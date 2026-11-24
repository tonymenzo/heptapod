"""Expected background events and histograms for each final state of the
library, through an experiment description.

    python histograms.py --experiment entry.json [--lumi 5.4]

Each record passes the description's prompt-region response (the muons from
hadron decays kept as its objects say, then the efficiencies and
resolutions) and counts for a final state when it has the final state's
objects at the description's thresholds and one of the prompt region's
triggers fires. A record's expected events are the sample's cross section,
K-factor and exposure times its weight over the sample's summed weight, times
the largest efficiency of the triggers that fire. Reads samples/*.json in the
library's working directory (LIBRARY_DIR or the current directory) and
HEPTAPOD from this checkout, or $HEPTAPOD_DIR. Writes histograms/<final
state>.json and histograms/<final state>.png.
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate import FINAL_STATES  # noqa: E402


def logbins(lo, hi, n):
    return [lo * (hi / lo) ** (i / n) for i in range(n + 1)]


def lin(lo, hi, n):
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


ROWS = {
    "2mu": ("two muons", {"mu": 2}, {
        "m_mumu": (r"$m_{\mu\mu}$ [GeV]", logbins(0.2, 120, 90), True),
        "pt_mumu": (r"dimuon $p_T$ [GeV]", logbins(0.1, 100, 45), True),
        "eta_mu1": (r"leading muon $\eta$", lin(2.0, 4.5, 25), False),
        "p_mu2": ("second muon momentum [GeV]", logbins(5, 1000, 46), True)}),
}
GROUPS = {
    "dy-mumu-m1-12": (r"Drell-Yan $\mu\mu$, $1 < m < 12$ GeV", "#4C72B0"),
    "dy-mumu-m12-120": (r"Drell-Yan $\mu\mu$, $12 < m < 120$ GeV", "#64B5CD"),
    "onia-cc": (r"prompt $J/\psi$, $\psi(2S)$", "#DD8452"),
    "onia-bb": (r"$\Upsilon(1S, 2S, 3S)$", "#C44E52"),
    "lightmeson-mumu": (r"$\eta, \rho, \omega, \phi, \eta'$", "#55A868"),
}


def _values(ev, objs, scr, truth):
    mu = scr._passing(ev, objs, "mu")
    if len(mu) < 2:
        return {}
    pair = truth.total([mu[0], mu[1]])
    return {"m_mumu": truth.mass(mu[0], mu[1]), "pt_mumu": pair.pt, "eta_mu1": mu[0].eta, "p_mu2": mu[1].p}


def _fill(args):
    sid, rows, spec_path = args
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads(Path(spec_path).read_text())
    prompt = next(r for r in spec["regions"] if r["id"] == "prompt")
    objs = scr.region_objects(spec, prompt)
    resp = scr.region_response(objs)
    ids = set(prompt.get("triggers") or [t["id"] for t in spec["triggers"]])
    trig = [t for t in spec["triggers"] if t["id"] in ids]
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    counts = {fs: {k: [0.0] * (len(o[1]) - 1) for k, o in ROWS[fs][2].items()} for fs in rows}
    selected = {fs: 0.0 for fs in rows}
    raw = {fs: 0 for fs in rows}
    sumw = 0.0
    for k, rec in enumerate(truth.records(WORK / meta["file"]["uri"])):
        ev = truth.build(rec)
        ev.index = k
        sumw += ev.weight
        scr.drop_nonprompt(ev, objs)
        ev = resp.apply(ev)
        eff, _ = scr.trigger_efficiency(ev, objs, trig)
        if eff == 0:
            continue
        for fs in rows:
            if not scr._final_state_ok(ev, objs, ROWS[fs][1]):
                continue
            w = ev.weight * eff
            selected[fs] += w
            raw[fs] += 1
            for key, x in _values(ev, objs, scr, truth).items():
                edges = ROWS[fs][2][key][1]
                for b in range(len(edges) - 1):
                    if edges[b] <= x < edges[b + 1]:
                        counts[fs][key][b] += w
                        break
    return sid, meta, sumw, selected, counts, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--lumi", type=float, default=5.4)
    a = ap.parse_args()
    by_sample = {}
    for fs, sids in FINAL_STATES.items():
        for sid in sids:
            by_sample.setdefault(sid, []).append(fs)
    jobs = [(sid, rows, a.experiment) for sid, rows in by_sample.items()]
    with Pool(min(len(jobs), 14)) as pool:
        res = {r[0]: r for r in pool.map(_fill, jobs)}
    outdir = WORK / "histograms"
    outdir.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = json.loads(Path(a.experiment).read_text())
    for fs, sids in FINAL_STATES.items():
        label, need, obs = ROWS[fs]
        data = {"final_state": fs, "label": label, "requires": need, "cuts": {}, "luminosity_fb": a.lumi,
                "experiment": f"{spec['id']}@{spec.get('version', '')}",
                "selection": ("the objects at the description's thresholds after its prompt response (muons from the "
                              "collision vertex), and a prompt-region trigger"),
                "samples": {}, "observables": {}}
        scale = {}
        for sid in sids:
            _, meta, sumw, selected, _, raw = res[sid]
            scale[sid] = meta["cross_section_pb"] * meta.get("k_factor", 1.0) * 1000 * a.lumi / sumw
            data["samples"][sid] = {"process": meta["process"], "cross_section_pb": meta["cross_section_pb"],
                                    "k_factor": meta.get("k_factor", 1.0), "generated": meta["generated"],
                                    "records": meta["events"], "selected_events": selected[fs] * scale[sid],
                                    "selected_mc": raw[fs], "level": meta["level"]}
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (key, (xl, edges, logx)) in zip(axes.flat, obs.items()):
            per = {sid: [c * scale[sid] for c in res[sid][4][fs][key]] for sid in sids}
            data["observables"][key] = {"label": xl, "edges": edges, "events": per}
            bottom = [0.0] * (len(edges) - 1)
            for sid in sorted(per, key=lambda x: sum(per[x])):
                if not any(per[sid]):
                    continue
                name, color = GROUPS.get(sid, (sid, "0.5"))
                ax.bar(edges[:-1], per[sid], width=[edges[i + 1] - edges[i] for i in range(len(edges) - 1)],
                       bottom=bottom, align="edge", label=name, color=color, linewidth=0)
                bottom = [b + v for b, v in zip(bottom, per[sid])]
            ax.set_xlabel(xl)
            ax.set_ylabel(f"events / bin, {a.lumi:g} fb$^{{-1}}$")
            if logx:
                ax.set_xscale("log")
            if any(bottom):
                ax.set_yscale("log")
                ax.set_ylim(bottom=max(min(v for v in bottom if v > 0) * 0.5, 1e-1))
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[0].legend(handles[::-1], labels[::-1], fontsize=8, frameon=False)
        fig.suptitle(f"{spec['id']} background, {label}: Pythia 8 full events, the description's response and triggers")
        fig.tight_layout()
        fig.savefig(outdir / f"{fs}.png", dpi=100)
        plt.close(fig)
        (outdir / f"{fs}.json").write_text(json.dumps(data))
        tot = sum(s["selected_events"] for s in data["samples"].values())
        print(f"{fs:6s} {tot:12.4g}  " + ", ".join(f"{sid} {s['selected_events']:.3g} ({s['selected_mc']})"
                                                for sid, s in data["samples"].items()))


if __name__ == "__main__":
    main()
