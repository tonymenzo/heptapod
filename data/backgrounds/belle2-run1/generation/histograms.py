"""Expected background events and histograms for each final state of the
library, through an experiment description.

    python histograms.py --experiment entry.json [--lumi 365]

Each event passes the description's prompt-region response (the electrons,
muons and photons from hadron decays kept where its objects record them, then
the efficiencies and resolutions), and counts for a final state when it has
at least the final state's objects and at most the counts the final state
bounds, at the description's thresholds, and one of the prompt region's
triggers fires; it is weighted by the cross section, the K-factor, the
exposure and the largest efficiency of the triggers that fire. Reads
samples/*.json in the library's working directory and HEPTAPOD from this
checkout, or $HEPTAPOD_DIR. Writes histograms/<final state>.json (the
selected events per sample, and per bin per sample for each observable) and
histograms/<final state>.png.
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


def lin(lo, hi, n):
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


MULT = lin(-0.5, 8.5, 9)
RECOIL = (r"recoil mass $M_{\mathrm{miss}}$ [GeV] (signed $\sqrt{|M^2|}$)", lin(-4, 11, 60))
# Each final state: its label, the objects it needs (at least), the counts
# it bounds (at most), and its observables (label, edges).
ROWS = {
    "2mu": ("two muons and no other track", {"mu": 2}, {"track": 2}, {
        "m_mumu": (r"$m_{\mu\mu}$ [GeV]", lin(0, 11, 55)),
        "p_mu1": ("leading muon momentum [GeV]", lin(0, 8, 40)),
        "m_miss": RECOIL,
        "n_gamma": ("photon multiplicity", MULT)}),
    "4mu": ("four muons and no other track", {"mu": 4}, {"track": 4}, {
        "m_4mu": (r"$m_{4\mu}$ [GeV]", lin(0, 11, 44)),
        "m_mumu_min": (r"smallest opposite-charge $m_{\mu\mu}$ [GeV]", lin(0, 10, 40)),
        "m_miss": RECOIL,
        "n_track": ("track multiplicity", MULT)}),
    "2mu-miss": ("two muons, missing momentum and no other track", {"mu": 2, "miss": 1}, {"track": 2}, {
        "m_miss": RECOIL,
        "m_mumu": (r"$m_{\mu\mu}$ [GeV]", lin(0, 11, 55)),
        "p_mu1": ("leading muon momentum [GeV]", lin(0, 8, 40)),
        "n_gamma": ("photon multiplicity", MULT)}),
    "2e": ("two electrons and no other track", {"e": 2}, {"track": 2}, {
        "m_ee": (r"$m_{ee}$ [GeV]", lin(0, 11, 55)),
        "p_e1": ("leading electron momentum [GeV]", lin(0, 8, 40)),
        "m_miss": RECOIL,
        "n_gamma": ("photon multiplicity", MULT)}),
    "3gamma": ("three photons and no track", {"gamma": 3}, {"track": 0}, {
        "m_gg_max": (r"largest $m_{\gamma\gamma}$ [GeV]", lin(0, 11, 55)),
        "m_3g": (r"$m_{3\gamma}$ [GeV]", lin(0, 12, 48)),
        "e_g1": ("leading photon energy [GeV]", lin(0, 8, 40)),
        "n_gamma": ("photon multiplicity", MULT)}),
    "gamma-miss": ("one photon, missing momentum and nothing else", {"gamma": 1, "miss": 1},
                   {"gamma": 1, "track": 0}, {
        "m_miss": RECOIL,
        "e_g1": ("photon energy [GeV]", lin(0, 8, 40)),
        "eta_g1": (r"photon $\eta$ (lab)", lin(-1.4, 2.0, 34)),
        "n_track": ("track multiplicity", MULT)}),
    "2track-miss": ("two tracks, missing momentum and no other track", {"track": 2, "miss": 1}, {"track": 2}, {
        "m_miss": RECOIL,
        "m_trk": (r"two-track mass [GeV] (pion masses)", lin(0, 11, 55)),
        "p_trk1": ("leading track momentum [GeV]", lin(0, 8, 40)),
        "n_gamma": ("photon multiplicity", MULT)}),
}
GROUPS = {
    "ee-mumu": (r"$\mu\mu(\gamma)$", "#4C72B0"),
    "ee-tautau": (r"$\tau\tau(\gamma)$", "#8172B3"),
    "ee-uds": (r"$q\bar{q}$, $q = u, d, s$", "#55A868"),
    "ee-cc": (r"$c\bar{c}$", "#64B5CD"),
    "ups4s-bb": (r"$\Upsilon(4S) \to B\bar{B}$", "#DD8452"),
    "ee-gg": (r"$\gamma\gamma$", "#C44E52"),
    "ee-bhabha": (r"Bhabha", "#937860"),
}


def signed_mass(p):
    m2 = p.e ** 2 - p.px ** 2 - p.py ** 2 - p.pz ** 2
    return math.copysign(math.sqrt(abs(m2)), m2)


def _passes(fs, ev, objs, scr):
    _, need, cap, _ = ROWS[fs]
    return scr._final_state_ok(ev, objs, need, cap)


def _values(fs, ev, objs, scr, truth):
    mu = scr._passing(ev, objs, "mu")
    el = scr._passing(ev, objs, "e")
    gam = scr._passing(ev, objs, "gamma")
    trk = scr._passing(ev, objs, "track")
    v = {"n_gamma": len(gam), "n_track": len(trk)}
    if "miss" in objs:
        v["m_miss"] = signed_mass(scr._missing(ev, objs))
    if len(mu) >= 2:
        v.update(m_mumu=truth.mass(mu[0], mu[1]), p_mu1=mu[0].p)
    if len(mu) >= 4:
        v["m_4mu"] = truth.mass(*mu[:4])
        pairs = [truth.mass(a, b) for i, a in enumerate(mu[:4]) for b in mu[i + 1:4] if a.charge == -b.charge]
        if pairs:
            v["m_mumu_min"] = min(pairs)
    if len(el) >= 2:
        v.update(m_ee=truth.mass(el[0], el[1]), p_e1=el[0].p)
    if gam:
        v.update(e_g1=gam[0].e, eta_g1=gam[0].eta)
    if len(gam) >= 3:
        v["m_3g"] = truth.mass(*gam[:3])
        v["m_gg_max"] = max(truth.mass(a, b) for i, a in enumerate(gam[:3]) for b in gam[i + 1:3])
    if len(trk) >= 2:
        a, b = (truth.P4(t.px, t.py, t.pz, math.sqrt(t.p ** 2 + 0.13957 ** 2)) for t in trk[:2])
        v.update(m_trk=truth.mass(a, b), p_trk1=trk[0].p)
    return v


def _fill(args):
    sid, rows, spec_path = args
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads(Path(spec_path).read_text())
    prompt = next(r for r in spec["regions"] if r["regime"] == "prompt")
    objs = scr.region_objects(spec, prompt)
    resp = scr.region_response(objs)
    ids = set(prompt.get("triggers") or [t["id"] for t in spec["triggers"]])
    trig = [t for t in spec["triggers"] if t["id"] in ids]
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    counts = {fs: {k: [0.0] * (len(o[1]) - 1) for k, o in ROWS[fs][3].items()} for fs in rows}
    selected = {fs: 0.0 for fs in rows}
    raw = {fs: 0 for fs in rows}
    n = 0
    for k, rec in enumerate(truth.records(WORK / meta["file"]["uri"])):
        ev = truth.build(rec)
        ev.index = k
        scr.drop_nonprompt(ev, objs)
        ev = resp.apply(ev)
        n += 1
        eff, _ = scr.trigger_efficiency(ev, objs, trig)
        if eff == 0:
            continue
        for fs in rows:
            if not _passes(fs, ev, objs, scr):
                continue
            selected[fs] += eff
            raw[fs] += 1
            for key, x in _values(fs, ev, objs, scr, truth).items():
                if key not in ROWS[fs][3]:
                    continue
                edges = ROWS[fs][3][key][1]
                for b in range(len(edges) - 1):
                    if edges[b] <= x < edges[b + 1]:
                        counts[fs][key][b] += eff
                        break
    return sid, meta, n, selected, counts, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--lumi", type=float, default=365.0)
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
        label, need, cap, obs = ROWS[fs]
        data = {"final_state": fs, "label": label, "requires": need, "cuts": {"at_most": cap},
                "luminosity_fb": a.lumi, "experiment": f"{spec['id']}@{spec.get('version', '')}",
                "selection": ("at least the final state's objects and at most its bounded counts, at the "
                              "description's thresholds after its prompt response, and a prompt-region trigger"),
                "samples": {}, "observables": {}}
        scale = {}
        for sid in sids:
            _, meta, n, selected, _, raw = res[sid]
            scale[sid] = meta["cross_section_pb"] * meta.get("k_factor", 1.0) * 1000 * a.lumi / n
            data["samples"][sid] = {"process": meta["process"], "cross_section_pb": meta["cross_section_pb"],
                                    "k_factor": meta.get("k_factor", 1.0), "generated": n,
                                    "selected_events": selected[fs] * scale[sid], "selected_mc": raw[fs],
                                    "level": meta["level"]}
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (key, (xl, edges)) in zip(axes.flat, obs.items()):
            per = {sid: [c * scale[sid] for c in res[sid][4][fs][key]] for sid in sids}
            data["observables"][key] = {"label": xl, "edges": edges, "events": per}
            bottom = [0.0] * (len(edges) - 1)
            for sid in sorted(per, key=lambda s: sum(per[s])):
                if not any(per[sid]):
                    continue
                name, color = GROUPS.get(sid, (sid, "0.5"))
                ax.bar(edges[:-1], per[sid], width=[edges[i + 1] - edges[i] for i in range(len(edges) - 1)],
                       bottom=bottom, align="edge", label=name, color=color, linewidth=0)
                bottom = [b + v for b, v in zip(bottom, per[sid])]
            ax.set_xlabel(xl)
            ax.set_ylabel(f"events / bin, {a.lumi:g} fb$^{{-1}}$")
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
        print(f"{fs:12s} {tot:12.4g}  " + ", ".join(f"{sid} {s['selected_events']:.3g} ({s['selected_mc']})"
                                                   for sid, s in data["samples"].items()))


if __name__ == "__main__":
    main()
