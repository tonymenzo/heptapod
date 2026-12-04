"""Expected background events and histograms for each final state of the
library, through an experiment description.

    python histograms.py --experiment entry.json [--lumi 138] [--final-states gamma-gamma ...] [--jobs 14]

Each event passes the description's prompt-region response (efficiencies and
resolutions), and counts for a final state when it has the final state's
objects at the description's thresholds and one of the prompt region's
triggers fires; it is weighted by the cross section, the K-factor, the
exposure and the largest efficiency of the triggers that fire. Reads
samples/*.json in the library's working directory and HEPTAPOD from this checkout, or $HEPTAPOD_DIR. Writes
histograms/<final state>.json (the selected events per sample, and per bin
per sample for each observable) and histograms/<final state>.png, for every
final state or those --final-states names. Misidentified objects are not
counted here: the histograms hold genuine objects only.
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
# The library's working directory: the background store's <experiment id>/ directory, holding samples/,
# histograms/ and the validation. The current directory unless LIBRARY_DIR says otherwise.
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))

from generate import FINAL_STATES  # noqa: E402


def logbins(lo, hi, n):
    return [lo * (hi / lo) ** (i / n) for i in range(n + 1)]


def lin(lo, hi, n):
    return [lo + (hi - lo) * i / n for i in range(n + 1)]


MULT = lin(-0.5, 6.5, 7)
# Each final state: its label, the objects it needs, and its observables
# (label, edges, log x) computed from the objects that pass. CUTS adds a
# missing-pT threshold and vetoed objects where the final state needs them.
ROWS = {
    "2l": (r"two leptons ($e$, $\mu$)", {"l": 2}, {
        "m_ll": (r"$m_{\ell\ell}$ [GeV]", logbins(10, 10000, 60), True),
        "pt_l1": ("leading lepton $p_T$ [GeV]", logbins(5, 3000, 55), True),
        "eta_l1": (r"leading lepton $\eta$", lin(-2.5, 2.5, 50), False),
        "n_l": ("lepton multiplicity", MULT, False)}),
    "e-mu": ("an electron and a muon", {"e": 1, "mu": 1}, {
        "m_emu": (r"$m_{e\mu}$ [GeV]", logbins(10, 5000, 55), True),
        "pt_l1": ("leading lepton $p_T$ [GeV]", logbins(5, 3000, 55), True),
        "met": (r"$p_T^{\mathrm{miss}}$ [GeV]", logbins(1, 2000, 55), True),
        "n_l": ("lepton multiplicity", MULT, False)}),
    "3l": ("three leptons", {"l": 3}, {
        "m_3l": (r"$m_{3\ell}$ [GeV]", logbins(30, 5000, 50), True),
        "pt_l3": ("third lepton $p_T$ [GeV]", lin(0, 200, 40), False),
        "met": (r"$p_T^{\mathrm{miss}}$ [GeV]", logbins(1, 2000, 55), True),
        "n_l": ("lepton multiplicity", MULT, False)}),
    "4l": ("four leptons", {"l": 4}, {
        "m_4l": (r"$m_{4\ell}$ [GeV]", logbins(30, 3000, 60), True),
        "m_z1": ("$m_{Z_1}$ [GeV]", lin(4, 116, 56), False),
        "pt_l4": ("fourth lepton $p_T$ [GeV]", lin(0, 80, 40), False),
        "n_l": ("lepton multiplicity", MULT, False)}),
    "l-met": ("a lepton and missing $p_T$", {"l": 1}, {
        "mt": (r"$m_T(\ell, p_T^{\mathrm{miss}})$ [GeV]", logbins(10, 10000, 60), True),
        "met": (r"$p_T^{\mathrm{miss}}$ [GeV]", logbins(1, 5000, 60), True),
        "pt_l1": ("leading lepton $p_T$ [GeV]", logbins(5, 5000, 60), True),
        "n_l": ("lepton multiplicity", MULT, False)}),
    "gamma-gamma": ("two photons", {"gamma": 2}, {
        "m_gg": (r"$m_{\gamma\gamma}$ [GeV]", logbins(20, 5000, 55), True),
        "pt_g1": ("leading photon $p_T$ [GeV]", logbins(20, 3000, 50), True),
        "eta_g1": (r"leading photon $\eta$", lin(-2.5, 2.5, 50), False),
        "n_gamma": ("photon multiplicity", MULT, False)}),
    "3gamma": ("three photons", {"gamma": 3}, {
        "m_3g": (r"$m_{3\gamma}$ [GeV]", logbins(30, 5000, 50), True),
        "pt_g1": ("leading photon $p_T$ [GeV]", logbins(20, 3000, 50), True),
        "pt_g3": ("third photon $p_T$ [GeV]", lin(0, 200, 40), False),
        "n_gamma": ("photon multiplicity", MULT, False)}),
    "gamma-met": ("a photon and missing $p_T$", {"gamma": 1}, {
        "pt_g1": ("leading photon $p_T$ [GeV]", logbins(100, 4000, 45), True),
        "met": (r"$p_T^{\mathrm{miss}}$ [GeV]", logbins(1, 4000, 55), True),
        "eta_g1": (r"leading photon $\eta$", lin(-2.5, 2.5, 50), False),
        "n_gamma": ("photon multiplicity", MULT, False)}),
    "jet-met": ("jets and missing $p_T$", {"jet": 1}, {
        "met": (r"$p_T^{\mathrm{miss}}$ [GeV]", logbins(100, 5000, 50), True),
        "pt_j1": ("leading jet $p_T$ [GeV]", logbins(30, 5000, 50), True),
        "ht": ("$H_T$ [GeV]", logbins(30, 8000, 50), True),
        "n_jet": ("jet multiplicity", MULT, False)}),
}
# Each process (its samples' ids without the mass or pT slice): a label and a
# fixed colour, so a process looks the same in every figure.
GROUPS = {
    "dy-ll": (r"Drell-Yan $\ell\ell$", "#4C72B0"),
    "dy-tautau": (r"Drell-Yan $\tau\tau$", "#8172B3"),
    "tt-2l": (r"$t\bar{t}$", "#DD8452"),
    "ww-2l": (r"$WW$", "#55A868"),
    "wz-3l": (r"$WZ$", "#C44E52"),
    "zz-4l": (r"$ZZ$", "#937860"),
    "w-lv": (r"$W \to \ell\nu$", "#64B5CD"),
    "aa": (r"$\gamma\gamma$", "#4C72B0"),
    "aj": (r"$\gamma$ + jet", "#DD8452"),
    "za-vva": (r"$Z(\nu\nu)\gamma$", "#55A868"),
    "wa-lva": (r"$W(\ell\nu)\gamma$", "#C44E52"),
    "zj-vvj": (r"$Z(\nu\nu)$ + jet", "#4C72B0"),
    "wj-lvj": (r"$W(\ell\nu)$ + jet", "#64B5CD"),
}


def group(sid):
    import re
    return re.sub(r"-(m|pt)\d+(-\d+)?$", "", sid)


CUTS = {
    "l-met": {"met_min": 30},
    "gamma-met": {"met_min": 100, "veto": ["l"]},
    "jet-met": {"met_min": 250, "veto": ["l", "gamma"]},
}


def _passes(fs, ev, objs, scr):
    if not all(len(scr._passing(ev, objs, o)) >= c for o, c in ROWS[fs][1].items()):
        return False
    c = CUTS.get(fs, {})
    if ev.met.pt < c.get("met_min", 0.0):
        return False
    return not any(scr._passing(ev, objs, o) for o in c.get("veto", []))


def _values(fs, ev, objs, scr, truth):
    lep = scr._passing(ev, objs, "l")
    gam = scr._passing(ev, objs, "gamma")
    jets = scr._passing(ev, objs, "jet")
    met = ev.met.pt
    v = {}
    if fs in ("2l", "3l", "4l", "e-mu", "l-met"):
        v["n_l"] = len(lep)
    if fs == "2l" and len(lep) >= 2:
        v.update(m_ll=truth.mass(lep[0], lep[1]), pt_l1=lep[0].pt, eta_l1=lep[0].eta)
    if fs == "e-mu":
        e, mu = scr._passing(ev, objs, "e"), scr._passing(ev, objs, "mu")
        if e and mu:
            v.update(m_emu=truth.mass(e[0], mu[0]), pt_l1=max(e[0].pt, mu[0].pt), met=met)
    if fs == "3l" and len(lep) >= 3:
        v.update(m_3l=truth.mass(*lep[:3]), pt_l3=lep[2].pt, met=met)
    if fs == "4l" and len(lep) >= 4:
        v.update(m_4l=truth.mass(*lep[:4]), pt_l4=lep[3].pt)
        pairs = [(a, b) for i, a in enumerate(lep) for b in lep[i + 1:] if a.pid == -b.pid]
        if pairs:
            v["m_z1"] = min((truth.mass(a, b) for a, b in pairs), key=lambda m: abs(m - 91.19))
    if fs == "l-met" and lep:
        v.update(mt=truth.mt(lep[0], ev.met), met=met, pt_l1=lep[0].pt)
    if fs in ("gamma-gamma", "gamma-met", "3gamma"):
        v["n_gamma"] = len(gam)
    if fs == "3gamma" and len(gam) >= 3:
        v.update(m_3g=truth.mass(*gam[:3]), pt_g1=gam[0].pt, pt_g3=gam[2].pt)
    if fs == "gamma-gamma" and len(gam) >= 2:
        v.update(m_gg=truth.mass(gam[0], gam[1]), pt_g1=gam[0].pt, eta_g1=gam[0].eta)
    if fs == "gamma-met" and gam:
        v.update(pt_g1=gam[0].pt, met=met, eta_g1=gam[0].eta)
    if fs == "jet-met":
        v["n_jet"] = len(jets)
        if jets:
            v.update(met=met, pt_j1=jets[0].pt, ht=sum(j.pt for j in jets))
    return v


def _fill(args):
    sid, rows, spec_path = args
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads(Path(spec_path).read_text())
    prompt = next(r for r in spec["regions"] if r["regime"] == "prompt")
    objs = scr.region_objects(spec, prompt)
    resp = scr.region_response(objs)
    trig = [t for t in spec["triggers"] if t["id"] in set(prompt.get("triggers") or [t["id"] for t in spec["triggers"]])]
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    counts = {fs: {k: [0.0] * (len(o[1]) - 1) for k, o in ROWS[fs][2].items()} for fs in rows}
    selected = {fs: 0.0 for fs in rows}
    n = 0
    for k, rec in enumerate(truth.records(WORK / meta["file"]["uri"])):
        ev = truth.build(rec)
        ev.index = k
        ev = resp.apply(ev)
        n += 1
        eff, _ = scr.trigger_efficiency(ev, objs, trig)
        if eff == 0:
            continue
        for fs in rows:
            ok = _passes(fs, ev, objs, scr)
            vals = _values(fs, ev, objs, scr, truth)
            if ok:
                selected[fs] += eff
            for key, x in vals.items():
                if not ok and not key.startswith("n_"):
                    continue
                edges = ROWS[fs][2][key][1]
                for b in range(len(edges) - 1):
                    if edges[b] <= x < edges[b + 1]:
                        counts[fs][key][b] += eff
                        break
    return sid, meta, n, selected, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--lumi", type=float, default=138.0)
    ap.add_argument("--final-states", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    chosen = {fs: sids for fs, sids in FINAL_STATES.items() if not a.final_states or fs in a.final_states}
    by_sample = {}
    for fs, sids in chosen.items():
        for sid in sids:
            by_sample.setdefault(sid, []).append(fs)
    jobs = [(sid, rows, a.experiment) for sid, rows in by_sample.items()]
    with Pool(min(len(jobs), a.jobs)) as pool:
        res = {r[0]: r for r in pool.map(_fill, jobs)}
    outdir = WORK / "histograms"
    outdir.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = json.loads(Path(a.experiment).read_text())
    for fs, sids in chosen.items():
        label, need, obs = ROWS[fs]
        data = {"final_state": fs, "label": label, "requires": need, "cuts": CUTS.get(fs, {}), "luminosity_fb": a.lumi,
                "experiment": f"{spec['id']}@{spec.get('version', '')}",
                "selection": "the objects at the description's thresholds after its prompt response, and a prompt-region trigger",
                "samples": {}, "observables": {}}
        scale = {}
        for sid in sids:
            _, meta, n, selected, _ = res[sid]
            scale[sid] = meta["cross_section_pb"] * meta.get("k_factor", 1.0) * 1000 * a.lumi / n
            data["samples"][sid] = {"process": meta["process"], "cross_section_pb": meta["cross_section_pb"],
                                    "k_factor": meta.get("k_factor", 1.0), "generated": n,
                                    "selected_events": selected[fs] * scale[sid],
                                    "selected_mc": round(selected[fs]),
                                    "level": meta["level"]}
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (key, (xl, edges, logx)) in zip(axes.flat, obs.items()):
            per = {sid: [c * scale[sid] for c in res[sid][4][fs][key]] for sid in sids}
            data["observables"][key] = {"label": xl, "edges": edges, "events": per}
            groups = {}
            for sid, v in per.items():
                g = group(sid)
                groups[g] = [a + b for a, b in zip(groups.get(g, [0.0] * len(v)), v)]
            bottom = [0.0] * (len(edges) - 1)
            for g in sorted(groups, key=lambda g: sum(groups[g])):
                if not any(groups[g]):
                    continue
                name, color = GROUPS.get(g, (g, "0.5"))
                ax.bar(edges[:-1], groups[g], width=[edges[i + 1] - edges[i] for i in range(len(edges) - 1)],
                       bottom=bottom, align="edge", label=name, color=color, linewidth=0)
                bottom = [b + v for b, v in zip(bottom, groups[g])]
            ax.set_xlabel(xl)
            ax.set_ylabel(f"events / bin, {a.lumi:g} fb$^{{-1}}$")
            if logx:
                ax.set_xscale("log")
            if any(bottom):
                ax.set_yscale("log")
                ax.set_ylim(bottom=max(min(v for v in bottom if v > 0) * 0.5, 1e-3))
        handles, labels = axes.flat[0].get_legend_handles_labels()
        axes.flat[0].legend(handles[::-1], labels[::-1], fontsize=8, frameon=False)
        fig.suptitle(f"{spec['id']} background, {label}: Pythia 8 full events, K-factors, the description's response and triggers")
        fig.tight_layout()
        fig.savefig(outdir / f"{fs}.png", dpi=100)
        plt.close(fig)
        (outdir / f"{fs}.json").write_text(json.dumps(data))
        tot = sum(s["selected_events"] for s in data["samples"].values())
        print(f"{fs:12s} {tot:12.4g}  " + ", ".join(f"{sid} {s['selected_events']:.3g}" for sid, s in data["samples"].items()))


if __name__ == "__main__":
    main()
