"""Validation of the atlas-13tev-run2 library against the background of the
ATLAS jet plus missing transverse momentum search (arXiv:2102.10874, 139
fb-1): the SM prediction in its signal region per inclusive missing-pT
threshold (the table labelled tab:srsum, IM0-IM12).

The search's signal-region selection is applied to the samples' truth
objects after the description's prompt response: missing pT above 200 GeV;
at most four jets with pT > 30 GeV and |eta| < 2.8, the leading one with
pT > 150 GeV and |eta| < 2.4; every such jet at least 0.4 in azimuth from the
missing pT (0.6 for missing pT up to 250 GeV); no electron with pT > 7 GeV
and |eta| < 2.47, no muon with pT > 7 GeV and |eta| < 2.5, no hadronic tau
with visible pT > 20 GeV and |eta| < 2.5 and no photon with pT > 10 GeV and
|eta| < 2.37 (Sec. 4 and the table labelled tab:regions); weighted by the description's met-200
trigger efficiency. The library's yield above each threshold is compared
with the search's prediction, which is normalised to data in its control
regions.

    python validate.py --experiment entry.json

Reads samples/*.json in the library's working directory (LIBRARY_DIR or the
current directory) and writes validation.json and validation.png there.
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
sys.path.insert(0, str(REPO / "data/backgrounds/cms-13tev-run2/generation"))

from generate import FINAL_STATES  # noqa: E402

# arXiv:2102.10874, the table labelled tab:srsum: inclusive signal regions, the SM prediction after the control-region fit.
THRESHOLDS = [200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
PREDICTED = [3120000, 1346000, 597000, 286000, 146400, 45550, 16800, 7070, 3180, 1560, 720, 407, 223]
PREDICTED_UNC = [40000, 16000, 8000, 4000, 2300, 1000, 500, 240, 130, 80, 60, 34, 19]
GROUPS = {"Z(nu nu) + jet": "zj-vvj", "W(l nu) + jet": "wj-lvj", "ttbar (dileptonic)": "tt-2l"}


def _dphi(a, b):
    d = abs(math.atan2(a.py, a.px) - math.atan2(b.py, b.px))
    return 2 * math.pi - d if d > math.pi else d


def _run(args):
    sid, spec_path = args
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads(Path(spec_path).read_text())
    prompt = next(r for r in spec["regions"] if r["regime"] == "prompt")
    objs = scr.region_objects(spec, prompt)
    resp = scr.region_response(objs)
    trig = [t for t in spec["triggers"] if t["id"] == "met-200"]
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    above = [0.0] * len(THRESHOLDS)
    n = 0
    for k, rec in enumerate(truth.records(WORK / meta["file"]["uri"])):
        ev = truth.build(rec)
        ev.index = k
        scr.drop_nonprompt(ev, objs)
        ev = resp.apply(ev)
        n += 1
        met = ev.met
        if met.pt <= 200:
            continue
        jets = [j for j in ev.jets if j.pt > 30 and abs(j.eta) < 2.8]
        if not jets or len(jets) > 4 or jets[0].pt <= 150 or abs(jets[0].eta) >= 2.4:
            continue
        if min(_dphi(j, met) for j in jets) <= (0.6 if met.pt <= 250 else 0.4):
            continue
        if any(o.pt > 7 and abs(o.eta) < 2.47 for o in ev.electrons):
            continue
        if any(o.pt > 7 and abs(o.eta) < 2.5 for o in ev.muons):
            continue
        if any(t.decay == "had" and t.visible is not None and t.visible.pt > 20 and abs(t.visible.eta) < 2.5
               for t in ev.taus):
            continue
        if any(o.pt > 10 and abs(o.eta) < 2.37 for o in ev.photons):
            continue
        eff, _ = scr.trigger_efficiency(ev, objs, trig)
        for i, t in enumerate(THRESHOLDS):
            if met.pt > t:
                above[i] += eff
    return sid, meta, n, above


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--lumi", type=float, default=139.0)
    a = ap.parse_args()
    sids = FINAL_STATES["jet-met"]
    with Pool(min(len(sids), 14)) as pool:
        res = pool.map(_run, [(sid, a.experiment) for sid in sids])
    per = {}
    for sid, meta, n, above in res:
        w = meta["cross_section_pb"] * meta.get("k_factor", 1.0) * 1000 * a.lumi / n
        per[sid] = [x * w for x in above]
    rows = []
    for i, t in enumerate(THRESHOLDS):
        lib = sum(v[i] for v in per.values())
        groups = {g: sum(v[i] for s, v in per.items() if s.startswith(p)) for g, p in GROUPS.items()}
        rows.append({"label": f"missing pT > {t} GeV", "met_min_gev": t, "library": lib, "published": PREDICTED[i], "published_unc": PREDICTED_UNC[i],
                     "ratio": lib / PREDICTED[i], "by_process": groups})
        print(f"MET > {t:5d}  library {lib:10.4g}  ATLAS {PREDICTED[i]:10.4g}  ratio {lib / PREDICTED[i]:.3f}  "
              + ", ".join(f"{g} {v:.3g}" for g, v in groups.items()))
    out = {"target": "ATLAS jet + missing pT search, arXiv:2102.10874, table tab:srsum: SM prediction per inclusive missing-pT region",
           "selection": " ".join(__doc__.split("\n\n")[1].split()), "luminosity_fb": a.lumi, "rows": rows}
    (WORK / "validation.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, rx) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.errorbar(THRESHOLDS, PREDICTED, yerr=PREDICTED_UNC, fmt="ko", label="ATLAS SM prediction (control-region fit)")
    bottom = [0.0] * len(THRESHOLDS)
    for g in GROUPS:
        vals = [r["by_process"][g] for r in rows]
        ax.bar(THRESHOLDS, vals, bottom=bottom, width=40, label=f"library: {g}", alpha=0.8)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_yscale("log")
    ax.set_ylabel(f"events above threshold, {a.lumi:g} fb$^{{-1}}$")
    ax.legend(fontsize=8, frameon=False)
    rx.plot(THRESHOLDS, [r["ratio"] for r in rows], "ko")
    rx.axhspan(1 / 3, 3, color="0.9")
    rx.axhline(1, color="0.5", lw=0.8)
    rx.set_ylim(0, 2)
    rx.set_ylabel("library / ATLAS")
    rx.set_xlabel("missing $p_T$ threshold [GeV]")
    fig.suptitle("atlas-13tev-run2 library against the ATLAS jet + missing $p_T$ search")
    fig.tight_layout()
    fig.savefig(WORK / "validation.png", dpi=100)


if __name__ == "__main__":
    main()
