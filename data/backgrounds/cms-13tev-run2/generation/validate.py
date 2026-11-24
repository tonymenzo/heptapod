"""Validation of the cms-13tev-run2 background library against the dimuon
background estimates of CMS-EXO-19-019 (arXiv:2103.02708, HEPData
ins1849964 v2, table "Data and estimated background yields in the dimuon
channel").

The samples pass the entry's prompt response and the analysis' dimuon
selection: two opposite-sign muons with pT > 53 GeV and |eta| < 2.4, the
single-muon trigger, 140 fb-1. Writes validation.json and validation.png. HEPTAPOD is this checkout, or $HEPTAPOD_DIR
and the entry from $EXPERIMENT_ENTRY.
"""
import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[4]
# The library's working directory: the background store's <experiment id>/ directory, holding samples/,
# histograms/ and the validation. The current directory unless LIBRARY_DIR says otherwise.
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))
ENTRY = Path(os.environ.get("EXPERIMENT_ENTRY", str(Path(__file__).resolve().parents[3] / "experiments" / "cms-13tev-run2@0.2.2")))
LUMI_FB = 140.0
EDGES = [120, 400, 600, 900, 1300, 1800, 13000]
GROUPS = {"DY": ["dy-ll-m60-120", "dy-ll-m120-400", "dy-ll-m400-1500", "dy-ll-m1500"],
          "ttbar + other": ["tt-2l", "tt-2l-m1000-3000", "tt-2l-m3000", "ww-2l", "ww-2l-m600"]}


def _run(sid):
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads((ENTRY / "entry.json").read_text())
    spec = copy.deepcopy(spec)
    spec["objects"]["mu"]["pt_min"] = 53
    region = next(r for r in spec["regions"] if r["id"] == "prompt")
    objs = scr.region_objects(spec, region)
    resp = scr.region_response(objs)
    trig = [t for t in spec["triggers"] if t["id"] == "single-muon-50"]
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    counts = [0.0] * (len(EDGES) - 1)
    n = 0
    for k, rec in enumerate(truth.records(WORK / meta["file"]["uri"])):
        ev = truth.build(rec)
        ev.index = k
        n += 1
        ev = resp.apply(ev)
        eff, _ = scr.trigger_efficiency(ev, objs, trig)
        mu = scr._passing(ev, objs, "mu")
        if eff == 0 or len(mu) < 2 or mu[0].charge * mu[1].charge >= 0:
            continue
        m = truth.mass(mu[0], mu[1])
        for b in range(len(EDGES) - 1):
            if EDGES[b] <= m < EDGES[b + 1]:
                counts[b] += eff
                break
    kf = meta["k_factor"]
    scale = meta["cross_section_pb"] * kf * 1000 * LUMI_FB / n
    return sid, [c * scale for c in counts]


def main():
    ids = sorted({s for v in GROUPS.values() for s in v})
    with Pool(len(ids)) as pool:
        res = dict(pool.map(_run, ids))
    hd = yaml.safe_load((ENTRY / "sources/hepdata/ins1849964-v2/data_and_estimated_background_yields_in_the_dimuon_channel.yaml").read_text())
    bins = [(v["low"], v["high"]) for v in hd["independent_variables"][0]["values"]]
    pub = {dv["header"]["name"]: [v["value"] for v in dv["values"]] for dv in hd["dependent_variables"]}
    pub_map = {"DY": pub["DY background estimate"], "ttbar + other": pub["ttbar + Other background estimate"]}
    rows = []
    for b, (lo, hi) in enumerate(bins):
        if lo < 120:
            continue
        i = EDGES.index(lo)
        row = {"mass_gev": [lo, hi], "observed": pub["Data"][b]}
        for g, sids in GROUPS.items():
            ours = sum(res[s][i] for s in sids)
            row[g] = {"library": ours, "published": pub_map[g][b], "ratio": ours / pub_map[g][b]}
        rows.append(row)
    out = {"target": "CMS-EXO-19-019, HEPData ins1849964 v2, dimuon background estimates by mass range",
           "selection": "two opposite-sign muons, pT > 53 GeV, |eta| < 2.4, single-muon-50 trigger, entry prompt response",
           "luminosity_fb": LUMI_FB, "rows": rows}
    (WORK / "validation.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['mass_gev'][0]:>5}-{r['mass_gev'][1]:<6} DY {r['DY']['library']:10.4g} / {r['DY']['published']:10.4g} = {r['DY']['ratio']:.2f}   "
              f"tt+other {r['ttbar + other']['library']:10.4g} / {r['ttbar + other']['published']:10.4g} = {r['ttbar + other']['ratio']:.2f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [f"{r['mass_gev'][0]:.0f}-{r['mass_gev'][1]:.0f}" for r in rows]
    for g, mk in (("DY", "o"), ("ttbar + other", "s")):
        ax.plot(x, [r[g]["ratio"] for r in rows], mk + "-", label=g)
    ax.axhline(1, color="k", lw=0.8)
    ax.axhspan(1 / 3, 3, color="0.9", zorder=0, label="factor 3")
    ax.set_yscale("log")
    ax.set_ylabel("library / published")
    ax.set_xlabel("m(mumu) [GeV]")
    ax.set_title("cms-13tev-run2 background library vs CMS-EXO-19-019 (dimuon)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(WORK / "validation.png", dpi=110)


if __name__ == "__main__":
    main()
