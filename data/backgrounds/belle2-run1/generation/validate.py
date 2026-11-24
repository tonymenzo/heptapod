"""Validation of the belle2-run1 library against the dimuon and digamma
yields of the Belle II luminosity measurement (arXiv:2407.00965, Table 3 and
Sec. 4).

The measurement's selection is applied to the samples' truth objects, with
the description's acceptance and no other response: the two highest-momentum
oppositely charged tracks, both muons (dimuon: the measurement's limit of
0.5 GeV on a muon track's calorimeter energy, which rejects electrons) or the
two highest-energy photons (digamma), each with c.m. energy between 2.50 and 5.82 GeV, the higher above
3 GeV (dimuon) or 4 GeV (digamma), back to back within 5 degrees in polar
and azimuthal angle (2.5 degrees in azimuth for digamma) in the c.m. frame,
lab polar angles between 37.8 and 120.5 degrees, and for dimuon a pair mass
above 9 GeV. The library's yield in the measured luminosity is compared with
the yield the measurement's simulation predicts, N_obs / (f_L1 f_HLT) =
sigma epsilon L: the trigger corrections are those of simulated to recorded
events, which truth objects do not need.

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate import BETA, SAMPLES  # noqa: E402

# Table 3 of arXiv:2407.00965: N_obs, f_L1, f_HLT and the measured luminosity per channel.
TARGET = {
    "dimuon": {"n_obs": 1.2344e8, "f_l1": 1.1719, "f_hlt": 0.9987, "luminosity_fb": 361.97,
               "sigma_nb": 1.1472, "epsilon": 0.2540},
    "digamma": {"n_obs": 3.1228e8, "f_l1": 1.0140, "f_hlt": 0.9971, "luminosity_fb": 366.57,
                "sigma_nb": 5.0686, "epsilon": 0.1653},
}


def cm(o):
    g = 1 / math.sqrt(1 - BETA**2)
    pz, e = g * (o.pz - BETA * o.e), g * (o.e - BETA * o.pz)
    return o.px, o.py, pz, e


def angles(v):
    px, py, pz, _ = v
    return math.degrees(math.atan2(math.hypot(px, py), pz)), math.degrees(math.atan2(py, px))


def passes(a, b, channel):
    va, vb = cm(a), cm(b)
    if va[3] < vb[3]:
        a, b, va, vb = b, a, vb, va
    if not all(2.50 <= v[3] <= 5.82 for v in (va, vb)):
        return False
    if va[3] <= (3.0 if channel == "dimuon" else 4.0):
        return False
    (ta, pa), (tb, pb) = angles(va), angles(vb)
    if abs(ta + tb - 180) >= 5:
        return False
    if abs(abs(pa - pb) - 180) >= (5 if channel == "dimuon" else 2.5):
        return False
    for o in (a, b):
        th = math.degrees(math.atan2(o.pt, o.pz))
        if not 37.8 < th < 120.5:
            return False
    if channel == "dimuon":
        e = va[3] + vb[3]
        p = [va[k] + vb[k] for k in range(3)]
        if math.sqrt(max(e * e - sum(x * x for x in p), 0.0)) <= 9.0:
            return False
    return True


def _run(args):
    sid, spec_path = args
    from tools.experiment import screen as scr
    from tools.truth import objects as truth

    spec = json.loads(Path(spec_path).read_text())
    objs = scr.region_objects(spec, next(r for r in spec["regions"] if r["regime"] == "prompt"))
    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    n, sel = 0, {"dimuon": 0, "digamma": 0}
    for rec in truth.records(WORK / meta["file"]["uri"]):
        ev = truth.build(rec)
        n += 1
        trk = sorted(scr._passing(ev, objs, "track"), key=lambda o: -o.p)
        if (len(trk) >= 2 and trk[0].charge * trk[1].charge < 0 and abs(trk[0].pid) == abs(trk[1].pid) == 13
                and passes(trk[0], trk[1], "dimuon")):
            sel["dimuon"] += 1
        gam = sorted(scr._passing(ev, objs, "gamma"), key=lambda o: -o.e)
        if len(gam) >= 2 and passes(gam[0], gam[1], "digamma"):
            sel["digamma"] += 1
    return sid, meta, n, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    a = ap.parse_args()
    with Pool(len(SAMPLES)) as pool:
        res = pool.map(_run, [(sid, a.experiment) for sid in SAMPLES])
    rows = []
    for ch, t in TARGET.items():
        lumi_pb = t["luminosity_fb"] * 1000
        per = {sid: meta["cross_section_pb"] * meta["k_factor"] * lumi_pb * sel[ch] / n for sid, meta, n, sel in res}
        lib = sum(per.values())
        pub = t["n_obs"] / (t["f_l1"] * t["f_hlt"])
        rows.append({"channel": ch, "luminosity_fb": t["luminosity_fb"], "library": lib, "published": pub,
                     "ratio": lib / pub, "by_sample": per,
                     "selected_mc": {sid: sel[ch] for sid, _, _, sel in res},
                     "measurement": t})
        print(f"{ch:8s} library {lib:.4g}  published sigma*eps*L {pub:.4g}  ratio {lib / pub:.3f}  "
              + ", ".join(f"{s} {v:.3g}" for s, v in sorted(per.items(), key=lambda kv: -kv[1]) if v))
    out = {"target": "Belle II luminosity measurement, arXiv:2407.00965, Table 3: N_obs / (f_L1 f_HLT) per channel",
           "selection": __doc__.split("\n\n")[1].replace("\n", " "), "rows": rows}
    (WORK / "validation.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [r["published"] for r in rows], width=0.4, label="measurement's simulation, N_obs/(f_L1 f_HLT)")
    ax.bar([i + 0.2 for i in x], [r["library"] for r in rows], width=0.4, label="this library (truth objects)")
    for i, r in enumerate(rows):
        ax.text(i, max(r["published"], r["library"]) * 1.02, f"ratio {r['ratio']:.2f}", ha="center")
    ax.set_xticks(list(x), [r["channel"] for r in rows])
    ax.set_ylabel("events")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("belle2-run1 library against the luminosity measurement")
    fig.tight_layout()
    fig.savefig(WORK / "validation.png", dpi=100)


if __name__ == "__main__":
    main()
