"""Validation of the lhcb-13tev-run2 library against the LHCb measurement of
Z -> mu mu production at 13 TeV (arXiv:1607.06495): the cross section in its
fiducial acceptance, two muons with 2.0 < eta < 4.5 and pT > 20 GeV and a
dimuon mass between 60 and 120 GeV, 198.0 +- 0.9 (stat) +- 4.7 (syst) +- 7.7
(lumi) pb.

The fiducial selection is applied to the Drell-Yan samples' truth muons
(prompt, dressed with photons within 0.1), with no detector response, since
the measurement is corrected for it. The library's cross section, with its
K-factor, is compared with the measured one.

    python validate.py

Reads samples/*.json in the library's working directory (LIBRARY_DIR or the
current directory) and writes validation.json and validation.png there.
"""
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))

SAMPLES = ["dy-mumu-m1-12", "dy-mumu-m12-120"]
# arXiv:1607.06495, Sec. 6: the fiducial Z -> mu mu cross section and its uncertainties (pb).
MEASURED = {"pb": 198.0, "stat": 0.9, "syst": 4.7, "lumi": 7.7}


def _run(sid):
    from tools.truth import objects as truth

    meta = json.loads((WORK / "samples" / f"{sid}.json").read_text())
    sumw = sel = 0.0
    for rec in truth.records(WORK / meta["file"]["uri"]):
        ev = truth.build(rec)
        sumw += ev.weight
        mu = [m for m in ev.muons if m.prompt and m.pt > 20 and 2.0 < m.eta < 4.5]
        if len(mu) >= 2 and mu[0].charge * mu[1].charge < 0 and 60 < truth.mass(mu[0], mu[1]) < 120:
            sel += ev.weight
    return sid, meta, sumw, sel


def main():
    with Pool(len(SAMPLES)) as pool:
        res = pool.map(_run, SAMPLES)
    per = {sid: meta["cross_section_pb"] * meta["k_factor"] * sel / sumw for sid, meta, sumw, sel in res}
    lib = sum(per.values())
    unc = math.sqrt(sum(MEASURED[k] ** 2 for k in ("stat", "syst", "lumi")))
    row = {"label": "Z -> mu mu, 2.0 < eta < 4.5, pT > 20 GeV, 60 < m < 120 GeV", "library": lib,
           "published": MEASURED["pb"], "published_unc": unc, "ratio": lib / MEASURED["pb"], "by_sample": per,
           "selected_mc": {sid: None for sid in per}}
    print(f"Z fiducial: library {lib:.4g} pb  LHCb {MEASURED['pb']} +- {unc:.3g} pb  ratio {lib / MEASURED['pb']:.3f}  {per}")
    out = {"target": "LHCb Z -> mu mu fiducial cross section at 13 TeV, arXiv:1607.06495", "unit": "pb",
           "selection": " ".join(__doc__.split("\n\n")[1].split()), "rows": [row]}
    (WORK / "validation.json").write_text(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar([0], [MEASURED["pb"]], yerr=[unc], width=0.5, label="LHCb measurement")
    ax.bar([1], [lib], width=0.5, label="this library (truth muons, K-factor)")
    ax.text(0.5, max(lib, MEASURED["pb"]) * 1.08, f"ratio {lib / MEASURED['pb']:.2f}", ha="center")
    ax.set_xticks([0, 1], ["measured", "library"])
    ax.set_ylabel("fiducial cross section [pb]")
    ax.set_ylim(0, max(lib, MEASURED["pb"]) * 1.25)
    ax.set_title(r"$Z \to \mu\mu$, $2 < \eta < 4.5$, $p_T > 20$ GeV")
    fig.tight_layout()
    fig.savefig(WORK / "validation.png", dpi=100)


if __name__ == "__main__":
    main()
