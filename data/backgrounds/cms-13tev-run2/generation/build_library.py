"""Assemble a background library for an experiment description from the samples, the
histograms and the validation in the library's working directory, and the
experiment description.

    python build_library.py --experiment <description dir> --out <data>/backgrounds/<id>

Copies the generation scripts, histograms and validation into the output
directory and writes library.json there: the final states with their
samples and expected events, the backgrounds the description states for its
non-prompt regions, every sample with its settings and hashes, the
validation, and the limitations.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The library's working directory: the background store's <experiment id>/ directory, holding samples/,
# histograms/ and the validation. The current directory unless LIBRARY_DIR says otherwise.
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())

from generate import FINAL_STATES  # noqa: E402

DESCRIPTION = ("Standard Model backgrounds for the common final states at this experiment, generated once as full events "
               "with Pythia 8 (showers, multiparton interactions, hadronization) and reused by every theory screened against it. "
               "Each final state lists the processes that make it and the events expected after the description's thresholds, "
               "efficiencies and triggers.")
QUOTED = [
    {"id": "multijet", "label": "jets only (dijet and multijet)",
     "treatment": "QCD multijet production is not simulated: the hard process misses the jet energy response and the tails. A dijet signal is compared with the background fitted to data in the CMS dijet search, quoted per dijet-mass bin from its HEPData record when a theory needs it.",
     "cite": ["trig-ht"]},
    {"id": "nonprompt", "label": "same-sign and nonprompt leptons, and multijet events faking leptons or photons",
     "treatment": "The screen makes photons and electrons from the samples' jets, and photons from their electrons, at the description's misidentification rates, as weights per event. Multijet production is simulated only at 20 < pT < 100 GeV (jj-pt20-100, in the three-photon final state), and nonprompt leptons from heavy-flavour decays are not counted. Where these matter they are quoted from the published search whose final state matches the theory's.",
     "cite": []},
]
LIMITATIONS = [
    "Events are stored as truth objects: jets are anti-$k_t$ $R = 0.4$ above 20 GeV, and isolation is available in a cone of 0.3 only. There is no pileup.",
    "Missing $p_T$ is the vector sum of the invisible particles; mismeasured jets never fake it.",
    "The final states' events and histograms count genuine objects only; the screen adds the samples' jets misidentified as photons and electrons, and electrons misidentified as photons, at the description's rates. The jets are particle-level jets above 20 GeV, so misidentified objects below about 16 GeV are not made.",
    "Mass and $p_T$ slices are generated separately and summed; W and Z plus jet samples are used only where a jet and large missing $p_T$ are required, so they do not overlap the inclusive W samples.",
    r"K-factors are applied to Drell-Yan (also to tau pairs) and $t\bar{t}$; the other processes are at leading order, an assumption that typically underestimates them by 10-50%.",
    "The description has no single-electron trigger yet, so final states with one electron are recorded only through the other triggers.",
    r"Not yet included: $tW$, $t\bar{t}V$, triboson, photon-initiated dileptons, and the backgrounds quoted on demand.",
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy(src, out, rel):
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.samefile(src)):
        shutil.copyfile(src, dst)
    return {"uri": rel, "sha256": sha(dst)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    entry = json.loads((Path(a.experiment) / "entry.json").read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = {"experiment": f"{entry['id']}@{entry['version']}", "description": DESCRIPTION,
           "generation": {f: copy(HERE / f, out, f"generation/{f}")
                          for f in ("generate.py", "histograms.py", "validate.py", "build_library.py")},
           "final_states": {}, "stated": [], "quoted": QUOTED, "samples": [], "validation": None,
           "limitations": LIMITATIONS}
    for fs in FINAL_STATES:
        h = json.loads((WORK / "histograms" / f"{fs}.json").read_text())
        lib["luminosity_fb"] = h["luminosity_fb"]
        rows = sorted(h["samples"].items(), key=lambda kv: -kv[1]["selected_events"])
        lib["final_states"][fs] = {
            "label": h["label"], "requires": h["requires"], "cuts": h.get("cuts", {}), "selection": h["selection"],
            "samples": [{"id": sid, "events": s["selected_events"], "selected_mc": s["selected_mc"]} for sid, s in rows],
            "events": sum(s["selected_events"] for _, s in rows),
            "histograms": {"data": copy(WORK / "histograms" / f"{fs}.json", out, f"histograms/{fs}.json"),
                           "figure": copy(WORK / "histograms" / f"{fs}.png", out, f"histograms/{fs}.png")},
            "observables": {k: v["label"] for k, v in h["observables"].items()}}
    for r in entry.get("regions") or []:
        if r.get("regime") != "prompt" and r.get("background"):
            b = r["background"]
            lib["stated"].append({"region": r["id"], "regime": r["regime"], "events": b["events"],
                                  "rel_unc": b.get("rel_unc"), "luminosity_fb": (r.get("exposure") or entry["exposure"]).get("luminosity_fb"),
                                  "cite": b.get("cite"), "rationale": b.get("rationale")})
    for f in sorted((WORK / "samples").glob("*.json")):
        m = json.loads(f.read_text())
        m["final_states"] = [fs for fs, sids in FINAL_STATES.items() if m["id"] in sids]
        lib["samples"].append(m)
    v = json.loads((WORK / "validation.json").read_text())
    lib["validation"] = {"final_state": "2l", "target": v["target"], "selection": v["selection"],
                         "luminosity_fb": v["luminosity_fb"], "rows": v["rows"], "tolerance": 3.0,
                         "passed": all(1 / 3 <= r[g]["ratio"] <= 3 for r in v["rows"] for g in ("DY", "ttbar + other")),
                         "cite": "dimuon-yields",
                         "result": copy(WORK / "validation.json", out, "validation.json"),
                         "figure": copy(WORK / "validation.png", out, "validation.png")}
    lib["final_states"]["2l"]["validated"] = True
    (out / "library.json").write_text(json.dumps(lib, indent=1) + "\n")
    print("final states", {k: f"{v['events']:.3g}" for k, v in lib["final_states"].items()})


if __name__ == "__main__":
    main()
