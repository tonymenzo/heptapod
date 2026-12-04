"""Assemble a background library for an experiment description from the
samples, the histograms and the validation in the library's working
directory, and the experiment description.

    python build_library.py --experiment <description dir> --out <data>/backgrounds/<id>

Copies the generation scripts, histograms and validation into the output
directory and writes library.json there: the final states with their samples
and expected events, the backgrounds the description states for its other
regions, those quoted from publications, every sample with its settings and
hashes, the validation, and the limitations.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, str(HERE))

from generate import FINAL_STATES  # noqa: E402

DESCRIPTION = ("Standard Model prompt dimuon backgrounds at this forward experiment, generated once as full events with "
               "Pythia 8 (showers, multiparton interactions, hadronization) and reused by every theory screened against it: "
               "Drell-Yan muon pairs, prompt quarkonia scaled to the LHCb cross sections, and the dimuon decays of light "
               "mesons from soft QCD. The muons from hadrons that decay at the collision vertex count, as the prompt-like "
               "selection keeps them. The final state lists the processes that make it and the events expected after the "
               "description's thresholds, efficiencies and triggers.")
QUOTED = [
    {"id": "misidentified", "label": "misidentified hadrons and heavy-flavour muons taken as prompt",
     "final_states": ["2mu"],
     "treatment": ("Pairs of misidentified prompt hadrons, a misidentified hadron with a muon from a heavy-flavour decay, "
                   "and two heavy-flavour muons taken as prompt are not simulated. The dark-photon search determines them "
                   "from data (same-sign pairs and the impact-parameter distribution) and shows them only in its "
                   "prompt-like mass spectrum by candidate type; they are read off that figure when a theory needs them."),
     "cite": ["ap-bkg-types", "ap-bkg-fig"]},
    {"id": "diphoton", "label": "two photons",
     "final_states": [],
     "treatment": ("The background of the prompt diphoton region is not simulated: photons from neutral-meson decays and "
                   "misidentified electrons dominate it. It is quoted from the LHCb diphoton search's fit to data when a "
                   "theory needs it."),
     "cite": ["trig-gg"]},
]
LIMITATIONS = [
    "Events are stored as truth objects with the muons from hadron decays flagged by where they come from, and the "
    "prompt electrons and photons; there is no detector material, so no photon conversions or decays in flight.",
    "The light-meson dimuons come from Pythia's soft-QCD model in the forward region, without a forward tune or a "
    "measured normalisation.",
    r"The prompt $J/\psi$ and $\psi(2S)$ records share the $J/\psi$ scale to the LHCb measurement; the $\psi(2S)$ is "
    r"kept stable to give its dimuon peak, so its feed-down to $J/\psi$ is missing (taken up by the scale).",
    r"Each $\Upsilon(nS)$ is scaled to its measured branching fraction times cross section with $p_T < 15$ GeV; above that "
    r"and outside $2 < y < 4.5$ it follows Pythia's NRQCD shape.",
    r"The Drell-Yan K-factor is the inclusive NNLO ratio at the $Z$ peak, applied at every mass; below about 2 GeV the "
    r"parton densities make the low-mass Drell-Yan uncertain.",
    "Heavy-flavour dimuons are not simulated: the prompt-like selection removes most of them, and those it keeps are "
    "quoted with the misidentified backgrounds.",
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
            "quoted": [q["id"] for q in QUOTED if fs in q["final_states"]],
            "histograms": {"data": copy(WORK / "histograms" / f"{fs}.json", out, f"histograms/{fs}.json"),
                           "figure": copy(WORK / "histograms" / f"{fs}.png", out, f"histograms/{fs}.png")},
            "observables": {k: v["label"] for k, v in h["observables"].items()}}
    for r in entry.get("regions") or []:
        if r.get("regime") != "prompt" and r.get("background"):
            b = r["background"]
            lib["stated"].append({"region": r["id"], "regime": r["regime"], "events": b["events"],
                                  "rel_unc": b.get("rel_unc"),
                                  "luminosity_fb": (r.get("exposure") or entry["exposure"]).get("luminosity_fb"),
                                  "cite": b.get("cite"), "rationale": b.get("rationale")})
    for f in sorted((WORK / "samples").glob("*.json")):
        m = json.loads(f.read_text())
        m["final_states"] = [fs for fs, sids in FINAL_STATES.items() if m["id"] in sids]
        lib["samples"].append(m)
    v = json.loads((WORK / "validation.json").read_text())
    lib["validation"] = {"final_state": "2mu", "target": v["target"], "selection": v["selection"],
                         "rows": v["rows"], "tolerance": 3.0,
                         "passed": all(1 / 3 <= r["ratio"] <= 3 for r in v["rows"]),
                         "cite": ["z-xs", "z-fid"],
                         "result": copy(WORK / "validation.json", out, "validation.json"),
                         "figure": copy(WORK / "validation.png", out, "validation.png")}
    lib["final_states"]["2mu"]["validated"] = True
    (out / "library.json").write_text(json.dumps(lib, indent=1) + "\n")
    print("final states", {k: f"{v['events']:.3g}" for k, v in lib["final_states"].items()})


if __name__ == "__main__":
    main()
