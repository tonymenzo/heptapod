"""Assemble a background library for an experiment description from the
samples, the histograms and the validation in the library's working
directory, and the experiment description.

    python build_library.py --experiment <description dir> --out <data>/backgrounds/<id>

Copies the generation scripts, histograms and validation into the output
directory and writes library.json there: the final states with their
samples and expected events, the backgrounds the description states for its
non-prompt regions, the backgrounds quoted from publications, every sample
with its settings and hashes, the validation, and the limitations.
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

DESCRIPTION = ("Standard Model backgrounds for the low-multiplicity final states at this experiment, generated once as "
               "full events with Pythia 8 at its beams (initial-state radiation, showers, hadronization, decays), "
               "normalised to the Belle II cross sections, and reused by every theory screened against it. The "
               "electrons, muons and photons from hadron decays are kept, as the experiment records them. Each final "
               "state lists the processes that make it and the events expected after the description's thresholds, "
               "efficiencies and triggers.")
# Belle II Physics Book, Table 143: expected background after the single-photon selection in 20 fb-1, per A' mass.
MONOPHOTON_20FB = [(0.5, 4.3, 15335), (1, 4.3, 16012), (2, 4.3, 14399), (3, 38.3, 7931), (4, 42.6, 5693),
                   (5, 46.8, 4659), (6, 51.1, 3587), (7, None, 4251), (8, None, 1869)]


def quoted(lumi):
    scale = lumi / 20.0
    return [
        {"id": "single-photon", "label": "one photon and missing energy, with lost particles",
         "final_states": ["gamma-miss"],
         "treatment": ("A single photon with nothing else comes from e+e- -> gamma gamma (gamma) and radiative Bhabha "
                       "events whose other particles are lost in gaps and outside the acceptance, which truth objects "
                       "cannot model. It is quoted from the Belle II single-photon study: the expected background "
                       "after its selection per dark-photon mass, in its signal window (the photon energy within "
                       "-3 and +1.5 resolutions of the peak), scaled linearly from 20 fb-1 to this exposure. It is a "
                       "simulation of the early detector, without two-photon backgrounds, so it is optimistic below "
                       "about 2 GeV; its selection is tighter than the description's photon, so pair it with the "
                       "study's efficiency, not the screen's, when a theory needs a limit."),
         "observable": "dark photon mass (recoil mass) [GeV]",
         "luminosity_fb": lumi,
         "table": {"columns": ["mass_gev", "low_mass_selection", "high_mass_selection"],
                   "rows": [[m, None if lo is None else round(lo * scale, 3), round(hi * scale, 3)]
                            for m, lo, hi in MONOPHOTON_20FB],
                   "comment": "the low-mass selection for masses up to 6 GeV, the high-mass one above"},
         "cite": ["physics-book-monophoton", "physics-book-monophoton-bkg", "physics-book-monophoton-2gamma",
                  "physics-book-monophoton-window"]},
        {"id": "two-photon", "label": "two-photon processes, e+e- -> e+e- l+l-",
         "final_states": ["2mu", "2e", "2mu-miss", "2track-miss", "4mu"],
         "treatment": ("e+e- -> e+e- e+e- (39.7 nb) and e+e- -> e+e- mu+mu- (18.9 nb) with the pair mass above 0.5 GeV "
                       "are not simulated: Pythia's photon-photon collisions start at a pair mass of 5 GeV. With the beam "
                       "electrons lost down the beam pipe they give two soft tracks and missing energy; they are quoted "
                       "from the published search whose final state matches the theory's, when a theory needs it."),
         "cite": ["physics-book-xs"]},
    ]


# Final states whose background is the quoted one: the samples are shown for reference only.
QUOTED_ONLY = {"gamma-miss"}

LIMITATIONS = [
    "Events are stored as truth objects with every electron, muon, photon and charged hadron; there are no jets. "
    "Missing momentum counts neutrinos, $K_L$ and neutrons as missing; detector gaps, beam backgrounds, "
    "fake photons and particle misidentification are not modelled.",
    "Each sample is normalised to the Belle II reference cross section (KKMC, BABAYAGA.NLO); the Pythia cross "
    "sections it replaces are recorded with each sample.",
    r"Bhabha scattering is the $t$-channel only, and $\Upsilon(4S) \to B\bar{B}$ is decayed by Pythia, not EvtGen, "
    r"without the coherent $B^0\bar{B}^0$ state.",
    "Light-quark pairs below a mass of 2 GeV, and the two-photon processes, are not generated.",
    "One photon and nothing else is served by the quoted background, not the samples: truth objects have no "
    "detector gaps and no veto wider than the photon acceptance, so the samples count every gamma gamma and "
    "Bhabha event with a particle outside 17-150 degrees, about a hundred times the background a hermetic veto "
    "leaves. Their events are shown for reference.",
    "Two tracks with missing energy at low mass have the same lost-particle backgrounds and the two-photon "
    "processes, which are not simulated; the expected events there are not a reliable background.",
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
    lumi = entry["exposure"]["luminosity_fb"]
    lib = {"experiment": f"{entry['id']}@{entry['version']}", "description": DESCRIPTION,
           "generation": {f: copy(HERE / f, out, f"generation/{f}")
                          for f in ("generate.py", "histograms.py", "validate.py", "build_library.py")},
           "final_states": {}, "stated": [], "quoted": quoted(lumi), "samples": [], "validation": None,
           "limitations": LIMITATIONS}
    for fs in FINAL_STATES:
        h = json.loads((WORK / "histograms" / f"{fs}.json").read_text())
        lib["luminosity_fb"] = h["luminosity_fb"]
        rows = sorted(h["samples"].items(), key=lambda kv: -kv[1]["selected_events"])
        lib["final_states"][fs] = {
            "label": h["label"], "requires": h["requires"], "cuts": h.get("cuts", {}), "selection": h["selection"],
            "samples": [{"id": sid, "events": s["selected_events"], "selected_mc": s["selected_mc"]} for sid, s in rows],
            "events": sum(s["selected_events"] for _, s in rows),
            "quoted": [q["id"] for q in lib["quoted"] if fs in q["final_states"]],
            **({"background": "quoted"} if fs in QUOTED_ONLY else {}),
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
                         "rows": v["rows"], "tolerance": 1.5,
                         "passed": all(1 / 1.5 <= r["ratio"] <= 1.5 for r in v["rows"]),
                         "cite": ["lumi-yields", "lumi-selection"],
                         "result": copy(WORK / "validation.json", out, "validation.json"),
                         "figure": copy(WORK / "validation.png", out, "validation.png")}
    lib["final_states"]["2mu"]["validated"] = True
    (out / "library.json").write_text(json.dumps(lib, indent=1) + "\n")
    print("final states", {k: f"{v['events']:.3g}" for k, v in lib["final_states"].items()})


if __name__ == "__main__":
    main()
