"""SM background samples for belle2-run1, generated with Pythia 8 as full
events in the laboratory frame (7 GeV e- along +z on 4 GeV e+, the beams of
the description): initial-state radiation from the electron and positron
parton densities, final-state showers, hadronization and decays (Pythia's
defaults). Each event is reduced at generation to HEPTAPOD's truth objects
with the electrons, muons and photons from hadron and tau decays kept and
flagged (nonprompt), and the charged hadrons, and written as an objects file.

    python generate.py [sample ...] [--events N]     all samples by default

Writes samples/<id>.objects.jsonl.gz and samples/<id>.json (settings,
Pythia's cross section, the reference cross section the sample is normalised
to and its ratio to Pythia's as k_factor, events, sha256) in the library's
working directory (the background store's belle2-run1/ directory: the current
directory, or LIBRARY_DIR). HEPTAPOD is this checkout, or $HEPTAPOD_DIR.

The Upsilon(4S) is not a Pythia process: it is put at rest in the c.m. frame
(boosted to the laboratory) and decayed by Pythia to B+B- and B0 B0bar with
f00 = 0.487 (BaBar, hep-ex/0504001); its cross section is the reference one.
Bhabha scattering is the t-channel gamma*/Z exchange only, and e+e- -> gamma
gamma is Pythia's f fbar -> gamma gamma; both are normalised to the
reference cross section in 10-170 degrees (c.m.) with E > 0.15 GeV.
"""
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))
E1, E2 = 7.0, 4.0
SQRT_S = math.sqrt((E1 + E2) ** 2 - (E1 - E2) ** 2)
BEAMS = ["Beams:idA = 11", "Beams:idB = -11", "Beams:frameType = 2", f"Beams:eA = {E1}", f"Beams:eB = {E2}"]
COMMON = ["Next:numberCount = 0", "Init:showChangedSettings = off", "Init:showProcesses = off",
          "Init:showChangedParticleData = off", "Next:numberShowEvent = 0", "Next:numberShowProcess = 0",
          "Next:numberShowInfo = 0", "Random:setSeed = on"]
# No jets at Belle II: the threshold keeps the clustering from making any.
OBJECTS = {"R": 0.4, "jet_ptmin": 1000.0, "jet_eta_max": 4.9, "nonprompt": True}


def pair(flavours, m_min):
    """e+e- -> gamma*/Z -> f fbar with initial-state radiation down to a pair
    mass m_min (the Z's default lower mass, 10 GeV, would remove the
    radiative return)."""
    return BEAMS + ["WeakSingleBoson:ffbar2gmZ = on", "23:onMode = off", f"23:onIfAny = {flavours}",
                    f"23:mMin = {m_min}", f"PhaseSpace:mHatMin = {m_min}"]


UPSILON = ["ProcessLevel:all = off", "300553:new = Upsilon(4S) void 3 0 0 10.5794 0.0205 10.52 10.64 0.",
           "300553:addChannel = 1 0.513 0 521 -521", "300553:addChannel = 1 0.487 0 511 -511"]

# reference: the cross section (nb) the sample is normalised to, and where
# a window applies, the window ("cm_10_170": both leading particles of the
# kind within 10-170 degrees in the c.m. frame with E > 0.15 GeV).
SAMPLES = {
    "ee-mumu": dict(process="e+ e- > mu+ mu- (gamma), m_mumu > 0.25 GeV", settings=pair("13", 0.25),
                    events=1000000, seed=11,
                    reference={"nb": 1.148, "cite": "physics-book-xs", "comment": "KKMC, mu+ mu- (gamma)"}),
    "ee-tautau": dict(process="e+ e- > tau+ tau- (gamma)", settings=pair("15", 3.6), events=1000000, seed=12,
                      reference={"nb": 0.919, "cite": "physics-book-xs", "comment": "KKMC, tau+ tau- (gamma)"}),
    "ee-uds": dict(process="e+ e- > q qbar (gamma), q = u, d, s, m_qq > 2 GeV", settings=pair("1 2 3", 2.0),
                   events=500000, seed=13,
                   reference={"nb": 1.61 + 0.40 + 0.38, "cite": "physics-book-xs",
                              "comment": "KKMC, u ubar + d dbar + s sbar (gamma): 1.61 + 0.40 + 0.38 nb"}),
    "ee-cc": dict(process="e+ e- > c cbar (gamma)", settings=pair("4", 3.8), events=500000, seed=14,
                  reference={"nb": 1.30, "cite": "physics-book-xs", "comment": "KKMC, c cbar (gamma)"}),
    "ups4s-bb": dict(process="e+ e- > Upsilon(4S) > B Bbar", settings=UPSILON, events=500000, seed=15,
                     reference={"nb": 1.110, "cite": "physics-book-xs", "comment": "Upsilon(4S)"}),
    "ee-gg": dict(process="e+ e- > gamma gamma, pT > 0.5 GeV",
                  settings=BEAMS + ["PromptPhoton:ffbar2gammagamma = on", "PhaseSpace:pTHatMin = 0.5"],
                  events=1000000, seed=16,
                  reference={"nb": 4.99, "cite": "physics-book-xs", "window": {"kind": 22, "cut": "cm_10_170"},
                             "comment": "BABAYAGA.NLO, gamma gamma (gamma), 10-170 degrees (c.m.), E > 0.15 GeV"}),
    "ee-bhabha": dict(process="e+ e- > e+ e- (t-channel gamma*/Z), pT > 0.5 GeV",
                      settings=BEAMS + ["WeakBosonExchange:ff2ff(t:gmZ) = on", "PhaseSpace:pTHatMin = 0.5"],
                      events=1000000, seed=17,
                      reference={"nb": 300.0, "cite": "physics-book-xs", "window": {"kind": 11, "cut": "cm_10_170"},
                                 "comment": "BABAYAGA.NLO, e+ e- (gamma), 10-170 degrees (c.m.), E > 0.15 GeV"}),
}
BETA = (E1 - E2) / (E1 + E2)
# Every sample can reach every low-multiplicity final state (through lost or
# soft particles), so each final state reads all of them.
FINAL_STATES = {fs: list(SAMPLES) for fs in ("2mu", "4mu", "2mu-miss", "2e", "3gamma", "gamma-miss", "2track-miss")}


def in_window(ev, kind):
    """Both leading final-state particles of |pid| kind within 10-170 degrees
    in the c.m. frame with E > 0.15 GeV."""
    g = 1 / math.sqrt(1 - BETA**2)
    fin = sorted((ev[i] for i in range(ev.size()) if ev[i].isFinal() and abs(ev[i].id()) == kind),
                 key=lambda p: -p.e())[:2]
    if len(fin) < 2:
        return False
    for p in fin:
        pz, e = g * (p.pz() - BETA * p.e()), g * (p.e() - BETA * p.pz())
        th = math.degrees(math.atan2(math.hypot(p.px(), p.py()), pz))
        if not (10 < th < 170 and e > 0.15):
            return False
    return True


def run(job):
    sid, n_events = job
    import pythia8mc
    from tools.truth import objects as truth

    s = dict(SAMPLES[sid], events=n_events or SAMPLES[sid]["events"])
    py = pythia8mc.Pythia("", False)
    settings = COMMON + s["settings"] + [f"Random:seed = {s['seed']}"]
    for line in settings:
        if not py.readString(line):
            raise ValueError(f"Pythia rejected {line!r}")
    if not py.init():
        raise RuntimeError(f"{sid}: Pythia init failed")
    keys = ("id", "status", "mother1", "mother2", "px", "py", "pz", "e")
    gun = sid == "ups4s-bb"
    window = (s["reference"].get("window") or {}).get("kind")
    passed = [0]

    def events():
        n = 0
        while n < s["events"]:
            if gun:
                py.event.reset()
                py.event.append(300553, 1, 0, 0, 0.0, 0.0, E1 - E2, E1 + E2, SQRT_S)
            if not py.next():
                continue
            ev = py.event
            if window and in_window(ev, window):
                passed[0] += 1
            cols = {k: [] for k in keys}
            for i in range(ev.size()):
                p = ev[i]
                for k, v in zip(keys, (p.id(), p.status(), p.mother1(), p.mother2(),
                                       p.px(), p.py(), p.pz(), p.e())):
                    cols[k].append(v)
            yield truth.build(truth._pythia_record(cols, 1.0), **OBJECTS)
            n += 1

    out = WORK / "samples" / f"{sid}.objects.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = truth.write_objects(out, events(), hadrons=True)
    ref = s["reference"]
    if gun:
        sigma_py, err_py, k = None, None, 1.0
        xs = ref["nb"] * 1e3
    else:
        info = py.infoPython()
        sigma_py, err_py = info.sigmaGen() * 1e9, info.sigmaErr() * 1e9
        in_ref = sigma_py * (passed[0] / n if window else 1.0)
        k = ref["nb"] * 1e3 / in_ref
        xs = sigma_py
    meta = {"id": sid, "process": s["process"], "generator": f"Pythia {py.parm('Pythia:versionNumber'):.3f}",
            "level": "full events (initial-state radiation, showers, hadronization, decays), stored as truth "
                     "objects with the non-prompt electrons, muons and photons and the charged hadrons",
            "objects": {**OBJECTS, "isolation_cone": 0.3, "hadrons": True}, "settings": settings,
            "cross_section_pb": xs, "cross_section_error_pb": err_py,
            "pythia_cross_section_pb": sigma_py,
            "reference": {**ref, "pythia_in_window_pb": (sigma_py * passed[0] / n) if window and sigma_py else None},
            "k_factor": k,
            "source": (f"{ref['nb']} nb ({ref['comment']}; Belle II Physics Book, Table 18) / "
                       + (f"{sigma_py * (passed[0] / n if window else 1) / 1e3:.4g} nb (Pythia"
                          + (", same window)" if window else ")") if sigma_py else "the reference itself")),
            "events": n,
            "file": {"uri": f"samples/{sid}.objects.jsonl.gz", "sha256": hashlib.sha256(out.read_bytes()).hexdigest()},
            "reach": None, "seconds": round(time.time() - t0, 1)}
    (WORK / "samples" / f"{sid}.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--events", type=int, default=None, help="events per sample (default: each sample's own)")
    a = ap.parse_args()
    ids = a.samples or list(SAMPLES)
    with Pool(min(len(ids), 14)) as pool:
        for m in pool.imap_unordered(run, [(i, a.events) for i in ids]):
            print(f"{m['id']:12s} {m['cross_section_pb']:.4g} pb  k={m['k_factor']:.3f}  {m['events']} events  "
                  f"{m['seconds']} s", flush=True)
