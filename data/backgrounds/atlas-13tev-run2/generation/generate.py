"""SM background samples for cms-13tev-run2, generated with Pythia 8 as full
events: initial- and final-state showers, multiparton interactions,
hadronization and decays (Pythia's defaults). Each event is reduced at
generation to HEPTAPOD's truth objects (prompt dressed electrons and muons
with their isolation, prompt photons, taus with their decays, anti-kt R = 0.4
jets above 20 GeV with b and c labels, and the missing momentum) and written
as an objects file, which HEPTAPOD reads as it reads complete records.

    python generate.py [sample ...]          all samples by default

Writes samples/<id>.objects.jsonl.gz and samples/<id>.json (settings, cross
section, events, sha256, and the reach: the invariant mass the products of
the hard scattering can have, which the screen uses to count a sample
without selected events as zero in a mass window it cannot reach). HEPTAPOD is this checkout, or $HEPTAPOD_DIR. W bosons decay
to e, mu and tau; Z bosons to e and mu, or to taus or neutrinos where the
sample says so.
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
# The library's working directory: the background store's <experiment id>/ directory, holding samples/,
# histograms/ and the validation. The current directory unless LIBRARY_DIR says otherwise.
WORK = Path(os.environ.get("LIBRARY_DIR") or Path.cwd())
sys.path.insert(0, os.environ.get("HEPTAPOD_DIR", str(REPO)))
COMMON = ["Beams:eCM = 13000", "Next:numberCount = 0", "Init:showChangedSettings = off", "Init:showProcesses = off",
          "Init:showChangedParticleData = off", "Next:numberShowEvent = 0", "Next:numberShowProcess = 0",
          "Next:numberShowInfo = 0", "Random:setSeed = on"]
OBJECTS = {"R": 0.4, "jet_ptmin": 20.0, "jet_eta_max": 4.9}
Z_LL = ["23:onMode = off", "23:onIfAny = 11 13", "23:mMin = 4", "23:mMax = 13000"]
Z_TT = ["23:onMode = off", "23:onIfAny = 15", "WeakZ0:gmZmode = 0"]
Z_VV = ["23:onMode = off", "23:onIfAny = 12 14 16", "WeakZ0:gmZmode = 2"]
W_LV = ["24:onMode = off", "24:onIfAny = 11 13 15"]
AA = ["PromptPhoton:ffbar2gammagamma = on", "PromptPhoton:gg2gammagamma = on"]
AJ = ["PromptPhoton:qg2qgamma = on", "PromptPhoton:qqbar2ggamma = on"]
ZJ = ["WeakBosonAndParton:qqbar2gmZg = on", "WeakBosonAndParton:qg2gmZq = on"]
WJ = ["WeakBosonAndParton:qqbar2Wg = on", "WeakBosonAndParton:qg2Wq = on"]


def mhat(lo=None, hi=None):
    return ([f"PhaseSpace:mHatMin = {lo}"] if lo else []) + ([f"PhaseSpace:mHatMax = {hi}"] if hi else [])


def pthat(lo, hi=None):
    return [f"PhaseSpace:pTHatMin = {lo}"] + ([f"PhaseSpace:pTHatMax = {hi}"] if hi else [])


def dy(lo, hi):
    return ["WeakSingleBoson:ffbar2gmZ = on", f"PhaseSpace:mHatMin = {lo}", f"PhaseSpace:mHatMax = {hi}"] + Z_LL


SAMPLES = {
    "dy-ll-m12-60": dict(process="p p > gamma*/Z > l+ l-, 12 < m_ll < 60 GeV", settings=dy(12, 60), events=200000, seed=101),
    "dy-ll-m60-120": dict(process="p p > gamma*/Z > l+ l-, 60 < m_ll < 120 GeV", settings=dy(60, 120), events=200000, seed=102),
    "dy-ll-m120-400": dict(process="p p > gamma*/Z > l+ l-, 120 < m_ll < 400 GeV", settings=dy(120, 400), events=200000, seed=103),
    "dy-ll-m400-1500": dict(process="p p > gamma*/Z > l+ l-, 400 < m_ll < 1500 GeV", settings=dy(400, 1500), events=200000, seed=104),
    "dy-ll-m1500": dict(process="p p > gamma*/Z > l+ l-, m_ll > 1500 GeV", settings=dy(1500, -1), events=200000, seed=105),
    "tt-2l": dict(process="p p > t t~, t > b l+ nu, t~ > b~ l- nu~, m_tt < 1000 GeV",
                  settings=["Top:gg2ttbar = on", "Top:qqbar2ttbar = on", "PhaseSpace:mHatMax = 1000"] + W_LV,
                  events=200000, seed=201),
    "ww-2l": dict(process="p p > W+ W-, W > l nu, m_WW < 600 GeV",
                  settings=["WeakDoubleBoson:ffbar2WW = on", "PhaseSpace:mHatMax = 600"] + W_LV,
                  events=100000, seed=301),
    "ww-2l-m600": dict(process="p p > W+ W-, W > l nu, m_WW > 600 GeV",
                       settings=["WeakDoubleBoson:ffbar2WW = on", "PhaseSpace:mHatMin = 600"] + W_LV,
                       events=100000, seed=302),
    "zz-4l": dict(process="p p > (gamma*/Z)(gamma*/Z) > l+ l- l+ l-, m_ll > 4 GeV",
                  settings=["WeakDoubleBoson:ffbar2gmZgmZ = on"] + Z_LL, events=200000, seed=401),
    "wz-3l": dict(process="p p > W Z, W > l nu, Z > l+ l-, m_WZ < 500 GeV",
                  settings=["WeakDoubleBoson:ffbar2ZW = on"] + mhat(hi=500) + Z_LL + W_LV, events=100000, seed=501),
    "wz-3l-m500": dict(process="p p > W Z, W > l nu, Z > l+ l-, m_WZ > 500 GeV",
                       settings=["WeakDoubleBoson:ffbar2ZW = on"] + mhat(lo=500) + Z_LL + W_LV, events=100000, seed=502),
    "w-lv-m40-200": dict(process="p p > W > l nu, 40 < m_lnu < 200 GeV",
                         settings=["WeakSingleBoson:ffbar2W = on"] + mhat(40, 200) + W_LV, events=200000, seed=601),
    "w-lv-m200-1000": dict(process="p p > W* > l nu, 200 < m_lnu < 1000 GeV",
                           settings=["WeakSingleBoson:ffbar2W = on"] + mhat(200, 1000) + W_LV, events=100000, seed=602),
    "w-lv-m1000": dict(process="p p > W* > l nu, m_lnu > 1000 GeV",
                       settings=["WeakSingleBoson:ffbar2W = on"] + mhat(1000) + W_LV, events=100000, seed=603),
    "dy-tautau-m60-120": dict(process="p p > gamma*/Z > tau+ tau-, 60 < m_tautau < 120 GeV",
                              settings=["WeakSingleBoson:ffbar2gmZ = on"] + mhat(60, 120) + Z_TT, events=200000, seed=701),
    "dy-tautau-m120-1500": dict(process="p p > gamma*/Z > tau+ tau-, 120 < m_tautau < 1500 GeV",
                                settings=["WeakSingleBoson:ffbar2gmZ = on"] + mhat(120, 1500) + Z_TT, events=100000, seed=703),
    "dy-tautau-m1500": dict(process="p p > gamma*/Z > tau+ tau-, m_tautau > 1500 GeV",
                            settings=["WeakSingleBoson:ffbar2gmZ = on"] + mhat(1500) + Z_TT, events=100000, seed=704),
    "tt-2l-m1000-3000": dict(process="p p > t t~, t > b l+ nu, t~ > b~ l- nu~, 1000 < m_tt < 3000 GeV",
                             settings=["Top:gg2ttbar = on", "Top:qqbar2ttbar = on"] + mhat(1000, 3000) + W_LV,
                             events=100000, seed=203),
    "tt-2l-m3000": dict(process="p p > t t~, t > b l+ nu, t~ > b~ l- nu~, m_tt > 3000 GeV",
                        settings=["Top:gg2ttbar = on", "Top:qqbar2ttbar = on"] + mhat(3000) + W_LV,
                        events=100000, seed=204),
    "aa-pt20-200": dict(process="p p > gamma gamma, 20 < pT < 200 GeV",
                        settings=AA + pthat(20, 200), events=200000, seed=801),
    "aa-pt200": dict(process="p p > gamma gamma, pT > 200 GeV", settings=AA + pthat(200), events=100000, seed=802),
    "aj-pt20-100": dict(process="p p > gamma j, 20 < pT < 100 GeV", settings=AJ + pthat(20, 100), events=100000, seed=813),
    "aj-pt100-400": dict(process="p p > gamma j, 100 < pT < 400 GeV", settings=AJ + pthat(100, 400), events=100000, seed=811),
    "aj-pt400": dict(process="p p > gamma j, pT > 400 GeV", settings=AJ + pthat(400), events=100000, seed=812),
    "jj-pt20-100": dict(process="p p > j j (QCD), 20 < pT < 100 GeV", settings=["HardQCD:all = on"] + pthat(20, 100),
                        events=100000, seed=921),
    "za-vva": dict(process="p p > Z gamma, Z > nu nu~, pT > 100 GeV",
                   settings=["WeakBosonAndParton:ffbar2gmZgm = on"] + pthat(100) + Z_VV, events=100000, seed=821),
    "wa-lva": dict(process="p p > W gamma, W > l nu, pT > 100 GeV",
                   settings=["WeakBosonAndParton:ffbar2Wgm = on"] + pthat(100) + W_LV, events=100000, seed=822),
    "zj-vvj-pt150-500": dict(process="p p > Z j, Z > nu nu~, 150 < pT < 500 GeV",
                             settings=ZJ + pthat(150, 500) + Z_VV, events=100000, seed=901),
    "zj-vvj-pt500": dict(process="p p > Z j, Z > nu nu~, pT > 500 GeV", settings=ZJ + pthat(500) + Z_VV, events=100000, seed=902),
    "wj-lvj-pt150-500": dict(process="p p > W j, W > l nu, 150 < pT < 500 GeV",
                             settings=WJ + pthat(150, 500) + W_LV, events=100000, seed=911),
    "wj-lvj-pt500": dict(process="p p > W j, W > l nu, pT > 500 GeV",
                         settings=WJ + pthat(500) + W_LV, events=100000, seed=912),
}
# K-factors: the cited higher-order cross section over Pythia's LO one for
# the same process (60 < m_ll < 120 GeV per flavour for DY; inclusive ttbar).
KFACTORS = {
    "dy": {"k_factor": 1.324, "source": "1928 pb (NNLO QCD, NLO EW, FEWZ, per flavour, 60-120 GeV; CMS-EXO-19-019 Sec. 9) / 1455.7 pb (Pythia LO)"},
    "tt": {"k_factor": 1.627, "source": "832 pb (NNLO+NNLL, Top++; CMS-TOP-17-001) / 511.5 pb (Pythia LO, inclusive)"},
}


def kfactor(sid):
    k = KFACTORS.get(sid.split("-")[0])
    return k or {"k_factor": 1.0, "source": "none: leading order, an assumption"}


DY = ["dy-ll-m12-60", "dy-ll-m60-120", "dy-ll-m120-400", "dy-ll-m400-1500", "dy-ll-m1500"]
TT = ["tt-2l", "tt-2l-m1000-3000", "tt-2l-m3000"]
WW = ["ww-2l", "ww-2l-m600"]
WZ = ["wz-3l", "wz-3l-m500"]
W = ["w-lv-m40-200", "w-lv-m200-1000", "w-lv-m1000"]
DYTT = ["dy-tautau-m60-120", "dy-tautau-m120-1500", "dy-tautau-m1500"]
WJ_ = ["wj-lvj-pt150-500", "wj-lvj-pt500"]
FINAL_STATES = {
    "2l": DY + TT + WW + WZ + ["zz-4l"] + DYTT,
    "e-mu": TT + WW + DYTT + WZ,
    "3l": WZ + ["zz-4l"],
    "4l": ["zz-4l"],
    "l-met": W + TT + WW + WZ + DYTT,
    "gamma-gamma": ["aa-pt20-200", "aa-pt200"],
    "3gamma": ["aa-pt20-200", "aa-pt200", "aj-pt20-100", "aj-pt100-400", "aj-pt400", "jj-pt20-100"],
    "gamma-met": ["za-vva", "wa-lva", "aj-pt100-400", "aj-pt400"],
    "jet-met": ["zj-vvj-pt150-500", "zj-vvj-pt500"] + WJ_ + TT,
}


REACH_RATIONALE = ("The products of the hard scattering share its invariant mass, which the generation bounds by "
                   "PhaseSpace:mHatMax, and any subset of them has a mass no larger. Showers only lower it. "
                   "Objects from initial-state radiation or multiparton interactions are not bounded.")


def reach(settings):
    """The invariant mass the products of the sample's hard scattering can
    have, from the generated mHat range: an upper bound only, since showers
    and invisible decay products lower the mass of the visible products.
    None for a sample without an upper mHat bound (a pT slice bounds no
    mass)."""
    hi = None
    for line in settings:
        k, _, v = line.partition("=")
        if k.strip() == "PhaseSpace:mHatMax" and float(v) > 0:
            hi = float(v)
    return {"mass_max_gev": hi, "rationale": REACH_RATIONALE} if hi else None


def run(sid):
    import pythia8mc
    from tools.truth import objects as truth

    s = SAMPLES[sid]
    py = pythia8mc.Pythia("", False)
    settings = COMMON + s["settings"] + [f"Random:seed = {s['seed']}"]
    for line in settings:
        if not py.readString(line):
            raise ValueError(f"Pythia rejected {line!r}")
    if not py.init():
        raise RuntimeError(f"{sid}: Pythia init failed")
    keys = ("id", "status", "mother1", "mother2", "px", "py", "pz", "e")

    def events():
        n = 0
        while n < s["events"]:
            if not py.next():
                continue
            ev = py.event
            cols = {k: [] for k in keys}
            for i in range(ev.size()):
                p = ev[i]
                cols["id"].append(p.id())
                cols["status"].append(p.status())
                cols["mother1"].append(p.mother1())
                cols["mother2"].append(p.mother2())
                cols["px"].append(p.px())
                cols["py"].append(p.py())
                cols["pz"].append(p.pz())
                cols["e"].append(p.e())
            yield truth.build(truth._pythia_record(cols, 1.0), **OBJECTS)
            n += 1

    out = WORK / "samples" / f"{sid}.objects.jsonl.gz"
    out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    n = truth.write_objects(out, events())
    info = py.infoPython()
    meta = {"id": sid, "process": s["process"], "generator": f"Pythia {py.parm('Pythia:versionNumber'):.3f}",
            "level": "full events (showers, multiparton interactions, hadronization, decays), stored as truth objects",
            "objects": {**OBJECTS, "isolation_cone": 0.3}, "settings": settings,
            "cross_section_pb": info.sigmaGen() * 1e9, "cross_section_error_pb": info.sigmaErr() * 1e9,
            "events": n, "file": {"uri": f"samples/{sid}.objects.jsonl.gz", "sha256": hashlib.sha256(out.read_bytes()).hexdigest()},
            **kfactor(sid), "reach": reach(settings), "seconds": round(time.time() - t0, 1)}
    (WORK / "samples" / f"{sid}.json").write_text(json.dumps(meta, indent=1))
    return meta

if __name__ == "__main__":
    ids = sys.argv[1:] or list(SAMPLES)
    with Pool(min(len(ids), 14)) as pool:
        for m in pool.imap_unordered(run, ids):
            print(f"{m['id']:18s} {m['cross_section_pb']:.4g} pb  {m['events']} events  {m['seconds']} s", flush=True)
