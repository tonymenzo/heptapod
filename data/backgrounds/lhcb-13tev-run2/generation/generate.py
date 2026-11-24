"""SM prompt dimuon samples for lhcb-13tev-run2, generated with Pythia 8 as
full events (initial- and final-state showers, multiparton interactions,
hadronization and decays) at 13 TeV and reduced to HEPTAPOD's truth objects,
with the muons from hadron decays kept and flagged (nonprompt, displaced);
electrons and photons are the prompt ones.

    python generate.py [sample ...] [--events N]

Each sample runs as several chunks with their own seeds, merged into one file.

Drell-Yan events are stored as they come. In the quarkonium and soft-QCD
samples the mesons that decay to muon pairs at the collision vertex (J/psi,
psi(2S), the Upsilons; eta, rho, omega, phi, eta') are kept stable; each one
in the forward region is then decayed by Pythia to its dimuon channels only,
inside its own event, and that event is a record weighted by the meson's
dimuon branching fraction (Pythia's decay table). A record is stored when it
has two muons near the LHCb acceptance (1.9 < eta < 4.6, p > 8 GeV, pT > 0.4
GeV); the sample's cross section is Pythia's times the stored weight per
generated event, so the stored records give the expected events directly.
The prompt J/psi and psi(2S) records are scaled to the LHCb prompt J/psi
cross section, and each Upsilon(nS) to its measured branching fraction times
cross section, in the measurements' acceptance.

Writes samples/<id>.objects.jsonl.gz and samples/<id>.json in the library's
working directory (LIBRARY_DIR or the current directory). HEPTAPOD is this
checkout, or $HEPTAPOD_DIR.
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
COMMON = ["Beams:eCM = 13000", "Next:numberCount = 0", "Init:showChangedSettings = off", "Init:showProcesses = off",
          "Init:showChangedParticleData = off", "Next:numberShowEvent = 0", "Next:numberShowProcess = 0",
          "Next:numberShowInfo = 0", "Random:setSeed = on"]
OBJECTS = {"R": 0.4, "jet_ptmin": 20.0, "jet_eta_max": 4.9, "nonprompt": True}
ETA, P_MIN, PT_MIN = (1.9, 4.6), 8.0, 0.4
CHARMONIA, BOTTOMONIA = (443, 100443), (553, 100553, 200553)
LIGHT = (221, 113, 223, 333, 331)


def dy(lo, hi):
    return ["WeakSingleBoson:ffbar2gmZ = on", "23:onMode = off", "23:onIfAny = 13", f"23:mMin = {lo}",
            f"23:mMax = {hi}", f"PhaseSpace:mHatMin = {lo}", f"PhaseSpace:mHatMax = {hi}"]


def stable(pids):
    return [f"{p}:mayDecay = off" for p in pids]


# The Drell-Yan K-factor: the cited higher-order cross section over Pythia's LO one (60 < m_ll < 120 GeV, per
# flavour), as in the cms-13tev-run2 library; an inclusive ratio, applied at every mass and rapidity.
DY_K = {"k_factor": 1.324, "source": "1928 pb (NNLO QCD, NLO EW, FEWZ, per flavour, 60-120 GeV; CMS-EXO-19-019 Sec. 9) "
                                     "/ 1455.7 pb (Pythia LO), the cms-13tev-run2 library's"}
# norm: the measurement each meson's records are scaled to, in its acceptance (pT, |y| window).
SAMPLES = {
    "dy-mumu-m1-12": dict(process="p p > gamma*/Z > mu+ mu-, 1 < m_mumu < 12 GeV", settings=dy(1, 12),
                          stored=60000, chunks=4, max_events=40000000, seed=1101, k=DY_K),
    "dy-mumu-m12-120": dict(process="p p > gamma*/Z > mu+ mu-, 12 < m_mumu < 120 GeV", settings=dy(12, 120),
                            stored=60000, chunks=2, max_events=20000000, seed=1102, k=DY_K),
    "onia-cc": dict(process="p p > prompt J/psi, psi(2S) (NRQCD, with chi_c feed-down), > mu+ mu-",
                    settings=["Charmonium:all = on", "PhaseSpace:pTHatMin = 1.0"] + stable(CHARMONIA),
                    decay=CHARMONIA, stored=60000, chunks=2, max_events=20000000, seed=1103,
                    norm={"pids": [443], "pt_max": 14.0, "y": (2.0, 4.5), "pb": 15.03e6, "times_br": False,
                          "applies_to": list(CHARMONIA), "cite": "jpsi-xs",
                          "comment": "prompt J/psi, pT < 14 GeV, 2.0 < y < 4.5: 15.03 ub (LHCb, arXiv:1509.00771v5, with the erratum)"}),
    "onia-bb": dict(process="p p > Upsilon(1S, 2S, 3S) (NRQCD, with chi_b feed-down), > mu+ mu-",
                    settings=["Bottomonium:all = on", "PhaseSpace:pTHatMin = 1.0"] + stable(BOTTOMONIA),
                    decay=BOTTOMONIA, stored=40000, chunks=3, max_events=20000000, seed=1104,
                    norm={"each": {553: 4687.0, 100553: 1134.0, 200553: 561.0}, "pt_max": 15.0, "y": (2.0, 4.5),
                          "times_br": True, "cite": "upsilon-xs",
                          "comment": "B(nS -> mu mu) x sigma(nS), pT < 15 GeV, 2 < y < 4.5: 4687, 1134, 561 pb (LHCb, arXiv:1804.09214)"}),
    "lightmeson-mumu": dict(process="p p (soft QCD, non-diffractive) > eta, rho, omega, phi, eta' > mu+ mu- (X)",
                            settings=["SoftQCD:nonDiffractive = on"] + stable(LIGHT), decay=LIGHT,
                            stored=90000, chunks=3, max_events=40000000, seed=1105),
}
FINAL_STATES = {"2mu": list(SAMPLES)}


def _in_acceptance(p):
    pt = math.hypot(p[0], p[1])
    pp = math.sqrt(pt * pt + p[2] ** 2)
    if pt < PT_MIN or pp < P_MIN:
        return False
    eta = math.asinh(p[2] / pt)
    return ETA[0] < eta < ETA[1]


def _rapidity(p):
    return 0.5 * math.log((p[3] + p[2]) / (p[3] - p[2]))


def _keep_muons(ev):
    """The stored objects: every muon, and the prompt electrons and photons."""
    ev.electrons = [o for o in ev.electrons if o.prompt]
    ev.photons = [o for o in ev.photons if o.prompt]
    return ev


def run(job):
    """One chunk of a sample: its records in samples/<id>.part<k>.objects.jsonl.gz, and its counts."""
    sid, chunk, n_stored = job
    import pythia8mc
    from tools.truth import objects as truth

    s = SAMPLES[sid]
    target = n_stored
    py = pythia8mc.Pythia("", False)
    settings = COMMON + s["settings"] + [f"Random:seed = {s['seed'] * 100 + chunk}"]
    for line in settings:
        if not py.readString(line):
            raise ValueError(f"Pythia rejected {line!r}")
    if not py.init():
        raise RuntimeError(f"{sid}: Pythia init failed")
    decay = s.get("decay") or ()
    gun, br = None, {}
    if decay:
        gun = pythia8mc.Pythia("", False)
        for line in ["ProcessLevel:all = off", "Next:numberCount = 0", "Init:showChangedSettings = off",
                     "Init:showChangedParticleData = off", "Random:setSeed = on",
                     f"Random:seed = {s['seed'] * 100 + 50 + chunk}"]:
            if not gun.readString(line):
                raise ValueError(f"Pythia rejected {line!r}")
        for pid in decay:
            for line in (f"{pid}:onMode = off", f"{pid}:onIfAll = 13 -13"):
                if not gun.readString(line):
                    raise ValueError(f"Pythia rejected {line!r}")
        gun.init()
        pd = py.particleData
        for pid in decay:
            e = pd.particleDataEntryPtr(pid)
            br[pid] = sum(e.channel(i).bRatio() for i in range(e.sizeChannels())
                          if {13, -13} <= {e.channel(i).product(k) for k in range(e.channel(i).multiplicity())})
    keys = ("id", "status", "mother1", "mother2", "px", "py", "pz", "e")
    norm = s.get("norm")
    norm_pids = set(norm.get("pids") or norm.get("each", {})) if norm else set()
    st = {"generated": 0, "stored": 0, "in_norm": {}, "states": []}

    def cols_of(ev):
        c = {k: [] for k in keys}
        for i in range(ev.size()):
            q = ev[i]
            for k, v in zip(keys, (q.id(), q.status(), q.mother1(), q.mother2(), q.px(), q.py(), q.pz(), q.e())):
                c[k].append(v)
        return c

    def two_muons(ev):
        n = 0
        for i in range(ev.size()):
            q = ev[i]
            if abs(q.id()) == 13 and q.isFinal() and _in_acceptance((q.px(), q.py(), q.pz())):
                n += 1
                if n == 2:
                    return True
        return False

    def records():
        while st["stored"] < target and st["generated"] < s["max_events"]:
            if not py.next():
                continue
            st["generated"] += 1
            ev = py.event
            if not decay:
                if two_muons(ev):
                    st["stored"] += 1
                    st["states"].append(0)
                    yield _keep_muons(truth.build(truth._pythia_record(cols_of(ev), 1.0), **OBJECTS))
                continue
            base = None
            for i in range(ev.size()):
                q = ev[i]
                if q.id() not in decay or not q.isFinal():
                    continue
                if q.id() in norm_pids:
                    v = (q.px(), q.py(), q.pz(), q.e())
                    if q.pT() < norm["pt_max"] and norm["y"][0] < _rapidity(v) < norm["y"][1]:
                        st["in_norm"][q.id()] = st["in_norm"].get(q.id(), 0) + 1
                if q.pAbs() < 2 * P_MIN or not (ETA[0] - 0.3 < q.eta() < ETA[1] + 0.3):
                    continue
                gun.event.reset()
                gun.event.append(q.id(), 1, 0, 0, q.px(), q.py(), q.pz(), q.e(), q.m())
                if not gun.next() or not two_muons(gun.event):
                    continue
                base = base or cols_of(ev)
                c = {k: list(v) for k, v in base.items()}
                c["status"][i] = -91
                g = gun.event
                for k in range(g.size()):
                    d = g[k]
                    if d.isFinal():
                        for key, val in zip(keys, (d.id(), 91, i, 0, d.px(), d.py(), d.pz(), d.e())):
                            c[key].append(val)
                st["stored"] += 1
                st["states"].append(q.id())
                yield _keep_muons(truth.build(truth._pythia_record(c, br[q.id()]), **OBJECTS))

    out = WORK / "samples" / f"{sid}.part{chunk}.objects.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    truth.write_objects(out, records())
    info = py.infoPython()
    return {"sid": sid, "chunk": chunk, "path": str(out), "generated": st["generated"], "stored": st["stored"],
            "in_norm": st["in_norm"], "states": st["states"], "sigma_pb": info.sigmaGen() * 1e9,
            "sigma_err_pb": info.sigmaErr() * 1e9, "br": br, "settings": settings,
            "version": py.parm("Pythia:versionNumber"), "seconds": time.time() - t0}


def merge(sid, parts):
    """One sample from its chunks: the records concatenated, each meson's records scaled to its measured rate
    where the sample names one, and the sample's cross section."""
    import gzip

    s = SAMPLES[sid]
    parts = sorted(parts, key=lambda r: r["chunk"])
    gen = sum(r["generated"] for r in parts)
    sigma = sum(r["sigma_pb"] * r["generated"] for r in parts) / gen
    err = math.sqrt(sum((r["sigma_err_pb"] * r["generated"]) ** 2 for r in parts)) / gen
    br = parts[0]["br"]
    in_norm = {}
    for r in parts:
        for pid, n in r["in_norm"].items():
            in_norm[int(pid)] = in_norm.get(int(pid), 0) + n
    norm, scale, rows = s.get("norm"), {}, []
    if norm and "each" in norm:
        for pid, pb in norm["each"].items():
            g = sigma * in_norm.get(pid, 0) / gen * (br[pid] if norm["times_br"] else 1.0)
            scale[pid] = pb / g if g > 0 else 1.0
            rows.append({"pid": pid, "measured_pb": pb, "pythia_pb": g, "scale": scale[pid]})
    elif norm:
        g = sum(sigma * in_norm.get(pid, 0) / gen for pid in norm["pids"])
        k = norm["pb"] / g if g > 0 else 1.0
        scale = {pid: k for pid in norm["applies_to"]}
        rows.append({"pids": norm["pids"], "measured_pb": norm["pb"], "pythia_pb": g, "scale": k})
    out = WORK / "samples" / f"{sid}.objects.jsonl.gz"
    sumw, n = 0.0, 0
    with gzip.open(out, "wt") as fout:
        for r in parts:
            with gzip.open(r["path"], "rt") as fin:
                for line, pid in zip(fin, r["states"]):
                    row = json.loads(line)
                    row["weight"] = row["weight"] * scale.get(pid, 1.0)
                    sumw += row["weight"]
                    n += 1
                    fout.write(json.dumps(row, separators=(",", ":")) + "\n")
    for r in parts:
        Path(r["path"]).unlink()
    meta = {"id": sid, "process": s["process"], "generator": f"Pythia {parts[0]['version']:.3f}",
            "level": "full events (showers, multiparton interactions, hadronization, decays), stored as truth objects "
                     "with the muons from hadron decays flagged (nonprompt, displaced) and the prompt electrons and photons",
            "objects": {**OBJECTS, "isolation_cone": 0.3, "nonprompt_kept": ["mu"]},
            "settings": parts[0]["settings"][:-1] + [f"Random:seed = {s['seed']} x 100 + chunk ({len(parts)} chunks)"],
            "pythia_cross_section_pb": sigma, "cross_section_error_pb": err, "generated": gen, "events": n,
            "filter": f"two muons with {ETA[0]} < eta < {ETA[1]}, p > {P_MIN} GeV, pT > {PT_MIN} GeV",
            "dimuon_branching_fractions": {str(k): v for k, v in br.items()} or None,
            "cross_section_pb": sigma * sumw / gen,
            "cross_section_note": "Pythia's cross section times the stored records' weight per generated event: the "
                                  "rate of the stored records, with the event weights relative to it",
            "k_factor": (s.get("k") or {}).get("k_factor", 1.0),
            "normalisation": {"to": norm["comment"], "cite": norm["cite"], "rows": rows} if norm else None,
            "source": (s.get("k") or {}).get("source") or (norm["comment"] if norm else "none: leading order, an assumption"),
            "file": {"uri": f"samples/{sid}.objects.jsonl.gz", "sha256": hashlib.sha256(out.read_bytes()).hexdigest()},
            "reach": None, "seconds": round(sum(r["seconds"] for r in parts), 1)}
    (WORK / "samples" / f"{sid}.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--events", type=int, default=None, help="records to store per sample (default: each sample's own)")
    a = ap.parse_args()
    ids = a.samples or list(SAMPLES)
    jobs = []
    for sid in ids:
        k = SAMPLES[sid].get("chunks", 1)
        total = a.events or SAMPLES[sid]["stored"]
        jobs += [(sid, c, total // k + (1 if c < total % k else 0)) for c in range(k)]
    with Pool(min(len(jobs), 14)) as pool:
        parts = pool.map(run, jobs)
    for sid in ids:
        m = merge(sid, [r for r in parts if r["sid"] == sid])
        print(f"{m['id']:18s} {m['cross_section_pb']:.4g} pb stored  {m['events']} records of {m['generated']} events  "
              f"{m['seconds']} s  norm {m['normalisation'] and [round(r['scale'], 3) for r in m['normalisation']['rows']]}",
              flush=True)
