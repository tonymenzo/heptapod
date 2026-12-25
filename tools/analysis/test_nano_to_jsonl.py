#!/usr/bin/env python3
"""
# test_nano_to_jsonl.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for NanoAODToJSONLTool. The conversion arithmetic is tested without
uproot; the file-reading tests write a small synthetic flat-NanoAOD file with
uproot and are skipped (not failed) when uproot/numpy are absent.

Run with:
    python test_nano_to_jsonl.py
"""

import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.analysis.nano_to_jsonl import (
    DEFAULT_COLLECTIONS, NanoAODToJSONLTool, _p4, build_event)

try:
    import numpy as np
    import uproot
    HAVE_UPROOT = True
except ImportError:
    HAVE_UPROOT = False


def test_p4_kinematics():
    p = _p4(100.0, 0.0, 0.0, 0.0)
    assert abs(p["px"] - 100) < 1e-9 and abs(p["pz"]) < 1e-9
    assert abs(p["E"] - 100) < 1e-9
    p = _p4(50.0, 1.0, math.pi / 2, 5.0)
    assert abs(p["py"] - 50) < 1e-9
    assert abs(p["E"] ** 2 - (p["px"] ** 2 + p["py"] ** 2 + p["pz"] ** 2 + 25)) < 1e-6
    print("[OK] test_p4_kinematics")


def test_build_event_from_columns():
    cols = {
        "Electron_pt": [[120.0, 30.0], []],
        "Electron_eta": [[0.5, -1.0], []],
        "Electron_phi": [[0.1, 2.0], []],
        "Electron_mass": [[0.0, 0.0], []],
        "Electron_charge": [[-1, 1], []],
        "Jet_pt": [[200.0], [80.0]],
        "Jet_eta": [[0.0], [2.0]],
        "Jet_phi": [[3.0], [-1.0]],
        "Jet_mass": [[10.0], [8.0]],
        "MET_pt": [40.0, 10.0],
        "MET_phi": [0.0, math.pi / 2],
    }
    ev = build_event(cols, 0, DEFAULT_COLLECTIONS, event_id=7)
    d = ev["data"]
    assert ev["event_id"] == 7 and ev["schema"] == "evtjsonl-1.0"
    assert [e["pt"] for e in d["electrons"]] == [120.0, 30.0]
    assert d["electrons"][0]["charge"] == -1.0
    assert d["muons"] == [] and d["photons"] == []
    assert len(d["jets"]) == 1 and d["jets"][0]["m"] == 10.0
    assert abs(d["met"]["px"] - 40.0) < 1e-9
    assert d["n"] == 3
    ev1 = build_event(cols, 1, DEFAULT_COLLECTIONS, event_id=8)
    assert ev1["data"]["electrons"] == [] and len(ev1["data"]["jets"]) == 1
    assert abs(ev1["data"]["met"]["py"] - 10.0) < 1e-9
    print("[OK] test_build_event_from_columns")


def _write_nano(path, events, lumi=1, flat=True):
    """events: list of (electron_pts, run, event). Writes a minimal Events tree."""
    import awkward as ak
    ept = ak.Array([e[0] for e in events])
    n = len(events)
    branches = {
        "run": np.array([e[1] for e in events], dtype=np.uint32),
        "luminosityBlock": np.full(n, lumi, dtype=np.uint32),
        "event": np.array([e[2] for e in events], dtype=np.uint64),
        "MET_pt": np.full(n, 25.0, dtype=np.float32),
        "MET_phi": np.zeros(n, dtype=np.float32),
    }
    if flat:
        branches["Electron_pt"] = ept
        branches["Electron_eta"] = ak.Array([[0.3] * len(e[0]) for e in events])
        branches["Electron_phi"] = ak.Array([[1.0] * len(e[0]) for e in events])
        branches["Electron_mass"] = ak.Array([[0.0] * len(e[0]) for e in events])
    types = {k: ("var * float32" if isinstance(v, ak.Array) else v.dtype)
             for k, v in branches.items()}
    with uproot.recreate(path) as f:
        f.mktree("Events", types)  # a real TTree (a bare dict makes an RNTuple)
        f["Events"].extend(branches)


def test_tool_converts_file_and_counts():
    if not HAVE_UPROOT:
        print("[SKIP] test_tool_converts_file_and_counts (no uproot)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        _write_nano(Path(tmp, "a.root"), [([100.0, 20.0], 1, 1), ([], 1, 2),
                                          ([55.0], 1, 3)])
        res = json.loads(NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["a.root"], output_path="out/ev.jsonl"))
        assert res["status"] == "ok" and res["n_events"] == 3
        assert res["objects_written"]["electrons"] == 3
        lines = [json.loads(l) for l in Path(tmp, "out/ev.jsonl").read_text().splitlines()]
        assert len(lines) == 3
        assert abs(lines[0]["data"]["electrons"][0]["pt"] - 100.0) < 1e-4
        assert lines[2]["event"] == 3 and lines[2]["lumi"] == 1
        assert lines[1]["data"]["particles"] == []   # no electrons: empty, not missing
        assert abs(lines[0]["data"]["met"]["met"] - 25.0) < 1e-4
        assert "warning" not in res
    print("[OK] test_tool_converts_file_and_counts")


def test_tool_max_events_and_multiple_files_and_duplicates():
    if not HAVE_UPROOT:
        print("[SKIP] test_tool_max_events_and_multiple_files_and_duplicates (no uproot)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        _write_nano(Path(tmp, "a.root"), [([10.0], 1, 1), ([11.0], 1, 2)])
        _write_nano(Path(tmp, "b.root"), [([12.0], 1, 2), ([13.0], 1, 3)])  # event 2 repeats
        res = json.loads(NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["a.root", "b.root"], output_path="ev.jsonl"))
        assert res["n_events"] == 4 and res["n_files"] == 2
        assert "duplicates" in res["warning"] and "1 event" in res["warning"]
        res = json.loads(NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["a.root", "b.root"], output_path="ev3.jsonl",
            max_events=3, chunk_size=1))
        assert res["n_events"] == 3
    print("[OK] test_tool_max_events_and_multiple_files_and_duplicates")


def test_tool_rejects_edm_wrapped_file():
    if not HAVE_UPROOT:
        print("[SKIP] test_tool_rejects_edm_wrapped_file (no uproot)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        _write_nano(Path(tmp, "edm.root"), [([1.0], 1, 1)], flat=False)
        out = NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["edm.root"], output_path="ev.jsonl")
        assert out.startswith("Error:") and "NANOAODSIM" in out
    print("[OK] test_tool_rejects_edm_wrapped_file")


def test_tool_rejects_bad_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        t = NanoAODToJSONLTool(base_directory=tmp)
        assert "No input files" in t.execute(input_files=[], output_path="o.jsonl")
        assert "Input not found" in t.execute(input_files=["nope.root"], output_path="o.jsonl")
        Path(tmp, "x.root").write_bytes(b"")
        assert "outside sandbox" in t.execute(input_files=["x.root"], output_path="../o.jsonl")
        assert "outside sandbox" in t.execute(input_files=["../x.root"], output_path="o.jsonl")
    print("[OK] test_tool_rejects_bad_inputs")


def _write_lq_nano(path, with_gen=True):
    """
    Three events, each two S1 -> e j decays of a 1 TeV S1, built so that the
    true pairs are (leading e, second jet) and (second e, leading jet), each
    pair 1.2 apart in phi: 'leading' pairs them wrongly, 'min_delta_r' and
    'balanced' (with min_delta_r) find them. All objects massless.
    """
    import awkward as ak
    c = 1 - math.cos(1.2)
    pa, pb = 1e6 / (2 * 500 * c), 1e6 / (2 * 300 * c)     # m(e, j) = 1000
    ev = {k: [] for k in ("ept", "eeta", "ephi", "eq", "eid",
                          "jpt", "jeta", "jphi",
                          "gpt", "geta", "gphi", "gm", "gid", "gst", "gmo")}
    for off in (0.0, 0.7, 2.0):
        wrap = lambda x: math.atan2(math.sin(x), math.cos(x))
        ev["ept"].append([500.0, 300.0]); ev["eeta"].append([0.0, 0.5])
        ev["ephi"].append([wrap(off), wrap(off + math.pi)])
        ev["eq"].append([-1, 1]); ev["eid"].append([11, -11])
        ev["jpt"].append([pb, pa]); ev["jeta"].append([0.5, 0.0])
        ev["jphi"].append([wrap(off + math.pi + 1.2), wrap(off + 1.2)])
        # an incoming parton as NanoAOD stores it: pt 0, eta ~ 2e4
        ev["gpt"].append([0.0, 300.0, 300.0, 50.0]); ev["geta"].append([23488.0, 0.2, -0.4, 1.0])
        ev["gphi"].append([0.0, wrap(off), wrap(off + math.pi), 0.3])
        ev["gm"].append([0.0, 1000.0, 1000.0, 0.0])
        ev["gid"].append([21, 9000005, -9000005, 2]); ev["gst"].append([21, 22, 22, 23])
        ev["gmo"].append([-1, 0, 0, 1])
    n = 3
    br = {"run": np.ones(n, dtype=np.uint32),
          "luminosityBlock": np.ones(n, dtype=np.uint32),
          "event": np.arange(1, n + 1, dtype=np.uint64),
          "Electron_pt": ak.Array(ev["ept"]), "Electron_eta": ak.Array(ev["eeta"]),
          "Electron_phi": ak.Array(ev["ephi"]),
          "Electron_mass": ak.Array([[0.0, 0.0]] * n),
          "Electron_charge": ak.values_astype(ak.Array(ev["eq"]), np.int32),
          "Electron_pdgId": ak.values_astype(ak.Array(ev["eid"]), np.int32),
          "Jet_pt": ak.Array(ev["jpt"]), "Jet_eta": ak.Array(ev["jeta"]),
          "Jet_phi": ak.Array(ev["jphi"]), "Jet_mass": ak.Array([[0.0, 0.0]] * n)}
    if with_gen:
        br.update({"GenPart_pt": ak.Array(ev["gpt"]), "GenPart_eta": ak.Array(ev["geta"]),
                   "GenPart_phi": ak.Array(ev["gphi"]), "GenPart_mass": ak.Array(ev["gm"]),
                   "GenPart_pdgId": ak.values_astype(ak.Array(ev["gid"]), np.int32),
                   "GenPart_status": ak.values_astype(ak.Array(ev["gst"]), np.int32),
                   "GenPart_statusFlags": ak.values_astype(ak.Array([[0, 0, 0, 0]] * n), np.int32),
                   "GenPart_genPartIdxMother": ak.values_astype(ak.Array(ev["gmo"]), np.int32)})
    types = {}
    for k, v in br.items():
        if isinstance(v, ak.Array):
            types[k] = "var * int32" if "int32" in str(v.type) else "var * float32"
        else:
            types[k] = v.dtype
    with uproot.recreate(path) as f:
        f.mktree("Events", types)
        f["Events"].extend(br)


def test_lq_chain_through_the_analysis_tools():
    """
    NanoAOD -> JSONL (reco particles with id, GenPart to a second file) ->
    GetHardestN / GetHardestNJets -> ResonanceReconstruction with the three
    pairings, and the truth S1 mass from CalculateInvariantMass. Seen at LPC
    (2026-12-25): the reco JSONL had electrons only under data.electrons with
    a float pdgId and no generator particles, so none of these tools could
    read the leptons or the truth S1.
    """
    if not HAVE_UPROOT:
        print("[SKIP] test_lq_chain_through_the_analysis_tools (no uproot)")
        return
    from tools.analysis.kinematics import (
        CalculateInvariantMassTool, GetHardestNJetsTool, GetHardestNTool)
    from tools.analysis.reconstruction import ResonanceReconstructionTool
    with tempfile.TemporaryDirectory() as tmp:
        _write_lq_nano(Path(tmp, "lq.root"))
        res = json.loads(NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["lq.root"], output_path="ev.jsonl",
            gen_output_path="gen.jsonl"))
        assert res["status"] == "ok" and res["gen_particles_written"] == 12, res
        ev = json.loads(Path(tmp, "ev.jsonl").read_text().splitlines()[0])
        parts = ev["data"]["particles"]
        assert [p["id"] for p in parts] == [11, -11], parts
        assert all(isinstance(p["id"], int) for p in parts)
        assert ev["data"]["n"] == 4                 # the particles list is not counted
        gen = json.loads(Path(tmp, "gen.jsonl").read_text().splitlines()[0])
        g = gen["data"]["particles"]
        assert [p["id"] for p in g] == [21, 9000005, -9000005, 2], g
        assert g[3]["mother"] == 1 and g[1]["status"] == 22 and gen["event"] == 1
        assert g[0]["pz"] == 0.0 and g[0]["E"] == 0.0          # pt 0: no overflow

        def call(tool, **kw):
            r = json.loads(tool(base_directory=tmp).execute(**kw))
            assert r.get("status") == "ok", r
            return r
        call(GetHardestNTool, input_path="ev.jsonl", output_path="e2.jsonl",
             n_hardest=2, pdgids=[11, -11])
        call(GetHardestNJetsTool, input_path="ev.jsonl", output_path="j2.jsonl",
             n_hardest=2)
        got = {}
        for pairing, mdr in (("leading", None), ("min_delta_r", None),
                             ("balanced", 0.4)):
            r = call(ResonanceReconstructionTool, particle_arrays=["e2.jsonl", "j2.jsonl"],
                     template="two_body_symmetric", pairing=pairing, min_delta_r=mdr,
                     reference_mass=1000.0, output_prefix=f"reco_{pairing}")
            assert r["pairing"] == pairing and r["summary"]["both"]["n"] == 6, r
            got[pairing] = r["summary"]["both"]
        for pairing in ("min_delta_r", "balanced"):
            assert abs(got[pairing]["median"] - 1000.0) < 0.5, got
            assert got[pairing]["fraction_in_window"] == 1.0, got
        # leading with leading: (500, jet b) and (300, jet a), both off 1 TeV
        assert got["leading"]["fraction_in_window"] == 0.0, got

        r = call(CalculateInvariantMassTool, input_file="gen.jsonl",
                 output_file="truth.npy", pdgids=[9000005], particle_indices=[0],
                 reference_mass=1000.0)
        assert abs(r["summary"]["median"] - 1000.0) < 0.01, r
        assert r["summary"]["fraction_in_window"] == 1.0, r

        # 'balanced' on events with neither 2 nor 4 objects (here 6): each such
        # event fails and is counted, the sample is not stopped.
        r = call(ResonanceReconstructionTool,
                 particle_arrays=["e2.jsonl", "j2.jsonl", "e2.jsonl"],
                 template="two_body_symmetric", output_prefix="six")
        assert r["n_events_failed"] == 3 and "neither 2 nor 4" in r["warning"], r

        # One array only: the two-array pairings are refused.
        out = ResonanceReconstructionTool(base_directory=tmp).execute(
            particle_arrays=["e2.jsonl"], template="two_body_symmetric",
            pairing="leading")
        assert "exactly two particle_arrays" in out, out

        # gen_output_path on a file without GenPart: refused, nothing written.
        _write_lq_nano(Path(tmp, "nogen.root"), with_gen=False)
        out = NanoAODToJSONLTool(base_directory=tmp).execute(
            input_files=["nogen.root"], output_path="ng.jsonl",
            gen_output_path="ng_gen.jsonl")
        assert "No generator particles" in out, out
        assert not Path(tmp, "ng.jsonl").exists() and not Path(tmp, "ng_gen.jsonl").exists()
    print("[OK] test_lq_chain_through_the_analysis_tools")


def test_mass_summary():
    from tools.analysis.mass_summary import mass_summary
    s = mass_summary([0.0, 900.0, 1000.0, 1100.0, 1300.0], reference_mass=1000.0)
    assert s["n"] == 4 and s["n_failed"] == 1, s
    assert s["n_in_window"] == 3 and abs(s["fraction_in_window"] - 0.75) < 1e-12, s
    assert abs(s["median"] - 1050.0) < 1e-9, s
    assert mass_summary([0.0])["n"] == 0
    print("[OK] test_mass_summary")


def main():
    tests = [
        test_p4_kinematics,
        test_build_event_from_columns,
        test_tool_converts_file_and_counts,
        test_tool_max_events_and_multiple_files_and_duplicates,
        test_tool_rejects_edm_wrapped_file,
        test_tool_rejects_bad_inputs,
        test_lq_chain_through_the_analysis_tools,
        test_mass_summary,
    ]
    ok = True
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {t.__name__}: {type(e).__name__}: {e}")
            ok = False
    print("Test suite completed successfully! [OK]" if ok
          else "Test suite completed with failures! [FAIL]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
