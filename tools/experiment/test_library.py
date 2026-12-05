"""
# test_library.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The experiment descriptions HEPTAPOD ships and their background libraries:
finding a description, choosing the samples for a final state, checking
their files, and a screen against a shipped description.
"""

import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.experiment import format as fmt  # noqa: E402
from tools.experiment import library  # noqa: E402
from tools.experiment.test_experiment import SPEC, _dimuon, _lhe  # noqa: E402
from tools.experiment.tool import ScreenExperimentTool  # noqa: E402


def _data(tmp_path, with_library=True):
    data, store = tmp_path / "data", tmp_path / "store"
    samples = []
    for sid in ("dy", "tt", "w"):
        f = store / "x" / "samples" / f"{sid}.lhe"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
        samples.append({"id": sid, "cross_section_pb": 0.001, "k_factor": 1.3,
                        "file": {"uri": f"samples/{sid}.lhe", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()},
                        **({"reach": {"mass_max_gev": 120.0, "rationale": "x"}} if sid == "w" else {})})
    lib = {"luminosity_fb": 100, "limitations": ["no pileup"],
           "quoted": [{"id": "fakes", "label": "fakes", "treatment": "quoted"},
                      {"id": "mono", "label": "one photon", "treatment": "quoted per mass",
                       "final_states": ["gamma-met"], "observable": "mass [GeV]", "luminosity_fb": 100,
                       "table": {"columns": ["mass_gev", "events"], "rows": [[1.0, 80.0], [2.0, 50.0]]},
                       "cite": ["mono"], "internal": "not passed on"}], "samples": samples,
           "final_states": {
               "2l": {"label": "two leptons", "requires": {"l": 2}, "samples": [{"id": "dy"}, {"id": "tt"}]},
               "e-mu": {"label": "e mu", "requires": {"e": 1, "mu": 1}, "samples": [{"id": "tt"}]},
               "l-met": {"label": "lepton", "requires": {"l": 1}, "cuts": {"met_min": 30},
                         "samples": [{"id": "w"}, {"id": "tt"}]},
               "gamma-met": {"label": "photon", "requires": {"gamma": 1}, "cuts": {"veto": ["l"]},
                             "samples": [{"id": "w"}]},
               "gamma-gamma": {"label": "two photons", "requires": {"gamma": 2}, "background": "quoted",
                               "samples": [{"id": "w"}]}}}
    (data / "backgrounds" / "x").mkdir(parents=True)
    (data / "backgrounds" / "x" / "library.json").write_text(json.dumps(lib))
    for v in ("0.1.0", "0.2.0", "0.10.0"):
        d = data / "experiments" / f"x@{v}"
        d.mkdir(parents=True)
        spec = dict(SPEC, id="x", version=v)
        if with_library:
            spec["backgrounds"] = {"library": "data/backgrounds/x/library.json"}
        (d / "entry.json").write_text(json.dumps(spec))
    return data, store


@pytest.mark.parametrize("fs,want", [({"mu": 2}, ["2l"]), ({"e": 1, "mu": 1}, ["2l", "e-mu"]),
                                     ({"mu": 1}, ["l-met"]), ({"gamma": 1}, ["gamma-met"]),
                                     ({"gamma": 1, "mu": 1}, ["l-met"]), ({"jet": 2}, [])])
def test_the_most_specific_serving_final_states(tmp_path, fs, want):
    data, _ = _data(tmp_path)
    lib = json.loads((data / "backgrounds/x/library.json").read_text())
    assert library.matching(lib, fs) == want


def test_versions_are_ordered_as_numbers(tmp_path):
    data, _ = _data(tmp_path)
    assert library.available(data) == {"x": ["0.1.0", "0.2.0", "0.10.0"]}
    assert library.find_entry("x", data).name == "x@0.10.0"
    assert library.find_entry("x@0.1.0", data).name == "x@0.1.0"
    with pytest.raises(ValueError, match=r"the experiments are x \(0\.1\.0, 0\.2\.0, 0\.10\.0\)"):
        library.find_entry("atlas", data)


def test_resolve_gives_the_samples_with_their_hashes(tmp_path):
    data, store = _data(tmp_path)
    out = library.resolve("x@0.2.0", {"mu": 2}, store, data)
    assert out["experiment"]["id"] == "x" and out["experiment"]["version"] == "0.2.0"
    assert len(out["experiment"]["sha256"]) == 64
    assert [b["id"] for b in out["backgrounds"]] == ["dy", "tt"]
    assert out["backgrounds"][0]["k_factor"] == 1.3 and os.path.isabs(out["backgrounds"][0]["path"])
    assert out["library"]["final_states"][0]["id"] == "2l" and out["library"]["quoted"][0]["id"] == "fakes"
    assert (store / library.CHECKED).is_file()
    assert library.resolve("x", {"mu": 1}, store, data)["backgrounds"][0]["reach"] == {"mass_max_gev": 120.0}


def test_quoted_backgrounds_follow_their_final_states_with_their_tables(tmp_path):
    data, store = _data(tmp_path)
    assert [q["id"] for q in library.resolve("x", {"mu": 2}, store, data)["library"]["quoted"]] == ["fakes"]
    q = library.resolve("x", {"gamma": 1}, store, data)["library"]["quoted"]
    assert [x["id"] for x in q] == ["fakes", "mono"]
    assert q[1]["table"]["rows"][1] == [2.0, 50.0] and q[1]["cite"] == ["mono"] and "internal" not in q[1]


def test_a_quoted_final_state_gives_no_samples(tmp_path):
    data, store = _data(tmp_path)
    out = library.resolve("x", {"gamma": 2}, store, data)
    assert [f["id"] for f in out["library"]["final_states"]] == ["gamma-gamma"]
    assert out["backgrounds"] == [] and "quoted, not simulated" in out["note"]
    assert library.resolve("x", {"gamma": 2}, None, data)["backgrounds"] == []


def test_a_changed_or_missing_sample_is_refused(tmp_path):
    data, store = _data(tmp_path)
    (store / "x/samples/dy.lhe").write_text("other")
    with pytest.raises(ValueError, match="SHA-256"):
        library.resolve("x", {"mu": 2}, store, data)
    (store / "x/samples/dy.lhe").unlink()
    with pytest.raises(ValueError, match="not in the background store.*generation"):
        library.resolve("x", {"mu": 2}, store, data)
    with pytest.raises(ValueError, match="background store is not set"):
        library.resolve("x", {"mu": 2}, None, data)


def test_no_library_or_no_serving_final_state_says_so(tmp_path):
    data, store = _data(tmp_path)
    assert "not known" in library.resolve("x", {"jet": 2}, store, data)["note"]
    data2, _ = _data(tmp_path / "b", with_library=False)
    out = library.resolve("x", {"mu": 2}, None, data2)
    assert out["library"] is None and "no background library" in out["note"]


def test_the_screen_takes_a_shipped_description_by_id(tmp_path):
    data, store = _data(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "sig.lhe").write_text(_lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    tool = ScreenExperimentTool(base_directory=str(work), background_store=str(store), experiments_path=str(data))
    listed = json.loads(tool.execute())["experiments"]
    assert listed[0]["experiment"] == "x@0.10.0" and "2l" in listed[0]["library_final_states"]
    out = json.loads(tool.execute(experiment="x", signal_path="sig.lhe", final_state={"mu": 2},
                                  resonance={"mass_gev": 300.0}))
    assert out["experiment"]["version"] == "0.10.0" and out["library"]["final_states"][0]["id"] == "2l"
    comp = out["regions"][0]["background"]
    assert {c["id"] for c in comp if c.get("source") == "simulated"} == {"dy", "tt"}
    assert all(c.get("sample") == "library" and len(c["sha256"]) == 64 for c in comp if c.get("source") == "simulated")
    assert "Two Experiments" in tool.execute(experiment="x", experiment_path="e.json", signal_path="sig.lhe",
                                             final_state={"mu": 2})


def test_own_samples_screen_a_final_state_the_library_lacks(tmp_path):
    data, store = _data(tmp_path)
    entry = data / "experiments" / "x@0.10.0" / "entry.json"
    spec = json.loads(entry.read_text())
    spec["objects"]["jet"] = {"pt_min": 30, "abs_eta_max": 2.5, "cite": "mu"}
    spec["triggers"].append({"id": "ht150", "objects": [{"type": "ht", "pt_min": 150}], "cite": "trig"})
    entry.write_text(json.dumps(spec))
    work = tmp_path / "work"
    work.mkdir()
    dijet = [(1.0, [(1, (100.0, 0.5, 0.0)), (-1, (100.0, -0.5, 3.1))])] * 5
    (work / "sig.lhe").write_text(_lhe(dijet))
    (work / "qcd.lhe").write_text(_lhe(dijet * 2))
    tool = ScreenExperimentTool(base_directory=str(work), background_store=str(store), experiments_path=str(data))
    kw = dict(experiment="x", signal_path="sig.lhe", final_state={"jet": 2})
    assert "no background samples" in tool.execute(**kw)
    out = json.loads(tool.execute(**kw, backgrounds=[{"id": "qcd", "path": "qcd.lhe", "cross_section_pb": 1.0,
                                                      "cite": "a generator run"}]))
    assert out["library"]["final_states"] == [] and "your samples alone" in out["note"]
    (c,) = out["regions"][0]["background"]
    assert c["sample"] == "user-supplied" and c["path"] == "qcd.lhe" and c["selected_raw"] == 10
    # beside the library's samples, each is marked
    (work / "dimuon.lhe").write_text(_lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    out = json.loads(tool.execute(experiment="x", signal_path="dimuon.lhe", final_state={"mu": 2},
                                  backgrounds=[{"id": "own", "path": "dimuon.lhe", "cross_section_pb": 1.0}]))
    assert {c["id"]: c["sample"] for c in out["regions"][0]["background"]} == {
        "dy": "library", "tt": "library", "own": "user-supplied"}


def test_the_screen_records_an_own_description(tmp_path):
    (tmp_path / "exp.json").write_text(json.dumps(SPEC))
    (tmp_path / "sig.lhe").write_text(_lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    out = json.loads(ScreenExperimentTool(base_directory=str(tmp_path)).execute(
        experiment_path="exp.json", signal_path="sig.lhe", final_state={"mu": 2},
        backgrounds=[{"id": "dy", "path": "sig.lhe", "cross_section_pb": 0.001}]))
    assert out["experiment"]["id"] == "toy-collider" and out["experiment"]["source"] == "exp.json"


def test_the_shipped_descriptions_pass_their_check():
    shipped = library.available()
    assert {"atlas-13tev-run2", "belle2-run1", "cms-13tev-run2", "faser-run3", "lhcb-13tev-run2",
            "na62-dump"} <= set(shipped)
    for i in shipped:
        spec = json.loads((library.find_entry(i) / "entry.json").read_text())
        assert fmt.check(spec) == [], i


def test_the_shipped_library_is_complete():
    entry = json.loads((library.find_entry("cms-13tev-run2") / "entry.json").read_text())
    lib = json.loads(library.library_path(entry).read_text())
    ids = {s["id"] for s in lib["samples"]}
    for fs in lib["final_states"].values():
        assert {s["id"] for s in fs["samples"]} <= ids
    for s in lib["samples"]:
        assert len(s["file"]["sha256"]) == 64 and set(s["file"]) == {"uri", "sha256"}


@pytest.mark.parametrize("requires,fs,short", [({"mu": 4}, {"mu": 6}, {"mu": [6, 4]}),
                                               ({"mu": 4}, {"mu": 4}, {}),
                                               ({"l": 2}, {"e": 1, "mu": 1}, {}),
                                               ({"l": 2}, {"e": 2, "mu": 2}, {"l": [4, 2]}),
                                               ({"e": 1, "mu": 1}, {"e": 2, "mu": 1}, {"e": [2, 1]}),
                                               ({"mu": 2, "miss": 1}, {"mu": 2, "miss": 1, "gamma": 1},
                                                {"gamma": [1, 0]})])
def test_the_multiplicity_a_library_final_state_falls_short_of(requires, fs, short):
    assert library.shortfall(requires, fs) == short


def test_a_signal_above_every_library_multiplicity_says_so(tmp_path):
    data, store = _data(tmp_path)
    assert "multiplicity_shortfall" not in library.resolve("x", {"mu": 2}, store, data)["library"]
    out = library.resolve("x", {"mu": 4}, store, data)
    assert out["library"]["multiplicity_shortfall"] == {"2l": {"l": [4, 2]}}
    assert "no library final state matches the signal's multiplicity" in out["note"]
    assert [b["id"] for b in out["backgrounds"]] == ["dy", "tt"]          # still screened, and said so
    work = tmp_path / "work"
    work.mkdir()
    (work / "sig.lhe").write_text(_lhe([(1.0, _dimuon(300.0, 100.0) + _dimuon(200.0, 100.0))] * 5))
    tool = ScreenExperimentTool(base_directory=str(work), background_store=str(store), experiments_path=str(data))
    res = json.loads(tool.execute(experiment="x", signal_path="sig.lhe", final_state={"mu": 4}))
    assert res["library"]["multiplicity_shortfall"] == {"2l": {"l": [4, 2]}}
    assert res["regions"][0]["warnings"][0].startswith("no library final state matches")


def test_belle2_has_no_six_muon_final_state():
    entry = json.loads((library.find_entry("belle2-run1") / "entry.json").read_text())
    lib = json.loads(library.library_path(entry).read_text())
    assert library.matching(lib, {"mu": 6}) == ["4mu"]
    assert library.shortfall(lib["final_states"]["4mu"]["requires"], {"mu": 6}) == {"mu": [6, 4]}
    assert library.shortfall(lib["final_states"]["4mu"]["requires"], {"mu": 4}) == {}
