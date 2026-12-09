"""
# test_fanout.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

PythiaCPPFromRunCardTool(lhe_paths=...): one worker per LHE file, with
distinct seeds. No Pythia is needed: the worker plumbing is run for real
with failing specs, and the tool's aggregation with the workers replaced.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.pythia import fanout, generate  # noqa: E402
from tools.pythia.generate import PythiaCPPFromRunCardTool  # noqa: E402


def _safe(base):
    def safe(rel):
        full = os.path.abspath(os.path.join(base, rel))
        return full if full.startswith(str(base) + os.sep) else None

    return safe


def test_globs_are_expanded_sorted_and_sandboxed(tmp_path):
    (tmp_path / "run").mkdir()
    for i in (2, 0, 1):
        (tmp_path / "run" / f"pwgevents-{i:04d}.lhe").write_text("x")
    files, problem = fanout.expand_lhe_paths(
        ["run/pwgevents-*.lhe", "run/pwgevents-0001.lhe"], _safe(tmp_path)
    )
    assert problem is None
    assert [os.path.basename(f) for f in files] == [
        "pwgevents-0000.lhe", "pwgevents-0001.lhe", "pwgevents-0002.lhe"
    ]
    assert fanout.expand_lhe_paths(["../x/*.lhe"], _safe(tmp_path))[1] == (
        "Access Denied", "../x/*.lhe"
    )
    assert fanout.expand_lhe_paths(["run/*.gz"], _safe(tmp_path))[1][0] == (
        "File Not Found"
    )


def test_every_job_gets_its_own_seed():
    assert fanout.job_seeds(11, 3, 900_000_000) == [11, 12, 13]
    assert fanout.job_seeds(-1, 3, 900_000_000) == [1, 2, 3]
    assert fanout.job_seeds(900_000_000, 2, 900_000_000) == [900_000_000, 1]


def test_worker_failures_come_back_as_errors(tmp_path):
    def spec(name, tool, runtime):
        d = tmp_path / name
        d.mkdir()
        return {
            "schema": fanout.SPEC_SCHEMA,
            "tool": tool,
            "state": {"base_directory": str(tmp_path)},
            "runtime": runtime,
            "spec_path": str(d / "job.json"),
            "result_path": str(d / "result.json"),
            "worker_log": str(d / "worker.log"),
        }

    crashed, refused = fanout.run_jobs(
        [
            spec("a", "NoSuchTool", {}),
            spec("b", "PythiaCPPFromRunCardTool",
                 {"data_dir": "out", "cmnd_path": "../outside.cmnd",
                  "n_events": 1}),
        ],
        n_jobs=2,
        timeout_s=300,
    )
    assert crashed["error"] == "Worker Failed" and "code" in crashed["reason"]
    assert "NoSuchTool" in (tmp_path / "a" / "worker.log").read_text()
    # A tool's own error is plain text, carried through as the reason.
    assert refused["error"] == "Tool Error"
    assert "Access Denied" in refused["reason"]


# ---------------------------------------------------------------------- #
# The tool, with Pythia, the driver build and the workers replaced
# ---------------------------------------------------------------------- #

def _workspace(tmp_path):
    (tmp_path / "cards").mkdir()
    (tmp_path / "cards" / "shower.cmnd").write_text("POWHEG:veto = 1\n")
    (tmp_path / "lhe").mkdir()
    for i in range(3):
        (tmp_path / "lhe" / f"pwgevents-{i:04d}.lhe").write_text("x")


def _fake_result(tmp_path, i, spec, calls):
    """What a real job reports after showering its file."""
    if spec["runtime"]["lhe_path"].endswith("0002.lhe") and calls.get(
        "fail_last"
    ):
        return {"status": "error", "error": "Tool Error",
                "reason": "Error: Pythia Init Failed"}
    yoda = os.path.join(spec["runtime"]["data_dir"], "rivet.yoda")
    Path(tmp_path, yoda).write_text(f"yoda {i}\n")
    return {
        "status": "ok", "accepted": 100, "failed": 1, "lhe_exhausted": True,
        "xsec": {"sigmaGen_pb": 760.0 + i, "sigmaErr_pb": 1.0},
        "rivet": {"output_yoda": yoda},
        "powheg_hooks": {"attached": True, "isr_vetoes": 10,
                         "fsr_vetoes": 2, "events_with_veto": 7},
        "warnings": [f"The LHE file ran out after 100 of 1000 events. ({i})",
                     "Events are WEIGHTED."],
    }


def _fake_run_jobs(tmp_path, calls):
    def run_jobs(specs, n_jobs, timeout_s):
        calls["specs"], calls["n_jobs"] = specs, n_jobs
        return [_fake_result(tmp_path, i, s, calls) for i, s in enumerate(specs)]

    return run_jobs


def _no_locate(self):
    self._install = None


@pytest.fixture
def canned(tmp_path, monkeypatch):
    _workspace(tmp_path)
    monkeypatch.setattr(PythiaCPPFromRunCardTool, "_locate", _no_locate)
    monkeypatch.setattr(generate, "build_driver", lambda *a: None)
    calls = {}
    monkeypatch.setattr(fanout, "run_jobs", _fake_run_jobs(tmp_path, calls))
    return PythiaCPPFromRunCardTool(base_directory=str(tmp_path)), calls


def _go(tool, **kw):
    args = dict(data_dir="fan", cmnd_path="cards/shower.cmnd", n_events=1000,
                lhe_paths=["lhe/pwgevents-*.lhe"], store="full",
                rivet_analyses=["MC_TTBAR:TTMODE=ONELEP"])
    args.update(kw)
    # A fresh instance per call: a tool keeps runtime fields between
    # execute calls.
    tool = PythiaCPPFromRunCardTool(base_directory=tool.base_directory)
    out = tool.execute(**args)
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return out


def test_each_file_is_a_job_with_its_own_seed(canned, merges):
    tool, calls = canned
    r = _go(tool, seed=40, n_jobs=2)
    assert r["status"] == "ok" and r["n_files"] == 3 and r["n_jobs"] == 2
    specs = calls["specs"]
    assert [s["runtime"]["seed"] for s in specs] == [40, 41, 42]
    assert [s["runtime"]["data_dir"] for s in specs] == [
        "fan/job_000", "fan/job_001", "fan/job_002"
    ]
    assert all(s["runtime"]["shower_lhe"] and s["runtime"]["rivet_output"]
               == "" for s in specs)
    assert "lhe_paths" not in specs[0]["runtime"]
    assert specs[0]["runtime"]["rivet_analyses"] == ["MC_TTBAR:TTMODE=ONELEP"]


def test_job_results_are_summed(canned, tmp_path, merges):
    tool, _ = canned
    r = _go(tool, seed=40)
    assert r["accepted"] == 300 and r["failed"] == 3
    assert r["powheg_hooks"] == {"isr_vetoes": 30, "fsr_vetoes": 6,
                                 "events_with_veto": 21}
    # Running each file to its end is expected, not warned about each time.
    assert r["warnings"] == ["Events are WEIGHTED."]
    assert r["files_showered_to_end"] == 3
    saved = json.loads((tmp_path / "fan" / "jobs.json").read_text())
    assert [j["sigma_pb"] for j in saved["jobs"]] == [760.0, 761.0, 762.0]


def test_a_failed_job_makes_the_run_partial(canned, merges):
    tool, calls = canned
    calls["fail_last"] = True
    r = _go(tool)
    assert r["status"] == "partial" and r["jobs_ok"] == 2
    assert r["jobs"][2]["error"] == "Tool Error"
    assert any("seeds 1..3" in w for w in r["warnings"])


def test_bad_requests_are_refused_before_any_job(canned):
    tool, calls = canned
    assert "not both" in _go(tool, lhe_path="lhe/pwgevents-0000.lhe")
    assert "complete event record" in _go(tool, store="finals")
    assert "matches no file" in _go(tool, lhe_paths=["lhe/*.gz"])
    assert "escapes" in _go(tool, lhe_paths=["../*.lhe"])
    assert "outside" in _go(tool, seed=0)
    assert "specs" not in calls


def test_chunk_size_is_shared_by_the_workers(canned, merges):
    """chunk_size bounds the whole run: 16 workers each holding a full
    batch of showered events exhausted a 52 GB laptop."""
    tool, calls = canned
    r = _go(tool, n_jobs=2, chunk_size=1000)
    assert [s["runtime"]["chunk_size"] for s in calls["specs"]] == [500] * 3
    assert r["chunk_size_per_job"] == 500
    _go(tool, n_jobs=1, chunk_size=1000)
    assert calls["specs"][0]["runtime"]["chunk_size"] == 1000
    _go(tool, n_jobs=3, chunk_size=2)
    assert calls["specs"][0]["runtime"]["chunk_size"] == 1


# ---------------------------------------------------------------------- #
# The equivalent-runs merge
# ---------------------------------------------------------------------- #

@pytest.fixture
def merges(tmp_path, monkeypatch):
    """RivetMergeTool replaced: records each call and writes the output."""
    calls = []

    class FakeMerge:
        def __init__(self, **state):
            calls.append({"state": state})

        def execute(self, **kw):
            calls[-1].update(kw)
            out = Path(tmp_path, kw["output_path"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("merged\n")
            return json.dumps({"status": "ok",
                               "output_yoda": kw["output_path"]})

    monkeypatch.setattr("tools.rivet.merge.RivetMergeTool", FakeMerge)
    return calls


def test_jobs_merge_as_equivalent_runs(canned, merges):
    tool, _ = canned
    r = _go(tool)
    (merge,) = merges
    assert merge["equivalent"] is True
    assert merge["output_path"] == "fan/rivet.yoda"
    assert len(merge["yoda_paths"]) == 3
    assert r["rivet"]["merged_from"] == merge["yoda_paths"]
    assert "RivetPlotTool" in r["next"]


def test_a_partial_run_merges_what_succeeded(canned, merges):
    tool, calls = canned
    calls["fail_last"] = True
    _go(tool, rivet_output="out/ttbar.yoda")
    assert merges[0]["output_path"] == "out/ttbar.yoda"
    assert len(merges[0]["yoda_paths"]) == 2


def test_one_file_is_copied_not_merged(canned, merges, tmp_path):
    tool, _ = canned
    r = _go(tool, lhe_paths=["lhe/pwgevents-0000.lhe"])
    assert r["status"] == "ok" and merges == []
    assert (tmp_path / "fan" / "rivet.yoda").read_text() == "yoda 0\n"


def test_rivet_output_must_stay_in_the_sandbox(canned, merges):
    tool, calls = canned
    assert "Access Denied" in _go(tool, rivet_output="../x.yoda")
    assert "specs" not in calls
