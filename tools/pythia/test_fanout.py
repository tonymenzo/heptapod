"""
# test_fanout.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

tools/pythia/fanout.py: one worker process per LHE file, with distinct
seeds. No Pythia is needed: the worker plumbing is run for real with
failing specs.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.pythia import fanout  # noqa: E402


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
