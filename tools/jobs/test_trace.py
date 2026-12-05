"""
# test_trace.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.

Tests for the job <-> provenance-trace link (tools/jobs/trace_link.py) and the
cite_args declared in toolkit.yaml.

The trace tests need toolbase's ``toolbase.trace`` (toolbase >= the release
that ships docs/TRACE.md) importable, and skip otherwise. Offline: the
detached round trip uses AuditTrailTool, the manifest test a test-only tool run
by the runner in-process.
"""

import importlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("HEPTAPOD_JOB_SLOTS_DIR", tempfile.mkdtemp(prefix="jobs_slots_"))

import tools.jobs.job_manager as jm  # noqa: E402
from tools.jobs import runner, trace_link  # noqa: E402
from tools.jobs.jobs_tool import JobStatusTool, SubmitJobTool  # noqa: E402
from orchestral.tools.base.tool import BaseTool  # noqa: E402
from orchestral.tools.base.field_utils import RuntimeField, StateField  # noqa: E402

try:
    from toolbase import trace as tb_trace
except Exception:  # noqa: BLE001
    tb_trace = None

needs_trace = pytest.mark.skipif(
    tb_trace is None or not hasattr(tb_trace, "child_call"),
    reason="toolbase.trace not importable")


class _ManifestTool(BaseTool):
    """Test-only: writes a dataset and a manifest naming it, like Pythia."""

    out_dir: str = RuntimeField(description="Output directory")
    fail: bool = RuntimeField(default=False, description="Return an Error:")
    base_directory: str = StateField(description="Base sandbox directory")

    def _run(self) -> str:
        if self.fail:
            return "Error: Test Failure\nReason: asked to"
        d = os.path.join(self.base_directory, self.out_dir)
        os.makedirs(d, exist_ok=True)
        Path(d, "events.dat").write_text("1 2 3\n")
        Path(d, "run.log").write_text("log\n")
        Path(d, "manifest.json").write_text(json.dumps(
            {"outputs": {"events": "events.dat", "log": f"{self.out_dir}/run.log",
                         "missing": "nope.dat"}}))
        return json.dumps({"status": "ok", "data_dir": self.out_dir,
                           "manifest_json": f"{self.out_dir}/manifest.json"})


def _ctx(tmp_path, base):
    return {"call_id": "c-0123456789", "dir": str(tmp_path / "trace"),
            "agent": "ag-test", "toolkit": "heptapod", "version": "9.9.9",
            "base": str(base)}


def _calls(ctx):
    p = Path(ctx["dir"]) / "calls.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _spec_job(base, args, trace=None):
    """A queued manifesttest job, spec written by hand (in-process runner)."""
    jid = jm.new_job_id()
    jdir = jm.job_dir(str(base), jid)
    os.makedirs(jdir)
    spec = {"schema": jm.SPEC_SCHEMA, "job_id": jid, "tool": "manifesttest",
            "args": args, "state": {"base_directory": str(base)},
            "submitted": datetime.now(timezone.utc).isoformat()}
    if trace is not None:
        spec["trace"] = trace
    jm.write_json_atomic(os.path.join(jdir, "spec.json"), spec)
    jm.write_json_atomic(os.path.join(jdir, "status.json"), {
        "schema": jm.STATUS_SCHEMA, "job_id": jid, "tool": "manifesttest",
        "state": "queued", "pid": None, "exit_code": None, "submitted": None,
        "started": None, "finished": None, "error": None})
    return jid, jdir


@pytest.fixture
def manifest_tool(monkeypatch):
    monkeypatch.setitem(jm.WHITELIST, "manifesttest",
                        ("tools.jobs.test_trace", "_ManifestTool"))


def _wait(base, jid, seconds=15.0):
    deadline = time.time() + seconds
    st = {}
    while time.time() < deadline:
        st = json.loads(JobStatusTool(base_directory=str(base), job_id=jid)._run())
        if st.get("state") in jm.TERMINAL_STATES:
            return st
        time.sleep(0.2)
    return st


# ── submit: the context reaches the spec ───────────────────────────────

def test_capture_none_when_not_traced():
    assert trace_link.capture() is None


def test_capture_none_without_toolbase_trace(monkeypatch):
    monkeypatch.setitem(sys.modules, "toolbase.trace", None)  # import fails
    assert trace_link._trace_module() is None
    assert trace_link.capture() is None
    with trace_link.inner_call({"call_id": "c-1", "dir": "/x"}, "T", {}, "j") as call:
        assert call.id is None
        call.result = "x"


@needs_trace
def test_submit_under_trace_links_inner_call(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    ctx = _ctx(tmp_path, base)
    args = {"action": "record", "stage": "t", "status": "ok",
            "summary": "traced", "data": "{}"}
    with tb_trace.bind(ctx):
        out = json.loads(SubmitJobTool(base_directory=str(base), tool_name="audittrail",
                                       tool_args=json.dumps(args))._run())
    jid = out["job_id"]
    spec = jm.read_json(os.path.join(jm.job_dir(str(base), jid), "spec.json"))
    assert spec["trace"] == ctx
    st = _wait(base, jid)
    assert st["state"] == "done"
    calls = _calls(ctx)
    assert len(calls) == 1
    rec = calls[0]
    assert rec["parent"] == ctx["call_id"]
    assert rec["agent"] == "ag-test" and rec["toolkit"] == "heptapod"
    assert rec["version"] == "9.9.9"
    assert rec["tool"] == "AuditTrail"
    assert rec["ok"] is True
    assert rec["args"][trace_link.JOB_ID_ARG] == jid
    assert rec["args"]["summary"] == "traced"
    assert st["trace_call"] == rec["id"]


def test_submit_untraced_spec_unchanged(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    args = {"action": "record", "stage": "t", "status": "ok",
            "summary": "plain", "data": "{}"}
    out = json.loads(SubmitJobTool(base_directory=str(base), tool_name="audittrail",
                                   tool_args=json.dumps(args))._run())
    jid = out["job_id"]
    spec = jm.read_json(os.path.join(jm.job_dir(str(base), jid), "spec.json"))
    assert "trace" not in spec
    st = _wait(base, jid)
    assert st["state"] == "done"
    assert "trace_call" not in st
    assert not list(tmp_path.rglob("calls.jsonl"))


# ── runner: the inner call, its files and outcome ──────────────────────

@needs_trace
def test_runner_records_declared_outputs(tmp_path, manifest_tool):
    base = tmp_path / "base"
    base.mkdir()
    ctx = _ctx(tmp_path, base)
    jid, jdir = _spec_job(base, {"out_dir": "data/run1"}, trace=ctx)
    assert runner.main(jdir) == 0
    (rec,) = _calls(ctx)
    assert rec["parent"] == ctx["call_id"] and rec["tool"] == "_Manifest"
    assert rec["ok"] is True and rec["args"][trace_link.JOB_ID_ARG] == jid
    paths = {f["path"] for f in rec["files"]}
    assert {"data/run1/manifest.json", "data/run1/events.dat",
            "data/run1/run.log"} <= paths
    assert all(f["sha256"] for f in rec["files"])
    assert jm.read_json(os.path.join(jdir, "status.json"))["trace_call"] == rec["id"]
    assert jm.read_json(os.path.join(jdir, "result.json"))["tool_error"] is False


@needs_trace
def test_runner_marks_tool_error_failed(tmp_path, manifest_tool):
    base = tmp_path / "base"
    base.mkdir()
    ctx = _ctx(tmp_path, base)
    _, jdir = _spec_job(base, {"out_dir": "d", "fail": True}, trace=ctx)
    assert runner.main(jdir) == 0
    (rec,) = _calls(ctx)
    assert rec["ok"] is False and rec["error"].startswith("Error: Test Failure")
    assert jm.read_json(os.path.join(jdir, "result.json"))["tool_error"] is True


@needs_trace
def test_runner_records_crash(tmp_path, manifest_tool, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    ctx = _ctx(tmp_path, base)

    def boom(self):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(_ManifestTool, "_run", boom)
    _, jdir = _spec_job(base, {"out_dir": "d"}, trace=ctx)
    assert runner.main(jdir) == 1
    (rec,) = _calls(ctx)
    assert rec["ok"] is False and "kaboom" in rec["error"]
    assert jm.read_json(os.path.join(jdir, "status.json"))["state"] == "failed"


def test_runner_untraced_and_bad_trace(tmp_path, manifest_tool):
    base = tmp_path / "base"
    base.mkdir()
    for trace in (None, "not a dict", {"call_id": "c-1"}):
        _, jdir = _spec_job(base, {"out_dir": "d"}, trace=trace)
        assert runner.main(jdir) == 0
        st = jm.read_json(os.path.join(jdir, "status.json"))
        assert st["state"] == "done" and "trace_call" not in st
    assert not list(tmp_path.rglob("calls.jsonl"))


def test_declared_outputs_tolerates_non_json(tmp_path):
    assert trace_link.declared_outputs("Error: x", str(tmp_path)) == []
    assert trace_link.declared_outputs("[1, 2]", str(tmp_path)) == []
    assert trace_link.declared_outputs(None, str(tmp_path)) == []


# ── toolkit.yaml cite_args ─────────────────────────────────────────────

def _toolkit_tools():
    import yaml

    data = yaml.safe_load((REPO_ROOT / "toolkit.yaml").read_text())
    return data["tools"]


def test_cite_args_name_runtime_fields():
    seen = 0
    for entry in _toolkit_tools():
        cite = entry.get("cite_args")
        if cite is None:
            continue
        seen += 1
        assert isinstance(cite, list) and 1 <= len(cite) <= 5, entry["name"]
        cls = getattr(importlib.import_module(entry["module"]), entry["name"])
        runtime = set(cls._get_runtime_fields())
        for arg in cite:
            assert isinstance(arg, str) and arg.split(".")[0] in runtime, (entry["name"], arg)
    assert seen >= 12


def test_toolkit_yaml_validates():
    try:
        from toolbase.validation import validate_toolkit
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"toolbase.validation not importable here: {e}")
    result = validate_toolkit(REPO_ROOT)
    assert result.is_valid, result.errors
