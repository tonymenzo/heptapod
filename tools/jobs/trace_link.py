"""
# trace_link.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Links a background job's tool call to the SubmitJob call that launched it, in
toolbase's provenance trace (toolbase docs/TRACE.md).

With tracing on, toolbase records every call it serves, SubmitJob included,
but the tool the job runs executes later in a detached runner and toolbase
never sees it. So SubmitJob captures ``toolbase.trace.current()`` and stores it
in spec.json under "trace"; the runner runs the tool inside
``toolbase.trace.child_call(ctx, ...)``, which appends a ``calls.jsonl`` record
whose ``parent`` is the SubmitJob call. The record's args are the tool's args
plus ``_job_id``, the key JobStatus and JobResult calls carry as ``job_id``.

Tracing is optional twice over: off (``current()`` is None) or an older
toolbase without ``toolbase.trace``. Either way capture() returns None, the
spec has no "trace" key and the runner runs the tool exactly as before.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
from typing import Any, Dict, Iterator, List, Optional

# Key under which the job id goes into the inner call's recorded args.
JOB_ID_ARG = "_job_id"

# Bounds on what declared_outputs() walks.
_MAX_DEPTH = 6
_MAX_PATHS = 200


def _trace_module():
    try:
        trace = importlib.import_module("toolbase.trace")
    except Exception:  # noqa: BLE001 -- older toolbase, or none at all
        return None
    if not hasattr(trace, "current") or not hasattr(trace, "child_call"):
        return None
    return trace


def capture() -> Optional[Dict[str, Any]]:
    """The traced call being served (SubmitJob's), or None when not traced."""
    trace = _trace_module()
    if trace is None:
        return None
    try:
        ctx = trace.current()
    except Exception:  # noqa: BLE001 -- tracing never breaks a submit
        return None
    return dict(ctx) if _usable(ctx) else None


def _usable(ctx: Any) -> bool:
    return (isinstance(ctx, dict) and isinstance(ctx.get("call_id"), str)
            and bool(ctx["call_id"]) and isinstance(ctx.get("dir"), str)
            and bool(ctx["dir"]))


class _Untraced:
    """Stands in for toolbase's child-call handle when nothing is recorded."""

    id = None

    def __init__(self) -> None:
        self.result: Any = None
        self.ok = True
        self.error: Optional[str] = None
        self.files: List[str] = []


@contextlib.contextmanager
def inner_call(ctx: Optional[Dict[str, Any]], tool: str,
               args: Dict[str, Any], job_id: str) -> Iterator[Any]:
    """Record the block as ``tool``'s call, child of ``ctx``.

    Yields a handle with ``.id``, ``.result``, ``.ok``, ``.error`` and
    ``.files``. Without a usable ``ctx`` the handle is inert and nothing is
    written. Exceptions in the block propagate unchanged (toolbase marks the
    record failed first).
    """
    trace = _trace_module() if _usable(ctx) else None
    if trace is None:
        yield _Untraced()
        return
    with contextlib.ExitStack() as stack:
        try:
            handle = stack.enter_context(
                trace.child_call(ctx, tool, {**args, JOB_ID_ARG: job_id}))
        except Exception:  # noqa: BLE001 -- tracing never breaks a job
            handle = _Untraced()
        yield handle


def _existing_file(raw: str, roots: List[str]) -> Optional[str]:
    if not raw or len(raw) > 4096 or "\n" in raw or "\0" in raw:
        return None
    p = os.path.expanduser(raw)
    cands = [p] if os.path.isabs(p) else [os.path.join(r, p) for r in roots]
    for c in cands:
        try:
            if os.path.isfile(c):
                return os.path.abspath(c)
        except (OSError, ValueError):
            pass
    return None


def _strings(value: Any, depth: int = 0) -> Iterator[str]:
    if depth > _MAX_DEPTH:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v, depth + 1)


def declared_outputs(output: Any, base_directory: str) -> List[str]:
    """Absolute paths of the files a tool's result declares.

    The files named in the result JSON (resolved against base_directory) and,
    for each manifest.json among them, the files its "outputs" name (resolved
    against the manifest's directory, then base_directory: MadGraph writes
    base-relative paths there, Pythia names files beside the manifest). Only
    existing regular files. Never raises.
    """
    try:
        data = json.loads(output) if isinstance(output, str) else None
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    base = os.path.abspath(base_directory or ".")
    out: List[str] = []
    seen = set()

    def add(path: Optional[str]) -> None:
        if path and path not in seen and len(out) < _MAX_PATHS:
            seen.add(path)
            out.append(path)

    try:
        for s in _strings(data):
            add(_existing_file(s, [base]))
        for path in list(out):
            if os.path.basename(path) != "manifest.json":
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
            except (OSError, ValueError):
                continue
            outputs = manifest.get("outputs") if isinstance(manifest, dict) else None
            roots = [os.path.dirname(path), base]
            for s in _strings(outputs):
                add(_existing_file(s, roots))
    except Exception:  # noqa: BLE001 -- a declared-files miss is not a job failure
        pass
    return out
