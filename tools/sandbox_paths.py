"""
# sandbox_paths.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Path arguments that name the sandbox: the ``<sandbox>`` placeholder, and an
absolute path inside the sandbox.

An absolute path inside the sandbox is mapped to the same path relative to
``base_directory``. Several tools join a path onto the sandbox after
stripping a leading slash, so an absolute path the agent copied from a
listing (``/abs/trial/workspace/mg5/UFO_x``) became
``/abs/trial/workspace/abs/trial/workspace/mg5/UFO_x`` and the call failed
with "UFO directory not found" (higgs-exotic, MadGraphFromRunCard). An
absolute path outside the sandbox is left as it is, for the tool to refuse.

Harnesses and run records show the sandbox root as ``<sandbox>`` (a
record shows ``<sandbox>/mg5/UFO_x`` for ``/abs/trial/dir/mg5/UFO_x``), and
an agent that reads one passes the placeholder back as a path:
``ufo_path: "<sandbox>/mg5/UFO_x"``. No file has that name, so the call
failed with "Path Not Found".

Every heptapod tool resolves a relative path against its
``base_directory``, the sandbox root, so the placeholder maps to a relative
path: ``<sandbox>/a/b`` to ``a/b`` and a bare ``<sandbox>`` to ``.``. The
rewrite is applied to every string argument of every heptapod tool call,
including strings inside lists and dicts, and only to a string that begins
with the placeholder; no other value is touched.
"""

from __future__ import annotations

import re
from typing import Any

PLACEHOLDER = "<sandbox>"

# "<sandbox>", "<sandbox>/x", "<sandbox>\x"; case and surrounding blanks forgiven.
_LEADING = re.compile(r"^\s*<sandbox>(?:[/\\]+|\s*$)", re.IGNORECASE)


def strip_placeholder(value: Any) -> Any:
    """``value`` with a leading ``<sandbox>`` mapped to the sandbox root, as a
    path relative to it. Lists, tuples and dicts are rewritten element by
    element; anything else is returned unchanged."""
    if isinstance(value, str):
        m = _LEADING.match(value)
        if not m:
            return value
        rest = value[m.end():].rstrip()
        return rest or "."
    if isinstance(value, list):
        return [strip_placeholder(v) for v in value]
    if isinstance(value, tuple):
        return tuple(strip_placeholder(v) for v in value)
    if isinstance(value, dict):
        return {k: strip_placeholder(v) for k, v in value.items()}
    return value


def relative_inside(value: Any, base: str | None) -> Any:
    """``value`` with each absolute path inside ``base`` made relative to it
    (``base`` itself becomes ``.``); lists, tuples and dicts element by
    element; anything else unchanged."""
    if not base:
        return value
    if isinstance(value, str):
        if not value.startswith(("/", "~")):
            return value
        import os
        try:
            root = os.path.realpath(base)
            full = os.path.realpath(os.path.expanduser(value))
        except (OSError, ValueError):
            return value
        if full == root:
            return "."
        if full.startswith(root + os.sep):
            return os.path.relpath(full, root)
        return value
    if isinstance(value, list):
        return [relative_inside(v, base) for v in value]
    if isinstance(value, tuple):
        return tuple(relative_inside(v, base) for v in value)
    if isinstance(value, dict):
        return {k: relative_inside(v, base) for k, v in value.items()}
    return value


def _is_heptapod_tool(cls: type) -> bool:
    module = getattr(cls, "__module__", "") or ""
    return module == "tools" or module.startswith("tools.")


def install() -> bool:
    """Wrap ``BaseTool.execute`` so a heptapod tool's arguments have the
    placeholder mapped before the tool sees them. Idempotent; returns False
    when orchestral is not importable. Tools of other packages served from
    the same process are left alone."""
    try:
        from orchestral.tools.base.tool import BaseTool
    except Exception:  # pragma: no cover - orchestral is a core dependency
        return False
    original = BaseTool.execute
    if getattr(original, "_heptapod_sandbox_placeholder", False):
        return True

    def execute(self, stream_callback=None, **kwargs):
        if kwargs and _is_heptapod_tool(type(self)):
            base = getattr(self, "base_directory", None)
            kwargs = {k: relative_inside(strip_placeholder(v), base if isinstance(base, str) else None)
                      for k, v in kwargs.items()}
        return original(self, stream_callback=stream_callback, **kwargs)

    execute._heptapod_sandbox_placeholder = True  # type: ignore[attr-defined]
    execute.__wrapped__ = original  # type: ignore[attr-defined]
    execute.__doc__ = original.__doc__
    BaseTool.execute = execute
    return True
