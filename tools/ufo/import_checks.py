"""
# import_checks.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Static checks for the two UFO defects that most often stop a MadGraph import,
and the line-level map of a UFO file that both they and an import back-trace
use.

MadGraph raises ``name X define multiple time`` when two parameters in
parameters.py share a ``name``, and ``Some couplings have '1' order`` when a
coupling's order dict carries the placeholder key ``'1'``. Both are visible in
the files before MadGraph runs.

Unlike the rest of this package, the files are read as text, not with ``ast``:
a back-trace has to place a line inside an object in exactly the files that do
not parse.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Any, Dict, List, Optional

from .evaluate import _free_names

# A top-level ``var = Kind(`` line starts a UFO object; the object runs to the
# next top-level assignment.
_OBJECT_START = re.compile(r"^(\w+)\s*=\s*(\w+)\s*\(")
_TOP_LEVEL_ASSIGN = re.compile(r"^\w+\s*=")
_NAME = re.compile(r"""\bname\s*=\s*['"]([^'"]*)['"]""")
_ORDER = re.compile(r"\border\s*=\s*(\{[^}]*\})")
_VALUE = re.compile(r"""\bvalue\s*=\s*['"]([^'"]*)['"]""")


def ufo_objects(ufo_dir: str, filename: str) -> List[Dict[str, Any]]:
    """Top-level objects of one UFO file, in file order.

    Args:
        ufo_dir: The UFO directory.
        filename: A file in it, e.g. "parameters.py".

    Returns:
        One dict per object: ``var`` (the Python name), ``kind`` (Parameter,
        Coupling, Particle, ...), ``name`` (its ``name=`` attribute, else the
        var), ``file``, ``line`` and ``end_line`` (1-based, inclusive) and
        ``text``. Empty when the file is missing.
    """
    path = os.path.join(ufo_dir, filename)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return []

    out: List[Dict[str, Any]] = []
    for i, line in enumerate(lines):
        m = _OBJECT_START.match(line)
        if not m:
            continue
        end = i + 1
        while end < len(lines) and not _TOP_LEVEL_ASSIGN.match(lines[end]):
            end += 1
        while end > i + 1 and not lines[end - 1].strip():
            end -= 1
        text = "\n".join(lines[i:end])
        name = _NAME.search(text)
        out.append({
            "var": m.group(1),
            "kind": m.group(2),
            "name": name.group(1) if name else m.group(1),
            "file": filename,
            "line": i + 1,
            "end_line": end,
            "text": text,
        })
    return out


def object_at(ufo_dir: str, filename: str, line: int) -> Optional[Dict[str, Any]]:
    """The UFO object (as from ufo_objects) whose lines contain ``line``."""
    for obj in ufo_objects(ufo_dir, filename):
        if obj["line"] <= line <= obj["end_line"]:
            return obj
    return None


def duplicate_parameters(ufo_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parameter names that parameters.py defines more than once.

    MadGraph compares the ``name`` attribute, so that is the key here.

    Returns:
        ``{name: [parameter object, ...]}``, every definition of each
        duplicated name, as from ufo_objects.
    """
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for obj in ufo_objects(ufo_dir, "parameters.py"):
        if obj["kind"] == "Parameter":
            by_name.setdefault(obj["name"], []).append(obj)
    return {n: objs for n, objs in by_name.items() if len(objs) > 1}


def unordered_couplings(ufo_dir: str) -> List[Dict[str, Any]]:
    """Couplings whose order carries the placeholder key ``'1'``.

    MadGraph refuses to import a coupling with a ``'1'`` order.

    Returns:
        One coupling object (as from ufo_objects) per offender, with ``order``
        (the dict as written) and ``parameters`` (the parameters.py names its
        value uses) added.
    """
    params = {p["var"] for p in ufo_objects(ufo_dir, "parameters.py")
              if p["kind"] == "Parameter"}
    out: List[Dict[str, Any]] = []
    for obj in ufo_objects(ufo_dir, "couplings.py"):
        if obj["kind"] != "Coupling":
            continue
        m = _ORDER.search(obj["text"])
        try:
            order = ast.literal_eval(m.group(1)) if m else None
        except (ValueError, SyntaxError):
            order = None
        if not isinstance(order, dict) or "1" not in order:
            continue
        value = _VALUE.search(obj["text"])
        used = _free_names(value.group(1)) if value else set()
        out.append(dict(obj, order=order, parameters=sorted(used & params)))
    return out
