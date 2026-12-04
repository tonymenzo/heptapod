"""
# check_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

CheckUFOCouplingsTool: a UFO's couplings against the Feynman rules they should implement.
"""

import json
import os
from typing import Any, Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.ufo.check_couplings import check_couplings
from tools.ufo.evaluate import order_name_warnings

SCHEMA_VERSION = "ufo-coupling-check-1.0"


def _jsonable(v: Any) -> Any:
    if isinstance(v, complex):
        if abs(v.imag) <= 1e-12 * max(1.0, abs(v.real)):
            return v.real
        return {"re": v.real, "im": v.imag}
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


class CheckUFOCouplingsTool(BaseTool):
    """
    Compare a compiled UFO's couplings with the Feynman rules they should
    implement, vertex by vertex, at a parameter point.

    Each check names a vertex by its particles and gives the expected coupling
    as an expression in the UFO's parameter names, written as the UFO writes
    its own (`cmath.sqrt`, `complex(0,1)` or `1j`). The UFO's coupling for that
    particle set is summed over every vertex with exactly those particles,
    because FeynRules splits one interaction into several vertices when its
    pieces carry different coupling orders. The convention is the UFO's: the
    coupling multiplies the Lorentz structure and includes the factor of i and
    any symmetry factor. Check at more than one parameter point (overrides):
    a wrong expression can agree at the card defaults by accident.

    A model can compile and pass FeynRules' consistency checks and still carry
    a wrong sign, a missing factor of two or a swapped chirality. Writing the
    expected couplings from the Lagrangian, independently of the .fr file, and
    checking them here is how those are found.

    Input:
        ufo_dir: The UFO directory, relative to base_directory.
        checks: A JSON list of checks, or the path of a JSON file holding one.
            Each check is {"particles": [UFO particle names, any order],
            "expected": "<expression>", "lorentz": "<structure, e.g. FFV2>",
            "label": "<optional>"}. lorentz is needed only when the particle
            set has more than one Lorentz structure. Particle names use the
            UFO's variable spelling (mu__minus__, not mu-).
        overrides: JSON object of external-parameter overrides, e.g.
            {"MZp": 500.0, "gX": 0.1}.
        rtol: Relative tolerance on |UFO/expected - 1| (default 1e-6).

    Returns JSON:
        {"status": "ok", "schema": "ufo-coupling-check-1.0", "passed", "total",
         "results": [{"label", "particles", "lorentz", "expected", "ufo",
         "ratio", "status"}]}. A result's status is pass, fail, missing (no
        vertex with those particles), no_structure (the vertex lacks the
        named Lorentz structure), ambiguous (several structures and none
        named) or error (the expected expression did not evaluate). A ratio
        that is a clean factor (-1, 2, 1j) usually names the mistake.
        "warnings", when present, lists couplings whose order names
        coupling_orders.py does not declare (FeynRules writes an order named
        '1' for parameters declared InteractionOrder -> {X, 0}).
    """

    ufo_dir: str = RuntimeField(description="UFO directory, relative to base_directory")
    checks: str = RuntimeField(description="JSON list of checks, or the path of a JSON file holding one")
    overrides: Optional[str] = RuntimeField(default=None,
                                            description='JSON object of external-parameter overrides, e.g. {"MZp": 500.0}')
    rtol: Optional[float] = RuntimeField(default=1e-6, description="Relative tolerance (default 1e-6)")

    base_directory: str = StateField(description="Base sandbox directory")

    def _inside(self, rel: str) -> Optional[str]:
        base = os.path.realpath(self.base_directory)
        full = os.path.realpath(os.path.join(base, rel))
        return full if full == base or full.startswith(base + os.sep) else None

    def _run(self) -> str:
        d = self._inside(self.ufo_dir or "")
        if d is None:
            return self.format_error(error="Access Denied", reason="ufo_dir escapes base_directory",
                                     context=self.ufo_dir)
        if not os.path.isfile(os.path.join(d, "vertices.py")):
            return self.format_error(error="Invalid Input", reason="not a UFO directory: vertices.py is missing",
                                     context=self.ufo_dir)
        text = (self.checks or "").strip()
        if text and not text.startswith("["):
            p = self._inside(text)
            if p is None or not os.path.isfile(p):
                return self.format_error(error="Invalid Input",
                                         reason="checks is neither a JSON list nor a file inside base_directory",
                                         context=text)
            with open(p, encoding="utf-8") as fh:
                text = fh.read()
        try:
            checks: List[Dict[str, Any]] = json.loads(text)
            if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
                raise ValueError("expected a list of objects")
            for i, c in enumerate(checks):
                if not c.get("particles") or "expected" not in c:
                    raise ValueError(f"check {i} needs particles and expected")
        except ValueError as exc:
            return self.format_error(error="Invalid Input", reason=f"checks: {exc}")
        overrides: Dict[str, Any] = {}
        if self.overrides:
            try:
                overrides = json.loads(self.overrides)
                if not isinstance(overrides, dict):
                    raise ValueError("not a JSON object")
            except ValueError as exc:
                return self.format_error(error="Invalid Input", reason=f"overrides: {exc}",
                                         context=self.overrides)
        results = check_couplings(d, checks, overrides, rtol=float(self.rtol or 1e-6))
        out = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "ufo_dir": self.ufo_dir,
            "passed": sum(r["status"] == "pass" for r in results),
            "total": len(results),
            "results": [{k: _jsonable(v) for k, v in r.items()} for r in results],
        }
        if overrides:
            out["overrides_applied"] = overrides
        warnings = order_name_warnings(d)
        if warnings:
            out["warnings"] = warnings
        return json.dumps(out, indent=2)
