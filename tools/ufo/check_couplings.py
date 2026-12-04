"""
# check_couplings.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Compare a UFO's couplings with the Feynman rules they should implement.

Each check names a vertex by its particles and gives the expected coupling as
an expression in the UFO's own parameter names. The coupling the UFO holds for
that particle set is summed over every vertex with exactly those particles,
since FeynRules splits one interaction into several vertices when the pieces
carry different coupling orders, and is compared at a parameter point. A model
that compiles and passes FeynRules' own checks can still carry a wrong sign, a
missing factor of two or a swapped chirality; this is where they show.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from tools.ufo.evaluate import evaluate_couplings, evaluate_parameters, safe_eval, vertex_couplings

STATUSES = ("pass", "fail", "missing", "no_structure", "ambiguous", "error")


def couplings_by_particles(ufo_dir: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[tuple, Dict[str, complex]]:
    """``{sorted particle names: {lorentz structure: summed coupling}}`` over every vertex."""
    values, _ = evaluate_couplings(ufo_dir, overrides)
    out: Dict[tuple, Dict[str, complex]] = defaultdict(lambda: defaultdict(complex))
    for v in vertex_couplings(ufo_dir):
        key = tuple(sorted(v["particles"]))
        for c in v["couplings"]:
            li, name = c["lorentz_index"], c["coupling"]
            if li is None or name not in values or li >= len(v["lorentz"]):
                continue
            out[key][v["lorentz"][li]] += complex(values[name])
    return out


def check_couplings(ufo_dir: str, checks: List[Dict[str, Any]], overrides: Optional[Dict[str, Any]] = None,
                    rtol: float = 1e-6, atol: float = 1e-12) -> List[Dict[str, Any]]:
    """One result per check, ``status`` one of STATUSES.

    A check is ``{"particles": [...], "expected": "<expression>", "lorentz": "<structure>",
    "label": "..."}``; ``lorentz`` is needed only when the particle set has more than one
    Lorentz structure. ``expected`` uses the UFO's parameter names and its syntax
    (``cmath.sqrt``, ``complex(0,1)`` or ``1j``).
    """
    params, _ = evaluate_parameters(ufo_dir, overrides)
    table = couplings_by_particles(ufo_dir, overrides)
    results = []
    for c in checks:
        parts = [str(p) for p in c.get("particles") or []]
        r: Dict[str, Any] = {"label": c.get("label") or " ".join(parts), "particles": parts,
                             "expected_expression": c.get("expected"), "lorentz": c.get("lorentz")}
        try:
            exp = complex(safe_eval(str(c["expected"]), params))
        except (KeyError, ValueError, NameError, ZeroDivisionError, TypeError, SyntaxError) as exc:
            r.update(status="error", reason=f"expected could not be evaluated: {exc}")
            results.append(r)
            continue
        r["expected"] = exp
        groups = dict(table.get(tuple(sorted(parts)), {}))
        if not groups:
            r.update(status="missing", ufo=None)
        elif c.get("lorentz"):
            if c["lorentz"] in groups:
                r.update(_compare(groups[c["lorentz"]], exp, rtol, atol))
            else:
                r.update(status="no_structure", ufo=groups)
        elif len(groups) == 1:
            (lor, got), = groups.items()
            r["lorentz"] = lor
            r.update(_compare(got, exp, rtol, atol))
        else:
            r.update(status="ambiguous", ufo=groups,
                     reason="the vertex has several Lorentz structures; name one with lorentz")
        results.append(r)
    return results


def _compare(got: complex, exp: complex, rtol: float, atol: float) -> Dict[str, Any]:
    if abs(exp) <= atol:
        return {"ufo": got, "ratio": None, "status": "pass" if abs(got) <= atol else "fail"}
    ratio = got / exp
    return {"ufo": got, "ratio": ratio, "status": "pass" if abs(ratio - 1) <= rtol else "fail"}
