"""
# looptools_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
EvaluateLoopIntegrals and EvaluateOneLoopNumeric -- one-loop integrals and
whole one-loop results as numbers, from LoopTools.
"""

import json
import os
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .looptools import LoopTools, LoopToolsError, Settings, precision, stability
from .pvexpr import CONVENTIONS, FUNCTIONS, PVEvalError, PVExpr, PVExprError, PointValue, point_values, pv_mpmath

_IR = ("dimreg", "mass")


def _settings(mu2: float, delta: float, ir_regulator: str, lambda2: float,
              minmass: float) -> Settings:
    if ir_regulator not in _IR:
        raise ValueError(f"ir_regulator must be 'dimreg' or 'mass', not {ir_regulator!r}")
    if ir_regulator == "mass" and lambda2 <= 0:
        raise ValueError("ir_regulator 'mass' needs lambda2 > 0 (the photon mass squared)")
    return Settings(mudim=mu2, delta=delta, uvdiv=1.0,
                    lam=lambda2 if ir_regulator == "mass" else 0.0, minmass=minmass)


def _number(a, i: int) -> float:
    """An argument as a number: numbers, and strings that evaluate to one
    ("400^2", "2*150**2"); a symbol is refused with what to do."""
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(a)
    import sympy as _sp
    try:
        v = _sp.sympify(str(a).replace("^", "**"))
    except (_sp.SympifyError, TypeError, SyntaxError):
        v = None
    if v is None or v.free_symbols or not v.is_number:
        raise ValueError(f"integral {i}: argument {a!r} is not a number. LoopTools takes numbers "
                         "(squared momenta, then squared masses, e.g. 400^2); for a symbolic "
                         "integral use ComputeLoopIntegral, for a result with symbols "
                         "EvaluateOneLoopNumeric with points")
    return float(v)


class EvaluateLoopIntegrals(BaseTool):
    """
    Numerical values of one-loop Passarino-Veltman integrals from LoopTools.

    Each integral is {"function": name, "args": [...]}, with LoopTools'
    names and argument order (masses squared):
      A0(m2), A00(m2)
      B0, B1, B00, B11, B001, B111 (p2, m0sq, m1sq); DB0, DB1, DB00, DB11,
        DB001: d/dp2
      C0, C1, C2, C00, C11, C12, ... (p1sq, p2sq, p1p2sq, m0sq, m1sq, m2sq),
        p1p2sq = (p1+p2)^2
      D0, D1, ..., D00, D11, ... (p1sq, p2sq, p3sq, p4sq, p1p2sq, p2p3sq,
        m0sq, m1sq, m2sq, m3sq)
    Propagators are q^2 - m0^2, (q+k1)^2 - m1^2, ... with k1 = p1,
    k2 = p1+p2, k3 = p1+p2+p3; tensor coefficients are with respect to
    the k_i (C^mu = k1^mu C1 + k2^mu C2). Optional "args_im": imaginary
    parts, for complex masses m^2 - i m Gamma.

    Normalisation: mu^(4-D)/(i pi^(D/2) r_Gamma) int d^D q. Each result has
    three parts: "finite" (MS-bar at mu2 when delta = 0), "eps^-1" and
    "eps^-2" (coefficients, as [re, im]). The UV pole is in "eps^-1".

    IR divergences: ir_regulator "dimreg" (default) puts them in eps^-1 and
    eps^-2 too; "mass" regularises soft divergences with a photon mass
    squared lambda2 instead, keeping log(lambda2) in "finite" and only the
    UV pole in "eps^-1". Collinear divergences (a massless line between
    light external legs) need minmass > 0 or dimreg.

    A value LoopTools itself distrusts (its two implementations disagree,
    usually at unphysical kinematics) carries a "warnings" entry. A C or D
    tensor coefficient with an ill-conditioned Gram determinant
    (|det G|/scale^n < 1e-5, e.g. C11(0, mb^2, 0; M^2, M^2, m^2) with mb << M)
    is integrated over Feynman parameters (mpmath) instead, and says so in
    "engine_fallback"; so is any C or D function whose external invariants
    are below 1e-4 of the largest squared mass (C0 at a lepton's mass
    against TeV loop masses, where LoopTools loses digits), and any C
    function at invariants no real momenta have (a timelike invariant with
    a positive Gram determinant: f1 -> f2 V at (m1 - m2)^2 < q^2 < (m1 + m2)^2,
    where LoopTools' value is not the integral). Where that cannot be done
    it is listed "unreliable" and status is "unreliable".

    Output: {"status", "conventions", "settings", "results": [{"function",
    "args", "finite", "eps^-1", "eps^-2", "engine_fallback"?, "unreliable"?,
    "warnings"?}]}
    """

    integrals: List[Dict] = RuntimeField(
        description='[{"function": "C0", "args": [p1sq, p2sq, p1p2sq, m0sq, m1sq, m2sq]}, ...]')
    mu2: float = RuntimeField(default=1.0, description="Renormalisation scale mu^2")
    delta: float = RuntimeField(default=0.0, description="Delta in the finite part; 0 is MS-bar")
    ir_regulator: str = RuntimeField(default="dimreg", description="'dimreg' or 'mass' (photon mass)")
    lambda2: float = RuntimeField(default=1.0, description="Photon mass squared, ir_regulator 'mass'")
    minmass: float = RuntimeField(default=0.0, description="Masses below this regulate collinear limits")

    base_directory: str = StateField(description="Working directory")
    looptools_path: Optional[str] = StateField(default=None, description="LoopTools install prefix")

    def _run(self) -> str:
        try:
            settings = _settings(self.mu2, self.delta, self.ir_regulator, self.lambda2, self.minmass)
            lt = LoopTools.from_config(self.looptools_path)
            calls = []
            for i, item in enumerate(self.integrals):
                if not isinstance(item, dict) or "function" not in item or "args" not in item:
                    raise ValueError(f"integral {i}: give {{'function': ..., 'args': [...]}}")
                if item["function"] not in FUNCTIONS:
                    raise ValueError(f"integral {i}: unknown function {item['function']!r}")
                calls.append({"function": item["function"], "args": [_number(a, i) for a in item["args"]]})
            values = lt.integrals(calls, settings, [item.get("args_im") for item in self.integrals])
        except (LoopToolsError, ValueError, PVExprError) as exc:
            return self.format_error(error="LoopTools Error", reason=str(exc))
        results = []
        for c, v in zip(calls, values):
            r = {"function": c["function"], "args": c["args"], **v.as_dict()}
            if v.fallback:
                r["engine_fallback"] = v.fallback
            if v.unreliable:
                r["unreliable"] = v.unreliable
            if v.warnings:
                r["warnings"] = v.warnings
            results.append(r)
        status = "unreliable" if any("unreliable" in r for r in results) else "ok"
        return json.dumps({"status": status, "conventions": CONVENTIONS,
                           "settings": {"mu2": self.mu2, "delta": self.delta,
                                        "ir_regulator": self.ir_regulator,
                                        **({"lambda2": self.lambda2} if self.ir_regulator == "mass" else {}),
                                        "minmass": self.minmass},
                           "results": results}, indent=2)


class EvaluateOneLoopNumeric(BaseTool):
    """
    Evaluate a one-loop result written as a pvexpr file (PV functions times
    coefficients, plus a remainder; written by OneLoopAmplitude,
    ProjectFormFactors, ...) at parameter points, with LoopTools, and check
    the numbers.

    points: [{symbol: value, ...}, ...] -- every free symbol of the file
    (couplings, masses, invariants) needs a value. Masses inside PV
    arguments are already squared in the file.

    Per point: "value" ({"finite", "eps^-1", "eps^-2"}, each [re, im]; the
    finite part is MS-bar at mu2), and "checks":
      - mu: the finite part at mu2 and at mu2*1e4 differs by exactly the
        pole coefficients times the logs, as it must ("ok"/"failed");
      - lambda (ir_regulator "mass"): independent of the photon mass
        ("ok") or "ir_divergent", with the coefficient of log(lambda2);
      - uv: the numerical UV pole against the exact one (sum of each
        function's UV coefficient), "ok"/"failed".
    "uv_pole" is that exact pole as an expression. A UV-finite result has
    uv_pole 0 and must have mu "ok" with a mu-independent finite part.

    engine "mpmath" integrates Feynman parameters instead of calling
    LoopTools (no checks; below thresholds only) -- an independent
    cross-check of LoopTools on the same file. With LoopTools, a C or D
    tensor coefficient whose Gram determinant is ill-conditioned, or a C or
    D function at external invariants far below its masses, or a C function
    at invariants no real momenta have, is integrated with mpmath anyway
    ("engine_fallback"); a value neither can vouch for
    is listed "unreliable" and status is "unreliable".

    "precision" per point: digits_cancelled, log10 of the sum of the PV
    terms' moduli over the result, and digits_left of float64's 15. Above
    7 digits cancelled (or an exact zero from nonzero terms) the point is
    unreliable; above 4 it carries a warning.

    Output: {"status", "file", "functions", "uv_pole", "points": [{"point",
    "value", "precision", "checks", "warnings"?}]}
    """

    pvexpr_file: str = RuntimeField(description="pvexpr-1.0 JSON file, relative to base_directory")
    points: List[Dict[str, PointValue]] = RuntimeField(
        description="Parameter points: [{symbol: value}, ...]; a complex coupling as [re, im]")
    mu2: float = RuntimeField(default=1.0, description="Renormalisation scale mu^2")
    ir_regulator: str = RuntimeField(default="dimreg", description="'dimreg' or 'mass' (photon mass)")
    lambda2: float = RuntimeField(default=1.0, description="Photon mass squared, ir_regulator 'mass'")
    minmass: float = RuntimeField(default=0.0, description="Masses below this regulate collinear limits")
    engine: str = RuntimeField(default="looptools", description="'looptools' or 'mpmath'")
    checks: bool = RuntimeField(default=True, description="Run the mu/lambda/uv checks")

    base_directory: str = StateField(description="Working directory")
    looptools_path: Optional[str] = StateField(default=None, description="LoopTools install prefix")

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_directory, path)

    def _run(self) -> str:
        path = self._resolve(self.pvexpr_file)
        if not os.path.isfile(path):
            return self.format_error(error="File Not Found", reason=path)
        try:
            expr = PVExpr.read(path)
        except (PVExprError, KeyError) as exc:
            return self.format_error(error="Invalid pvexpr", reason=str(exc))
        free = expr.free_symbols()
        import re as _re
        unset = sorted(set(_re.findall(r"SPD?\(\s*\w+\s*,\s*\w+\s*\)", str(expr.to_sympy()))))
        if unset:
            return self.format_error(error="Unset Scalar Products", reason=(
                f"the pvexpr still has scalar products of momenta without values, {unset[:6]}: a point "
                "cannot supply them. Rerun OneLoopAmplitude with every scalar product of the "
                "independent momenta in invariants (keys like 'p1.k1', the result's 'momenta' "
                "names them), then project again"))
        for i, p in enumerate(self.points):
            missing = [s for s in free if s not in p]
            if missing:
                return self.format_error(error="Missing Values",
                                         reason=f"point {i} has no value for {', '.join(missing)}")
        try:
            settings = _settings(self.mu2, 0.0, self.ir_regulator, self.lambda2, self.minmass)
            if self.engine == "looptools":
                lt = LoopTools.from_config(self.looptools_path)
            elif self.engine != "mpmath":
                raise ValueError("engine must be 'looptools' or 'mpmath'")
            results = []
            for p_in in self.points:
                p = point_values(p_in)
                if self.engine == "mpmath":
                    from .pvexpr import evaluate
                    value = evaluate(expr, p, lambda n, a: pv_mpmath(n, a, mu2_value=self.mu2))
                    entry = {"point": p_in, "value": value.as_dict(), "precision": precision(value)}
                else:
                    value = lt.evaluate(expr, p, settings)
                    entry = {"point": p_in, "value": value.as_dict(), "precision": precision(value)}
                    if self.checks:
                        entry["checks"] = stability(lt, expr, p, settings)
                if value.fallback:
                    entry["engine_fallback"] = value.fallback
                if value.unreliable:
                    entry["unreliable"] = value.unreliable
                if value.warnings:
                    entry["warnings"] = value.warnings
                results.append(entry)
        except (LoopToolsError, PVEvalError, PVExprError, ValueError) as exc:
            return self.format_error(error="Evaluation Error", reason=str(exc))
        status = "unreliable" if any("unreliable" in r for r in results) else "ok"
        return json.dumps({"status": status, "file": path, "functions": expr.functions_present(),
                           "uv_pole": str(expr.uv_pole()), "engine": self.engine,
                           "points": results}, indent=2)
