"""
# packagex_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
ComputeLoopIntegral -- one one-loop integral in closed form (FeynCalc +
Package-X).
"""

import json
import os
import re
from typing import Dict, List, Optional

import sympy as sp
from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .packagex import LoopIntegral, PackageXError, run
from .pvexpr import CONVENTIONS, Delta, PVExpr, PVExprError, from_mathematica, text

_PARTS = ("full", "uv", "ir", "finite")


def _laurent(expr, n: int):
    """Coefficient of Delta^n in an expression polynomial in Delta (logs
    and powers left as they are)."""
    return sp.expand(expr, log=False, power_base=False, power_exp=False).coeff(Delta, n)


class ComputeLoopIntegral(BaseTool):
    """
    One one-loop integral in closed form: FeynCalc reduces the integrand to
    Passarino-Veltman functions (TID), and Package-X's LoopRefine writes
    them as logarithms, DiscB, dilogarithms and C0/D0.

    The integral is
        mu^(4-D)/(i pi^(D/2) r_Gamma) int d^D q  numerator / prod_i ((q + k_i)^2 - m_i^2),
    LoopTools' normalisation, so numerator 1 with propagators
    [["q", "m0"], ["q + p", "m1"]] is B0(p^2; m0^2, m1^2).
      - numerator: FeynCalc syntax in the loop momentum q and external
        momenta: "1", "SPD[q, p1]" (q.p1), "SPD[q, q]", "SPD[q, p1] SPD[q, p2]",
        or with a free index "FVD[q, mu]".
      - propagators: [[momentum, mass], ...], 1 to 4, masses not squared
        ("0" for massless), momenta like "q + p1 + p2".
      - invariants: scalar products of external momenta,
        {"p1.p1": "0", "p2.p2": "0", "p1.p2": "mh^2/2"}. Unset ones stay
        symbolic as SPD[p1, p2].
      - part: "full" (default), "uv" (the UV pole, Delta times its
        coefficient), "ir" (the IR poles), "finite" (MS-bar, Delta = 0).
      - series: {"variable": "mh", "point": "0", "order": 4} expands with
        LoopRefineSeries (Taylor series only: a large-mass limit with
        logarithms fails -- use MaRTIn's expansion for those). "point" may
        be "Infinity".
      - expand_c0: write ScalarC0/ScalarD0 as logarithms and dilogarithms.

    Four-point integrals without series: status "ok" with the PV
    decomposition (pv_decomposition, a pvexpr file), closed_form null and a
    note -- their closed forms are long and slow. Evaluate the
    decomposition with EvaluateOneLoopNumeric (looptools bundle), or give
    series.

    In the result Delta = 1/eps - gamma_E + log(4 pi) (Package-X's 1/Eps)
    and mu2 is mu^2. Closed-form functions: DiscB(s, m0, m1) (masses, not
    squared), KallenLambda, Ln(x, s) = log(x + i s 0), DiLog(x, s),
    ScalarC0/ScalarD0 (masses not squared), ScalarC0IR6 (an IR-divergent
    C0's finite part).

    Output: {"status", "closed_form": {"sympy", "mathematica", "latex"},
    "uv_pole" (exact, from the PV decomposition), "ir_poles": {"eps^-1",
    "eps^-2"}, "finite", "pv_decomposition": {"file" (pvexpr), "functions"},
    "file" (everything in full, as JSON; inline text is cut at max_chars),
    "script"}
    """

    numerator: str = RuntimeField(default="1", description="FeynCalc numerator, e.g. SPD[q, p1]")
    propagators: List[List[str]] = RuntimeField(description='[["q", "m0"], ["q + p1", "m1"], ...]')
    invariants: Optional[Dict[str, str]] = RuntimeField(default=None, description='{"p1.p2": "s/2", ...}')
    loop_momentum: str = RuntimeField(default="q", description="Loop momentum name")
    part: str = RuntimeField(default="full", description="full, uv, ir or finite")
    series: Optional[Dict[str, object]] = RuntimeField(
        default=None, description='{"variable": "mh", "point": "0", "order": 4}')
    expand_c0: bool = RuntimeField(default=False, description="Expand ScalarC0/D0 into logs and dilogs")
    name: str = RuntimeField(default="integral", description="Name for the script and pvexpr file")
    output_dir: str = RuntimeField(default="oneloop", description="Directory, relative to base_directory")
    timeout: int = RuntimeField(default=300, description="Seconds before Mathematica is stopped")
    max_chars: int = RuntimeField(default=6000, description="Longest expression returned inline")

    base_directory: str = StateField(description="Working directory")
    wolframscript_path: Optional[str] = StateField(default=None, description="wolframscript")
    packagex_path: Optional[str] = StateField(default=None, description="Directory with Package-X's OneLoop.m")

    def _clip(self, s: str) -> Dict[str, object]:
        return {"text": s} if len(s) <= self.max_chars else {
            "text": s[: self.max_chars], "truncated": True, "characters": len(s)}

    def _run(self) -> str:
        if self.part not in _PARTS:
            return self.format_error(error="Invalid Input", reason=f"part must be one of {', '.join(_PARTS)}")
        if not re.fullmatch(r"[A-Za-z][\w-]*", self.name):
            return self.format_error(error="Invalid Input", reason="name: letters, digits, _ and -")
        integral = LoopIntegral(self.numerator, [tuple(p) for p in self.propagators],
                                dict(self.invariants or {}), self.loop_momentum)
        workdir = self.output_dir if os.path.isabs(self.output_dir) else os.path.join(
            self.base_directory, self.output_dir)
        four_point = len(self.propagators) == 4 and not self.series
        try:
            integral.validate()
            cf = run(integral, self.packagex_path, workdir, series=None if four_point else self.series,
                     expand_c0=self.expand_c0, wolframscript=self.wolframscript_path,
                     timeout=self.timeout, name=self.name)
        except PackageXError as exc:
            return self.format_error(error="Package-X Error", reason=str(exc))

        try:
            pv = PVExpr.from_sympy(from_mathematica(cf.pave), meta={
                "source": "ComputeLoopIntegral", "numerator": self.numerator,
                "propagators": self.propagators, "invariants": self.invariants or {}})
            pv_file = pv.write(os.path.join(workdir, f"{self.name}.pvexpr.json"))
            uv = pv.uv_pole()
        except PVExprError as exc:
            return self.format_error(error="Conversion Error", reason=f"{exc}\nPV decomposition: {cf.pave}")

        report: Dict[str, object] = {
            "status": "ok", "conventions": CONVENTIONS,
            "pv_decomposition": {"file": pv_file, "functions": pv.functions_present(),
                                 **self._clip(text(pv.to_sympy()))},
            "uv_pole": text(uv), "script": cf.script}
        if four_point:
            # The PV decomposition is a result in its own right, so this is
            # "ok" -- "refused" would send the caller away from a file it can use.
            report["closed_form"] = None
            report["note"] = ("four-point integral: the PV decomposition is returned (pv_decomposition, "
                              "its file a pvexpr) but no closed form without series -- D0's closed form "
                              "is long and slow. Evaluate the decomposition with EvaluateOneLoopNumeric "
                              "or EvaluateOneLoop mode numeric, or give series for a closed form")
            return json.dumps(report, indent=2)

        try:
            closed = from_mathematica(cf.closed)
            eps1 = from_mathematica(cf.eps1)
            eps2 = from_mathematica(cf.eps2)
        except PVExprError as exc:
            return self.format_error(error="Conversion Error", reason=f"{exc}\nclosed form: {cf.closed}")
        finite = _laurent(closed, 0)
        if self.series:
            # A truncated series: the poles are reported as Package-X gives
            # them, UV and IR together.
            report.update({"part": "full" if self.part == "full" else self.part,
                           "closed_form": {"sympy": self._clip(text(closed)),
                                           "mathematica": self._clip(cf.closed),
                                           "latex": self._clip(cf.latex)},
                           "poles": {"eps^-1": text(eps1), "eps^-2": text(eps2)},
                           "finite": self._clip(text(finite))})
            if self.part != "full":
                report["note"] = "with series, part is ignored: poles are reported UV and IR together"
        else:
            # Package-X's 1/Eps carries UV and IR poles alike; the UV one is
            # known exactly from the PV functions, so the rest is IR.
            ir1 = sp.simplify(eps1 - uv)
            chosen = {"full": closed, "uv": uv * Delta, "ir": ir1 * Delta + eps2 * Delta ** 2,
                      "finite": finite}[self.part]
            report.update({
                "part": self.part,
                "closed_form": {"sympy": self._clip(text(chosen)),
                                **({"mathematica": self._clip(cf.closed), "latex": self._clip(cf.latex)}
                                   if self.part == "full" else {})},
                "ir_poles": {"eps^-1": text(ir1), "eps^-2": text(eps2)},
                "finite": self._clip(text(finite)),
            })
        if self.series:
            report["series"] = self.series
        # Everything in full, whatever max_chars cut from the reply.
        full = {"closed_form": {"sympy": text(closed), "mathematica": cf.closed, "latex": cf.latex},
                "finite": text(finite), "uv_pole": text(uv),
                "eps^-1": text(eps1), "eps^-2": text(eps2), "conventions": CONVENTIONS}
        if "ir_poles" in report:
            full["ir_poles"] = report["ir_poles"]
        report["file"] = os.path.join(workdir, f"{self.name}.closed.json")
        with open(report["file"], "w") as fh:
            json.dump(full, fh, indent=2)
        return json.dumps(report, indent=2)
