"""
# compare_martin.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
CompareWithMartin -- a oneloop result against MaRTIn's for the same model.

The two stacks are independent end to end -- FeynArts + FeynCalc + Package-X
against QGRAF + FORM + MaRTIn's recursive tensor integration -- and meet at
the same .fr: WriteFeynArtsModel writes the FeynArts model and a UFO of the
same Lagrangian, from which WriteMartinModel writes MaRTIn's.

Normalisation (pinned by tests): MaRTIn returns R = i x the amputated
amplitude, so pvexpr's M = R/i; MaRTIn's 1/ep is pvexpr's Delta (its
measure factors eM[...] are 1 in MS-bar, its IRA auxiliary mass mIRA is set
to 0 here, as in a full calculation where IRA's counterterms remove it).

What is compared is one structure's coefficient on each side (or the whole
thing for a scalar result): a pvexpr structure (struct1, or its FeynCalc
text) against a MaRTIn structure (a product of its non-scalar heads --
MathDirac[...], pol[...], eestar[...] -- as its Mathematica output prints
it; the result lists them). Rules map MaRTIn's symbols and scalar products
onto the pvexpr's ({"G": "gs", "MT": "mt", "SPform[q1,q2]": "mH^2/2"}).

  uv          pvexpr's exact UV pole against MaRTIn's 1/ep coefficient (IRA).
  expansion   Package-X's Taylor series of the pvexpr (EvaluateOneLoop's
              series) against MaRTIn's expansion (ep^0), term by term.

Verdicts as CompareMartinResults: equal, opposite_sign, different (with the
ratio when it is a constant).
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import sympy as sp

from .pvexpr import Delta, PVExpr, PVExprError, from_mathematica, parse, text

#: MaRTIn heads that are numbers, not structures.
_SCALAR_HEADS = {"SPform", "eM", "sqrt", "Sqrt"}


class CompareError(ValueError):
    pass


def read_martin_math(path: str) -> sp.Expr:
    """MaRTIn's Mathematica result file (results/math.<run>/diasum.m)."""
    raw = Path(path).read_text()
    raw = re.sub(r"\(\*.*?\*\)", "", raw, flags=re.S).strip()
    if raw.startswith("{") and raw.endswith("}"):
        raw = raw[1:-1]
    raw = re.sub(r"\s+", " ", raw).replace("sqrt2", "Sqrt[2]")
    # MaRTIn's polarisation labels (pol[fH,mom,q1,in]) use Python keywords,
    # which the parser underneath cannot take as names.
    raw = re.sub(r"\b(in|is|as|if|or|and|not|for|from|def|del|lambda|pass|class|global|with|yield)\b",
                 r"\1Kw", raw)
    return from_mathematica(raw)


def martin_math_file(ref: str, runs_dir: str) -> str:
    """A run name (runs_dir/<name>), a diasum.m, or a run directory."""
    p = Path(ref)
    if p.suffix == ".m" and p.is_file():
        return str(p)
    run = p if p.is_dir() else Path(runs_dir) / ref
    name = run.name
    f = run / "results" / f"math.{name}" / "diasum.m"
    if not f.is_file():
        raise CompareError(f"no MaRTIn Mathematica result at {f} (run RunMartin first)")
    return str(f)


def _is_structure(f) -> bool:
    return isinstance(f, sp.core.function.AppliedUndef) and f.func.__name__ not in _SCALAR_HEADS


def _real(expr: sp.Expr) -> sp.Expr:
    """Conjugate(x) -> x: real couplings (FeynRules writes y and y^* apart)."""
    return expr.replace(lambda e: (isinstance(e, sp.core.function.AppliedUndef) and e.func.__name__ == "Conjugate")
                        or isinstance(e, sp.conjugate), lambda e: e.args[0])


def split_structures(expr: sp.Expr) -> Dict[sp.Expr, sp.Expr]:
    """{structure: coefficient}, a structure being the product of a term's
    non-scalar function heads (1 when there are none)."""
    out: Dict[sp.Expr, sp.Expr] = {}
    for term in sp.Add.make_args(sp.expand(expr, log=False, power_base=False, power_exp=False)):
        facs = sp.Mul.make_args(term)
        st = sp.Mul(*[f for f in facs if _is_structure(f) or (f.is_Pow and _is_structure(f.base))])
        c = sp.Mul(*[f for f in facs if not (_is_structure(f) or (f.is_Pow and _is_structure(f.base)))])
        out[st] = out.get(st, 0) + c
    return out


def _apply_rules(expr: sp.Expr, rules: Dict[str, str]) -> sp.Expr:
    for k, v in rules.items():
        key = from_mathematica(k)
        val = from_mathematica(v) if isinstance(v, str) else sp.sympify(v)
        expr = expr.xreplace({key: val}) if not isinstance(key, sp.Symbol) else expr.subs(
            {s: val for s in expr.free_symbols if s.name == key.name})
    return expr


def martin_side(path: str, structure: Optional[str], rules: Dict[str, str]) -> Tuple[sp.Expr, List[str]]:
    """M = R/i for one MaRTIn structure, with eM -> 1 and mIRA -> 0, after rules."""
    expr = read_martin_math(path)
    expr = expr.replace(lambda e: isinstance(e, sp.core.function.AppliedUndef) and e.func.__name__ == "eM",
                        lambda e: sp.Integer(1))
    expr = expr.subs({s: 0 for s in expr.free_symbols if s.name == "mIRA"})
    expr = _apply_rules(expr, rules)
    parts = split_structures(expr)
    names = [sp.sstr(k) for k in parts]
    if structure is None or structure.strip() in ("", "1"):
        key = sp.Integer(1)
    else:
        key = from_mathematica(structure)
    if key not in parts:
        raise CompareError(f"MaRTIn structure {structure!r} not in the result; its structures: {names}")
    return sp.expand(parts[key] / sp.I), names


def oneloop_side(pv: PVExpr, structure: Optional[str]) -> PVExpr:
    """The coefficient of one structure (struct symbol or FeynCalc text)."""
    table = pv.meta.get("structures", {})
    if not table:
        return pv
    if structure is None:
        raise CompareError(f"the pvexpr has structures; choose one of {table}")
    sym = structure if structure in table else next(
        (k for k, v in table.items() if re.sub(r"\s", "", v) == re.sub(r"\s", "", structure)), None)
    if sym is None:
        raise CompareError(f"structure {structure!r} not in the pvexpr; its structures: {table}")
    e = pv.to_sympy()
    s = next(x for x in e.free_symbols if x.name == sym)
    coeff = sp.expand(e).coeff(s)
    rest = {x: 0 for x in e.free_symbols if x.name in table and x.name != sym}
    return PVExpr.from_sympy(coeff.subs(rest), symbols=pv.symbols, meta={k: v for k, v in pv.meta.items()
                                                                         if k != "structures"})


@dataclass
class Verdict:
    verdict: str
    left: str
    right: str
    difference: str
    ratio: Optional[str] = None


def verdict(left: sp.Expr, right: sp.Expr, point: Optional[Dict[str, float]] = None,
            rtol: float = 1e-9) -> Verdict:
    """equal / opposite_sign / different, symbolically, else at a point."""
    d = sp.simplify(left - right)
    if d == 0:
        return Verdict("equal", text(left), text(right), "0")
    if sp.simplify(left + right) == 0:
        return Verdict("opposite_sign", text(left), text(right), text(d), "-1")
    ratio = sp.simplify(left / right) if right != 0 else None
    if point:
        from .pvexpr import evaluate_closed_form
        a = evaluate_closed_form(left, point)
        b = evaluate_closed_form(right, point)
        scale = max(abs(a), abs(b), 1e-300)
        if abs(a - b) <= rtol * scale:
            return Verdict("equal", text(left), text(right), text(d))
        if abs(a + b) <= rtol * scale:
            return Verdict("opposite_sign", text(left), text(right), text(d), "-1")
    return Verdict("different", text(left), text(right), text(d),
                   text(ratio) if ratio is not None and not ratio.free_symbols else None)


# ── the tool ─────────────────────────────────────────────────────────────

import json  # noqa: E402

from orchestral.tools.base.tool import BaseTool  # noqa: E402
from orchestral.tools.base.field_utils import RuntimeField, StateField  # noqa: E402


def _kw(structure: Optional[str]) -> Optional[str]:
    """A MaRTIn structure as printed, with the keyword labels renamed as on read."""
    if structure is None:
        return None
    return re.sub(r"\b(in|is|as|if|or|and|not|for|from|def|del|lambda|pass|class|global|with|yield)\b",
                  r"\1Kw", re.sub(r"\s+", " ", structure))


class CompareWithMartin(BaseTool):
    """
    Compare a oneloop result (a pvexpr from OneLoopAmplitude or
    ProjectFormFactors) with MaRTIn's for the same model -- an independent
    second calculation (QGRAF + FORM + recursive tensor integration).

    The MaRTIn side is either an existing RunMartin run (martin: run name or
    diasum.m), or run here: model = the WriteFeynArtsModel manifest (its UFO,
    of the same .fr, becomes the MaRTIn model) and martin_problem = {"incoming":
    [...], "outgoing": [...], "quantity": "uv" | "expansion", "order": n,
    "qgraf_extra": "..."} with MaRTIn's field names (ft, fH, fa, fg, ...; the
    result lists the model's).

    Normalisation: pvexpr's M = MaRTIn's R / i; MaRTIn's 1/ep is Delta; eM -> 1,
    mIRA -> 0.

    oneloop_structure / martin_structure pick the coefficient compared:
    a pvexpr structure (struct1 or its FeynCalc text, e.g. "MTD[mu, nu]") and
    the MaRTIn structure as its output prints it (e.g.
    "MathDirac[UbarSp[ft,su3col,j1,mom,q1],q1,USp[ft,su3col,j1,mom,q1]]");
    omit both for scalar results. rules map MaRTIn's symbols and scalar
    products onto the pvexpr's ({"G": "gs", "SPform[q1,q2]": "mH^2/2"});
    oneloop_rules do the same on the pvexpr side ({"CF": "4/3"}).

    mode "uv": the pvexpr's exact UV pole against MaRTIn's 1/ep pole.
    mode "expansion": Package-X's Taylor series of the pvexpr (series:
    {"variable", "point", "order"}) against MaRTIn's expansion at ep^0 --
    e.g. a heavy-mass limit, MaRTIn expanding in the external momenta.

    point: values for a numerical comparison when the symbolic one is
    inconclusive. real_couplings (default true): Conjugate(y) -> y on both
    sides, since FeynRules' FeynArts output keeps y and y^* apart.

    Output: {"status", "verdict": "equal" | "opposite_sign" | "different",
    "oneloop", "martin", "difference", "ratio", "martin_structures"}
    """

    oneloop: str = RuntimeField(description="pvexpr file")
    martin: Optional[str] = RuntimeField(default=None, description="RunMartin run name, or its diasum.m")
    model: Optional[str] = RuntimeField(default=None, description="WriteFeynArtsModel manifest, to run MaRTIn")
    martin_problem: Optional[Dict[str, object]] = RuntimeField(default=None, description="MaRTIn problem to run")
    mode: str = RuntimeField(default="uv", description="uv or expansion")
    oneloop_structure: Optional[str] = RuntimeField(default=None, description="pvexpr structure")
    martin_structure: Optional[str] = RuntimeField(default=None, description="MaRTIn structure as printed")
    rules: Optional[Dict[str, Union[str, float, int]]] = RuntimeField(default=None, description="MaRTIn -> pvexpr names")
    oneloop_rules: Optional[Dict[str, Union[str, float, int]]] = RuntimeField(default=None, description="pvexpr-side values")
    series: Optional[Dict[str, object]] = RuntimeField(default=None, description="expansion: Package-X series")
    point: Optional[Dict[str, float]] = RuntimeField(default=None, description="Numerical comparison point")
    real_couplings: bool = RuntimeField(default=True, description="Conjugate(x) -> x on both sides")
    runs_dir: str = RuntimeField(default="martin_runs", description="Where MaRTIn runs live")
    name: str = RuntimeField(default="compare", description="Run name when MaRTIn is run here")
    timeout: int = RuntimeField(default=1800, description="Seconds for MaRTIn / Mathematica")

    base_directory: str = StateField(description="Working directory")
    wolframscript_path: Optional[str] = StateField(default=None, description="wolframscript")
    packagex_path: Optional[str] = StateField(default=None, description="Directory with OneLoop.m")
    martin_path: Optional[str] = StateField(default=None, description="MaRTIn checkout")
    qgraf_path: Optional[str] = StateField(default=None, description="QGRAF executable")
    form_path: Optional[str] = StateField(default=None, description="FORM executable")

    def _abs(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(self.base_directory, p)

    def _run_martin(self) -> str:
        from config_resolve import resolve_path
        from tools.form.form_runner import resolve_form
        from tools.martin.from_ufo import martin_model
        from tools.martin.run import MartinRunError, MartinRunner, Problem
        from tools.ufoform.model import Model
        manifest = json.loads(Path(self._abs(self.model)).read_text())
        ufo = manifest.get("lint", {}).get("vertices", {}).get("ufo_dir")
        if not ufo or not os.path.isdir(ufo):
            raise CompareError("the model's manifest has no UFO; run WriteFeynArtsModel with compare_ufo=true")
        name = re.sub(r"\W", "", manifest["model"]["name"]).upper() + "M"
        models = self._abs(os.path.join(self.runs_dir, "models"))
        if not os.path.isfile(os.path.join(models, "form", f"model_{name}")):
            martin_model(Model(ufo, gauge="feynman", ghosts=True), name).write(models)
        p = dict(self.martin_problem or {})
        try:
            problem = Problem(name, list(p["incoming"]), list(p["outgoing"]),
                              quantity=str(p.get("quantity", self.mode if self.mode == "uv" else "expansion")),
                              order=p.get("order"), qgraf_extra=str(p.get("qgraf_extra", "")))
            form = resolve_form(self.form_path)
            import shutil
            runner = MartinRunner(self.martin_path or resolve_path("martin_path"),
                                  self.qgraf_path or resolve_path("qgraf_path"), shutil.which(form) or form)
            out = runner.run(problem, self._abs(os.path.join(self.runs_dir, self.name)), models,
                             timeout=self.timeout, overwrite=True)
        except (KeyError, MartinRunError) as exc:
            raise CompareError(f"MaRTIn: {exc}") from None
        if out.status != "ok" or not out.math_result:
            raise CompareError(f"MaRTIn failed: {out.message} {[f.message for f in out.failures][:2]}")
        return out.math_result

    def _run(self) -> str:
        if self.mode not in ("uv", "expansion"):
            return self.format_error(error="Invalid Input", reason="mode must be uv or expansion")
        try:
            pv = PVExpr.read(self._abs(self.oneloop))
            math = self._run_martin() if self.martin is None else martin_math_file(
                self._abs(self.martin) if os.path.exists(self._abs(self.martin)) else self.martin,
                self._abs(self.runs_dir))
            right, names = martin_side(math, _kw(self.martin_structure), {k: str(v) for k, v in (self.rules or {}).items()})
            left_pv = oneloop_side(pv, self.oneloop_structure)
            ep = sp.Symbol("ep")
            if self.mode == "uv":
                left = left_pv.uv_pole()
                right = sp.expand(right).coeff(ep, -1)
            else:
                if not self.series:
                    raise CompareError("expansion mode needs series {variable, point, order}")
                from . import analytic
                stem = re.sub(r"\W", "_", os.path.basename(self.oneloop).replace(".pvexpr.json", "")) + "_series"
                cf = analytic.run(left_pv, self.packagex_path, os.path.dirname(self._abs(self.oneloop)), stem,
                                  series=self.series, wolframscript=self.wolframscript_path, timeout=self.timeout)
                left = sp.expand(from_mathematica(cf.closed), log=False).coeff(Delta, 0)
                right = sp.expand(right).coeff(ep, 0)
            if self.oneloop_rules:
                left = _apply_rules(left, {k: str(v) for k, v in self.oneloop_rules.items()})
            if self.real_couplings:
                left, right = _real(left), _real(right)
            v = verdict(sp.expand(left), sp.expand(right), self.point)
        except (CompareError, PVExprError, ValueError) as exc:
            return self.format_error(error="Comparison Error", reason=str(exc))
        return json.dumps({"status": "ok", "mode": self.mode, "verdict": v.verdict,
                           "oneloop": v.left, "martin": v.right, "difference": v.difference,
                           "ratio": v.ratio, "martin_file": math, "martin_structures": names}, indent=2)
