"""
# analytic.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A pvexpr in closed form: its PV functions handed to Package-X's LoopRefine
(OneLoop.m, loaded from packagex_path).

The map from pvexpr (LoopTools' names and arguments) to Package-X is the
one ComputeLoopIntegral pins with tests: same argument order, masses
unsquared, PVC[#00 pairs, #1s, #2s, ...] for C_{0..0 1..1 2..2}; the
derivative functions DB* are LoopRefine's closed form differentiated in
p^2. Package-X's 1/Eps is pvexpr's Delta. A coefficient's dimension D
becomes 4 - 2 Eps and the product is expanded to Eps^0, which keeps the
rational terms.

Every user symbol is renamed hP<name> inside Mathematica (D, E, I, N, C,
Gamma ... would otherwise collide with built-ins) and back on output.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import sympy as sp

from .packagex import _latex, oneloop_file, resolve_packagex
from .pvexpr import FUNCTIONS, PVExpr, Delta, eps, mu2

_PREFIX = "hP"


def _mma(expr) -> str:
    """sympy -> Mathematica text with every symbol renamed hP<name>."""
    expr = sp.sympify(expr).subs(sp.Symbol("D"), 4 - 2 * sp.Symbol("Eps"))
    ren = {s: sp.Symbol(_PREFIX + s.name) for s in expr.free_symbols if s.name != "Eps"}
    text = sp.mathematica_code(expr.xreplace(ren))
    return text.replace("Eps", "X`Eps")


def _pvx(name: str, args) -> str:
    f = FUNCTIONS[name]
    n = {"A": 1, "B": 2, "C": 3, "D": 4}[f.family]
    inv = [_mma(a) for a in args[: f.nargs - n]]
    ms = [f"PowerExpand[Sqrt[{_mma(a)}]]" for a in args[f.nargs - n:]]
    idx = "" if f.indices == "0" else f.indices
    n00 = idx.count("0") // 2
    counts = [idx.count(str(k)) for k in range(1, n)]
    head = {"A": "X`PVA", "B": "X`PVB", "C": "X`PVC", "D": "X`PVD"}[f.family]
    if f.derivative:
        # d/dp^2 of the closed form
        body = f"{head}[{', '.join(str(c) for c in [n00] + counts)}, heptapodS, {', '.join(ms)}]"
        return f"(D[X`LoopRefine[{body}], heptapodS] /. heptapodS -> {inv[0]})"
    return f"{head}[{', '.join(str(c) for c in [n00] + counts + inv + ms)}]"


def pvexpr_to_packagex(pv: PVExpr) -> str:
    parts = [f"({_mma(t.coefficient)})*{_pvx(t.function, t.args)}" for t in pv.terms]
    if pv.rational != 0:
        parts.append(f"({_mma(pv.rational)})")
    return " + ".join(parts) or "0"


def build_script(pv: PVExpr, oneloop: str, series: Optional[Dict[str, object]] = None,
                 expand_c0: bool = False) -> str:
    expr = pvexpr_to_packagex(pv)
    refine = "heptapodRes = X`LoopRefine[heptapodX];"
    if series:
        var = str(series["variable"])
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", var):
            raise ValueError(f"series variable must be a plain name, not {var!r}")
        point = _mma(sp.sympify(series["point"])) if str(series["point"]) not in ("Infinity", "oo") else "Infinity"
        refine = (f"heptapodSer = X`LoopRefineSeries[heptapodX, {{hP{var}, {point}, {int(series['order'])}}}];\n"
                  f"If[heptapodSer === $Failed, Print[\"STATUS: series failed\"]; Exit[1]];\nheptapodRes = Normal[heptapodSer];")
    expand = "heptapodRes = X`C0Expand[X`D0Expand[heptapodRes]];" if expand_c0 else ""
    return f'''(* EvaluateOneLoop: a pvexpr through Package-X's LoopRefine *)
Block[{{$ContextPath}}, BeginPackage["X`"]; Get["{oneloop}"]; EndPackage[]];
heptapodX = {expr};
{refine}
{expand}
heptapodRes = Normal[Series[heptapodRes, {{X`Eps, 0, 0}}]];
If[!FreeQ[heptapodRes, X`PVA | X`PVB | X`PVC | X`PVD], Print["STATUS: LoopRefine left PV functions"]; Exit[1]];
Print["SYMBOLIC_RESULT[closed]: ", ToString[heptapodRes, InputForm]];
Print["SYMBOLIC_RESULT[eps2]: ", ToString[Coefficient[Expand[heptapodRes], X`Eps, -2], InputForm]];
Print["SYMBOLIC_RESULT[eps1]: ", ToString[Coefficient[Expand[heptapodRes], X`Eps, -1], InputForm]];
heptapodTex = heptapodRes /. {{X`Eps -> 1/\\[CapitalDelta], X`Mu -> \\[Mu], X`DiscB -> DiscB, X`ScalarC0 -> ScalarC0,
  X`ScalarD0 -> ScalarD0, X`ScalarC0IR6 -> ScalarC0IR6, X`Kallen\\[Lambda] -> \\[Lambda], X`Ln -> Ln, X`DiLog -> DiLog}};
heptapodTex = heptapodTex /. s_Symbol /; StringMatchQ[SymbolName[s], "hP" ~~ __] :> Symbol[StringDrop[SymbolName[s], 2]];
Print["LATEX_RESULT[closed]: ", ToString[TeXForm[heptapodTex]]];
Print["STATUS: complete"];
'''


def unprefix(text: str) -> str:
    return re.sub(r"\bhP([A-Za-z][A-Za-z0-9]*)", r"\1", text)


@dataclass
class ClosedForm:
    closed: str
    eps1: str
    eps2: str
    latex: str
    script: str
    cached: bool = False


#: Closed forms are kept here, in the working directory, keyed by the SHA-256
#: of the Wolfram program (expression, series, OneLoop.m path): the same
#: request is not run twice.
CACHE_DIR = ".packagex_cache"


def run(pv: PVExpr, packagex_path: Optional[str], workdir: str, name: str,
        series: Optional[Dict[str, object]] = None, expand_c0: bool = False,
        wolframscript: Optional[str] = None, timeout: int = 600) -> ClosedForm:
    import hashlib
    import json
    from dataclasses import asdict
    from .amplitude import AmplitudeError, mathematica_errors, run_wl
    code = build_script(pv, oneloop_file(resolve_packagex(packagex_path)), series, expand_c0)
    cache = Path(workdir) / CACHE_DIR / f"{hashlib.sha256(code.encode()).hexdigest()}.json"
    if cache.is_file():
        try:
            return ClosedForm(**{**json.loads(cache.read_text()), "cached": True})
        except (ValueError, TypeError):
            pass
    script, res = run_wl(code, workdir, name, wolframscript, timeout)
    sym = res.parsed_results.get("symbolic", {})
    if res.parsed_results.get("status") != "complete":
        raise AmplitudeError(f"Package-X run failed ({res.parsed_results.get('status')}): "
                             f"{mathematica_errors(res.stdout + res.stderr)}")
    tex = res.parsed_results.get("latex", {}).get("closed", "")
    out = ClosedForm(unprefix(sym["closed"]), unprefix(sym.get("eps1", "0")),
                     unprefix(sym.get("eps2", "0")), _latex(tex), script)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({k: v for k, v in asdict(out).items() if k != "cached"}))
    except OSError:
        pass
    return out
