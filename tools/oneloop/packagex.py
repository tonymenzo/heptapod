"""
# packagex.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
One one-loop integral in closed form: FeynCalc reduces it, Package-X
evaluates it.

Package-X (H. Patel, CPC 197 (2015) 276, 218 (2017) 66) is no longer
distributed; its library of analytic results, OneLoop.m, ships with
FeynHelpers by the author's permission. packagex_path is the directory
holding OneLoop.m. Package-X's own tensor front end, LoopIntegrate, is not
in that file, so the integrand is reduced to Passarino-Veltman functions
by FeynCalc's TID first, and OneLoop.m's LoopRefine (or LoopRefineSeries)
turns those into closed forms.

Normalisations, pinned by tests:
  - FeynCalc's TID writes int d^Dq ... as i pi^2 times PaVe functions; the
    division by i pi^2 gives LoopTools' normalisation, pvexpr's.
  - FeynCalc's PaVe[i.., {invariants}, {m^2..}] and Package-X's
    PVX[#0 pairs, #1, #2, .., invariants, m..] take the invariants in the
    same order (FeynHelpers' toPackageX), masses unsquared in Package-X.
  - Package-X's 1/Eps is 1/eps - gamma_E + log 4 pi, i.e. pvexpr's Delta
    (exactly, for single poles), and Mu is mu.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ONELOOP_FILE = "OneLoop.m"

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_MOMENTUM = re.compile(r"^[A-Za-z0-9+\-*/ ()]+$")


class PackageXError(ValueError):
    """Bad input, a missing install, or a failed Mathematica run."""


def resolve_packagex(path: Optional[str] = None) -> Optional[str]:
    if path:
        return path
    from config_resolve import resolve_path
    return resolve_path("packagex_path")


def oneloop_file(packagex_path: Optional[str]) -> str:
    """OneLoop.m under packagex_path (the directory, or the file itself)."""
    if not packagex_path:
        raise PackageXError("packagex_path is not configured: set it to the directory holding "
                            "Package-X's OneLoop.m (FeynHelpers ships it in "
                            "ExternalTools/OneLoopFromPackageX)")
    p = Path(packagex_path)
    f = p if p.name == ONELOOP_FILE else p / ONELOOP_FILE
    if not f.is_file():
        raise PackageXError(f"no {ONELOOP_FILE} at {p}")
    return str(f)


@dataclass
class LoopIntegral:
    """int d^Dq numerator / prod_i ((q + k_i)^2 - m_i^2), in pvexpr's
    normalisation (divided by i pi^(D/2) r_Gamma mu^(-2 eps))."""
    numerator: str                                  # FeynCalc: 1, SPD[q, p1], FVD[q, mu] ...
    propagators: List[Tuple[str, str]]              # [(momentum, mass), ...], mass unsquared
    invariants: Dict[str, str] = field(default_factory=dict)   # {"p1.p2": "mh^2/2", ...}
    loop_momentum: str = "q"

    def validate(self) -> None:
        if not _IDENT.match(self.loop_momentum):
            raise PackageXError(f"loop momentum must be a plain name, not {self.loop_momentum!r}")
        if not 1 <= len(self.propagators) <= 4:
            raise PackageXError("give 1 to 4 propagators")
        for item in self.propagators:
            if len(item) != 2:
                raise PackageXError(f"a propagator is [momentum, mass], got {item!r}")
            mom, mass = item
            if not _MOMENTUM.match(str(mom)) or self.loop_momentum not in re.findall(r"[A-Za-z]\w*", str(mom)):
                raise PackageXError(f"propagator momentum {mom!r} must be a sum of momenta "
                                    f"containing the loop momentum {self.loop_momentum}")
            if not str(mass).strip():
                raise PackageXError(f"propagator {mom!r} has no mass (use 0)")
        for key in self.invariants:
            if not re.fullmatch(r"\s*\w+\s*\.\s*\w+\s*", key):
                raise PackageXError(f"invariant keys are 'a.b' scalar products, e.g. 'p1.p2', not {key!r}")
            if self.loop_momentum in [s.strip() for s in key.split(".")]:
                raise PackageXError(f"{key!r}: invariants cannot involve the loop momentum")


def _fad(integral: LoopIntegral) -> str:
    return "FAD[" + ", ".join(f"{{{m}, {mass}}}" for m, mass in integral.propagators) + "]"


def _scalar_products(integral: LoopIntegral) -> str:
    lines = []
    for key, value in integral.invariants.items():
        a, b = [s.strip() for s in key.split(".")]
        lines.append(f"SPD[{a}, {b}] = {value}; SP[{a}, {b}] = {value};")
    return "\n".join(lines)


def build_script(integral: LoopIntegral, oneloop: str, series: Optional[Dict[str, object]] = None,
                 expand_c0: bool = False) -> str:
    """The Wolfram Language program; it prints SYMBOLIC_RESULT markers:
    pave (the PV decomposition, LoopTools' normalisation), closed (the
    closed form), eps1 and eps2 (coefficients of Package-X's 1/Eps and
    1/Eps^2) and LATEX_RESULT[closed]."""
    integral.validate()
    q = integral.loop_momentum
    series_code = "heptapodRes = X`LoopRefine[heptapodX];"
    if series:
        var, point, order = series["variable"], series["point"], int(series["order"])
        if not _IDENT.match(str(var)):
            raise PackageXError(f"series variable must be a plain name, not {var!r}")
        series_code = (f"heptapodSer = X`LoopRefineSeries[heptapodX, {{{var}, {point}, {order}}}];\n"
                       f"If[heptapodSer === $Failed, Print[\"STATUS: series failed\"]; Exit[1]];\n"
                       f"heptapodRes = Normal[heptapodSer];")
    expand = "heptapodRes = X`C0Expand[X`D0Expand[heptapodRes]];" if expand_c0 else ""
    return f'''(* ComputeLoopIntegral: FeynCalc TID, then Package-X's LoopRefine *)
$FeynCalcStartupMessages = False;
Needs["FeynCalc`"];
$LeviCivitaSign = -1;
Block[{{$ContextPath}}, BeginPackage["X`"]; Get["{oneloop}"]; EndPackage[]];
FCClearScalarProducts[];
{_scalar_products(integral)}
heptapodInt = ({integral.numerator}) {_fad(integral)};
heptapodPave = Expand[FCE[TID[heptapodInt, {q}, ToPaVe -> True, UsePaVeBasis -> True]] / (I Pi^2)];
If[!FreeQ[heptapodPave, FAD | FeynAmpDenominator | {q}],
  Print["STATUS: reduction incomplete"]; Print["SYMBOLIC_RESULT[pave]: ", ToString[heptapodPave, InputForm]]; Exit[1]];
heptapodPave = heptapodPave /. (h : PaVe | B0 | B1 | B00 | B11 | C0 | D0 | A0 | A00)[a___, (PaVeAutoOrder | PaVeAutoReduce) -> _, b___] :> h[a, b];
Print["SYMBOLIC_RESULT[pave]: ", ToString[heptapodPave, InputForm]];
sq[m_] := PowerExpand[Sqrt[m]];
heptapodX = heptapodPave /. {{
  PaVe[i___Integer, l1_List, l2_List] :> Switch[Length[l2],
    1, X`PVA[Count[{{i}}, 0]/2, sq[l2[[1]]]],
    2, X`PVB[Count[{{i}}, 0]/2, Count[{{i}}, 1], Sequence @@ l1, Sequence @@ (sq /@ l2)],
    3, X`PVC[Count[{{i}}, 0]/2, Count[{{i}}, 1], Count[{{i}}, 2], Sequence @@ l1, Sequence @@ (sq /@ l2)],
    4, X`PVD[Count[{{i}}, 0]/2, Count[{{i}}, 1], Count[{{i}}, 2], Count[{{i}}, 3], Sequence @@ l1, Sequence @@ (sq /@ l2)]],
  A0[m_] :> X`PVA[0, sq[m]], A00[m_] :> X`PVA[1, sq[m]],
  B0[p_, a_, b_] :> X`PVB[0, 0, p, sq[a], sq[b]], B1[p_, a_, b_] :> X`PVB[0, 1, p, sq[a], sq[b]],
  B00[p_, a_, b_] :> X`PVB[1, 0, p, sq[a], sq[b]], B11[p_, a_, b_] :> X`PVB[0, 2, p, sq[a], sq[b]],
  C0[a_, b_, c_, m0_, m1_, m2_] :> X`PVC[0, 0, 0, a, b, c, sq[m0], sq[m1], sq[m2]],
  D0[a_, b_, c_, d_, e_, f_, m0_, m1_, m2_, m3_] :> X`PVD[0, 0, 0, 0, a, b, c, d, e, f, sq[m0], sq[m1], sq[m2], sq[m3]]
}};
{series_code}
{expand}
heptapodRes = Expand[heptapodRes];
If[!FreeQ[heptapodRes, X`PVA | X`PVB | X`PVC | X`PVD], Print["STATUS: LoopRefine left PV functions"]; Exit[1]];
Print["SYMBOLIC_RESULT[closed]: ", ToString[heptapodRes, InputForm]];
Print["SYMBOLIC_RESULT[eps2]: ", ToString[Coefficient[heptapodRes, X`Eps, -2], InputForm]];
Print["SYMBOLIC_RESULT[eps1]: ", ToString[Coefficient[heptapodRes, X`Eps, -1], InputForm]];
heptapodTex = heptapodRes /. {{X`Eps -> 1/\\[CapitalDelta], X`Mu -> \\[Mu], X`DiscB -> DiscB, X`ScalarC0 -> ScalarC0,
  X`ScalarD0 -> ScalarD0, X`ScalarC0IR6 -> ScalarC0IR6, X`Kallen\\[Lambda] -> \\[Lambda], X`Ln -> Ln, X`DiLog -> DiLog}};
Print["LATEX_RESULT[closed]: ", ToString[TeXForm[heptapodTex]]];
Print["STATUS: complete"];
'''


@dataclass
class ClosedForm:
    pave: str                 # Mathematica text of the PV decomposition
    closed: str               # Mathematica text of the closed form
    eps1: str                 # coefficient of Package-X's 1/Eps (UV + IR)
    eps2: str                 # coefficient of 1/Eps^2 (IR)
    latex: str
    script: str
    stdout: str = ""


def run(integral: LoopIntegral, packagex_path: Optional[str], workdir: str,
        series: Optional[Dict[str, object]] = None, expand_c0: bool = False,
        wolframscript: Optional[str] = None, timeout: int = 300, name: str = "integral") -> ClosedForm:
    """Write and run the program; raises PackageXError on failure."""
    from tools.wolfram.wolfram_runner import WolframRunner
    code = build_script(integral, oneloop_file(resolve_packagex(packagex_path)), series, expand_c0)
    os.makedirs(workdir, exist_ok=True)
    script = os.path.join(workdir, f"{name}.wl")
    Path(script).write_text(code)
    if wolframscript is None:
        from config_resolve import resolve_path
        wolframscript = resolve_path("wolframscript_path")
    result = WolframRunner(wolframscript, timeout_sec=timeout,
                           latex_postprocess=_latex).run_script(script, working_dir=workdir)
    sym = result.parsed_results.get("symbolic", {})
    status = result.parsed_results.get("status")
    if not result.success or status != "complete":
        detail = _mathematica_errors(result.stdout + "\n" + result.stderr)
        raise PackageXError(f"Mathematica run failed ({status or 'no status'}): {detail}"
                            + (f"\nPV decomposition: {sym['pave']}" if "pave" in sym else ""))
    return ClosedForm(sym["pave"], sym["closed"], sym.get("eps1", "0"), sym.get("eps2", "0"),
                      result.parsed_results.get("latex", {}).get("closed", ""), script, result.stdout)


_FUNCTION_NAMES = re.compile(r"\\text\{(DiscB|ScalarC0IR6|ScalarC0|ScalarD0|Ln|DiLog)\}")


def _latex(tex: str) -> str:
    """TeXForm output: Package-X's function names upright, then the usual
    tidying of multi-letter symbols (mt -> m_t)."""
    from tools.wolfram.wolfram_runner import tidy_text_symbols
    return tidy_text_symbols(_FUNCTION_NAMES.sub(r"\\operatorname{\1}", tex))


def _mathematica_errors(text: str, limit: int = 1500) -> str:
    """Mathematica's messages (Symbol::tag: ...), or the tail of the output."""
    msgs = [line.strip() for line in text.splitlines() if re.match(r"\s*[\w`$]+::\w+:", line)]
    out = "\n".join(dict.fromkeys(msgs)) if msgs else text.strip()[-limit:]
    return out[:limit]
