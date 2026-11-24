"""
# checks.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Consistency checks of a one-loop result (CheckOneLoop).

  uv_finite            the exact UV pole of the pvexpr vanishes.
  ward                 an external photon or gluon's polarisation replaced by
                       its momentum: k1_mu M^{mu ...} must vanish up to terms
                       that physical polarisations of the OTHER legs kill (a
                       leg's own momentum on its own index), evaluated with
                       LoopTools at the given points.
  analytic_vs_numeric  Package-X's closed form against LoopTools at the points.
  mu_independence      a renormalised (UV-finite) result's finite part at mu and
                       10^4 mu (LoopTools).
  gauge_independence   not_applicable: rerunning in a second gauge needs a
                       model generated in it; reported as such, never faked.

Each verdict is "ok", "failed" (with the residual) or "not_applicable"
(with the reason).
"""

import re
from typing import Dict, List

from .amplitude import PREAMBLE, STRUCTURES, AmplitudeError, _scalar_products

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_MOM = re.compile(r"^[A-Za-z0-9 +\-*/()]+$")


def build_ward_script(saved: str, invariants: Dict[str, str], index: str, momentum: str,
                      replace: Dict[str, str], drop: List[List[str]]) -> str:
    """Contract the free index with the leg's momentum, rewrite momenta
    (replace, e.g. {"p": "k1 + k2"}), drop each [momentum, index] pair
    (a leg's own momentum on its own index), and emit what is left."""
    if not _NAME.match(index) or not _NAME.match(momentum):
        raise AmplitudeError("ward: index and momentum are plain names")
    for k, v in replace.items():
        if not _NAME.match(k) or not _MOM.match(v):
            raise AmplitudeError(f"ward: replace {k!r} -> {v!r} must map a momentum to a sum of momenta")
    for pair in drop:
        if len(pair) != 2 or not all(_NAME.match(x) for x in pair):
            raise AmplitudeError(f"ward: drop entries are [momentum, index], got {pair!r}")
    rules = ", ".join(f"{k} -> {v}" for k, v in replace.items())
    drops = "".join(f" /. Pair[LorentzIndex[{i}, ___], Momentum[{m}, ___]] -> 0" for m, i in drop)
    return PREAMBLE + STRUCTURES + _scalar_products(invariants) + f'''
heptapodSaved = Get["{saved}"];
{{heptapodAmps, heptapodR, heptapodTreeSaved}} = heptapodSaved[[1 ;; 3]];
(* each diagram's reduced amplitude, when OneLoopAmplitude saved it (older files: none) *)
heptapodDiagrams = If[Length[heptapodSaved] >= 4, heptapodSaved[[4]], {{}}];
heptapodR = heptapodClean[FCI[heptapodR]];
heptapodW = Contract[heptapodR FCI[FVD[{momentum}, {index}]]];
heptapodW = FCReplaceMomenta[heptapodW, {{{rules}}}] // ExpandScalarProduct // Expand;
(* Fermion traces, gamma5 ones included, are left unevaluated in the amplitude.
   Simplified inside (k1.k1 -> 0 ...) and evaluated, as ProjectFormFactors does;
   what NDR still refuses (gamma5 with four matrices) in four dimensions,
   counted. Unsimplified, a vanishing trace (k1-slash k1-slash gamma5 ...)
   failed the check of a gauge-invariant S -> Z gamma amplitude. *)
heptapodW = heptapodW /. DiracTrace[t_] :> DiracTrace[DiracSimplify[t], DiracTraceEvaluate -> True];
heptapodG5in4 = Count[heptapodW, DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]], Infinity];
heptapodW = heptapodW /. DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]] :>
    DiracTrace[ChangeDimension[t, 4], DiracTraceEvaluate -> True];
heptapodW = heptapodW // Contract // EpsEvaluate // ExpandScalarProduct // Expand;
heptapodW = Expand[heptapodW{drops}];
Print["NUMERICAL_RESULT[gamma5_traces_in_4d]: ", heptapodG5in4];
heptapodEmit[heptapodW, "W"];
Print["STATUS: complete"];
'''
