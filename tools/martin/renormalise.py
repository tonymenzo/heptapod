"""
# renormalise.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
MS-bar counterterms and one-loop running from MaRTIn's UV poles.

Every result here is read off a MaRTIn result computed with the model's
own Feynman rules (from_ufo), so the conventions are those of the model
and of MaRTIn's output, which is i x (the amputated 1PI function), with
external momenta incoming along the fermion flow. Each convention below
is pinned by a test against a textbook result (tests/test_renormalise.py).

COUNTERTERMS (MS-bar: the counterterm is minus the pole)

  fermion   L_ct = psibar i dslash (dZ_L PL + dZ_R PR) psi
                   - psibar (dM_L PL + dM_R PR) psi
            -> Feynman rule i pslash (dZ_L PL + dZ_R PR) - i (dM_L PL + dM_R PR),
            so dZ_X = i c[pslash PX], dM_X = -i c[PX] (c the pole's coefficient).
            For a Dirac mass, dM = m dZ + dm.
            QCD, Feynman gauge: dZ = -C_F g^2/(16 pi^2 ep), dm = -3 C_F m g^2/(16 pi^2 ep).
  vector    L_ct = -1/4 dZ F^2 + ... -> -i dZ (q^2 g - q q), so dZ = c[q^2 g - q q]/i;
            the coefficient of g alone gives d(M^2) = i c[g] (Z M^2 included),
            of q q alone must vanish by transversality and is reported.
  scalar    L_ct = dZ |dphi|^2 - dM2 |phi|^2 -> i (dZ q^2 - dM2):
            dZ = i c[q^2], dM2 = -i c[1].
  vertex    counterterm = dV x (tree vertex), so dV = -c[tree].

RUNNING (one loop, MS-bar, d = 4 - 2 ep)

A coupling x renormalised as x_0 = mu^(k_x ep) Z_x x, with Z_x = 1 + a_x/ep,
runs with
    beta_x = x sum_y k_y y d a_x / d y,
k = 1 for gauge and Yukawa couplings (the default), 2 for a quartic. For
a gauge coupling, a_g = c g^2 gives beta_g = 2 c g^3.

An operator basis renormalised as Q_bare = Z Q (Buras' convention:
<Q>_bare,amputated = Z_q^-n/2 Z <Q>), with the one-loop insertion poles
M (<Q_j>^(1)|pole = sum_i M_ji <Q_i>^tree) and the legs' field
counterterms, has
    Z = 1 + M + (1/2 sum_legs dZ_leg),
    gamma = Z^-1 dZ/dln mu = - sum_y k_y y d a / d y      (a = Z - 1),
so that mu dC/dmu = gamma^T C. For QCD corrections to the current-current
operators gamma = (alpha_s / 4 pi) [[-6/N, 6], [6, -6/N]] (test).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .project import Decomposition, ProjectionError, Term, decompose, read_saved


#: IRA's auxiliary mass: its terms are cancelled by IRA's own counterterms.
_NO_MIRA = "S mIRA;\nid mIRA = 0;\n"


@dataclass
class CounterTerms:
    values: Dict[str, str]               # name -> pole coefficient (of 1/ep), sympy text
    decomposition: Decomposition
    notes: List[str]


def _s(text):
    import re
    import sympy as sp
    t = re.sub(r"\b(q\d+)\.(q\d+)\b", r"\1_dot_\2", text).replace("^", "**").replace("i_", "I")
    names = set(re.findall(r"\b[A-Za-z_]\w*\b", t)) - {"I"}
    return sp.sympify(t, locals={**{n: sp.Symbol(n) for n in names}, "I": sp.I})


def _txt(expr) -> str:
    import sympy as sp
    return sp.sstr(sp.factor(sp.simplify(expr))).replace("**", "^")


def _two_point_legs(terms: List[Term]):
    """The momentum and fermion line of a two-point function."""
    for t in terms:
        for key in t.lines:
            return key[0], key
        for leg, _, _ in t.pols:
            return leg[:-1], None
    return "q1", None


def fermion_basis(mom: str, key, leg_colour: Optional[Dict[str, str]] = None) -> Dict[str, List[Term]]:
    def term(scale: str, args):
        return Term(scalar=[scale], lines={key: list(args)}, leg_colour=dict(leg_colour or {}))
    return {
        "pslash_L": [term("1/2", [mom]), term("-1/2", [mom, "G5"])],
        "pslash_R": [term("1/2", [mom]), term("1/2", [mom, "G5"])],
        "L": [term("1/2", ["one"]), term("-1/2", ["G5"])],
        "R": [term("1/2", ["one"]), term("1/2", ["G5"])],
    }


def vector_basis(mom: str, coloured: bool) -> Dict[str, List[Term]]:
    """g and q q between the two polarisations. q^2 g and g are not
    independent structures -- a projection cannot tell them apart -- so
    the transverse and mass parts are separated afterwards, by the
    coefficients' dependence on q^2."""
    c = "pv" if coloured else None
    e, s = f"{mom}e", f"{mom}s"
    return {"g": [Term(pols=[(e, "px", c), (s, "px", c)])],
            "qq": [Term(pols=[(e, mom, c), (s, mom, c)])]}


def _q2_split(expr, mom: str):
    """{power of q^2: coefficient} of a polynomial in q^2."""
    import sympy as sp
    q2 = sp.Symbol(f"{mom}_dot_{mom}")
    poly = sp.Poly(sp.expand(expr), q2)
    return {m[0]: c for m, c in zip(poly.monoms(), poly.coeffs())}


def two_point(form: str, sav: str, kind: str, statements: str = "") -> CounterTerms:
    """MS-bar counterterms of a field from its self-energy's 1/ep pole.

    kind: "fermion", "vector" or "scalar"."""
    import sympy as sp
    # IRA's auxiliary-mass terms are cancelled by IRA's own counterterms.
    terms = read_saved(form, sav, ep_power=-1, statements=_NO_MIRA + statements)
    if not terms:
        raise ProjectionError("the self-energy has no 1/ep pole")
    mom, key = _two_point_legs(terms)
    notes = []
    if kind == "fermion":
        if key is None:
            raise ProjectionError("not a fermion self-energy")
        d = decompose(form, terms, fermion_basis(mom, key, terms[0].leg_colour))
        c = {k: _s(v) for k, v in d.coefficients.items()}
        vals = {"dZ_L": sp.I * c["pslash_L"], "dZ_R": sp.I * c["pslash_R"],
                "dM_L": -sp.I * c["L"], "dM_R": -sp.I * c["R"]}
        if sp.simplify(vals["dZ_L"] - vals["dZ_R"]) == 0 and sp.simplify(vals["dM_L"] - vals["dM_R"]) == 0:
            vals["dZ"], vals["dM"] = vals["dZ_L"], vals["dM_L"]
    elif kind == "vector":
        coloured = any(c for t in terms for _, _, c in t.pols)
        d = decompose(form, terms, vector_basis(mom, coloured))
        c = {k: _s(v) for k, v in d.coefficients.items()}
        # pole = c_T (q^2 g - q q) + c_M g  ->  c[qq] = -c_T, c[g] = c_T q^2 + c_M
        transverse = -c["qq"]
        metric = sp.expand(c["g"] - transverse * sp.Symbol(f"{mom}_dot_{mom}"))
        vals = {"dZ": transverse / sp.I, "dM2": sp.I * metric}
        if set(_q2_split(transverse, mom)) - {0} or set(_q2_split(metric, mom)) - {0}:
            notes.append("the pole is not transverse plus a mass term: its q q and g parts "
                         "do not combine into q^2 g - q q")
    elif kind == "scalar":
        d = decompose(form, terms, {"1": [Term()]})
        parts = _q2_split(_s(d.coefficients["1"]), mom)
        vals = {"dZ": sp.I * parts.get(1, 0), "dM2": -sp.I * parts.get(0, 0)}
        if set(parts) - {0, 1}:
            notes.append(f"the pole has powers of q^2 beyond 1: {sorted(parts)}")
    else:
        raise ValueError(f"kind {kind!r}: fermion, vector or scalar")
    if not d.complete:
        notes.append("the pole has structures outside the basis; see the residual")
    return CounterTerms({k: _txt(v) for k, v in vals.items()}, d, notes)


def vertex(form: str, loop_sav: str, tree_sav: str, loop_statements: str = "",
           tree_statements: str = "") -> CounterTerms:
    """The MS-bar vertex counterterm dV (counterterm = dV x tree) from a
    vertex's 1/ep pole and its tree level (a loops = 0 run, same legs)."""
    loop = read_saved(form, loop_sav, ep_power=-1, statements=_NO_MIRA + loop_statements)
    tree = read_saved(form, tree_sav, statements=tree_statements)
    d = decompose(form, loop, {"tree": tree})
    notes = [] if d.complete else ["the pole is not proportional to the tree vertex; see the residual"]
    return CounterTerms({"dV": _txt(-_s(d.coefficients["tree"]))}, d, notes)


def beta(coupling: str, a: str, weights: Optional[Dict[str, int]] = None) -> str:
    """One-loop beta_x = x sum_y k_y y da/dy, a the residue of Z_x - 1."""
    import sympy as sp
    ax = _s(a)
    x = sp.Symbol(coupling)
    weights = weights or {}
    total = sum(weights.get(str(y), 1) * y * sp.diff(ax, y) for y in ax.free_symbols
                if str(y) not in ("pi", "nc"))
    return _txt(x * total)


@dataclass
class Mixing:
    M: Dict[str, Dict[str, str]]          # inserted j -> basis i -> pole coefficient
    Z: Dict[str, Dict[str, str]]          # residue of Z - 1
    gamma: Dict[str, Dict[str, str]]
    decomposition: Decomposition
    notes: List[str]


def operator_mixing(form: str, loop_sav: str, trees: Dict[str, List[Term]],
                    coefficients: Dict[str, str], legs_dZ: str,
                    weights: Optional[Dict[str, int]] = None, loop_statements: str = "") -> Mixing:
    """One-loop mixing of operators from the 1/ep pole of their insertion.

    Args:
        loop_sav: one-loop insertion with all coefficients symbolic.
        trees: name -> the tree-level structure of each operator (its
            coefficient set to 1, the others to 0).
        coefficients: name -> the coefficient symbol in the model (C1, ...).
        legs_dZ: 1/2 x the sum of the external legs' field counterterms
            (residues of 1/ep), e.g. 2*dZ_q for four quarks.
    """
    import sympy as sp
    loop = read_saved(form, loop_sav, ep_power=-1, statements=_NO_MIRA + loop_statements)
    d = decompose(form, loop, trees)
    names = list(trees)
    c = {i: _s(d.coefficients[i]) for i in names}
    syms = {j: sp.Symbol(coefficients[j]) for j in names}
    M = {j: {i: sp.simplify(sp.diff(c[i], syms[j])) for i in names} for j in names}
    leftover = sp.simplify(sum(c[i] for i in names).subs({s: 0 for s in syms.values()}))
    notes = [] if d.complete else ["the pole has structures outside the basis; see the residual"]
    if leftover != 0:
        notes.append("part of the pole does not depend on the operator coefficients")
    dz = _s(legs_dZ)
    Z = {j: {i: M[j][i] + (dz if i == j else 0) for i in names} for j in names}
    weights = weights or {}

    def gamma_of(a):
        return -sum(weights.get(str(y), 1) * y * sp.diff(a, y) for y in a.free_symbols
                    if str(y) not in ("pi", "nc"))
    gamma = {j: {i: gamma_of(Z[j][i]) for i in names} for j in names}
    as_text = lambda m: {j: {i: _txt(v) for i, v in row.items()} for j, row in m.items()}
    return Mixing(as_text(M), as_text(Z), as_text(gamma), d, notes)
