"""
# fierz.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Four-fermion amplitudes onto a stated operator basis, in four dimensions.

A zero-momentum four-fermion amplitude from OneLoopAmplitude is
M = sum_k C_k S_k, each S_k a product of two spinor chains. Every S_k is a
fixed linear combination of the tree-level matrix elements <O> of the
basis operators, by the four-dimensional Clifford algebra and Fierz
identities; the coefficients are found numerically, with explicit Dirac
matrices and random c-number spinors, rationalised, and the identity is
then checked at fresh spinors (residual reported, refused above 1e-10).
So c_O = sum_k F_kO C_k exactly, and the same numbers check the Fierz
relations between operators.

Process orientation "x y~ > z w~" (OneLoopAmplitude's): u(p1) is x, vbar(p2)
is y~, ubar(k1) is z, v(k2) is w~. Two pairings of the chains:
  direct   [ubar(k1) G u(p1)] [vbar(p2) G' v(k2)]   from (zbar G x)(ybar G' w)
  crossed  [ubar(k1) G v(k2)] [vbar(p2) G' u(p1)]   from (zbar G w)(ybar G' x)
Bases (sigma^{mu nu} = (i/2)[gamma^mu, gamma^nu], P_L,R = (1 -+ gamma5)/2):
  chiral  (zbar G x)(ybar G' w) for x != w: S_XY = P_X x P_Y (4),
          V_XY = gamma^mu P_X x gamma_mu P_Y (4), T_XX = sigma P_X x sigma P_X (2);
          <O> = S_direct(G, G'). Complete in four dimensions.
  delta_f2  x = w = a, y = z = b, operators (bbar G a)(bbar G' a):
          VLL, VRR (gamma^mu P_L,R x gamma_mu P_L,R), SLL, SRR (P_L,R x P_L,R),
          SLR (P_L x P_R); <O> = S_d(G, G') + S_d(G', G) - S_c(G, G') - S_c(G', G)
          (two Wick contractions, the crossed one with the Fermi sign), so an
          operator of two identical bilinears has <O> = 2 (S_d - S_c). The
          other Dirac structures are not independent: <VLR> = -2 <SLR>,
          <TLL> = -12 <SLL>, <TRR> = -12 <SRR> (fierz_relations checks them).
M = sum_O c_O <O> is L_eff = sum_O c_O O at tree level; H_eff = -L_eff.
"""

import re
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Dirac representation, metric (+,-,-,-), gamma5 = i g0 g1 g2 g3
_I2, _Z2 = np.eye(2), np.zeros((2, 2))
_SIG = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
GAMMA = [np.block([[_I2, _Z2], [_Z2, -_I2]]).astype(complex)] + \
        [np.block([[_Z2, s], [-s, _Z2]]).astype(complex) for s in _SIG]
G5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]
PL, PR = (np.eye(4) - G5) / 2, (np.eye(4) + G5) / 2
METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
_PROJ = {"L": PL, "R": PR}

#: The tolerance of the identity S_k = sum_O F_kO <O> at fresh spinors.
FIERZ_TOLERANCE = 1e-10

BASES = ("chiral", "delta_f2")


class FierzError(ValueError):
    pass


# ── chains ──────────────────────────────────────────────────────────────

_SPINOR = re.compile(r"Spinor\[\s*(-?)\s*Momentum\[\s*(\w+)\s*(?:,\s*D\s*)?\]\s*,[^\]]*\]")
_ELEM = re.compile(r"^(GA|GAD)\[\s*(\w+)\s*\]$")


def _split_top(s: str, sep: str) -> List[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def _label(m) -> str:
    return ("v" if m.group(1) else "u") + "(" + m.group(2) + ")"


def parse_structure(s: str) -> List[Tuple[str, List[Tuple[str, str]], str]]:
    """A product of spinor chains as [(left, [element, ...], right)]; an
    element is ("index", mu) for gamma^mu or ("matrix", "5" | "6" | "7")."""
    chains = []
    for factor in _split_top(s, "*"):
        parts = _split_top(factor, ".")
        if len(parts) < 2 or not parts[0].startswith("Spinor") or not parts[-1].startswith("Spinor"):
            raise FierzError(f"{factor!r}: not a spinor chain (colour factors and momenta are not handled)")
        left, right = _SPINOR.fullmatch(parts[0]), _SPINOR.fullmatch(parts[-1])
        if not left or not right:
            raise FierzError(f"{factor!r}: spinors of an unexpected form")
        elems = []
        for e in parts[1:-1]:
            m = _ELEM.match(e)
            if not m:
                raise FierzError(f"{e!r} in {factor!r}: only gamma matrices with Lorentz indices and gamma5, "
                                 "P_R, P_L (GA[5], GA[6], GA[7]) at zero external momenta")
            idx = m.group(2)
            elems.append(("matrix", idx) if idx in ("5", "6", "7") else ("index", idx))
        chains.append((_label(left), elems, _label(right)))
    if len(chains) != 2:
        raise FierzError(f"{s!r}: {len(chains)} spinor chains, not two")
    return chains


def _matrix(elems, values: Dict[str, int]) -> np.ndarray:
    m = np.eye(4, dtype=complex)
    for kind, x in elems:
        if kind == "matrix":
            m = m @ {"5": G5, "6": PR, "7": PL}[x]
        else:
            m = m @ GAMMA[values[x]]
    return m


def chain_value(chains, spinors: Dict[str, np.ndarray]) -> complex:
    """The product of chains, every repeated index summed with the metric;
    spinors: label -> 4-vector (a left spinor is used as a row)."""
    idx = sorted({x for _, el, _ in chains for k, x in el if k == "index"})
    total = 0j
    for vals in np.ndindex(*([4] * len(idx))):
        values = dict(zip(idx, vals))
        sign = 1.0
        for x in idx:
            sign *= METRIC[values[x], values[x]]
        prod = 1 + 0j
        for left, el, right in chains:
            prod *= spinors["L" + left] @ _matrix(el, values) @ spinors["R" + right]
        total += sign * prod
    return total


# ── operators ───────────────────────────────────────────────────────────

def _gamma_pair(kind: str, X: str, Y: str):
    """(left matrices, right matrices) to contract, as lists of (weight, A, B)."""
    if kind == "S":
        return [(1.0, _PROJ[X], _PROJ[Y])]
    if kind == "V":
        return [(METRIC[m, m], GAMMA[m] @ _PROJ[X], GAMMA[m] @ _PROJ[Y]) for m in range(4)]
    out = []
    for m in range(4):
        for n in range(4):
            s = 0.5j * (GAMMA[m] @ GAMMA[n] - GAMMA[n] @ GAMMA[m])
            out.append((METRIC[m, m] * METRIC[n, n], s @ _PROJ[X], s @ _PROJ[Y]))
    return out


def _pairing(kind, X, Y, a, b, c, d, spinors):
    """sum over the contraction of [a G b][c G' d], with G of (kind, X), G' of (kind, Y)."""
    return sum(w * (spinors["L" + a] @ A @ spinors["R" + b]) * (spinors["L" + c] @ B @ spinors["R" + d])
               for w, A, B in _gamma_pair(kind, X, Y))


#: Operator name -> (kind, X, Y).
OPERATORS = {
    "chiral": {f"{k}{x}{y}": (k, x, y) for k in "SV" for x in "LR" for y in "LR"} | {"TLL": ("T", "L", "L"),
                                                                                       "TRR": ("T", "R", "R")},
    "delta_f2": {"VLL": ("V", "L", "L"), "VRR": ("V", "R", "R"), "SLL": ("S", "L", "L"), "SRR": ("S", "R", "R"),
                 "SLR": ("S", "L", "R")},
}

#: Dirac structures of identical bilinears that the delta_f2 basis expresses
#: through its operators, with the coefficients fierz_relations checks.
DELTA_F2_RELATIONS = {"VLR": (("V", "L", "R"), {"SLR": Fraction(-2)}),
                      "TLL": (("T", "L", "L"), {"SLL": Fraction(-12)}),
                      "TRR": (("T", "R", "R"), {"SRR": Fraction(-12)})}

DEFINITIONS = {
    "chiral": ("O = (zbar G x)(ybar G' w) for 'x y~ > z w~': S_XY = (zbar P_X x)(ybar P_Y w), V_XY = (zbar "
               "gamma^mu P_X x)(ybar gamma_mu P_Y w), T_XX = (zbar sigma^{mu nu} P_X x)(ybar sigma_{mu nu} P_X w), "
               "sigma^{mu nu} = (i/2)[gamma^mu, gamma^nu], P_L,R = (1 -+ gamma5)/2; <O> = [ubar(k1) G u(p1)] "
               "[vbar(p2) G' v(k2)]"),
    "delta_f2": ("O = (bbar G a)(bbar G' a) for 'a b~ > b a~': VLL = (bbar gamma^mu P_L a)(bbar gamma_mu P_L a), "
                 "VRR (P_R), SLL = (bbar P_L a)(bbar P_L a), SRR (P_R), SLR = (bbar P_L a)(bbar P_R a); <O> = "
                 "S_d(G, G') + S_d(G', G) - S_c(G, G') - S_c(G', G) with S_d = [ubar(k1) G u(p1)][vbar(p2) G' "
                 "v(k2)], S_c = [ubar(k1) G v(k2)][vbar(p2) G' u(p1)] (two Wick contractions, Fermi sign); "
                 "<VLR> = -2 <SLR>, <TLL> = -12 <SLL>, <TRR> = -12 <SRR>"),
}


def operator_value(basis: str, op, spinors) -> complex:
    kind, X, Y = OPERATORS[basis][op] if isinstance(op, str) else op
    d = ("u(k1)", "u(p1)", "v(p2)", "v(k2)")
    c = ("u(k1)", "v(k2)", "v(p2)", "u(p1)")
    if basis == "chiral":
        return _pairing(kind, X, Y, *d, spinors)
    val = _pairing(kind, X, Y, *d, spinors) - _pairing(kind, X, Y, *c, spinors)
    return val + _pairing(kind, Y, X, *d, spinors) - _pairing(kind, Y, X, *c, spinors)


def random_spinors(rng) -> Dict[str, np.ndarray]:
    labels = ("u(k1)", "v(p2)", "u(p1)", "v(k2)")
    return {side + lab: rng.normal(size=4) + 1j * rng.normal(size=4) for side in "LR" for lab in labels}


def _rationalise(x: complex, scale: float) -> Fraction:
    if abs(x.imag) > 1e-9 * max(scale, 1.0):
        raise FierzError(f"a complex Fierz coefficient {x}")
    return Fraction(x.real).limit_denominator(96)


def reduce_structures(structures: Dict[str, str], basis: str, samples: int = 24,
                      seed: int = 7) -> Tuple[Dict[str, Dict[str, Fraction]], float]:
    """{struct: {operator: F}} with S_struct = sum_O F <O>, and the largest
    relative residual of that identity at fresh spinors."""
    if basis not in BASES:
        raise FierzError(f"basis {basis!r}: one of {', '.join(BASES)}")
    ops = list(OPERATORS[basis])
    parsed = {k: parse_structure(v) for k, v in structures.items()}
    for k, ch in parsed.items():
        labels = sorted(x for left, _, right in ch for x in (left, right))
        if labels != sorted(("u(k1)", "u(p1)", "v(p2)", "v(k2)")):
            raise FierzError(f"{k}: spinors {labels}; the process must be 'x y~ > z w~' (u(p1), vbar(p2), "
                             "ubar(k1), v(k2))")
    rng = np.random.default_rng(seed)
    sp_ = [random_spinors(rng) for _ in range(samples)]
    A = np.array([[operator_value(basis, o, s) for o in ops] for s in sp_])
    out = {}
    for k, ch in parsed.items():
        b = np.array([chain_value(ch, s) for s in sp_])
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        scale = max(abs(x).max(), 1.0)
        out[k] = {o: _rationalise(complex(v), scale) for o, v in zip(ops, x) if abs(v) > 1e-9 * scale}
    worst = 0.0
    for s in [random_spinors(rng) for _ in range(6)]:
        vals = {o: operator_value(basis, o, s) for o in ops}
        for k, ch in parsed.items():
            lhs = chain_value(ch, s)
            rhs = sum(float(f) * vals[o] for o, f in out[k].items())
            worst = max(worst, abs(lhs - rhs) / max(abs(lhs), 1e-300))
    return out, worst


def fierz_relations(samples: int = 6, seed: int = 11) -> Dict[str, float]:
    """The delta_f2 relations <VLR> = -2 <SLR>, <TLL> = -12 <SLL>,
    <TRR> = -12 <SRR> at random spinors: the largest relative residual of each."""
    rng = np.random.default_rng(seed)
    res = {}
    for name, (op, rhs) in DELTA_F2_RELATIONS.items():
        worst = 0.0
        for _ in range(samples):
            s = random_spinors(rng)
            lhs = operator_value("delta_f2", op, s)
            r = sum(float(f) * operator_value("delta_f2", o, s) for o, f in rhs.items())
            worst = max(worst, abs(lhs - r) / abs(lhs))
        res[name] = worst
    return res


def _zero_or_self(expr, points: int = 3, seed: int = 13):
    """0 when expr vanishes identically, else expr: each PV function's
    coefficient (and the rest), a rational function of the symbols (D
    included), evaluated exactly at random rational values; one that
    vanishes at three random points is taken as zero (sympy's simplify is
    too slow for box amplitudes)."""
    import random
    import sympy as sp
    from .pvexpr import PVExpr
    pv = PVExpr.from_sympy(sp.expand(expr))
    rng = random.Random(seed)
    for c in [t.coefficient for t in pv.terms] + [pv.rational]:
        c = sp.sympify(c)
        if c == 0:
            continue
        syms = sorted(c.free_symbols, key=lambda x: x.name)
        for _ in range(points):
            v = sp.nsimplify(c.subs({x: sp.Rational(rng.randint(7, 97), rng.randint(3, 31)) for x in syms}))
            if v != 0:
                return expr
    return sp.Integer(0)


def operators_in_chiral(seed: int = 5) -> Dict[str, Dict[str, Fraction]]:
    """Each delta_f2 operator's <O> in the chiral basis (direct pairing)."""
    rng = np.random.default_rng(seed)
    ch = list(OPERATORS["chiral"])
    sp_ = [random_spinors(rng) for _ in range(24)]
    A = np.array([[operator_value("chiral", o, s) for o in ch] for s in sp_])
    out = {}
    for o in OPERATORS["delta_f2"]:
        b = np.array([operator_value("delta_f2", o, s) for s in sp_])
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        scale = max(abs(x).max(), 1.0)
        out[o] = {c: _rationalise(complex(v), scale) for c, v in zip(ch, x) if abs(v) > 1e-9 * scale}
    return out


def coefficients(amplitude_terms, structures: Dict[str, str], basis: str):
    """c_O for a sympy amplitude linear in the structure symbols. Returns
    {"coefficients": {operator: sympy}, "structures": {struct: {chiral
    operator: F}}, "residual": the numeric Fierz residual, "remainder": the
    part free of structures, "outside": for delta_f2, the chiral components
    the delta_f2 operators leave over (each zero when the amplitude is
    Fierz consistent)}."""
    import sympy as sp
    F, residual = reduce_structures(structures, "chiral")
    if residual > FIERZ_TOLERANCE:
        raise FierzError(f"the structures are not in the chiral basis: residual {residual:.1e}")
    syms = {k: sp.Symbol(k) for k in structures}
    expr = sp.expand(amplitude_terms)
    chiral = {o: sp.Integer(0) for o in OPERATORS["chiral"]}
    for k, s in syms.items():
        ck = expr.coeff(s)
        for o, f in F[k].items():
            chiral[o] += sp.Rational(f.numerator, f.denominator) * ck
    rem = expr.subs({s: 0 for s in syms.values()})
    res = {"structures": F, "residual": residual, "remainder": rem}
    if basis == "chiral":
        res["coefficients"] = chiral
        return res
    if basis != "delta_f2":
        raise FierzError(f"basis {basis!r}: one of {', '.join(BASES)}")
    G = operators_in_chiral()
    ops, ch = list(OPERATORS["delta_f2"]), list(OPERATORS["chiral"])
    Gm = sp.Matrix([[sp.Rational(G[o].get(c, Fraction(0)).numerator, G[o].get(c, Fraction(0)).denominator)
                     for c in ch] for o in ops])
    P = (Gm * Gm.T).inv() * Gm
    vec = sp.Matrix([chiral[c] for c in ch])
    cvec = P * vec
    res["coefficients"] = {o: sp.expand(cvec[i]) for i, o in enumerate(ops)}
    left = vec - Gm.T * cvec
    res["outside"] = {c: _zero_or_self(left[j]) for j, c in enumerate(ch)}
    res["operators_in_chiral"] = G
    return res


def check_tensor_algebra(samples: int = 4, seed: int = 3) -> Sequence[float]:
    """gamma^mu gamma^rho gamma^nu P_L x gamma_mu gamma_rho gamma_nu P_L =
    16 gamma^mu P_L x gamma_mu P_L between spinors: the relative residual at
    random spinors (a check of the index summation)."""
    rng = np.random.default_rng(seed)
    out = []
    s3 = ("Spinor[Momentum[k1, D], m, 1] . GA[a] . GA[r] . GA[n] . GA[7] . Spinor[Momentum[p1, D], m, 1]*"
          "Spinor[-Momentum[p2, D], m, 1] . GA[a] . GA[r] . GA[n] . GA[7] . Spinor[-Momentum[k2, D], m, 1]")
    for _ in range(samples):
        s = random_spinors(rng)
        lhs = chain_value(parse_structure(s3), s)
        rhs = 16 * _pairing("V", "L", "L", "u(k1)", "u(p1)", "v(p2)", "v(k2)", s)
        out.append(abs(lhs - rhs) / abs(rhs))
    return out
