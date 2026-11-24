"""
# pvexpr.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
pvexpr -- the one interchange format of the one-loop tools.

A one-loop result is a sum of Passarino-Veltman functions times
coefficients, plus a remainder with no loop function in it:

    {"format": "pvexpr-1.0",
     "conventions": {...},                       # CONVENTIONS, checked on read
     "coefficients": [{"function": "C0",
                       "args": ["0", "0", "mh**2", "mt**2", "mt**2", "mt**2"],
                       "coefficient": "-2*mt**2*yt/v"}, ...],
     "rational": "...",                          # the remainder
     "symbols": {"mt": {"positive": true}, ...}}

Every expression is sympy text. The remainder may hold closed forms:
log, sqrt, asin, polylog, and Package-X's DiscB, KallenLambda, Ln, DiLog,
ScalarC0 and ScalarD0. Every tool reads and writes this, so no tool parses
another tool's Mathematica output itself.

Conventions (LoopTools', T. Hahn and M. Perez-Victoria, CPC 118 (1999)
153; LoopTools 2.16 manual, sect. "One-loop integrals"):

    T = mu^(4-D) / (i pi^(D/2) r_Gamma) * int d^D q  N(q) / (D_0 D_1 ...)
    D_i = (q + k_i)^2 - m_i^2,  k_0 = 0,  D = 4 - 2 eps,
    r_Gamma = Gamma(1-eps)^2 Gamma(1+eps) / Gamma(1-2 eps).

The UV pole appears as the symbol Delta = 1/eps - gamma_E + log(4 pi); the
MS-bar finite part is Delta = 0. Masses are squared masses; arguments come
in LoopTools' order (squared external momenta, then squared masses), and
tensor coefficients are with respect to the k_i: C^mu = k1^mu C1 + k2^mu C2.
Levi-Civita: Tr[g^a g^b g^c g^d g5] = -4 i eps^{abcd} with g5 = i g^0 g^1 g^2 g^3,
so eps^{0123} = +1; FeynCalc's $LeviCivitaSign = -1, set explicitly by the
programs that take traces.
A coefficient may depend on eps (or D): it is expanded, so O(eps) times a
pole leaves its rational term in the finite part.

Numbers come from two engines: LoopTools (tools/oneloop/looptools.py),
and the Feynman-parameter integrals here (mpmath), which need no external
program and serve where the integrand does not vanish inside the
parameter simplex -- below thresholds, for C and D functions.
"""


import itertools
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import sympy as sp

FORMAT = "pvexpr-1.0"

CONVENTIONS: Dict[str, str] = {
    "normalisation": "mu^(4-D) / (i pi^(D/2) r_Gamma) * int d^D q",
    "r_Gamma": "Gamma(1-eps)^2 Gamma(1+eps) / Gamma(1-2 eps)",
    "dimension": "D = 4 - 2 eps",
    "uv_pole": "Delta = 1/eps - EulerGamma + log(4 pi); MS-bar is Delta = 0",
    "masses": "squared",
    "arguments": "LoopTools order: squared momenta, then squared masses",
    "tensor_basis": "k_i, the momenta in the propagators (q + k_i)^2 - m_i^2",
    "metric": "(+,-,-,-)",
    "levi_civita": ("Tr[g^a g^b g^c g^d g5] = -4 i eps^{abcd} with g5 = i g^0 g^1 g^2 g^3, so "
                    "eps^{0123} = +1 (FeynCalc $LeviCivitaSign = -1)"),
}

#: Conventions a file may leave unstated, with the value it then has: a file
#: without levi_civita was written under FeynCalc's default, which is the
#: convention above.
_IMPLIED = {"levi_civita": CONVENTIONS["levi_civita"]}


class PVExprError(ValueError):
    """A malformed pvexpr, or one with other conventions."""


class PVEvalError(ValueError):
    """A function this engine cannot evaluate at this point."""


# ── the functions ────────────────────────────────────────────────────────

#: Number of arguments of each family: A(m^2), B(p^2; m0^2, m1^2),
#: C(p1^2, p2^2, (p1+p2)^2; m0^2, m1^2, m2^2),
#: D(p1^2, p2^2, p3^2, p4^2, (p1+p2)^2, (p2+p3)^2; m0^2, ..., m3^2).
NARGS = {"A": 1, "B": 3, "C": 6, "D": 10}

#: LoopTools' coefficient names in each family, in Nget order (clooptools.h:
#: aa0 = 0, aa00 = 3, bb0 = 0, bb1 = 3, ...: the offset is 3 * position).
_LT_INDICES = {
    "A": "0 00",
    "B": "0 1 00 11 001 111",
    "DB": "0 1 00 11 001",
    "C": ("0 1 2 00 11 12 22 001 002 111 112 122 222 0000 0011 0012 0022 "
          "1111 1112 1122 1222 2222"),
    "D": ("0 1 2 3 00 11 12 13 22 23 33 001 002 003 111 112 113 122 123 133 "
          "222 223 233 333 0000 0011 0012 0013 0022 0023 0033 1111 1112 1113 "
          "1122 1123 1133 1222 1223 1233 1333 2222 2223 2233 2333 3333 00001 "
          "00002 00003 00111 00112 00113 00122 00123 00133 00222 00223 00233 "
          "00333 11111 11112 11113 11122 11123 11133 11222 11223 11233 11333 "
          "12222 12223 12233 12333 13333 22222 22223 22233 22333 23333 33333"),
}


@dataclass(frozen=True)
class PVFunction:
    """One PV coefficient function, e.g. C12 or DB0."""
    name: str            # "C12"
    family: str          # "A", "B", "C" or "D" (derivatives: "B")
    indices: str         # "12"; "0" for the scalar function
    derivative: bool     # DB*: d/dp^2
    offset: int          # LoopTools' Nget offset (cc12 = 15)

    @property
    def nargs(self) -> int:
        return NARGS[self.family]

    @property
    def rank(self) -> int:
        return 0 if self.indices == "0" else len(self.indices)

    @property
    def zeros(self) -> int:
        """Pairs of 0 indices, i.e. powers of the metric (C00 -> 1)."""
        return 0 if self.indices == "0" else self.indices.count("0") // 2

    @property
    def momenta(self) -> Tuple[int, ...]:
        """The momentum indices (C112 -> (1, 1, 2))."""
        return () if self.indices == "0" else tuple(int(c) for c in self.indices if c != "0")


def _registry() -> Dict[str, PVFunction]:
    funcs = {}
    for key, names in _LT_INDICES.items():
        family = key[-1]
        for pos, idx in enumerate(names.split()):
            name = f"{key}{idx}"
            base = 18 if key == "DB" else 0   # dbb0 = 18 in clooptools.h
            funcs[name] = PVFunction(name, family, idx, key == "DB", base + 3 * pos)
    return funcs


#: Every PV function by name: A0, A00, B0, B1, ..., DB0, ..., C0, C12, ..., D0, D123, ...
FUNCTIONS: Dict[str, PVFunction] = _registry()


def pv_function(name: str) -> PVFunction:
    try:
        return FUNCTIONS[name]
    except KeyError:
        raise PVExprError(
            f"unknown PV function {name!r}; known: A0, A00, B0, B1, B00, B11, B001, "
            "B111, DB0, DB1, DB00, DB11, C0, Cij..., D0, Dij... (LoopTools' names)") from None


# ── closed-form special functions (Package-X's names) ────────────────────

class KallenLambda(sp.Function):
    """Kallen function a^2 + b^2 + c^2 - 2ab - 2ac - 2bc."""
    nargs = 3


class DiscB(sp.Function):
    """Package-X's DiscB[s, m0, m1] (masses, not squared):
    sqrt(lambda(s, m0^2, m1^2))/s * log((m0^2 + m1^2 - s + sqrt(lambda))/(2 m0 m1)),
    s with +i0. The discontinuity part of B0; pinned against B0 by a test."""
    nargs = 3


class Ln(sp.Function):
    """Package-X's Ln[x, s]: log(x + i s 0), s = +1 or -1."""
    nargs = 2


class DiLog(sp.Function):
    """Package-X's DiLog[x, s]: Li2(x + i s 0)."""
    nargs = 2


class ScalarC0(sp.Function):
    """Package-X's ScalarC0[s1, s2, s3, m0, m1, m2] (masses, not squared):
    C0(s1, s2, s3; m0^2, m1^2, m2^2)."""
    nargs = 6


class ScalarD0(sp.Function):
    """Package-X's ScalarD0[s1, ..., s6, m0, ..., m3] (masses, not squared):
    D0(s1, ..., s6; m0^2, ..., m3^2)."""
    nargs = 10


SPECIAL_FUNCTIONS = {f.__name__: f for f in (KallenLambda, DiscB, Ln, DiLog, ScalarC0, ScalarD0)}

#: The symbols with a fixed meaning in every pvexpr.
Delta = sp.Symbol("Delta")
eps = sp.Symbol("eps")
mu2 = sp.Symbol("mu2", positive=True)


def _pv_class(name: str):
    """The sympy function head of a PV function, e.g. C12(...)."""
    return sp.Function(name)


# ── parsing and printing ─────────────────────────────────────────────────

def _local_dict(symbols: Mapping[str, Mapping[str, bool]]) -> Dict[str, object]:
    local: Dict[str, object] = {"Delta": Delta, "eps": eps, "mu2": mu2}
    local.update(SPECIAL_FUNCTIONS)
    for name in FUNCTIONS:
        local[name] = _pv_class(name)
    for name, assumptions in symbols.items():
        local[name] = sp.Symbol(name, **dict(assumptions or {}))
    return local


def parse(text: str, symbols: Optional[Mapping[str, Mapping[str, bool]]] = None) -> sp.Expr:
    """sympy text -> expression, with the declared symbols' assumptions.

    A declared symbol shadows sympy's own name (E, I, S, N, beta, ...)."""
    from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                            implicit_multiplication_application)
    del implicit_multiplication_application  # explicit products only
    if not isinstance(text, str):
        text = str(text)
    try:
        return parse_expr(text, local_dict=_local_dict(symbols or {}),
                          transformations=standard_transformations, evaluate=True)
    except Exception as exc:  # sympy raises many types here
        raise PVExprError(f"cannot parse {text!r}: {exc}") from None


def text(expr) -> str:
    """Expression -> sympy text that :func:`parse` reads back."""
    return sp.sstr(sp.sympify(expr), full_prec=True)


# ── the container ────────────────────────────────────────────────────────

@dataclass
class PVTerm:
    function: str
    args: Tuple[sp.Expr, ...]
    coefficient: sp.Expr

    def __post_init__(self):
        f = pv_function(self.function)
        if len(self.args) != f.nargs:
            raise PVExprError(f"{self.function} takes {f.nargs} arguments, got {len(self.args)}")


@dataclass
class PVExpr:
    """A sum of PV functions times coefficients, plus a remainder."""
    terms: List[PVTerm] = field(default_factory=list)
    rational: sp.Expr = sp.Integer(0)
    symbols: Dict[str, Dict[str, bool]] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)

    # construction ---------------------------------------------------------
    @classmethod
    def from_sympy(cls, expr, symbols: Optional[Mapping[str, Mapping[str, bool]]] = None,
                   meta: Optional[Mapping[str, object]] = None) -> "PVExpr":
        """Split a sympy expression into PV terms and a remainder.

        expr is linear in PV function heads (B0(...), C12(...), ...); terms
        with the same function and arguments are combined."""
        expr = sp.expand(sp.sympify(expr), log=False, power_base=False, power_exp=False)
        heads = {_pv_class(n) for n in FUNCTIONS}
        collected: Dict[Tuple[str, Tuple[sp.Expr, ...]], sp.Expr] = {}
        rest = sp.Integer(0)
        for term in sp.Add.make_args(expr):
            calls = [a for a in term.atoms(sp.Function) if a.func in heads]
            if not calls:
                rest += term
                continue
            if len(calls) > 1:
                raise PVExprError(f"term with two PV functions: {term}")
            call = calls[0]
            coeff = sp.cancel(term / call)
            if coeff.has(call):
                raise PVExprError(f"term not linear in {call}: {term}")
            key = (call.func.__name__, tuple(call.args))
            collected[key] = collected.get(key, 0) + coeff
        terms = [PVTerm(f, args, sp.factor_terms(c)) for (f, args), c in collected.items() if c != 0]
        syms = dict(symbols or {})
        for s in sp.sympify(expr).free_symbols:
            if s.name not in syms and s not in (Delta, eps, mu2):
                syms[s.name] = _assumptions(s)
        return cls(terms, rest, syms, dict(meta or {}))

    def to_sympy(self) -> sp.Expr:
        return sum((t.coefficient * _pv_class(t.function)(*t.args) for t in self.terms),
                   sp.Integer(0)) + self.rational

    # serialisation --------------------------------------------------------
    def to_json(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "format": FORMAT,
            "conventions": dict(CONVENTIONS),
            "coefficients": [{"function": t.function, "args": [text(a) for a in t.args],
                              "coefficient": text(t.coefficient)} for t in self.terms],
            "rational": text(self.rational),
            "symbols": self.symbols,
        }
        if self.meta:
            out["meta"] = self.meta
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> "PVExpr":
        if data.get("format") != FORMAT:
            raise PVExprError(f"format {data.get('format')!r}, expected {FORMAT!r}")
        conv = data.get("conventions")
        if isinstance(conv, Mapping):
            conv = {**_IMPLIED, **conv}
        if conv != CONVENTIONS:
            diff = sorted(k for k in set(CONVENTIONS) | set(conv or {})
                          if (conv or {}).get(k) != CONVENTIONS.get(k))
            raise PVExprError(f"conventions differ from {FORMAT}'s in: {', '.join(diff)}")
        symbols = dict(data.get("symbols") or {})
        terms = []
        for c in data.get("coefficients") or []:
            terms.append(PVTerm(c["function"], tuple(parse(a, symbols) for a in c["args"]),
                                parse(c["coefficient"], symbols)))
        return cls(terms, parse(data.get("rational", "0"), symbols), symbols,
                   dict(data.get("meta") or {}))

    def write(self, path) -> str:
        Path(path).write_text(json.dumps(self.to_json(), indent=2) + "\n")
        return str(path)

    @classmethod
    def read(cls, path) -> "PVExpr":
        try:
            data = json.loads(Path(path).read_text())
        except json.JSONDecodeError as exc:
            raise PVExprError(f"{path}: not JSON ({exc})") from None
        return cls.from_json(data)

    # inspection -----------------------------------------------------------
    def functions_present(self) -> List[str]:
        return sorted({t.function for t in self.terms}, key=_function_order)

    def free_symbols(self) -> List[str]:
        syms = set()
        for t in self.terms:
            syms |= t.coefficient.free_symbols
            for a in t.args:
                syms |= a.free_symbols
        syms |= self.rational.free_symbols
        return sorted(s.name for s in syms if s not in (Delta, eps, mu2) and s.name != "D")

    def uv_pole(self) -> sp.Expr:
        """Coefficient of Delta (the UV 1/eps pole), exact.

        Each function's UV coefficient is a polynomial in its arguments
        (:func:`uv_coefficient`); the remainder must be finite."""
        total = sp.Integer(0)
        for t in self.terms:
            c = uv_coefficient(t.function, t.args)
            if c != 0:
                total += t.coefficient.subs(sp.Symbol("D"), 4 - 2 * eps).subs(eps, 0) * c
        return sp.factor(sp.expand(total))


def _assumptions(s: sp.Symbol) -> Dict[str, bool]:
    """The strongest of positive, negative, nonnegative, real a symbol has."""
    for key in ("positive", "negative", "nonnegative", "real"):
        if s.assumptions0.get(key):
            return {key: True}
    return {}


def _function_order(name: str):
    f = FUNCTIONS[name]
    return ("ABCD".index(f.family), f.derivative, f.rank, f.indices)


# ── exact UV coefficients ────────────────────────────────────────────────

def _external_invariants(family: str, args: Sequence) -> Tuple[List, List]:
    """(k_i - k_j)^2 for i < j, keyed (i, j), and the squared masses."""
    n = {"A": 1, "B": 2, "C": 3, "D": 4}[family]
    s = list(args[: len(args) - n])
    m = list(args[len(args) - n:])
    if family == "A":
        inv = {}
    elif family == "B":
        inv = {(0, 1): s[0]}
    elif family == "C":
        inv = {(0, 1): s[0], (1, 2): s[1], (0, 2): s[2]}
    else:
        # k1 = p1, k2 = p1+p2, k3 = p1+p2+p3 = -p4
        inv = {(0, 1): s[0], (1, 2): s[1], (2, 3): s[2], (0, 3): s[3],
               (0, 2): s[4], (1, 3): s[5]}
    return inv, m


def _delta_poly(family: str, args: Sequence, x: Sequence):
    """The Feynman-parameter denominator Delta(x) = sum x_i m_i^2 -
    sum_{i<j} x_i x_j (k_i - k_j)^2, with x_0 = 1 - sum x_i."""
    inv, m = _external_invariants(family, args)
    xs = [1 - sum(x)] + list(x)
    d = sum(xi * mi for xi, mi in zip(xs, m))
    for (i, j), sij in inv.items():
        d -= xs[i] * xs[j] * sij
    return d


def _simplex_integral(poly, x):
    """Exact integral of a polynomial over {x_i >= 0, sum x_i <= 1}."""
    res = sp.expand(poly)
    bounds = []
    for k, xk in enumerate(x):
        bounds.append((xk, 0, 1 - sum(x[k + 1:])))
    for xk, lo, hi in bounds:  # innermost first: x_0 ... with upper bound from the others
        res = sp.integrate(res, (xk, lo, hi))
    return sp.expand(res)


def _structure(f: PVFunction):
    """(N, k, n0, sign, pre) of the general Feynman-parameter formula

        T_{0^{2k} i1..im} = (-1)^(N+k+m) 2^-k int dS x_i1..x_im
                            Gamma(N - k - D/2) Delta^(D/2 + k - N)

    (dS: the simplex with total measure 1/(N-1)!), so with n0 = N - k - 2:
    n0 >= 1 gives Gamma(n0) Delta^-n0; n0 <= 0 gives
    (-1)^n0/(-n0)! Delta^-n0 (Delta_UV + H_{-n0} - log(Delta/mu^2))."""
    N = {"A": 1, "B": 2, "C": 3, "D": 4}[f.family]
    k = f.zeros
    m = len(f.momenta)
    n0 = N - k - 2
    sign = (-1) ** (N + k + m)
    return N, k, n0, sign, sp.Rational(1, 2 ** k)


def uv_coefficient(name: str, args: Sequence) -> sp.Expr:
    """The coefficient of Delta in a PV function, exact in its arguments.

    E.g. B0 -> 1, B1 -> -1/2, A0(m2) -> m2, B00 -> (m0^2 + m1^2)/4 - p^2/12,
    C00 -> 1/4."""
    f = pv_function(name)
    args = [sp.sympify(a) for a in args]
    if f.derivative:
        p2 = sp.Dummy("p2")
        return sp.expand(sp.diff(uv_coefficient(name[1:], [p2] + args[1:]), p2).subs(p2, args[0]))
    N, k, n0, sign, pre = _structure(f)
    if n0 >= 1:
        return sp.Integer(0)
    x = sp.symbols(f"x1:{N}")
    integrand = sp.Integer(1)
    for i in f.momenta:
        integrand *= x[i - 1]
    integrand *= _delta_poly(f.family, args, x) ** (-n0)
    c = sign * pre * sp.Integer(-1) ** (-n0) / sp.factorial(-n0)
    if N == 1:
        return sp.expand(c * integrand)
    return sp.expand(c * _simplex_integral(integrand, list(x)))


def gram_conditioning(name: str, args: Sequence[float]) -> Optional[float]:
    """|det G| / scale^n for a C or D tensor coefficient (None otherwise): G
    the Gram matrix k_i.k_j of the propagator momenta (n = 2 for C, 3 for
    D), scale the largest |argument| (squared momenta and masses). Tensor
    reduction divides by det G, so a small ratio means cancellations of
    that size between the scalar functions it combines -- LoopTools' C11
    at b -> s gamma with physical m_b (ratio ~ 1e-11) is 64% off,
    with no message. Scalar functions (C0, D0) need no reduction."""
    f = pv_function(name)
    if f.family not in ("C", "D") or f.indices == "0":
        return None
    inv, _ = _external_invariants(f.family, [float(a) for a in args])
    n = {"C": 2, "D": 3}[f.family]

    def sq(i, j):
        return 0.0 if i == j else inv[(min(i, j), max(i, j))]
    g = [[(sq(0, i) + sq(0, j) - sq(i, j)) / 2 for j in range(1, n + 1)] for i in range(1, n + 1)]
    det = float(sp.Matrix(g).det()) if n == 3 else g[0][0] * g[1][1] - g[0][1] * g[1][0]
    scale = max(abs(float(a)) for a in args)
    if scale == 0:
        return 0.0
    return abs(det) / scale ** n


def unrealisable_momenta(name: str, args: Sequence[float]) -> bool:
    """True for a C function (scalar or tensor) whose external invariants no
    real four-momenta have: a timelike invariant with a positive Gram
    determinant (-Kallen(p1^2, p2^2, p3^2)/4 > 0), e.g. f1 -> f2 V at q^2
    between (m1 - m2)^2 and (m1 + m2)^2. LoopTools' C functions there are
    not the integral (C0(1.6e5, 2.25e4, 1e5; 4.9e5, 8.1e5, 4.9e5) has a
    spurious imaginary part and is 99% off), while the Feynman-parameter
    integral still defines it below thresholds."""
    f = pv_function(name)
    if f.family != "C":
        return False
    inv, _ = _external_invariants("C", [float(a) for a in args])
    a, b, c = inv[(0, 1)], inv[(1, 2)], inv[(0, 2)]
    kallen = a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c
    scale = max(abs(a), abs(b), abs(c))
    return scale > 0 and max(a, b, c) > 0 and kallen < -1e-12 * scale * scale


def mass_hierarchy(name: str, args: Sequence[float]) -> Optional[float]:
    """max |external invariant| / max |squared mass| for a C or D function,
    scalar or tensor; None for A and B, and when every invariant or every
    mass is zero. LoopTools' C0 and D0 lose digits as this ratio falls:
    C0(0, p^2, p^2/25; M1^2, M1^2, M2^2) is 5e-12 off at 1e-4, 2e-8 at
    1e-8 and 6e-4 at 1e-12, and D0 is 1e-9 off at 1e-5."""
    f = pv_function(name)
    if f.family not in ("C", "D"):
        return None
    inv, m = _external_invariants(f.family, [float(a) for a in args])
    p = max(abs(v) for v in inv.values())
    mm = max(abs(v) for v in m)
    if p == 0 or mm == 0:
        return None
    return p / mm


# ── numerical evaluation (mpmath) ────────────────────────────────────────

@dataclass
class Value:
    """A Laurent series in eps: finite + eps1/eps + eps2/eps^2 (coefficients
    complex). With LoopTools' normalisation the finite part at Delta = 0 is
    MS-bar; eps1 is the full 1/eps coefficient (UV plus IR). warnings
    carries what the engine reported about the evaluation; fallback the
    integrals another engine evaluated instead (an ill-conditioned Gram
    determinant), and unreliable those no engine could vouch for.
    magnitude is the sum of the moduli of the finite parts added to make
    this value (0 for a single integral): magnitude / |finite| measures
    their cancellation."""
    finite: complex = 0j
    eps1: complex = 0j
    eps2: complex = 0j
    warnings: List[str] = field(default_factory=list)
    fallback: List[str] = field(default_factory=list)
    unreliable: List[str] = field(default_factory=list)
    magnitude: float = 0.0

    def __add__(self, other: "Value") -> "Value":
        def merge(a, b):
            return a + [w for w in b if w not in a]
        return Value(self.finite + other.finite, self.eps1 + other.eps1, self.eps2 + other.eps2,
                     merge(self.warnings, other.warnings), merge(self.fallback, other.fallback),
                     merge(self.unreliable, other.unreliable), self.size() + other.size())

    def size(self) -> float:
        """magnitude, or |finite| for a value that is not a sum."""
        return self.magnitude or abs(self.finite)

    def digits_cancelled(self) -> Optional[float]:
        """log10(magnitude / |finite|), the digits lost to cancellation
        between the parts of a sum; None when the sum is exactly zero but
        its parts are not."""
        if self.finite == 0:
            return None if self.magnitude else 0.0
        return max(math.log10(self.size() / abs(self.finite)), 0.0)

    def scale(self, c: Sequence[complex]) -> "Value":
        """Multiply by c0 + c1 eps + c2 eps^2."""
        c0, c1, c2 = (list(c) + [0, 0, 0])[:3]
        return Value(c0 * self.finite + c1 * self.eps1 + c2 * self.eps2,
                     c0 * self.eps1 + c1 * self.eps2, c0 * self.eps2, list(self.warnings),
                     list(self.fallback), list(self.unreliable), abs(c0) * self.magnitude)

    def as_dict(self) -> Dict[str, List[float]]:
        def pair(z):
            return [float(complex(z).real), float(complex(z).imag)]
        return {"finite": pair(self.finite), "eps^-1": pair(self.eps1), "eps^-2": pair(self.eps2)}


def _mp():
    import mpmath
    return mpmath


def _harmonic(n: int):
    return sum(sp.Rational(1, i) for i in range(1, n + 1))


def pv_mpmath(name: str, args: Sequence[float], mu2_value: float = 1.0, dps: int = 20) -> Value:
    """Evaluate a PV function by integrating its Feynman-parameter
    representation with mpmath.

    The UV pole is returned in eps1 (its coefficient, exact); the finite
    part is MS-bar (Delta = 0) at mu^2 = mu2_value. Logarithms carry the
    -i0 of the propagators. Integrands with a power of 1/Delta (C and D
    scalar-type functions, B derivatives) are refused where Delta has a
    zero inside the simplex -- above a threshold, or IR divergent; use
    LoopTools there."""
    mp = _mp()
    f = pv_function(name)
    N, k, n0, sign, pre = _structure(f)
    args = [mp.mpf(a) if not isinstance(a, complex) else mp.mpc(a) for a in args]
    if any(isinstance(a, mp.mpc) and a.imag != 0 for a in args):
        raise PVEvalError("complex masses need LoopTools")
    uv = complex(uv_coefficient(name, [sp.nsimplify(float(a), rational=True) for a in args])) \
        if n0 <= 0 else 0j
    with mp.workdps(dps):
        if N == 1:
            m2 = args[0]
            if m2 == 0:
                return Value(0j, uv)
            c = sign * pre * (-1) ** (-n0) / math.factorial(-n0)
            h = float(_harmonic(-n0))
            val = c * m2 ** (-n0) * (h - mp.log(m2 / mu2_value))
            return Value(complex(val), uv)

        x = sp.symbols(f"x1:{N}")
        d_expr = _delta_poly(f.family, [sp.Symbol(f"a{i}") for i in range(len(args))], x)
        subs_args = {sp.Symbol(f"a{i}"): float(a) for i, a in enumerate(args)}
        d_num = d_expr.subs(subs_args)
        ddp = None
        if f.derivative:
            # d Delta / d p^2 (the first argument): a polynomial in x.
            ddp = sp.diff(d_expr, sp.Symbol("a0")).subs(subs_args)
        delta_f = sp.lambdify(x, d_num, "mpmath")
        ddp_f = sp.lambdify(x, ddp, "mpmath") if ddp is not None else None
        mom = f.momenta

        if n0 >= 1:
            coef = sign * pre * math.gamma(n0)

            def g(*xs):
                d = delta_f(*xs)
                num = mp.mpf(1)
                for i in mom:
                    num *= xs[i - 1]
                if f.derivative:
                    return num * (-n0) * d ** (-n0 - 1) * ddp_f(*xs)
                return num * d ** (-n0)
        else:
            coef = sign * pre * (-1) ** (-n0) / math.factorial(-n0)
            h = float(_harmonic(-n0))

            def log_(d):
                return mp.log(abs(d) / mu2_value) - (1j * mp.pi if d < 0 else 0)

            def g(*xs):
                d = delta_f(*xs)
                if d == 0:
                    return 0      # an integrable log singularity hit exactly: measure zero
                num = mp.mpf(1)
                for i in mom:
                    num *= xs[i - 1]
                if f.derivative:
                    # d/dp2 [Delta^-n0 (h - log Delta)]
                    dd = ddp_f(*xs)
                    if n0 == 0:
                        return -num * dd / d
                    return num * dd * ((-n0) * d ** (-n0 - 1) * (h - log_(d)) - d ** (-n0 - 1))
                return num * d ** (-n0) * (h - log_(d))

        singular = n0 >= 1 or (f.derivative and n0 == 0)
        if singular and _has_zero_inside(delta_f, N - 1):
            raise PVEvalError(
                f"{name}{tuple(float(a) for a in args)}: the Feynman-parameter denominator "
                "vanishes inside the simplex (above a threshold, or IR divergent); "
                "evaluate with LoopTools")
        bps = _breakpoints(d_num, x[0]) if N == 2 else None
        val = coef * _integrate_simplex(g, N - 1, bps)
        return Value(complex(val), uv)


def _has_zero_inside(delta_f, dim: int, n: int = 12) -> bool:
    """Coarse sign scan of Delta over the simplex (vertices included)."""
    signs = set()
    for pt in itertools.product(range(n + 1), repeat=dim):
        if sum(pt) > n:
            continue
        d = delta_f(*[p / n for p in pt])
        if d == 0:
            return True
        signs.add(d > 0)
        if len(signs) > 1:
            return True
    return False


def _integrate_simplex(g: Callable, dim: int, breakpoints=None):
    """int over {x_i >= 0, sum x_i <= 1} of g, by nested tanh-sinh
    quadrature; in one dimension the interval is split at breakpoints."""
    mp = _mp()
    if dim == 1:
        return mp.quad(g, breakpoints or [mp.mpf(0), mp.mpf(1)])
    if dim == 2:
        return mp.quad(lambda x2: mp.quad(lambda x1: g(x1, x2), [0, 1 - x2]), [0, 1])
    if dim == 3:
        return mp.quad(lambda x3: mp.quad(
            lambda x2: mp.quad(lambda x1: g(x1, x2, x3), [0, 1 - x2 - x3]), [0, 1 - x3]), [0, 1])
    raise PVEvalError("five-point functions are not supported")


def _breakpoints(poly, x) -> list:
    """[0, ..., 1] split where a polynomial Delta(x) vanishes or is
    stationary in (0, 1): the logarithm is singular, or nearly so just
    below a threshold, there."""
    mp = _mp()
    pts = {mp.mpf(0), mp.mpf(1)}
    coeffs = [mp.mpf(float(c)) for c in sp.Poly(poly, x).all_coeffs()]
    for cs in (coeffs, [c * (len(coeffs) - 1 - i) for i, c in enumerate(coeffs[:-1])]):
        while len(cs) > 1 and cs[0] == 0:
            cs = cs[1:]
        if len(cs) < 2:
            continue
        for r in mp.polyroots(cs, maxsteps=200, extraprec=60):
            if abs(mp.im(r)) < mp.mpf(10) ** (-mp.mp.dps + 3) and 0 < mp.re(r) < 1:
                pts.add(mp.re(r))
    return sorted(pts)


# ── closed-form functions, numerically ───────────────────────────────────

def _tiny(scale, dps):
    mp = _mp()
    return mp.mpf(10) ** (-(dps + 8)) * max(mp.mpf(1), abs(scale))


def mp_special(dps: int = 30) -> Dict[str, Callable]:
    """mpmath implementations of the closed-form functions, for lambdify.

    The infinitesimal imaginary parts are taken at 10^-(dps+8) of the
    scale, with working precision raised to match."""
    mp = _mp()

    def kallen(a, b, c):
        return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c

    def discb(s, m0, m1):
        with mp.workdps(2 * dps + 20):
            sc = mp.mpc(s, _tiny(s, dps))
            lam = kallen(sc, m0 ** 2, m1 ** 2)
            r = mp.sqrt(lam)
            v = r / sc * mp.log((m0 ** 2 + m1 ** 2 - sc + r) / (2 * m0 * m1))
        return v

    def ln(x, s):
        with mp.workdps(2 * dps + 20):
            return mp.log(mp.mpc(x, s * _tiny(x, dps)))

    def dilog(x, s):
        with mp.workdps(2 * dps + 20):
            return mp.polylog(2, mp.mpc(x, s * _tiny(x, dps)))

    def c0(s1, s2, s3, m0, m1, m2):
        return mp.mpc(pv_mpmath("C0", [s1, s2, s3, m0 ** 2, m1 ** 2, m2 ** 2], dps=dps).finite)

    def d0(*a):
        return mp.mpc(pv_mpmath("D0", list(a[:6]) + [m ** 2 for m in a[6:]], dps=dps).finite)

    return {"KallenLambda": kallen, "DiscB": discb, "Ln": ln, "DiLog": dilog,
            "ScalarC0": c0, "ScalarD0": d0}


def evaluate_closed_form(expr, point: Mapping[str, float], dps: int = 30) -> complex:
    """Numerical value of a closed form (no PV functions) at a point."""
    return complex(_closed_form_mp(expr, point, dps))


def _closed_form_mp(expr, point: Mapping[str, float], dps: int):
    """A closed form at a point as an mpmath number at dps digits."""
    mp = _mp()
    expr = sp.sympify(expr)
    heads = {_pv_class(n) for n in FUNCTIONS}
    if any(a.func in heads for a in expr.atoms(sp.Function)):
        raise PVEvalError("expression holds PV functions; use evaluate()")
    subs = {s: point[s.name] for s in expr.free_symbols if s.name in point}
    missing = sorted(s.name for s in expr.free_symbols if s.name not in point)
    if missing:
        raise PVEvalError(f"no value for {', '.join(missing)}")
    # The values go in as mpmath numbers at the working precision: substituted
    # into sympy they become 15-digit Floats, and sympy's own arithmetic on
    # them (MF^2 - mf^2, ...) loses the digits a light-fermion dipole's
    # cancellations need (a g-2 closed form is off by 1e-4 at mf/MF = 1/200).
    expr = expr.subs(Delta, 0)
    syms = sorted(subs, key=lambda s: s.name)
    modules = [mp_special(dps), "mpmath"]
    with mp.workdps(dps):
        f = sp.lambdify(syms, expr, modules=modules)
        return mp.mpmathify(f(*[mp.mpmathify(subs[s]) for s in syms]))


@dataclass
class CheckedValue:
    """A closed form's value at a point, with what it cost to get it."""
    value: complex
    dps: int                  # the precision at which it was stable
    digits_cancelled: float   # log10(largest term / result): what float64 would lose
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        out = {"value": [self.value.real, self.value.imag], "dps": self.dps,
               "digits_cancelled": round(self.digits_cancelled, 1)}
        if self.warnings:
            out["warnings"] = self.warnings
        return out


#: Above this many digits cancelled, a closed form evaluated in float64
#: (numpy, a lambdify of its sympy text) keeps fewer than 8 good digits.
CANCELLATION_WARNING = 8.0


def evaluate_closed_form_checked(expr, point: Mapping[str, float], dps: int = 30,
                                 max_dps: int = 320) -> CheckedValue:
    """A closed form at a point, at a precision that holds: evaluated at dps
    and at a higher precision, raised until the two agree to 1e-15; and the
    cancellation between its terms (expanded), which is what 15-digit
    arithmetic would lose. A g-2 / EDM closed form at m_mu cancels terms of
    order m_T/m_mu^3 down to m_mu m_T/m_S^4: 17 digits, a wrong sign in
    float64."""
    mp = _mp()
    expr = sp.sympify(expr).subs(Delta, 0)
    terms = sp.Add.make_args(sp.expand_mul(expr))
    while True:
        with mp.workdps(dps + 20):
            hi = _closed_form_mp(expr, point, dps + 20)
            lo = _closed_form_mp(expr, point, dps)
            big = max((abs(_closed_form_mp(t, point, dps + 20)) for t in terms), default=mp.mpf(0))
            stable = abs(hi - lo) <= mp.mpf(10) ** -15 * max(abs(hi), mp.mpf(10) ** (-dps))
        lost = float(mp.log10(big / abs(hi))) if hi != 0 and big != 0 else (0.0 if big == 0 else float(dps))
        if stable or dps >= max_dps:
            break
        dps = min(max_dps, max(2 * dps, int(lost) + 30))
    out = CheckedValue(complex(hi), dps + 20, max(lost, 0.0))
    if not stable:
        out.warnings.append(f"not stable at {dps} digits: the value is uncertain")
    if out.digits_cancelled > CANCELLATION_WARNING:
        out.warnings.append(
            f"the closed form's terms cancel {out.digits_cancelled:.0f} digits at this point: in float64 "
            f"(numpy, a lambdify of its sympy text) it keeps about {max(0, 16 - out.digits_cancelled):.0f} "
            f"good digits, i.e. none or a wrong sign. This value was computed at {dps + 20} digits; "
            "evaluate it in mpmath (ExportExpression python does, at 50 digits) or use the series form")
    return out


# ── evaluation of a whole pvexpr ─────────────────────────────────────────

#: What a point's value may be (JSON has no complex numbers).
PointValue = Union[float, int, str, List[float], Dict[str, float]]


def point_value(name: str, v) -> Union[float, complex]:
    """A point's value: a number, or a complex coupling as [re, im],
    {"re": .., "im": ..} or text '0.2+0.1j' / '0.2 + 0.1*I'."""
    if isinstance(v, bool):
        raise PVEvalError(f"{name}: {v!r} is not a number")
    if isinstance(v, (int, float)):
        return float(v)
    try:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            z = complex(float(v[0]), float(v[1]))
        elif isinstance(v, dict) and v and set(v) <= {"re", "im"}:
            z = complex(float(v.get("re", 0.0)), float(v.get("im", 0.0)))
        elif isinstance(v, str):
            z = complex(re.sub(r"\*?\s*I\b", "j", v.replace(" ", "")))
        else:
            raise ValueError
    except (TypeError, ValueError):
        raise PVEvalError(f"{name}: {v!r} is not a number, [re, im] or '0.2+0.1j'") from None
    return z if z.imag else z.real


def point_values(point: Mapping[str, object]) -> Dict[str, Union[float, complex]]:
    """A whole point, each value read by point_value."""
    return {k: point_value(k, v) for k, v in point.items()}


def jsonable_point(point: Mapping[str, object]) -> Dict[str, object]:
    """A point for JSON output: a complex value as [re, im]."""
    return {k: ([v.real, v.imag] if isinstance(v, complex) else v) for k, v in point.items()}


def coefficient_series(coefficient, point: Mapping[str, float]) -> Tuple[complex, complex, complex]:
    """c0, c1, c2 of a coefficient's expansion in eps, at a point. The point's
    values go in first, so the series is of a rational function of D alone."""
    c = sp.sympify(coefficient)
    if c.has(sp.Symbol("D")):
        known = {}
        for s in c.free_symbols:
            if s.name in point and s.name != "D":
                v = point[s.name]
                v = point_value(s.name, v) if isinstance(v, (list, tuple, dict, str)) else complex(v)
                known[s] = sp.Float(complex(v).real, 30) + sp.I * sp.Float(complex(v).imag, 30)
        c = c.xreplace(known)
    c = c.subs(sp.Symbol("D"), 4 - 2 * eps)
    vals = []
    if c.has(eps):
        ser = sp.series(c, eps, 0, 3).removeO()
        parts = [ser.coeff(eps, n) for n in range(3)]
    else:
        parts = [c, 0, 0]
    for p in parts:
        vals.append(evaluate_closed_form(p, point) if p != 0 else 0j)
    return tuple(vals)


def numeric_args(term: PVTerm, point: Mapping[str, float]) -> List[float]:
    out = []
    for a in term.args:
        v = evaluate_closed_form(a, point)
        if abs(v.imag) > 1e-12 * max(1.0, abs(v.real)):
            raise PVEvalError(f"{term.function} argument {a} is complex at this point")
        out.append(v.real)
    return out


def evaluate(expr: PVExpr, point: Mapping[str, float],
             pv: Callable[[str, List[float]], Value]) -> Value:
    """Value of a pvexpr at a point; pv(name, args) evaluates one function
    (pv_mpmath, or a LoopTools engine's)."""
    total = Value()
    for t in expr.terms:
        total = total + pv(t.function, numeric_args(t, point)).scale(coefficient_series(t.coefficient, point))
    r = sp.sympify(expr.rational).subs(sp.Symbol("D"), 4 - 2 * eps)
    if r.has(eps):
        r = sp.limit(r, eps, 0)
    if r != 0:
        total = total + Value(evaluate_closed_form(r, point))
    return total


# ── translators ──────────────────────────────────────────────────────────

_CONTEXT = re.compile(r"\b(?:X|FeynCalc|Global|FeynArts)`(?:Private`)?")
_MMA_EXP = re.compile(r"(?<=[\d.])\*\^([+-]?\d+)")
_PRECISION = re.compile(r"(?<=\d)`[\d.]*")

#: Mathematica heads that sympy's parser leaves as undefined functions.
_MMA_HEADS = {
    "PolyLog": sp.polylog, "Kallenλ": KallenLambda, "KallenLambda": KallenLambda,
    "DiscB": DiscB, "Ln": Ln, "DiLog": DiLog, "ScalarC0": ScalarC0, "ScalarD0": ScalarD0,
    "Conjugate": sp.conjugate,
}


def from_mathematica(text_in: str, symbols: Optional[Mapping[str, Mapping[str, bool]]] = None,
                     replacements: Optional[Mapping[str, str]] = None) -> sp.Expr:
    """Mathematica InputForm (FeynCalc or Package-X output) -> sympy.

    Contexts (X`, FeynCalc`) are stripped; Package-X's closed-form heads
    and FeynCalc's PaVe functions (A0, B0, ..., PaVe[i, {invariants},
    {masses}]) become this module's. Package-X's 1/Eps (its
    DimRegEpsilon, 1/eps - gamma_E + log 4 pi) and FeynCalc's
    1/Epsilon in the same role become Delta; Mu and ScaleMu become
    sqrt(mu2). replacements renames symbols first ({"MT": "mt"})."""
    from sympy.parsing.mathematica import parse_mathematica
    s = _CONTEXT.sub("", text_in)
    s = _MMA_EXP.sub(r"*10^(\1)", s)
    s = _PRECISION.sub("", s)
    s = s.replace("Kallenλ", "KallenLambda")
    s = re.sub(r"\{\s*\}", "{HeptapodEmpty}", s)      # the parser has no empty list
    for old, new in (replacements or {}).items():
        s = re.sub(rf"\b{re.escape(old)}\b", new, s)
    try:
        expr = parse_mathematica(s)
    except Exception as exc:
        raise PVExprError(f"cannot parse Mathematica text: {exc}") from None
    return _from_mma_heads(expr, symbols or {})


def _paves(head: str, args) -> sp.Expr:
    """FeynCalc's scalar heads and PaVe[i.., {invariants}, {masses}] -> PV calls."""
    if head in ("A0", "A00", "B0", "B1", "B00", "B11", "C0", "D0", "DB0", "DB1", "DB00", "DB11"):
        return _pv_class(head)(*args)
    if head == "PaVe":
        idx = [a for a in args if not isinstance(a, (sp.Tuple, tuple))]
        lists = [a for a in args if isinstance(a, (sp.Tuple, tuple))]
        if len(lists) != 2:
            raise PVExprError(f"PaVe with unexpected arguments: {args}")
        inv, masses = list(lists[0]), list(lists[1])
        family = {1: "A", 2: "B", 3: "C", 4: "D"}.get(len(masses))
        if family is None:
            raise PVExprError(f"PaVe with {len(masses)} propagators is not supported")
        name = family + ("".join(str(int(i)) for i in idx) or "0")
        if name not in FUNCTIONS:
            raise PVExprError(f"PaVe coefficient {name} has no LoopTools counterpart")
        return _pv_class(name)(*(inv + masses))
    return None


def _from_mma_heads(expr, symbols) -> sp.Expr:
    local = _local_dict(symbols)

    def rebuild(e):
        if isinstance(e, sp.Tuple):
            return sp.Tuple(*[rebuild(a) for a in e.args if a != sp.Symbol("HeptapodEmpty")])
        if not e.args:
            if isinstance(e, sp.Symbol):
                if e.name in ("Eps", "Epsilon", "EpsilonUV"):
                    return 1 / Delta
                if e.name in ("Mu", "ScaleMu"):
                    return sp.sqrt(mu2)
                return local.get(e.name, e) if isinstance(local.get(e.name), sp.Symbol) else e
            return e
        args = [rebuild(a) for a in e.args]
        if isinstance(e, sp.core.function.AppliedUndef):
            head = e.func.__name__
            pv = _paves(head, args)
            if pv is not None:
                return pv
            if head in _MMA_HEADS:
                return _MMA_HEADS[head](*args)
            return sp.Function(head)(*args)
        return e.func(*args)

    return rebuild(expr)


def to_feyncalc(expr: PVExpr) -> str:
    """pvexpr -> FeynCalc input: PaVe[i.., {invariants}, {masses}] (FeynCalc's
    argument order is LoopTools', pinned by a test in the oneloop bundle)."""
    def fc(e) -> str:
        return sp.mathematica_code(e)

    parts = []
    for t in expr.terms:
        f = FUNCTIONS[t.function]
        n = {"A": 1, "B": 2, "C": 3, "D": 4}[f.family]
        inv = ", ".join(fc(a) for a in t.args[: f.nargs - n])
        ms = ", ".join(fc(a) for a in t.args[f.nargs - n:])
        if f.derivative:
            call = f"{t.function}[{', '.join(fc(a) for a in t.args)}]"
        else:
            idx = "0" if f.indices == "0" else ", ".join(f.indices)
            call = f"PaVe[{idx}, {{{inv}}}, {{{ms}}}]"
        parts.append(f"({fc(t.coefficient)})*{call}")
    if expr.rational != 0:
        parts.append(f"({fc(expr.rational)})")
    return " + ".join(parts) if parts else "0"


def looptools_calls(expr: PVExpr, point: Mapping[str, float]) -> List[Dict[str, object]]:
    """The driver requests (family, Nget offset, numeric arguments) a pvexpr
    needs at a point, one per distinct function and argument list."""
    seen, calls = set(), []
    for t in expr.terms:
        f = FUNCTIONS[t.function]
        args = numeric_args(t, point)
        key = (t.function, tuple(args))
        if key in seen:
            continue
        seen.add(key)
        calls.append({"function": t.function, "family": f.family, "index": f.offset, "args": args})
    return calls


# ── manipulation ─────────────────────────────────────────────────────────

def substitute(expr: PVExpr, values: Mapping[str, object]) -> PVExpr:
    """Replace symbols (by name) in coefficients, arguments and remainder,
    e.g. {"pp": 0} for a self-energy at zero momentum."""
    rules = {}
    for name, val in values.items():
        targets = [s for s in expr.to_sympy().free_symbols if s.name == name] or [sp.Symbol(name)]
        for t in targets:
            rules[t] = sp.sympify(val)
    total = sum((t.coefficient.subs(rules) * _pv_class(t.function)(*[a.subs(rules) for a in t.args])
                 for t in expr.terms), sp.Integer(0)) + sp.sympify(expr.rational).subs(rules)
    if total.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise PVExprError(
            f"substituting {dict(values)} makes coefficients singular: the PV reduction divided by "
            "an invariant that this value sets to zero (e.g. 1/p^2 at p^2 = 0). Put the value where "
            "the amplitude is reduced instead -- OneLoopAmplitude's invariants, e.g. {\"p1.p1\": 0} "
            "-- so FeynCalc reduces at that point; a derivative there needs a small nonzero value "
            "or a limit")
    return PVExpr.from_sympy(total, symbols=expr.symbols, meta=expr.meta)


def derivative(expr: PVExpr, name: str) -> PVExpr:
    """d/d(symbol) of a pvexpr. A PV function may depend on the symbol only
    through its first argument and only in the B family (B_k -> DB_k);
    anything else is refused."""
    targets = [s for s in expr.to_sympy().free_symbols if s.name == name]
    if not targets:
        return PVExpr.from_sympy(sp.Integer(0), symbols=expr.symbols, meta=expr.meta)
    x = targets[0]
    total = sp.diff(sp.sympify(expr.rational), x)
    for t in expr.terms:
        call = _pv_class(t.function)(*t.args)
        total += sp.diff(t.coefficient, x) * call
        dargs = [sp.diff(a, x) for a in t.args]
        if all(d == 0 for d in dargs):
            continue
        f = FUNCTIONS[t.function]
        if f.family != "B" or f.derivative or any(d != 0 for d in dargs[1:]):
            raise PVExprError(f"cannot differentiate {t.function}{t.args} with respect to {name}: "
                              "only B functions of p^2 are supported")
        dname = "D" + t.function
        if dname not in FUNCTIONS:
            raise PVExprError(f"{dname} does not exist in LoopTools")
        total += t.coefficient * dargs[0] * _pv_class(dname)(*t.args)
    return PVExpr.from_sympy(total, symbols=expr.symbols, meta=expr.meta)
