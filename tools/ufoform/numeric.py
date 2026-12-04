"""
# numeric.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Numerical evaluation of a squared amplitude, and phase-space points.

The FORM result is Mathematica syntax over model parameters, SP[pi,pj],
Den/DenC, Eps and the Mandelstam symbols; a width formula adds Sqrt and Pi. It is evaluated here directly,
without sympy: the expression is parsed with Python's ast after a
syntactic rewrite (brackets to parentheses, ^ to **), every node is
checked against a whitelist, and only then is it evaluated in a namespace
holding numbers and the four functions it may call.

Momenta are physical: incoming momenta enter, outgoing leave, so
sum(incoming) = sum(outgoing). The metric is (+,-,-,-).
"""

import ast
import cmath
import math
import random
from typing import Dict, List, Sequence, Tuple

FourVector = Tuple[float, float, float, float]


class EvaluationError(ValueError):
    """The expression contains something it should not."""


def dot(a: FourVector, b: FourVector) -> float:
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def _den(q2, m, w):
    """1 / (q2 - M^2 + i |M| W). |M|: an SLHA spectrum may give a Majorana
    mass a sign, which belongs in spin sums but not in the width term."""
    return 1.0 / (q2 - m * m + 1j * abs(m) * w)


def _denc(q2, m, w):
    return 1.0 / (q2 - m * m - 1j * abs(m) * w)


# Dirac representation, metric (+,-,-,-).
_G0 = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, -1, 0), (0, 0, 0, -1))
_G1 = ((0, 0, 0, 1), (0, 0, 1, 0), (0, -1, 0, 0), (-1, 0, 0, 0))
_G2 = ((0, 0, 0, -1j), (0, 0, 1j, 0), (0, 1j, 0, 0), (-1j, 0, 0, 0))
_G3 = ((0, 0, 1, 0), (0, 0, 0, -1), (-1, 0, 0, 0), (0, 1, 0, 0))


def _mat_mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4))
                 for i in range(4))


def _slash(p):
    """p-slash = gamma^mu p_mu = p^0 gamma^0 - p^i gamma^i."""
    return tuple(tuple(p[0] * _G0[i][j] - p[1] * _G1[i][j] - p[2] * _G2[i][j]
                       - p[3] * _G3[i][j] for j in range(4)) for i in range(4))


_G5 = tuple(tuple(1j * x for x in row)
            for row in _mat_mul(_mat_mul(_G0, _G1), _mat_mul(_G2, _G3)))


def _eps(a, b, c, d):
    """FORM's e_ of four momenta, by its defining trace:
    Tr(gamma_5 a-slash b-slash c-slash d-slash) = 4 e_(a,b,c,d), with
    gamma_5 = i gamma^0 gamma^1 gamma^2 gamma^3."""
    m = _G5
    for v in (a, b, c, d):
        m = _mat_mul(m, _slash(v))
    return sum(m[i][i] for i in range(4)) / 4


_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
    ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)
_FUNCTIONS = {"SP", "Den", "DenC", "Eps", "Sqrt"}


def to_python(expr: str) -> ast.Expression:
    """Parse a Mathematica-syntax result into a checked Python AST."""
    py = expr.replace("[", "(").replace("]", ")").replace("^", "**")
    try:
        tree = ast.parse(py, mode="eval")
    except SyntaxError as exc:
        raise EvaluationError(f"cannot parse result: {exc.msg}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise EvaluationError(f"unexpected construct {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS):
                raise EvaluationError(f"unexpected function {ast.unparse(node.func)}")
    return tree


def _top_level_terms(expr: str) -> List[str]:
    """Split a sum at its top-level + and - signs.

    A 2 -> 3 result runs to thousands of terms, and parsed whole it is one
    left-nested BinOp chain deep enough to exhaust Python's recursion limit.
    Term by term, every parse is shallow. A sign after an operator, an
    opening bracket or an exponent marker belongs to the operand.
    """
    terms, start, depth = [], 0, 0
    for i, ch in enumerate(expr):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch in "+-" and depth == 0 and i > start:
            prev = expr[start:i].rstrip()
            if prev and prev[-1] not in "*/^(,[eE":
                terms.append(expr[start:i])
                start = i
    terms.append(expr[start:])
    return [t for t in (t.strip() for t in terms) if t]


def evaluate(expr: str, momenta: Sequence[FourVector], parameters: Dict[str, complex],
             incoming: int) -> complex:
    """Evaluate a squared amplitude at one phase-space point.

    Args:
        expr: The Mathematica-syntax result.
        momenta: Physical four-momenta p1..pn, incoming first.
        parameters: Values of every model symbol in the result.
        incoming: How many of the momenta are incoming (1 or 2).
    """
    trees = [to_python(term) for term in _top_level_terms(expr)]
    vectors = {f"p{k}": tuple(p) for k, p in enumerate(momenta, 1)}
    ns: Dict[str, object] = dict(parameters)
    ns.update(vectors)
    ns["I"] = 1j
    ns["SP"] = dot
    ns["Den"] = _den
    ns["DenC"] = _denc
    ns["Eps"] = _eps
    ns["Sqrt"] = cmath.sqrt
    ns["Pi"] = math.pi
    if incoming == 2 and len(momenta) == 4:
        p1, p2, p3, p4 = momenta
        add = lambda a, b, s=1: tuple(x + s * y for x, y in zip(a, b))
        ns["s"] = dot(add(p1, p2), add(p1, p2))
        ns["t"] = dot(add(p1, p3, -1), add(p1, p3, -1))
        ns["u"] = dot(add(p1, p4, -1), add(p1, p4, -1))
    names = {n.id for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Name)}
    missing = names - set(ns)
    if missing:
        raise EvaluationError(f"no value for {', '.join(sorted(missing))}")
    return sum((complex(eval(compile(tree, "<msq>", "eval"), {"__builtins__": {}}, ns))
                for tree in trees), 0j)


# ---------------------------------------------------------------------------
# Phase space
# ---------------------------------------------------------------------------

def _kallen(a: float, b: float, c: float) -> float:
    return a * a + b * b + c * c - 2 * (a * b + a * c + b * c)


def two_body(sqrt_s: float, m1: float, m2: float, m3: float, m4: float,
             cos_theta: float, phi: float = 0.0) -> List[FourVector]:
    """A 2 -> 2 point in the centre-of-mass frame, beam along z."""
    s = sqrt_s * sqrt_s
    pin = math.sqrt(_kallen(s, m1 * m1, m2 * m2)) / (2 * sqrt_s)
    pout_sq = _kallen(s, m3 * m3, m4 * m4)
    if pout_sq < 0:
        raise ValueError("below threshold")
    pout = math.sqrt(pout_sq) / (2 * sqrt_s)
    e1, e2 = math.hypot(pin, m1), math.hypot(pin, m2)
    e3, e4 = math.hypot(pout, m3), math.hypot(pout, m4)
    st = math.sqrt(max(0.0, 1 - cos_theta * cos_theta))
    px, py, pz = pout * st * math.cos(phi), pout * st * math.sin(phi), pout * cos_theta
    return [(e1, 0.0, 0.0, pin), (e2, 0.0, 0.0, -pin),
            (e3, px, py, pz), (e4, -px, -py, -pz)]


def decay_two_body(m0: float, m1: float, m2: float,
                   cos_theta: float = 0.3, phi: float = 0.7) -> List[FourVector]:
    """A 1 -> 2 decay in the rest frame of the parent."""
    p = math.sqrt(_kallen(m0 * m0, m1 * m1, m2 * m2)) / (2 * m0)
    st = math.sqrt(1 - cos_theta * cos_theta)
    v = (p * st * math.cos(phi), p * st * math.sin(phi), p * cos_theta)
    return [(m0, 0.0, 0.0, 0.0),
            (math.hypot(p, m1), *v), (math.hypot(p, m2), -v[0], -v[1], -v[2])]


def rambo(sqrt_s: float, masses_in: Sequence[float], masses_out: Sequence[float],
          seed: int = 1) -> List[FourVector]:
    """A random n-body point (RAMBO, then rescaled for masses), with the
    incoming particles along z in the centre-of-mass frame."""
    rng = random.Random(seed)
    n = len(masses_out)
    qs = []
    for _ in range(n):
        c = 2 * rng.random() - 1
        f = 2 * math.pi * rng.random()
        e = -math.log(rng.random() * rng.random())
        st = math.sqrt(1 - c * c)
        qs.append((e, e * st * math.cos(f), e * st * math.sin(f), e * c))
    Q = [sum(q[i] for q in qs) for i in range(4)]
    M = math.sqrt(dot(Q, Q))
    b = [-Q[i] / M for i in (1, 2, 3)]
    g = Q[0] / M
    a = 1 / (1 + g)
    x = sqrt_s / M
    ps = []
    for q in qs:
        bq = b[0] * q[1] + b[1] * q[2] + b[2] * q[3]
        e = x * (g * q[0] + bq)
        ps.append((e, *(x * (q[i + 1] + b[i] * q[0] + a * bq * b[i]) for i in range(3))))
    # Massive rescaling: solve sum sqrt(m^2 + xi^2 |p|^2) = sqrt_s for xi.
    if any(masses_out):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            xi = 0.5 * (lo + hi)
            tot = sum(math.sqrt(m * m + xi * xi * (p[0] ** 2)) for m, p in zip(masses_out, ps))
            lo, hi = (xi, hi) if tot < sqrt_s else (lo, xi)
        ps = [(math.sqrt(m * m + xi * xi * p[0] ** 2), xi * p[1], xi * p[2], xi * p[3])
              for m, p in zip(masses_out, ps)]
    if len(masses_in) == 2:
        m1, m2 = masses_in
        s = sqrt_s * sqrt_s
        pin = math.sqrt(_kallen(s, m1 * m1, m2 * m2)) / (2 * sqrt_s)
        incoming = [(math.hypot(pin, m1), 0.0, 0.0, pin), (math.hypot(pin, m2), 0.0, 0.0, -pin)]
    else:
        incoming = [(sqrt_s, 0.0, 0.0, 0.0)]
    return incoming + ps
