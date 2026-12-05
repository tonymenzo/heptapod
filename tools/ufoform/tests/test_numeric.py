"""
# test_numeric.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Evaluating results numerically, and the phase-space points behind it.
"""

import math

import pytest

from tools.ufoform.numeric import (
    EvaluationError,
    _eps,
    _top_level_terms,
    decay_two_body,
    dot,
    evaluate,
    rambo,
    two_body,
)


def test_sums_split_only_at_top_level():
    assert _top_level_terms("- 3*a^(-2)*b + 2*Den[s-MZ^2,0,0]*x - 1.5e-3*y + c") == [
        "- 3*a^(-2)*b", "+ 2*Den[s-MZ^2,0,0]*x", "- 1.5e-3*y", "+ c"]


def test_a_very_long_sum_evaluates():
    """Parsed whole, a sum this long overflows Python's parser recursion;
    g g > s1 s1~ g produces 13 MB of it."""
    expr = " + ".join(f"{k}*x" for k in range(1, 20001))
    assert evaluate(expr, [], {"x": 1.0}, incoming=2) == pytest.approx(20000 * 20001 / 2)


def test_functions_and_inverse_dot_products():
    p = [(1.0, 0, 0, 1.0), (1.0, 0, 0, -1.0)]
    assert evaluate("1/(SP[p1,p2])", p, {}, incoming=2) == pytest.approx(0.5)
    assert evaluate("Den[4,1,0]*DenC[4,1,0]", p, {}, incoming=2) == pytest.approx(1 / 9)


def test_only_whitelisted_constructs_run():
    with pytest.raises(EvaluationError):
        evaluate("__import__('os')", [], {}, incoming=2)
    with pytest.raises(EvaluationError, match="no value for y"):
        evaluate("x + y", [], {"x": 1.0}, incoming=2)


def test_levi_civita_definition():
    # Tr(g5 g0 g1 g2 g3) = 4 e_(e0,e1,e2,e3) with g5 = i g0 g1 g2 g3 gives
    # e_ = i * (0123 component); antisymmetric under a swap.
    e0, e1, e2, e3 = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
    assert _eps(e0, e1, e2, e3) == pytest.approx(1j)
    assert _eps(e1, e0, e2, e3) == pytest.approx(-1j)
    assert _eps(e0, e0, e2, e3) == pytest.approx(0)


@pytest.mark.parametrize("make", [
    lambda: two_body(300.0, 0.0, 4.7, 91.188, 125.0, cos_theta=0.3),
    lambda: decay_two_body(173.0, 4.7, 80.4),
    lambda: rambo(1000.0, [0.0, 0.0], [173.0, 173.0, 0.0], seed=4),
])
def test_points_conserve_momentum_and_sit_on_shell(make):
    p = make()
    incoming = 1 if len(p) == 3 else 2
    total = [sum(v[i] for v in p[:incoming]) - sum(v[i] for v in p[incoming:]) for i in range(4)]
    assert max(abs(x) for x in total) < 1e-9
    assert all(dot(v, v) >= -1e-6 for v in p)
