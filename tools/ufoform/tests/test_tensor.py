"""
# test_tensor.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

UFO tensor strings expand exactly.
"""

from fractions import Fraction

import pytest

from tools.ufoform.tensor import Coefficient, Factor, TensorSyntaxError, parse_tensor


def _terms(text):
    return [((t.coeff.re, t.coeff.im), t.factors) for t in parse_tensor(text)]


def test_a_product_with_a_dummy_index():
    assert _terms("Gamma(3,2,-1)*ProjM(-1,1)") == [
        ((1, 0), (Factor("Gamma", (3, 2, -1)), Factor("ProjM", (-1, 1)))),
    ]


def test_float_literals_become_exact_fractions():
    terms = _terms("Metric(1,4)*Metric(2,3) - (Metric(1,3)*Metric(2,4))/2.")
    assert [c for c, _ in terms] == [(1, 0), (Fraction(-1, 2), 0)]


def test_the_imaginary_unit():
    (coeff, _), = _terms("complex(0,1)*P(-1,1)*P(-1,2)/3.")
    assert coeff == (0, Fraction(1, 3))


def test_a_scalar_structure():
    assert _terms("1") == [((1, 0), ())]


def test_coefficient_algebra():
    i = Coefficient(Fraction(0), Fraction(1))
    assert (i * i) == Coefficient(Fraction(-1))
    assert i.conjugate() == Coefficient(Fraction(0), Fraction(-1))
    assert Coefficient(Fraction(1, 2), Fraction(-3)).to_form() == "(1/2-3*i_)"


@pytest.mark.parametrize("text", [
    "cmath.sqrt(2)*Gamma(3,2,1)",   # not a rational coefficient
    "Gamma(3,2,1)/Metric(1,2)",     # division by a tensor
    "Gamma(3,2,1.5)",               # non-integer index
    "Gamma(3,2,",                   # not Python
])
def test_unsupported_input_is_refused(text):
    with pytest.raises(TensorSyntaxError):
        parse_tensor(text)
