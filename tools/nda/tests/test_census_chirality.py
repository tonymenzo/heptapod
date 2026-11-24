"""Chiral parts of fermion Lorentz structures, gamma5 included."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from tools.nda.census import _numeric, chiral_parts  # noqa: E402


def test_vector_counts_on_both_chiralities():
    assert chiral_parts("Gamma(3,2,1)") == (1, 1)


def test_projectors_select_one_chirality():
    assert chiral_parts("Gamma(3,2,-1)*ProjM(-1,1)") == (1, 0)
    assert chiral_parts("Gamma(3,2,-1)*ProjM(-1,1) - 2*Gamma(3,2,-1)*ProjP(-1,1)") == (1, -2)


def test_gamma5_is_right_minus_left():
    # An axial current gamma^mu gamma5 = gamma^mu (P_R - P_L).
    assert chiral_parts("Gamma(3,2,-1)*Gamma5(-1,1)") == (-1, 1)
    assert chiral_parts("Gamma(3,2,1) - Gamma(3,2,-1)*Gamma5(-1,1)") == (2, 0)


def test_gamma5_is_a_lorentz_object_not_a_number():
    assert _numeric("2*Gamma(3,2,-1)*Gamma5(-1,1)") == 2
