"""
# test_fermion_flow.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The fermion-flow conventions of the package README, one at a time.
The physics checks are in test_madgraph and test_decays; these pin the
rules themselves so a change to one is seen as that change.
"""

import pytest

from tools.ufoform.amplitude import ChainTerm, SquaredAmplitude, _c_element, _c_transform
from tools.ufoform.numeric import _den


def test_c_transform_reverses_and_signs_gamma_matrices():
    tokens = (("g", "mu"), ("PL",), ("slash", "p"), ("g5",))
    sign, out = _c_transform(tokens)
    # Two gamma matrices (one slashed): sign +; order reversed; P_L, g5 kept.
    assert sign == 1 and out == (("g5",), ("slash", "p"), ("PL",), ("g", "mu"))
    assert _c_transform((("g", "mu"),))[0] == -1
    assert _c_transform((("PL",), ("g5",)))[0] == 1


def test_c_transform_of_a_propagator_is_the_reversed_propagator():
    """C S(k)^T C^-1 = S(-k): the slashed term flips, the mass term does not."""
    prop = [ChainTerm("i_*D", "(-i_)*D", (("slash", "k"),)), ChainTerm("i_*m*D", "(-i_)*m*D")]
    flipped = _c_element(prop)
    assert flipped[0].scalar == "-(i_*D)" and flipped[1].scalar == "i_*m*D"


@pytest.mark.parametrize("role, incoming, sign", [
    ("row", False, ""),    # outgoing at the flow's exit: u-bar, u u-bar = p + m
    ("row", True, "-"),    # incoming at the exit: v-bar, v v-bar = p - m
    ("col", True, ""),     # incoming at the entry: u
    ("col", False, "-"),   # outgoing at the entry: v
])
def test_spin_sums_depend_only_on_the_place_on_the_flow(sm, role, incoming, sign):
    process = "t t~ > g g" if incoming else "g g > t t~"
    amp = SquaredAmplitude(sm, process)
    label = 1 if incoming else 3
    mass_term = amp._projector(label, role)[1]
    assert mass_term.scalar == f"{sign}MT"


def test_signed_masses_enter_the_width_term_as_absolute_values():
    assert _den(100.0, -10.0, 1.0) == _den(100.0, 10.0, 1.0)


def test_particles_by_pdg_code(sm):
    assert sm.particle("11").name == "e-" and sm.particle("-11").name == "e+"
    assert sm.particle("6").name == "t"
