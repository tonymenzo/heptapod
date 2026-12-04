"""
# test_rates.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Widths and cross sections against closed forms, in the UFO's own
parameters (tree level, MadGraph's default restriction).

Gamma(t -> b W) also reproduces the 1.4915 GeV MadGraph's sm card
carries, which is that same tree-level formula.
"""

import math

import pytest

from tools.form import FormRunner
from tools.ufoform import SquaredAmplitude
from tools.ufoform.rates import GEV2_TO_PB, cross_section, decay_width


@pytest.fixture(scope="module")
def p(sm):
    return {k: v.real for k, v in sm.numeric_namespace().items()}


def _msq(sm, tmp_path, process, **kw):
    amp = SquaredAmplitude(sm, process, **kw)
    return amp, amp.compute(FormRunner(timeout_sec=300), str(tmp_path)).msq


def test_top_width(form_available, sm, p, tmp_path):
    amp, msq = _msq(sm, tmp_path, "t > b w+")
    width, factors = decay_width(amp, msq)
    mt, mb, mw, g = p["MT"], p["MB"], p["MW"], p["ee"] / p["sw"]
    xb, xw = (mb / mt) ** 2, (mw / mt) ** 2
    lam = math.sqrt(1 + xb**2 + xw**2 - 2 * (xb + xw + xb * xw))
    expected = g**2 / (64 * math.pi) * mt**3 / mw**2 * lam \
        * ((1 - xb) ** 2 + xw * (1 + xb) - 2 * xw**2)
    assert width == pytest.approx(expected, rel=1e-12)
    assert width == pytest.approx(1.4915, abs=5e-5)
    assert (factors.initial_states, factors.identical_factor) == (6, 1)


def test_higgs_to_bottom_pair(form_available, sm, p, tmp_path):
    amp, msq = _msq(sm, tmp_path, "h > b b~")
    beta = math.sqrt(1 - 4 * p["MB"] ** 2 / p["MH"] ** 2)
    expected = 3 * p["MH"] * p["ymb"] ** 2 / (8 * math.pi * p["vev"] ** 2) * beta**3
    assert decay_width(amp, msq)[0] == pytest.approx(expected, rel=1e-12)


def test_z_to_electrons(form_available, sm, p, tmp_path):
    amp, msq = _msq(sm, tmp_path, "z > e+ e-")
    sw, cw, ee = p["sw"], p["cw"], p["ee"]
    cl, cr = ee / (sw * cw) * (-0.5 + sw**2), ee / (sw * cw) * sw**2
    expected = p["MZ"] * (cl**2 + cr**2) / (24 * math.pi)
    assert decay_width(amp, msq)[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("sqrt_s", [10.0, 200.0])
def test_qed_muon_pair_cross_section(form_available, sm, p, tmp_path, sqrt_s):
    amp, msq = _msq(sm, tmp_path, "e+ e- > mu+ mu-", exclude=["Z"])
    alpha = p["ee"] ** 2 / (4 * math.pi)
    expected = 4 * math.pi * alpha**2 / (3 * sqrt_s**2) * GEV2_TO_PB
    assert cross_section(amp, msq, sqrt_s)[0] == pytest.approx(expected, rel=1e-12)


def test_identical_final_state_factor(form_available, sm, tmp_path):
    amp, msq = _msq(sm, tmp_path, "e+ e- > a a")
    _, factors = cross_section(amp, msq, 100.0, cos_min=-0.9, cos_max=0.9)
    assert factors.identical_factor == 2


def test_closed_channels_are_refused(form_available, sm, tmp_path):
    amp, msq = _msq(sm, tmp_path, "e+ e- > z h")
    with pytest.raises(ValueError, match="below threshold"):
        cross_section(amp, msq, 150.0)
    amp, msq = _msq(sm, tmp_path, "z > e+ e-")
    with pytest.raises(ValueError, match="2 -> 2"):
        cross_section(amp, msq, 150.0)
