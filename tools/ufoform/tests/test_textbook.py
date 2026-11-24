"""
# test_textbook.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Squared amplitudes from MadGraph's SM UFO against textbook closed forms.

Each expected value is the spin- and color-SUMMED |M|^2 for massless
particles (Peskin-Schroeder 5.10, 5.105; Ellis-Stirling-Webber table 7.1,
whose averaged forms are multiplied back by the number of initial states).
Together they pin the conventions a translator can get wrong silently:

  - fermion signs between diagrams (Bhabha, Moller's interference terms);
  - the UFO momentum convention: P(mu,n) taken as incoming flips every
    triple-gauge vertex, which g g > g g cannot see (two per diagram) but
    q q~ > g g, g g > q q~ and q g > q g can -- they are off by factors of
    1.4 to 37 with it;
  - the four-gluon vertex's three color structures (g g > g g);
  - polarisation sums with two external gluons.
"""

import pytest

from tools.form import FormRunner
from tools.ufoform.amplitude import SquaredAmplitude
from tools.ufoform.numeric import dot, evaluate, two_body

POINT = two_body(500.0, 0, 0, 0, 0, cos_theta=0.37, phi=0.2)


def _stu(p):
    add = lambda a, b, s=1: tuple(x + s * y for x, y in zip(a, b))
    return (dot(add(p[0], p[1]), add(p[0], p[1])),
            dot(add(p[0], p[2], -1), add(p[0], p[2], -1)),
            dot(add(p[0], p[3], -1), add(p[0], p[3], -1)))


S, T, U = _stu(POINT)

# Summed |M|^2 divided by e^4 (QED) or g_s^4 (QCD).
CASES = [
    ("e+ e- > mu+ mu-", ["Z"], "ee", 8 * (T * T + U * U) / S**2),
    ("e+ e- > e+ e-", ["Z"], "ee",
     8 * ((S * S + U * U) / T**2 + 2 * U * U / (S * T) + (U * U + T * T) / S**2)),
    ("e- e- > e- e-", ["Z"], "ee",
     8 * ((S * S + U * U) / T**2 + 2 * S * S / (T * U) + (S * S + T * T) / U**2)),
    ("e+ e- > a a", [], "ee", 8 * (U / T + T / U)),
    ("u u~ > d d~", ["a", "Z", "W+"], "G", 36 * (4 / 9) * (T * T + U * U) / S**2),
    ("u d > u d", ["a", "Z", "W+"], "G", 36 * (4 / 9) * (S * S + U * U) / T**2),
    ("u u~ > g g", [], "G",
     36 * ((32 / 27) * (T * T + U * U) / (T * U) - (8 / 3) * (T * T + U * U) / S**2)),
    ("g g > u u~", [], "G",
     256 * ((1 / 6) * (T * T + U * U) / (T * U) - (3 / 8) * (T * T + U * U) / S**2)),
    ("u g > u g", [], "G",
     96 * (-(4 / 9) * (S * S + U * U) / (S * U) + (U * U + S * S) / T**2)),
    ("g g > g g", [], "G",
     256 * (9 / 2) * (3 - T * U / S**2 - S * U / T**2 - S * T / U**2)),
]


@pytest.mark.parametrize("process, exclude, coupling, expected", CASES,
                         ids=[c[0] for c in CASES])
def test_textbook_squared_amplitudes(form_available, sm, tmp_path,
                                     process, exclude, coupling, expected):
    amp = SquaredAmplitude(sm, process, exclude=exclude)
    result = amp.compute(FormRunner(timeout_sec=300), str(tmp_path))
    ns = sm.numeric_namespace()
    value = evaluate(result.msq, POINT, ns, incoming=2)
    g4 = ns[coupling].real ** 4
    assert value.imag == pytest.approx(0, abs=1e-12 * abs(value.real))
    assert value.real / g4 == pytest.approx(expected, rel=1e-10)


def test_the_symbolic_form_is_the_textbook_one(form_available, sm, tmp_path):
    amp = SquaredAmplitude(sm, "e+ e- > mu+ mu-", exclude=["Z"])
    result = amp.compute(FormRunner(), str(tmp_path))
    assert result.msq == "8*Den[s,0,0]^2*ee^4*u^2 + 8*Den[s,0,0]^2*ee^4*t^2"


def test_both_programs_are_kept_for_inspection(form_available, sm, tmp_path):
    result = SquaredAmplitude(sm, "u u~ > g g").compute(FormRunner(), str(tmp_path))
    assert result.color_program and result.lorentz_program
    assert result.diagrams == 3 and result.components == 3
    assert sorted(result.descriptions) == ["g(1,2)", "u(1,3)", "u~(2,3)"]
