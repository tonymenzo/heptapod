"""
# test_color_factor.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

ComputeColorFactor against textbook color sums.

Every expected value below is a standard result (Ellis-Stirling-Webber
ch. 1 and 7; Peskin-Schroeder 16.3) with TF = 1/2 unless stated, so a
change to the reduction that breaks one breaks a published number.

The dimension trap is pinned separately: FORM's `sum` makes dummies of the
default dimension, 4, and without `Dimension NC;` declared f^abc f^abc
comes out as 64 - 16/NC -- a plausible-looking wrong number, no error.
"""

import json
import re
from fractions import Fraction

import pytest

from tools.algebra import ComputeColorFactor
from tools.algebra.color import ColorSyntaxError, build_program, parse_structure


def _color(tmp_path, **kw) -> dict:
    out = ComputeColorFactor(base_directory=str(tmp_path), **kw)._run()
    assert out.lstrip().startswith("{"), out
    return json.loads(out)


def _exact(out) -> Fraction:
    return Fraction(out["numeric"]["exact"])


# ---------------------------------------------------------------------------
# Fully contracted color sums (FORM needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c1, c2, expected", [
    # q qbar -> gamma*/Z: delta_ij, summed: NC
    ("delta(i,j)", None, Fraction(3)),
    # q qbar -> g (one gluon): TF (NC^2-1)
    ("T(a,i,j)", None, Fraction(4)),
    # g g g vertex squared: f^abc f^abc = NC (NC^2-1)
    ("f(a,b,c)", None, Fraction(24)),
    # d^abc d^abc = (NC^2-4)(NC^2-1)/NC
    ("d(a,b,c)", None, Fraction(40, 3)),
    # q qbar -> g g: t-channel squared, CF^2 NC
    ("T(a,i,k)*T(b,k,j)", None, Fraction(16, 3)),
    # ... and its interference with the u-channel, -CF/2 (= CF(CF - CA/2) NC)
    ("T(a,i,k)*T(b,k,j)", "T(b,i,k)*T(a,k,j)", Fraction(-2, 3)),
    # ... the s-channel squared: CA CF NC
    ("I*f(a,b,c)*T(c,i,j)", None, Fraction(12)),
    # ... and the s-channel against the commutator it equals: also 12
    ("T(a,i,k)*T(b,k,j) - T(b,i,k)*T(a,k,j)", "I*f(a,b,c)*T(c,i,j)", Fraction(12)),
])
def test_textbook_color_sums(form_available, tmp_path, c1, c2, expected):
    out = _color(tmp_path, color_structure=c1, interfere_with=c2)
    assert out["status"] == "ok"
    assert _exact(out) == expected
    assert "warnings" not in out


def test_the_dimension_trap_stays_closed(form_available, tmp_path):
    out = _color(tmp_path, color_structure="f(a,b,c)")
    assert out["color_factor"] == "- NC + NC^3"
    program = build_program(parse_structure("f(a,b,c)"))
    assert "Dimension NC;" in program.code


def test_symbolic_tf_scales_as_it_must(form_available, tmp_path):
    # f is linear in the generator normalisation, so f f is linear in TF:
    # 2 TF NC (NC^2-1).
    out = _color(tmp_path, color_structure="f(a,b,c)", tf="TF")
    assert out["color_factor"] == "- 2*NC*TF + 2*NC^3*TF"
    assert "numeric" not in out


def test_tf_one_convention(form_available, tmp_path):
    # Tr(T^a T^b) = delta^ab doubles the one-gluon sum: NC^2 - 1.
    out = _color(tmp_path, color_structure="T(a,i,j)", tf="1")
    assert _exact(out) == 8


def test_nc_other_than_three(form_available, tmp_path):
    out = _color(tmp_path, color_structure="T(a,i,j)", nc=5)
    assert _exact(out) == 12


# ---------------------------------------------------------------------------
# Open indices (FORM needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c1, expected", [
    # T^a T^a = CF 1
    ("T(a,i,k)*T(a,k,j)", "- 1/2*delta[i,j]*NC^(-1) + 1/2*delta[i,j]*NC"),
    # f^acd f^bcd = CA delta^ab
    ("f(a,c,e)*f(b,c,e)", "delta_adj[a,b]*NC"),
    # Tr(T^a T^b T^c) = TF/2 (d^abc + i f^abc)
    ("T(a,i,j)*T(b,j,k)*T(c,k,i)", "1/4*f[a,b,c]*I + 1/4*d[a,b,c]"),
])
def test_open_structures_reduce_to_invariants(form_available, tmp_path, c1, expected):
    out = _color(tmp_path, color_structure=c1, square=False)
    assert out["color_factor"] == expected
    assert "numeric" not in out


def test_open_result_reports_its_free_indices(form_available, tmp_path):
    out = _color(tmp_path, color_structure="T(a,i,k)*T(a,k,j)", square=False)
    assert out["free_indices"] == {"i": "fundamental", "j": "fundamental"}


# ---------------------------------------------------------------------------
# Validation (no FORM needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, fragment", [
    ("T(a,i)", "takes 3 indices"),
    ("T(i,a,j)*T(a,i,k)", "both"),
    ("T(a,i,j)*T(a,j,k)*T(a,k,i)", "more than twice"),
    ("T(a,i,j) + T(a,i,k)", "different free indices"),
    ("g(a,b)", "Unknown name"),
    ("T(a,i,j) / T(a,j,i)", "Division"),
    ("T(a,i,j) ^ 2", "Unexpected character"),
    ("", "empty"),
])
def test_malformed_structures_are_named(text, fragment):
    with pytest.raises(ColorSyntaxError, match=fragment):
        parse_structure(text)


def test_mismatched_free_indices_between_amplitudes():
    with pytest.raises(ColorSyntaxError, match="different free indices"):
        build_program(parse_structure("T(a,i,j)"), parse_structure("T(b,i,j)"))


def test_conjugation_transposes_generators_and_flips_i():
    program = build_program(parse_structure("I*T(a,i,j)"))
    body = program.code.split("Local C = ", 1)[1].split(";", 1)[0]
    amp, conj = body.split("*(", 1)
    a, i, j = re.search(r"T\((\w+),(\w+),(\w+)\)\*i_", amp).groups()
    assert f"T({a},{j},{i})*(-i_)" in conj


def test_an_error_reaches_the_agent_as_a_message(tmp_path):
    out = ComputeColorFactor(
        base_directory=str(tmp_path), color_structure="T(a,i,j) + T(a,i,k)",
    )._run()
    assert out.startswith("Error: Invalid Color Structure")
    assert "different free indices" in out


def test_bad_tf_is_rejected(tmp_path):
    out = ComputeColorFactor(
        base_directory=str(tmp_path), color_structure="T(a,i,j)", tf="0.5",
    )._run()
    assert out.startswith("Error: Invalid Parameter")
