"""
# test_verify.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

VerifyResult's comparison and diagnosis, the readable structure notation,
complex point values, and the Lavoura oracle against its own closed forms --
all without Mathematica. The tool end to end is in test_oneloop.py.
"""

import json

import pytest

from tools.oneloop.amplitude import readable_structure, readable_structures
from tools.oneloop.pvexpr import PVEvalError, point_value, point_values
from tools.oneloop.verify import VerifyResult, _claim_value, diagnose


def test_agreement_within_tolerance():
    out = diagnose(1.00001e-9 + 2e-10j, 1e-9 + 2e-10j, 1e-4)
    assert out["verdict"] == "agree" and out["rel_diff"] < 1e-4
    assert diagnose(0j, 0j, 1e-4)["verdict"] == "agree"


@pytest.mark.parametrize("factor, words", [
    (-1, "overall sign"), (2, "factor 2"), (0.5, "factor 1/2"), (4, "factor 4"), (3, "colour factor"),
    (1j, "factor i"),
])
def test_simple_factors_are_named(factor, words):
    v = 3.2e-8 - 1.1e-8j
    out = diagnose(factor * v, v, 1e-6)
    assert out["verdict"] == "disagree" and words in out["diagnosis"][0], out


def test_conjugation_swapped_chiralities_and_diagrams():
    v = 2e-9 + 1e-9j
    assert "complex conjugation" in diagnose(v.conjugate(), v, 1e-6)["diagnosis"][0]
    other = 5e-9 - 3e-9j
    out = diagnose(other, v, 1e-6, alternatives={"the toolkit's sigma_R (L and R swapped)": other})
    assert "L and R swapped" in out["diagnosis"][0]
    d1, d2 = 1.5e-9 + 0.8e-9j, 0.5e-9 + 0.2e-9j
    total = d1 + d2
    parts = [("diagram 1 (loop F, F, B)", d1), ("diagram 2 (loop B, B, F)", d2)]
    assert "diagram 2" in diagnose(d1, total, 1e-6, per_diagram=parts)["diagnosis"][0]
    flipped = diagnose(d1 - d2, total, 1e-6, per_diagram=parts)["diagnosis"]
    assert any("diagram 2 (loop B, B, F) with the wrong sign" in t for t in flipped), flipped
    close = diagnose(1.003 * v, v, 1e-4)["diagnosis"][0]
    assert "close but not equal" in close
    assert "no common pattern" in diagnose(7.7 * v, v, 1e-6)["diagnosis"][0]


def test_claims_are_numbers_or_expressions():
    pt = {"x": 2.0, "y": complex(0.5, -0.25)}
    assert _claim_value("c", 1.5, pt) == 1.5
    assert _claim_value("c", [1.0, -2.0], pt) == complex(1, -2)
    assert _claim_value("c", "1.5e-9+2e-9j", pt) == complex(1.5e-9, 2e-9)
    assert abs(_claim_value("c", "x**2*re(y*conjugate(y))/(16*pi^2)", pt) - 4 * 0.3125 / (16 * 3.141592653589793 ** 2)) < 1e-15
    with pytest.raises(PVEvalError, match="no value for z"):
        _claim_value("c", "x*z", pt)


def test_point_values():
    assert point_values({"a": 1, "b": [0.1, 0.2], "c": "0.3-0.4j", "d": {"re": 1.0, "im": 0.0},
                         "e": "0.5 + 0.25*I"}) == {"a": 1.0, "b": 0.1 + 0.2j, "c": 0.3 - 0.4j, "d": 1.0,
                                                  "e": 0.5 + 0.25j}
    with pytest.raises(PVEvalError):
        point_value("a", "abc")


def test_unknown_quantity_and_empty_claims_are_refused(tmp_path):
    out = VerifyResult(base_directory=str(tmp_path), model={}, quantity="beta", process="x > y",
                       claims={"b": 1}, point={})._run()
    assert "Invalid Input" in out and "RenormaliseMartin" in out
    out = json.loads(VerifyResult(base_directory=str(tmp_path), model="nowhere.manifest.json", quantity="dipole",
                                  process="x > x a", claims={"a": 1}, point={})._run())
    assert out["verdict"] == "cannot_verify" and "no FeynArts model" in out["reason"]


def test_readable_structures():
    """FeynCalc's GA[7] is P_L = (1 - gamma5)/2, a projector, not 1 - gamma5.
    Structures are shown in P_L/P_R notation too."""
    s = ("Spinor[Momentum[k1], 0, 1] . GA[mu] . GA[7] . Spinor[Momentum[p1], 0, 1] Spinor[-Momentum[p2], 0, 1] . "
         "GA[mu] . GA[7] . Spinor[-Momentum[k2], 0, 1] SDF[Col1, Col3] SDF[Col2, Col4]")
    assert readable_structure(s) == ("[ubar(k1) gamma^mu P_L u(p1)] [vbar(p2) gamma^mu P_L v(k2)] "
                                     "delta(c1,c3) delta(c2,c4)")
    g = "Spinor[Momentum[k1, D], ms, 1] . GA[6] . Spinor[Momentum[p1, D], mb, 1]*FVD[p1, mu]*SUNTF[{Glu3}, Col2, Col1]"
    assert readable_structure(g) == "[ubar(k1) P_R u(p1)] p1^mu T^g3_(c2,c1)"
    out = readable_structures({"struct1": s, "struct2": "FVD[k1, mu]*FVD[k2, nu]"})
    assert set(out) == {"struct1", "notation"} and "projectors" in out["notation"]
    assert readable_structure("Spinor[Momentum[k1], 0, 1] . DiracSigma[GA[mu], GA[nu]] . Spinor[Momentum[p1], 0, 1]") is None


def test_lavoura_oracle_exact_integrals_reduce_to_its_closed_forms():
    """The test oracle's exact Feynman-parameter integrals against Lavoura's
    eqs. (20)-(25) at m1 = m2 = 0, and its sigmas likewise."""
    from tools.oneloop.tests import lavoura as lv
    for mF, mB in ((300.0, 700.0), (900.0, 500.0)):
        ex = lv.integrals(0, 0, mF, mB)
        cf = lv.integrals_massless(mF, mB)
        for a, b in zip(ex[0] + ex[1], cf[0] + cf[1]):
            assert abs(complex(a) - complex(b)) < 1e-12 * abs(complex(b))
    args = (0.0, 0.0, 400.0, 650.0, -1.0, 2.0 / 3, 0.3 - 0.1j, 0.2j, -0.5, 0.25)
    for x, y in zip(lv.sigmas(*args), lv.sigmas(*args, exact=False)):
        assert abs(x - y) < 1e-12 * abs(y)


def test_a_model_with_a_failed_lint_cannot_be_verified(tmp_path):
    """Fail closed: a manifest whose WriteFeynArtsModel lint failed (the
    dropped Yukawa vertex) gives no verdict, before any calculation."""
    manifest = tmp_path / "Bad.manifest.json"
    manifest.write_text(json.dumps({"model": {}, "manifest": {}, "lint": {
        "vertices": {"verdict": "failed"}, "interactions": {"verdict": "failed"}, "photon": {"verdict": "ok"}}}))
    out = json.loads(VerifyResult(base_directory=str(tmp_path), model=str(manifest), quantity="dipole",
                                  process="lep- > lep- a", claims={"a": 1e-9}, point={})._run())
    assert out["verdict"] == "cannot_verify" and "lint failed" in out["reason"] and "interactions" in out["reason"]
