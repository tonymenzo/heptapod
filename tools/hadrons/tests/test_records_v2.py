"""
# test_records_v2.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the heptapod-hadronic/2 additions to records.py
(docs/design/hadronic-weak-sector.md):

- the bcl and bsz forms against formulas written here, and the BCL threshold
  property (the series has zero slope in z at z = -1, q2 = t_cut);
- records with components, parameters correlated across components, and
  parameters derived from a constraint between components, with the
  uncertainty of a derived quantity following from the free parameters;
- the check of a /2 record, and that /1 records keep their meaning;
- EvaluateHadronicRecord with and without a component.

The records here are fixtures with made-up numbers, not physics data.
"""
import cmath
import copy
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import records as rec                            # noqa: E402
from tools.hadrons.records_tool import EvaluateHadronicRecordTool   # noqa: E402

T_CUT, T0, POLE = 34.0, 20.0, 5.3                                    # GeV^2, GeV^2, GeV


def z_of(x, tc=T_CUT, t0=T0):
    s, r = cmath.sqrt(tc - x), cmath.sqrt(tc - t0)
    return (s - r) / (s + r)


def x_of(z, tc=T_CUT, t0=T0):
    """The inverse map, for real z in (-1, 1)."""
    return tc - (tc - t0) * ((1 + z) / (1 - z)) ** 2


def bcl_here(a, x, pole=POLE):
    """Bourrely, Caprini, Lellouch, Phys. Rev. D 79 (2009) 013008, written independently."""
    z, n = z_of(x), len(a)
    series = sum(a[k] * (z ** k - (-1) ** (k - n) * k / n * z ** n) for k in range(n))
    return series / (1 - x / pole ** 2)


def bsz_here(a, x, pole=POLE):
    """Bharucha, Straub, Zwicky, JHEP 08 (2016) 098, written independently."""
    dz = z_of(x) - z_of(0.0)
    return sum(a[k] * dz ** k for k in range(len(a))) / (1 - x / pole ** 2)


def params(a):
    return {f"a_{k}": v for k, v in enumerate(a)}


SETTINGS = {"t_cut": T_CUT, "t0": T0, "pole_mass": POLE}
A = [0.42, -0.31, 0.27, -0.12]


# ------------------------------------------------------------------ the forms

@pytest.mark.parametrize("x", [-5.0, 0.0, 3.3, 12.0, 26.4])
def test_bcl_matches_its_formula(x):
    got = rec.evaluate_form("bcl", SETTINGS, params(A), x)
    assert got == pytest.approx(bcl_here(A, x), rel=1e-12)


@pytest.mark.parametrize("x", [-5.0, 0.0, 3.3, 12.0, 26.4])
def test_bsz_matches_its_formula(x):
    got = rec.evaluate_form("bsz", SETTINGS, params(A), x)
    assert got == pytest.approx(bsz_here(A, x), rel=1e-12)


def test_bsz_is_a0_at_zero():
    assert rec.evaluate_form("bsz", SETTINGS, params(A), 0.0) == pytest.approx(A[0], rel=1e-14)


def test_bcl_has_zero_slope_at_threshold():
    """d/dz of the BCL series vanishes at z = -1; the plain series' slope does not."""
    flat = {"t_cut": T_CUT, "t0": T0}                                # no pole: F is the series itself

    def slope(form, z, h=1e-5):
        f = lambda zz: rec.evaluate_form(form, flat, params(A), x_of(zz)).real
        return (f(z + h) - f(z - h)) / (2 * h)

    near = -1 + 1e-3
    assert abs(slope("bcl", near)) < 1e-2 * abs(slope("z_expansion", near))
    assert abs(slope("z_expansion", near)) > 0.1


def test_series_needs_coefficients():
    with pytest.raises(rec.RecordError):
        rec.evaluate_form("bcl", SETTINGS, {}, 1.0)


# ------------------------------------------------------------------ fixtures

CITE = {"id": "fixture", "source": "a test fixture", "locator": {"kind": "section", "value": "none"},
        "quote": "no quote"}


def two_ff_record():
    """f_plus (bcl) and f_zero (z_expansion, its last coefficient fixed by f_plus(0) = f_zero(0)),
    with a correlation between the components."""
    return {
        "format": rec.FORMAT_2, "id": "fixture-p-to-p", "version": "1.0.0", "kind": "meson_meson_ff",
        "process": "B -> pi", "variable": {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": 26.4,
                                           "outside": "refuse"},
        "definition": {"tex": "\\langle \\pi(k)|\\bar u\\gamma^\\mu b|B(p)\\rangle = \\ldots",
                       "conventions": "fixture"},
        "components": {
            "f_plus": {"parametrisation": dict(form="bcl", **SETTINGS),
                       "parameters": {f"a_{k}": {"value": v, "error": 0.02, "cite": "fixture"}
                                      for k, v in enumerate(A[:3])}},
            "f_zero": {"parametrisation": {"form": "z_expansion", "t_cut": T_CUT, "t0": T0},
                       "parameters": {"a_0": {"value": 0.51, "error": 0.03, "cite": "fixture"},
                                      "a_1": {"value": -1.4, "error": 0.2, "cite": "fixture"},
                                      "a_2": {"derived": {"equal_at": {"component": "f_plus", "x": 0.0}},
                                              "cite": "fixture"}}},
        },
        "correlations": {"names": ["f_plus.a_0", "f_zero.a_0"], "matrix": [[1.0, 0.6], [0.6, 1.0]]},
        "citations": [CITE],
    }


def constants_record(factor=2.0):
    return {
        "format": rec.FORMAT_2, "id": "fixture-constants", "version": "1.0.0", "kind": "nucleon_coupling",
        "process": "fixture",
        "components": {
            "a": {"parametrisation": {"form": "constant"},
                  "parameters": {"value": {"value": 0.3, "error": 0.01, "cite": "fixture"}}},
            "b": {"parametrisation": {"form": "constant"},
                  "parameters": {"value": {"derived": {"equal_at": {"component": "a", "x": 0.0,
                                                                     "factor": factor}},
                                           "rationale": "fixture"}}},
        },
        "citations": [CITE],
    }


# ------------------------------------------------------------------ components and derived parameters

def test_derived_parameter_meets_its_constraint():
    r = rec.Record(two_ff_record())
    assert r.components == ["f_plus", "f_zero"]
    assert r.value(0.0, component="f_zero") == pytest.approx(r.value(0.0, component="f_plus"), rel=1e-12)
    assert r.value(10.0, component="f_zero") != pytest.approx(r.value(10.0, component="f_plus"), rel=1e-3)
    assert "f_zero.a_2" not in r.names and "f_zero.a_2" not in r.values
    assert math.isfinite(r.parameter("a_2", component="f_zero"))


def test_derived_uncertainty_follows_the_free_parameters():
    """f_zero(0) is f_plus(0) for every value of the free parameters, so their uncertainties agree."""
    r = rec.Record(two_ff_record())
    up = r.evaluate(0.0, component="f_plus")
    u0 = r.evaluate(0.0, component="f_zero")
    assert u0["value"] == pytest.approx(up["value"], rel=1e-12)
    assert u0["uncertainty"] == pytest.approx(up["uncertainty"], rel=1e-6)
    assert up["uncertainty"] > 0


def test_factor_scales_value_and_uncertainty():
    r = rec.Record(constants_record(factor=2.0))
    a, b = r.evaluate(component="a"), r.evaluate(component="b")
    assert b["value"] == pytest.approx(2.0 * a["value"], rel=1e-12)
    assert b["uncertainty"] == pytest.approx(2.0 * a["uncertainty"], rel=1e-6)


def test_correlation_spans_components():
    """With f_plus.a_0 and f_zero.a_0 correlated, the uncertainty of f_zero at q2 > 0 changes."""
    d = two_ff_record()
    with_corr = rec.Record(d).evaluate(12.0, component="f_zero")["uncertainty"]
    d["correlations"]["matrix"] = [[1.0, 0.0], [0.0, 1.0]]
    without = rec.Record(d).evaluate(12.0, component="f_zero")["uncertainty"]
    assert with_corr != pytest.approx(without, rel=1e-3)


def test_component_is_required_and_must_exist():
    r = rec.Record(two_ff_record())
    with pytest.raises(rec.RecordError):
        r.value(1.0)
    with pytest.raises(rec.RecordError):
        r.value(1.0, component="f_T")
    with pytest.raises(rec.RecordError):
        r.value(30.0, component="f_plus")                          # outside the variable's range


def test_only_linear_parameters_can_be_derived():
    d = constants_record()
    d["components"]["b"] = {"parametrisation": {"form": "slope"},
                            "parameters": {"norm": {"value": 1.0, "error": 0.0, "cite": "fixture"},
                                           "b": {"derived": {"equal_at": {"component": "a", "x": 1.0}},
                                                 "cite": "fixture"}}}
    with pytest.raises(rec.RecordError, match="can be derived"):
        rec.Record(d).value(1.0, component="b")
    assert any("can be derived" in x for x in rec.check(d))


def test_coefficient_absent_at_the_point_is_refused():
    """With t0 = 0, z(0) = 0, so a_1 of a z_expansion does not enter at x = 0."""
    d = constants_record()
    d["components"]["b"] = {"parametrisation": {"form": "z_expansion", "t_cut": T_CUT, "t0": 0.0},
                            "parameters": {"a_0": {"value": 0.3, "error": 0.0, "cite": "fixture"},
                                           "a_1": {"derived": {"equal_at": {"component": "a", "x": 0.0}},
                                                   "cite": "fixture"}}}
    with pytest.raises(rec.RecordError, match="does not enter"):
        rec.Record(d).value(1.0, component="b")


def test_cycle_is_refused():
    d = constants_record()
    d["components"]["a"]["parameters"]["value"] = {"derived": {"equal_at": {"component": "b", "x": 0.0}},
                                                   "cite": "fixture"}
    with pytest.raises(rec.RecordError, match="cycle"):
        rec.Record(d).value(component="a")


# ------------------------------------------------------------------ the check

def test_valid_records_pass():
    assert rec.check(two_ff_record()) == []
    assert rec.check(constants_record()) == []


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(format=rec.FORMAT), "components need format"),
    (lambda d: d.pop("definition"), "needs definition"),
    (lambda d: d["definition"].pop("conventions"), "needs definition"),
    (lambda d: d.update(parametrisation={"form": "constant"}), "no top-level parametrisation"),
    (lambda d: d["correlations"].update(names=["f_plus.a_0", "f_zero.a_2"]), "free parameters"),
    (lambda d: d["correlations"].update(matrix=[[1.0, 0.6], [0.5, 1.0]]), "symmetric"),
    (lambda d: d["components"]["f_zero"]["parameters"]["a_2"]["derived"]["equal_at"].update(component="f_T"),
     "names no component"),
    (lambda d: d["components"]["f_zero"]["parameters"]["a_2"]["derived"]["equal_at"].update(component="f_zero"),
     "its own component"),
    (lambda d: d["components"]["f_zero"]["parameters"]["a_2"].update(value=0.1), "has no value"),
    (lambda d: d["components"]["f_zero"]["parameters"]["a_2"].pop("cite"), "needs cite or rationale"),
    (lambda d: d["components"]["f_plus"]["parametrisation"].update(form="bgl"), "form must be one of"),
])
def test_check_finds_problems(mutate, message):
    d = copy.deepcopy(two_ff_record())
    mutate(d)
    problems = rec.check(d)
    assert any(message in x for x in problems), problems


def test_v1_does_not_take_v2_features():
    d = {"format": rec.FORMAT, "id": "fixture-v1", "version": "1.0.0", "kind": "sm_input", "process": "x",
         "parametrisation": {"form": "constant"},
         "parameters": {"value": {"derived": {"equal_at": {"component": "a"}}, "cite": "fixture"}},
         "citations": [CITE]}
    problems = rec.check(d)
    assert any("kind must be one of" in x for x in problems)
    assert any("need format" in x for x in problems)


def test_v1_records_keep_their_attributes():
    r = rec.load("pi0-tff")
    assert r.components == [] and r.form and isinstance(r.settings, dict)
    assert set(r.values) == set(r.errors) == set(r.names)
    assert r.value(0.0) == r.value(0.0, component=None)


# ------------------------------------------------------------------ the tool

def _write(root: Path, d):
    rd = root / f"{d['id']}@{d['version']}"
    rd.mkdir(parents=True)
    (rd / "entry.json").write_text(json.dumps(d))


def test_tool_evaluates_components(tmp_path, monkeypatch):
    _write(tmp_path, two_ff_record())
    monkeypatch.setattr(rec, "DATA_DIR", tmp_path)
    run = lambda **kw: json.loads(EvaluateHadronicRecordTool(base_directory=str(tmp_path), **kw)._run())
    every = run(record="fixture-p-to-p", points=[0.0, 5.0])
    assert [(v["component"], v["x"]) for v in every["values"]] == [
        ("f_plus", 0.0), ("f_plus", 5.0), ("f_zero", 0.0), ("f_zero", 5.0)]
    assert every["definition"]["conventions"] == "fixture" and "components" in every
    one = run(record="fixture-p-to-p", points=[5.0], component="f_zero")
    assert [v["component"] for v in one["values"]] == ["f_zero"]
    listed = run()["records"]
    assert listed[0]["components"] == ["f_plus", "f_zero"]


def test_tool_refuses_a_component_of_a_v1_record():
    text = EvaluateHadronicRecordTool(base_directory=".", record="pi0-tff", points=[0.0],
                                      component="f_plus")._run()
    assert "no components" in text
