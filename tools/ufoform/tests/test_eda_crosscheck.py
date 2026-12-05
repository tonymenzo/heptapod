"""
# test_eda_crosscheck.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The same rates through heptapod's FeynCalc-based EDA tools.

EDA builds each diagram from abstract vertex types (vector-axial, yukawa);
the UFO's couplings are mapped onto them here by hand:

    Z e e:  i gamma^mu (cL P_L + cR P_R)  ->  gV = (cL+cR)/2, gA = (cL-cR)/2
    H b b:  i y_b / v                     ->  yukawa g = ymb / vev

EDA's propagators carry no width, so the UFO side runs on a card with every
width zeroed. Two independent engines -- FeynCalc in Mathematica and FORM
-- agreeing to 1e-12 on widths and on s-channel photon and Z cross
sections is a check on both. Needs wolframscript.
"""

import json
import os
import shutil

import pytest

from tools.form import FormRunner
from tools.ufoform import Model, SquaredAmplitude
from tools.ufoform.rates import cross_section, decay_width

from .madgraph_reference import zero_widths


@pytest.fixture(scope="module")
def wolframscript():
    from tools.wolfram import resolve_wolframscript
    path = resolve_wolframscript()
    if not (os.path.isfile(path) or shutil.which(path)):
        pytest.skip("wolframscript not available")
    return path


@pytest.fixture(scope="module")
def zero_width_sm(sm_ufo, tmp_path_factory):
    card = tmp_path_factory.mktemp("card") / "param_card.dat"
    shutil.copy(os.path.join(sm_ufo, "restrict_default.dat"), card)
    zero_widths(str(card))
    model = Model(sm_ufo, param_card=str(card))
    return model, {k: v.real for k, v in model.numeric_namespace().items()}


def _fermion(label):
    return {"label": label, "spin": 0.5}


def _ours(model, tmp_path, process, **kw):
    amp = SquaredAmplitude(model, process, **kw)
    return amp, amp.compute(FormRunner(timeout_sec=300), str(tmp_path)).msq


def _z_couplings(p):
    sw, cw, ee = p["sw"], p["cw"], p["ee"]
    cl, cr = ee / (sw * cw) * (-0.5 + sw**2), ee / (sw * cw) * sw**2
    return (cl + cr) / 2, (cl - cr) / 2


def test_z_width(form_available, wolframscript, zero_width_sm, tmp_path):
    from tools.eda.compute_rate_tools import ComputeDecayRate
    model, p = zero_width_sm
    gv, ga = _z_couplings(p)
    amp, msq = _ours(model, tmp_path, "z > e+ e-")
    eda = json.loads(ComputeDecayRate(
        diagram={"topology": "decay_1to2", "initial": [{"label": "Z", "spin": 1}],
                 "final": [_fermion("e"), _fermion("ebar")],
                 "vertices": [{"type": "vector-axial", "coupling": {"gV": "gV", "gA": "gA"}}]},
        values={"gV": gv, "gA": ga, "mZ": p["MZ"], "me": 0.0, "mebar": 0.0},
        assume_real_couplings=True, base_directory=str(tmp_path),
        wolframscript_path=wolframscript)._run())
    assert decay_width(amp, msq)[0] == pytest.approx(eda["width_GeV"], rel=1e-12)


def test_higgs_width(form_available, wolframscript, zero_width_sm, tmp_path):
    from tools.eda.compute_rate_tools import ComputeDecayRate
    model, p = zero_width_sm
    amp, msq = _ours(model, tmp_path, "h > b b~")
    eda = json.loads(ComputeDecayRate(
        diagram={"topology": "decay_1to2", "initial": [{"label": "H", "spin": 0}],
                 "final": [_fermion("b"), _fermion("bbar")],
                 "vertices": [{"type": "yukawa", "coupling": "g"}], "color_factor": 3},
        values={"g": p["ymb"] / p["vev"], "mH": p["MH"], "mb": p["MB"], "mbbar": p["MB"]},
        assume_real_couplings=True, base_directory=str(tmp_path),
        wolframscript_path=wolframscript)._run())
    assert decay_width(amp, msq)[0] == pytest.approx(eda["width_GeV"], rel=1e-12)


@pytest.mark.parametrize("mediator", ["photon", "Z"])
def test_s_channel_cross_sections(form_available, wolframscript, zero_width_sm, tmp_path, mediator):
    from tools.eda.compute_rate_tools import ComputeCrossSection
    model, p = zero_width_sm
    if mediator == "photon":
        exclude = ["Z"]
        vertices = [{"type": "vector", "coupling": "g"}] * 2
        propagator = {"label": "A", "spin": 1, "mass": 0}
        values = {"g": p["ee"]}
    else:
        exclude = ["a"]
        gv, ga = _z_couplings(p)
        vertices = [{"type": "vector-axial", "coupling": {"gV": "gV", "gA": "gA"}}] * 2
        propagator = {"label": "Z", "spin": 1}
        values = {"gV": gv, "gA": ga, "mZ": p["MZ"], "mProp0": p["MZ"]}
    values.update({"mf1": 0.0, "mf1bar": 0.0, "mf2": 0.0, "mf2bar": 0.0})
    amp, msq = _ours(model, tmp_path, "e+ e- > mu+ mu-", exclude=exclude)
    sqrt_s = 250.0
    eda = json.loads(ComputeCrossSection(
        diagram={"topology": "scattering_2to2",
                 "initial": [_fermion("f1"), _fermion("f1bar")],
                 "final": [_fermion("f2"), _fermion("f2bar")],
                 "vertices": vertices, "propagators": [propagator]},
        channel="s", sqrt_s=sqrt_s, values=values, assume_real_couplings=True,
        base_directory=str(tmp_path), wolframscript_path=wolframscript, timeout=600)._run())
    assert cross_section(amp, msq, sqrt_s)[0] == pytest.approx(eda["sigma_pb"], rel=1e-12)
