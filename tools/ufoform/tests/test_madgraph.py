"""
# test_madgraph.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Squared amplitudes against MadGraph's own standalone matrix elements.

MadGraph and this translator share nothing but the UFO: MadGraph builds
helicity amplitudes in Fortran, this builds traces in FORM. Each case
compares |M|^2 at MadGraph's phase-space point, with MadGraph's parameter
card, in BOTH gauges -- so every case is also a gauge-invariance check.

What the cases pin, beyond the textbook QED/QCD set:

  - chirality: e+ e- > mu+ mu- through gamma and Z at a generic angle, and
    t > b w+, are sensitive to P_L <-> P_R, i.e. to the UFO leg convention;
  - massive vector polarisation sums and the unitary-gauge propagator
    (e+ e- > w+ w-, u u~ > z z, w+ w- > w+ w-, the last with quartic and
    Higgs exchanges cancelling to ~1e-8 of each diagram);
  - Yukawa and HVV couplings (h > b b~, e+ e- > z h), massive quarks
    (g g > t t~), mixed QCD-electroweak (u d~ > w+ g), and 2 -> 3;
  - widths: s-channel resonances in Den/DenC;
  - the Levi-Civita convention: with widths, e+ e- > mu+ mu- a keeps T-odd
    Eps terms worth ~1e-7 of |M|^2; with the sign of Eps flipped the
    agreement drops from 1e-15 to 2e-7.

MadGraph prints its momenta to 7 digits by default; the reference driver
prints them in full, without which e+ e- > w+ w- disagreed at 4e-4 through
gauge cancellations amplifying the rounding.

Slow (MadGraph generation and compilation per process), so registered
under its own test-runner component.
"""

import math
import re
from collections import Counter

import pytest

from tools.form import FormRunner
from tools.ufoform import Model, SquaredAmplitude
from tools.ufoform import numeric
from tools.ufoform.rates import rate_factors

from .madgraph_reference import madgraph_point

NO_WIDTHS = [
    ("e+ e- > mu+ mu-", 1e-10),
    ("t > b w+", 1e-10),
    ("h > b b~", 1e-10),
    ("e+ e- > w+ w-", 1e-9),
    ("u u~ > z z", 1e-10),
    ("g g > t t~", 1e-10),
    ("e+ e- > z h", 1e-10),
    ("u d~ > w+ g", 1e-10),
    ("w+ w- > w+ w-", 1e-7),
    ("e+ e- > mu+ mu- a", 1e-10),
    # Three gluons on a quark line: the case the color-index naming broke.
    ("u u~ > g g g", 1e-10),
]
WITH_WIDTHS = [
    ("e+ e- > mu+ mu-", 1e-10),
    ("u u~ > e+ e-", 1e-10),
    ("u d~ > e+ ve", 1e-10),
]


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("madgraph")


def _ours_over_madgraph(sm_ufo, ref, process, gauge, workdir, msq_out=None):
    model = Model(sm_ufo, gauge=gauge, param_card=ref.param_card)
    amp = SquaredAmplitude(model, process, minimal_weighted=True)
    result = amp.compute(FormRunner(timeout_sec=1200), str(workdir),
                         stem=re.sub(r"\W+", "_", f"{process}_{gauge}"))
    incoming = sum(e.incoming for e in amp.externals)
    value = numeric.evaluate(result.msq, ref.momenta, model.numeric_namespace(), incoming)
    f = rate_factors(amp)
    if msq_out is not None:
        msq_out.update(msq=result.msq, model=model, incoming=incoming, factors=f)
    return value.real / f.initial_states / f.identical_factor / ref.matrix_element, value


@pytest.mark.parametrize("process, tol", NO_WIDTHS, ids=[p for p, _ in NO_WIDTHS])
def test_matches_madgraph_in_both_gauges(form_available, mg5_dir, sm_ufo, workdir, process, tol):
    ref = madgraph_point(mg5_dir, process, str(workdir))
    for gauge in ("unitary", "feynman"):
        ratio, value = _ours_over_madgraph(sm_ufo, ref, process, gauge, workdir)
        assert ratio == pytest.approx(1, abs=tol), gauge
        assert abs(value.imag) <= 1e-12 * abs(value.real)


@pytest.mark.parametrize("process, tol", WITH_WIDTHS, ids=[p for p, _ in WITH_WIDTHS])
def test_matches_madgraph_with_widths(form_available, mg5_dir, sm_ufo, workdir, process, tol):
    ref = madgraph_point(mg5_dir, process, str(workdir / "widths"), widths=True)
    ratio, _ = _ours_over_madgraph(sm_ufo, ref, process, "unitary", workdir)
    assert ratio == pytest.approx(1, abs=tol)


def test_the_levi_civita_convention(form_available, mg5_dir, sm_ufo, workdir, monkeypatch):
    process = "e+ e- > mu+ mu- a"
    ref = madgraph_point(mg5_dir, process, str(workdir / "eps"), widths=True)
    out = {}
    ratio, _ = _ours_over_madgraph(sm_ufo, ref, process, "unitary", workdir, out)
    assert ratio == pytest.approx(1, abs=1e-12)
    assert "Eps[" in out["msq"]

    def ratio_with(msq):
        v = numeric.evaluate(msq, ref.momenta, out["model"].numeric_namespace(), out["incoming"])
        f = out["factors"]
        return v.real / f.initial_states / f.identical_factor / ref.matrix_element

    # The Eps terms matter at this precision ...
    without = ratio_with(re.sub(r"Eps\[[^\]]*\]", "0", out["msq"]))
    assert abs(without - 1) > 1e-8
    # ... and their sign is what MadGraph says.
    real = numeric._eps
    monkeypatch.setattr(numeric, "_eps", lambda *a: -real(*a))
    assert abs(ratio_with(out["msq"]) - 1) > 1e-8


# Charge-conjugate fermion flow (Denner et al.), against MadGraph in both
# gauges. The leptoquark's [u, e-, S1~] joins two fermions; the MSSM's
# neutralinos and gluino are Majorana. Removing the chain-reversal sign
# moves e+ e- > n1 n1 by 1.7% and u u~ > go go by a factor 4.2; removing
# the C-transform of vertices met against their flow moves the leptoquark's
# e+ e- > u u~ by 57%. n3 has a negative (SLHA) mass. Processes may name
# particles by PDG code: MadGraph calls this UFO's sl1- `el-`.
FLOW_PROCESSES = [
    ("S1_LQ_RR_UFO", "u u~ > s1 s1~", "u u~ > s1 s1~"),
    ("S1_LQ_RR_UFO", "e- u > e- u", "e- u > e- u"),
    ("S1_LQ_RR_UFO", "e+ e- > u u~", "e+ e- > u u~"),
    ("MSSM_SLHA2", "e+ e- > n1 n1", "e+ e- > n1 n1"),
    ("MSSM_SLHA2", "e+ e- > n1 n3", "e+ e- > n1 n3"),
    ("MSSM_SLHA2", "u u~ > go go", "u u~ > go go"),
    ("MSSM_SLHA2", "g g > go go", "g g > go go"),
    ("MSSM_SLHA2", "n2 > n1 e+ e-", "n2 > n1 e+ e-"),
    ("MSSM_SLHA2", "el- > n1 e-", "1000011 > n1 e-"),
]


@pytest.mark.parametrize("model, mg_process, process", FLOW_PROCESSES,
                         ids=[f"{m}:{p}" for m, _, p in FLOW_PROCESSES])
def test_fermion_flow_matches_madgraph(form_available, mg5_dir, workdir, model, mg_process, process):
    from pathlib import Path
    if model == "S1_LQ_RR_UFO":
        ufo = str(Path(__file__).resolve().parents[2] / "mg5" / "test_files" / "models" / model)
        mg_model = ufo
    else:
        ufo, mg_model = str(Path(mg5_dir) / "models" / model), model
    ref = madgraph_point(mg5_dir, mg_process, str(workdir / "flow"), model=mg_model)
    for gauge in ("unitary", "feynman"):
        m = Model(ufo, gauge=gauge, param_card=ref.param_card)
        amp = SquaredAmplitude(m, process, minimal_weighted=True)
        result = amp.compute(FormRunner(timeout_sec=1200), str(workdir),
                             stem=re.sub(r"\W+", "_", f"flow_{model}_{process}_{gauge}"))
        incoming = sum(e.incoming for e in amp.externals)
        value = numeric.evaluate(result.msq, ref.momenta, m.numeric_namespace(), incoming)
        f = rate_factors(amp)
        assert value.real / f.initial_states / f.identical_factor / ref.matrix_element \
            == pytest.approx(1, abs=1e-10), gauge
