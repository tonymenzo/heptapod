"""
# test_gauge.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Gauge checks pass on MadGraph's SM and fail on copies of it with one gauge
coupling's sign flipped -- by eight to eleven orders of magnitude over the
tolerance, which is the point: the check must separate a broken model from
rounding, not merely notice something.
"""

import re
import shutil

import pytest

from tools.form import FormRunner
from tools.ufoform import Model
from tools.ufoform.gauge import check_gauge_invariance


def _broken(sm_ufo, tmp_path, coupling):
    ufo = tmp_path / f"sm_flipped_{coupling}"
    shutil.copytree(sm_ufo, ufo, ignore=shutil.ignore_patterns("*.pkl", "__pycache__"))
    path = ufo / "couplings.py"
    text = path.read_text()
    flipped = re.sub(rf"({coupling} = Coupling\(name = '{coupling}',\s*value = )'([^']*)'",
                     lambda m: m.group(1) + "'-(" + m.group(2) + ")'", text)
    assert flipped != text
    path.write_text(flipped)
    return str(ufo)


def _check(ufo, process, tmp_path):
    return check_gauge_invariance(Model(ufo), process, FormRunner(timeout_sec=900), str(tmp_path))


@pytest.mark.parametrize("process", ["u u~ > g g", "u d~ > w+ a", "g g > t t~"])
def test_the_standard_model_passes(form_available, sm_ufo, tmp_path, process):
    report = _check(sm_ufo, process, tmp_path)
    assert report.passed, report.ward
    assert max(report.ward.values()) < 1e-5


def test_the_radiation_zero_is_not_a_violation(form_available, sm_ufo, tmp_path):
    """u d~ > w+ a vanishes inside phase space. Normalised point by point,
    rounding there reads as 8e-5; against the mean |M|^2 it is ~1e-6."""
    report = _check(sm_ufo, "u d~ > w+ a", tmp_path)
    assert report.ward[4] < 1e-5


@pytest.mark.parametrize("coupling, process", [
    ("GC_10", "u u~ > g g"),     # triple-gluon vertex
    ("GC_4", "u d~ > w+ a"),     # W-W-photon vertex
])
def test_a_flipped_gauge_coupling_fails(form_available, sm_ufo, tmp_path, coupling, process):
    report = _check(_broken(sm_ufo, tmp_path, coupling), process, tmp_path)
    assert not report.passed
    assert max(report.ward.values()) > 1e2


def test_the_gauge_comparison_runs_where_goldstones_couple(form_available, sm_ufo, tmp_path):
    report = _check(sm_ufo, "t t~ > w+ w-", tmp_path)
    assert report.gauge_difference is not None and report.gauge_difference < 1e-8
    assert report.passed
    assert any("no external massless" in s for s in report.skipped)
