#!/usr/bin/env python3
"""
# test_nda_identical_two_body.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Two-body NDA widths against the exact Gamma = S g^2 beta / (16 pi M) for
scalar -> scalar scalar, with identical (S = 1/2) and distinct (S = 1) final
states. Regression for a supplied symmetry_factor of 0.5 (the multiplier
convention) being divided by, which put h -> ss at 4x the exact width.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.nda.nda_tool import EstimateDecayWidthNDATool

M_H, M_S, G = 125.0, 30.0, 1.0
BETA = math.sqrt(1.0 - 4.0 * M_S**2 / M_H**2)
# Documented two-body NDA accuracy against exact (phenomaton NDA skill).
LO, HI = 0.72, 1.0 + 1e-6


def _width(final_labels, symmetry_factor=None):
    diagram = {
        "topology": "tree_2body",
        "initial": [{"label": "H", "spin": 0, "mass": M_H}],
        "final": [{"label": lab, "spin": 0, "mass": M_S} for lab in final_labels],
        "vertices": [{"type": "scalar_cubic", "coupling": "ghss"}],
        "couplings": {"ghss": G},
    }
    if symmetry_factor is not None:
        diagram["symmetry_factor"] = symmetry_factor
    tool = EstimateDecayWidthNDATool(
        diagram=diagram, base_directory=tempfile.mkdtemp(),
        include_summary=False, record_finding=False,
    )
    result = json.loads(tool._run())
    assert result["status"] == "ok", result
    return result["width_gev"]


@pytest.mark.parametrize("symmetry_factor", [0.5, 2, None])
def test_h_to_identical_scalars(symmetry_factor):
    """h -> Sz Sz, ghss = 1, m 125/30: the trial call passed symmetry_factor 0.5."""
    exact = G**2 * BETA / (32.0 * math.pi * M_H)        # 6.98e-5 GeV
    ratio = _width(["Sz", "Sz"], symmetry_factor) / exact
    assert LO <= ratio <= HI, ratio


def test_h_to_distinct_scalars():
    exact = G**2 * BETA / (16.0 * math.pi * M_H)
    ratio = _width(["S1", "S2"]) / exact
    assert LO <= ratio <= HI, ratio


def test_symmetry_factor_rejects_nonpositive():
    from tools.nda.simple_diagram import parse_diagram, compute_symmetry_factor
    d = parse_diagram({
        "topology": "tree_2body",
        "initial": [{"label": "H", "spin": 0, "mass": M_H}],
        "final": [{"label": "Sz", "spin": 0, "mass": M_S}] * 2,
        "vertices": [{"type": "scalar_cubic", "coupling": 1.0}],
        "symmetry_factor": 0,
    })
    with pytest.raises(ValueError):
        compute_symmetry_factor(d)
