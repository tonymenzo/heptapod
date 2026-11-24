#!/usr/bin/env python3
"""
# test_nda_massless_vectors.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A massless vector has two helicities. Regression for the raw NDA spin sum
counting 2s+1 = 3 states per photon or gluon, which put a -> gamma gamma at
18x the exact width g^2 m^3 / (64 pi) for L = (g/4) a F Ftilde (9 states
where there are 4).
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.nda.nda_tool import EstimateDecayWidthNDATool  # noqa: E402
from tools.nda.simple_diagram import helicity_states  # noqa: E402

G, M = 1e-5, 30.0  # GeV^-1, GeV
EXACT = G**2 * M**3 / (64 * math.pi)  # identical photons included


def _run(final, vtype="dual-field-strength", color=None, initial=None):
    d = {"topology": "tree_2body",
         "initial": [initial or {"label": "a", "spin": 0, "mass": M}],
         "final": final, "vertices": [{"type": vtype, "coupling": G}], "check_quantum_numbers": False}
    if color is not None:
        d["color_factor"] = color
    r = json.loads(EstimateDecayWidthNDATool(diagram=d, base_directory=tempfile.mkdtemp(),
                                             include_summary=False)._run())
    assert r["status"] == "ok", r
    return r


PHOTON = {"label": "A", "spin": 1, "mass": 0}
GLUON = {"label": "g", "spin": 1, "mass": 0, "color": "8"}


def test_helicity_states():
    assert helicity_states(1, 0) == helicity_states(1, None) == 2
    assert helicity_states(1, 91.2) == 3
    assert helicity_states(2, 0) == 2 and helicity_states(2, 100.0) == 5
    assert helicity_states(0.5, 0) == 2 and helicity_states(0, 0) == 1


@pytest.mark.parametrize("vtype", ["dual-field-strength", "field-strength"])
def test_two_photons_against_exact(vtype):
    r = _run([PHOTON, PHOTON], vtype)
    # Two photons are 2 x 2 states: four times a pair of scalars.
    scalars = _run([{"label": "phi", "spin": 0, "mass": 0}] * 2, vtype)
    assert r["width_gev_nda_raw"] == pytest.approx(4 * scalars["width_gev_nda_raw"], rel=1e-12)
    # Within NDA's order of magnitude of the exact width (raw was 18x).
    assert 0.1 < r["width_gev_nda_raw"] / EXACT < 10
    assert 0.3 < r["width_gev"] / EXACT < 3


def test_two_gluons_carry_the_colour_factor_only():
    photons = _run([PHOTON, PHOTON])
    gluons = _run([GLUON, GLUON], color=8)
    for key in ("width_gev_nda_raw", "width_gev"):
        assert gluons[key] == pytest.approx(8 * photons[key], rel=1e-12)


def test_massive_vectors_keep_three_states():
    heavy = {"label": "Z", "spin": 1, "mass": 1.0}
    r = _run([heavy, heavy])
    scalars = _run([{"label": "phi", "spin": 0, "mass": 1.0}] * 2)
    assert r["width_gev_nda_raw"] == pytest.approx(9 * scalars["width_gev_nda_raw"], rel=1e-12)


def run_all_tests() -> bool:
    return pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
