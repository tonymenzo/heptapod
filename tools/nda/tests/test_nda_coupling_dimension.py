#!/usr/bin/env python3
"""
# test_nda_coupling_dimension.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The raw NDA width counts a dimensionful coupling in its own units. Regression
for a scalar trilinear (coupling in GeV) whose raw estimate used
Gamma ~ lambda^2 M / (16 pi), as though lambda were dimensionless, and came
out at 1.09 for H -> X X with g = 1 GeV where the exact width is 7e-5 GeV.

Every width is a mass: scaling all masses by k and each coupling by k^dim
must scale the raw and improved widths by k, for every vertex type.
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


def _run(diagram, **kw):
    out = EstimateDecayWidthNDATool(diagram=diagram, base_directory=tempfile.mkdtemp(),
                                    include_summary=False, **kw)._run()
    result = json.loads(out)
    assert result["status"] == "ok", out
    return result


def _diagram(topology, mother, finals, vtype, coupling, **vertex):
    return {
        "topology": topology,
        "initial": [{"label": "P", "spin": mother[0], "mass": mother[1]}],
        "final": [{"label": f"X{i}", "spin": s, "mass": m} for i, (s, m) in enumerate(finals)],
        "vertices": [{"type": vtype, "coupling": coupling, **vertex}],
    }


def test_scalar_trilinear_raw_matches_exact():
    # Gamma(H -> X X) = g^2 beta / (32 pi m_H), g in GeV.
    diagram = {"topology": "tree_2body",
               "initial": [{"label": "H", "spin": 0, "mass": 125}],
               "final": [{"label": "X_scalar", "spin": 0, "mass": 30}] * 2,
               "vertices": [{"type": "scalar-3pt", "coupling": 1}]}
    r = _run(diagram, energy_scale=125)
    exact = math.sqrt(1 - 4 * 30**2 / 125**2) / (32 * math.pi * 125)
    assert r["width_gev"] == pytest.approx(exact, rel=1e-6)
    assert r["width_gev_nda_raw"] == pytest.approx(exact, rel=0.3)
    assert r["formula_scaling"] == r"\Gamma \sim \frac{\lambda^2}{16\pi M}"


def test_explicit_dimension_overrides_the_type():
    base = ("tree_2body", (0, 125), [(0, 30), (0, 30)], "scalar-3pt")
    typed = _run(_diagram(*base, 1.0))["width_gev_nda_raw"]
    explicit = _run(_diagram(*base, 1.0, coupling_dimension=1))["width_gev_nda_raw"]
    dimensionless = _run(_diagram(*base, 1.0, coupling_dimension=0))["width_gev_nda_raw"]
    assert typed == pytest.approx(explicit)
    assert dimensionless == pytest.approx(typed * 125**2)


CASES = [
    # (label, topology, mother, finals, type, coupling, coupling mass dimension, formula)
    ("yukawa", "tree_2body", (0, 125), [("1/2", 4.0), ("1/2", 4.0)], "yukawa", 0.02, 0,
     r"\Gamma \sim \frac{y^2 M}{16\pi}"),
    ("gauge", "tree_2body", (1, 91.0), [("1/2", 0.1), ("1/2", 0.1)], "gauge-vector", 0.1, 0,
     r"\Gamma \sim \frac{g^2 M}{16\pi}"),
    ("scalar-3pt", "tree_2body", (0, 125), [(0, 30), (0, 30)], "scalar-3pt", 10.0, 1,
     r"\Gamma \sim \frac{\lambda^2}{16\pi M}"),
    ("field-strength", "tree_2body", (0, 1.0), [(1, 0), (1, 0)], "field-strength", 1e-3, -1,
     r"\Gamma \sim \frac{g^2 M^{3}}{16\pi}"),
    ("scalar-4pt", "tree_3body", (0, 100), [(0, 1), (0, 1), (0, 1)], "scalar-4pt", 1.0, 0,
     r"\Gamma \sim \frac{\lambda^2 M}{64\pi^3}"),
    ("dim6-4fermion", "tree_3body", ("1/2", 0.10566), [("1/2", 0.000511), ("1/2", 0), ("1/2", 0)],
     "dim6-4fermion", 1.1664e-5, -2, r"\Gamma \sim \frac{G_F^2 M^{5}}{64\pi^3}"),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_width_is_a_mass(case):
    _, topology, (s0, m0), finals, vtype, g, dim, formula = case
    k = 3.0
    r1 = _run(_diagram(topology, (s0, m0), finals, vtype, g))
    rk = _run(_diagram(topology, (s0, k * m0), [(s, k * m) for s, m in finals], vtype, g * k**dim))
    assert rk["width_gev_nda_raw"] == pytest.approx(k * r1["width_gev_nda_raw"], rel=1e-9)
    assert rk["width_gev"] == pytest.approx(k * r1["width_gev"], rel=1e-9)
    assert (r1.get("formula_scaling") or r1["formula"]) == formula
    # Raw and improved estimates agree to within the NDA's order of magnitude.
    assert 0.02 < r1["width_gev_nda_raw"] / r1["width_gev"] < 50


def test_muon_decay_raw_estimate():
    # G_F^2 m_mu^5 / (192 pi^3) = 3.0e-19 GeV.
    r = _run(_diagram("tree_3body", ("1/2", 0.10566), [("1/2", 0.000511), ("1/2", 0), ("1/2", 0)],
                      "dim6-4fermion", 1.1664e-5))
    exact = 1.1664e-5**2 * 0.10566**5 / (192 * math.pi**3)
    assert 0.3 < r["width_gev_nda_raw"] / exact < 3


def run_all_tests() -> bool:
    return pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
