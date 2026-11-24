#!/usr/bin/env python3
"""
# test_nda_user_labels.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A label that names an SM particle is used as one only when the given spin
and mass fit. Regression (higgs-exotic): h -> s s with s a 30 GeV scalar
failed with "charge not conserved: incoming=0.00, outgoing=-0.67", s having
been read as the strange quark, and "Quantum numbers not defined for h".
"""

import json
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.nda.nda_tool import EstimateDecayWidthNDATool
from tools.nda.particle_database import lookup_particle
from tools.nda.simple_diagram import Particle, parse_diagram


def _run(diagram):
    tool = EstimateDecayWidthNDATool(diagram=diagram, base_directory=tempfile.mkdtemp(),
                                     include_summary=False, record_finding=False)
    return tool._run()


def _h_to(final):
    return {
        "topology": "tree_2body",
        "initial": [{"label": "h", "spin": 0, "mass": 125}],
        "final": final,
        "vertices": [{"type": "scalar_cubic", "coupling": "g"}],
        "couplings": {"g": 1.0},
    }


def test_h_to_s_s_with_s_a_light_scalar_runs_and_notes_the_assumption():
    out = json.loads(_run(_h_to([{"label": "s", "spin": 0, "mass": 30}] * 2)))
    assert out["status"] == "ok", out
    beta = math.sqrt(1 - 4 * 30.0**2 / 125.0**2)
    exact = beta / (32 * math.pi * 125.0)
    assert 0.72 <= out["width_gev"] / exact <= 1.0 + 1e-6
    [note] = out["notes"]
    assert "neutral singlets" in note and "final 0 (s)" in note and "final 1 (s)" in note
    assert "initial 0" not in note   # h with spin 0 and mass 125 is the SM Higgs


def test_a_label_matches_the_database_only_with_its_spin_and_mass():
    assert lookup_particle(Particle(label="s", spin=0.5)).name == "strange quark"
    assert lookup_particle(Particle(label="s", spin=0.0, mass=30.0)) is None
    assert lookup_particle(Particle(label="s", spin=0.5, mass=30.0)) is None
    assert lookup_particle(Particle(label="h", spin=0.0, mass=125.0)).name == "Higgs boson"
    assert lookup_particle(Particle(label="Z", spin=1.0, mass=20.0)) is None   # a dark Z


def test_stated_quantum_numbers_are_used_for_a_user_defined_particle():
    charged = _h_to([{"label": "chi+", "spin": 0, "mass": 30, "charge": 1},
                     {"label": "chi+", "spin": 0, "mass": 30, "charge": 1}])
    out = _run(charged)
    assert "Diagram Validation Failed" in out and "charge not conserved" in out
    paired = _h_to([{"label": "chi+", "spin": 0, "mass": 30, "charge": 1},
                    {"label": "chi-", "spin": 0, "mass": 30, "charge": -1}])
    assert json.loads(_run(paired))["status"] == "ok"


def test_an_sm_label_with_matching_spin_still_checks_conservation():
    d = parse_diagram({
        "topology": "tree_2body",
        "initial": [{"label": "H", "spin": 0, "mass": 125}],
        "final": [{"label": "b", "spin": "1/2", "mass": 4.2}, {"label": "b", "spin": "1/2", "mass": 4.2}],
        "vertices": [{"type": "yukawa", "coupling": 0.02}],
    })
    ok, warnings = d.validate()
    assert not ok and any("charge not conserved" in w for w in warnings)
    assert not d.notes
