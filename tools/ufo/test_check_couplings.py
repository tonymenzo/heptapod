"""
# test_check_couplings.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

UFO couplings against expected Feynman rules, on a UFO written on the fly: a
vertex FeynRules split in two by coupling order, a vertex with two Lorentz
structures, overrides, and the tool's inputs.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.ufo.check_couplings import check_couplings  # noqa: E402
from tools.ufo.check_tool import CheckUFOCouplingsTool  # noqa: E402

PARTICLES = '''
from object_library import all_particles, Particle
import parameters as Param

Zp = Particle(pdg_code = 9900032, name = 'Zp', antiname = 'Zp', spin = 3, color = 1,
              mass = Param.MZp, width = Param.WZp, texname = 'Zp', antitexname = 'Zp', charge = 0)
mu__minus__ = Particle(pdg_code = 13, name = 'mu-', antiname = 'mu+', spin = 2, color = 1,
                       mass = Param.ZERO, width = Param.ZERO, texname = 'mu-', antitexname = 'mu+', charge = -1)
mu__plus__ = mu__minus__.anti()
h = Particle(pdg_code = 25, name = 'h', antiname = 'h', spin = 1, color = 1,
             mass = Param.MH, width = Param.WH, texname = 'h', antitexname = 'h', charge = 0)
'''
PARAMETERS = '''
from object_library import all_parameters, Parameter
gX = Parameter(name = 'gX', nature = 'external', type = 'real', value = 0.2,
               texname = 'gX', lhablock = 'NP', lhacode = [ 1 ])
eps = Parameter(name = 'eps', nature = 'external', type = 'real', value = 0.01,
                texname = 'eps', lhablock = 'NP', lhacode = [ 2 ])
MZp = Parameter(name = 'MZp', nature = 'external', type = 'real', value = 500.0,
                texname = 'MZp', lhablock = 'MASS', lhacode = [ 9900032 ])
gL = Parameter(name = 'gL', nature = 'internal', type = 'real', value = 'gX/2.',
               texname = 'gL')
'''
COUPLINGS = '''
from object_library import all_couplings, Coupling
GC_1 = Coupling(name = 'GC_1', value = '-(complex(0,1)*gL)', order = {'NP':1})
GC_2 = Coupling(name = 'GC_2', value = '-(complex(0,1)*eps*gX)/2.', order = {'NP':1,'QED':1})
GC_3 = Coupling(name = 'GC_3', value = 'complex(0,1)*gX*cmath.sqrt(2)', order = {'NP':1})
GC_4 = Coupling(name = 'GC_4', value = '2*complex(0,1)*gX**2*MZp', order = {'NP':2})
'''
VERTICES = '''
from object_library import all_vertices, Vertex
import particles as P
import couplings as C
import lorentz as L
V_1 = Vertex(name = 'V_1', particles = [ P.mu__plus__, P.mu__minus__, P.Zp ], color = [ '1' ],
             lorentz = [ L.FFV2, L.FFV3 ], couplings = {(0,0):C.GC_1,(0,1):C.GC_3})
V_2 = Vertex(name = 'V_2', particles = [ P.mu__plus__, P.mu__minus__, P.Zp ], color = [ '1' ],
             lorentz = [ L.FFV2 ], couplings = {(0,0):C.GC_2})
V_3 = Vertex(name = 'V_3', particles = [ P.Zp, P.Zp, P.h ], color = [ '1' ],
             lorentz = [ L.VVS1 ], couplings = {(0,0):C.GC_4})
'''


@pytest.fixture
def ufo(tmp_path):
    d = tmp_path / "UFO"
    d.mkdir()
    for name, text in (("particles", PARTICLES), ("parameters", PARAMETERS),
                       ("couplings", COUPLINGS), ("vertices", VERTICES)):
        (d / f"{name}.py").write_text(text)
    return d


def _by_label(results):
    return {r["label"]: r for r in results}


def test_split_vertices_are_summed_and_structures_kept_apart(ufo):
    r = _by_label(check_couplings(str(ufo), [
        {"label": "left", "particles": ["Zp", "mu__minus__", "mu__plus__"], "lorentz": "FFV2",
         "expected": "-1j*gX/2*(1 + eps)"},
        {"label": "right", "particles": ["mu__plus__", "Zp", "mu__minus__"], "lorentz": "FFV3",
         "expected": "1j*gX*cmath.sqrt(2)"},
        {"label": "hzz", "particles": ["h", "Zp", "Zp"], "expected": "2j*gX**2*MZp"},
    ]))
    assert [r[k]["status"] for k in ("left", "right", "hzz")] == ["pass"] * 3
    assert r["hzz"]["lorentz"] == "VVS1"


def test_mistakes_show_as_ratios_and_statuses(ufo):
    r = _by_label(check_couplings(str(ufo), [
        {"label": "sign", "particles": ["h", "Zp", "Zp"], "expected": "-2j*gX**2*MZp"},
        {"label": "two structures", "particles": ["Zp", "mu__minus__", "mu__plus__"], "expected": "1j*gX"},
        {"label": "no such vertex", "particles": ["h", "h", "Zp"], "expected": "1"},
        {"label": "no such structure", "particles": ["Zp", "mu__minus__", "mu__plus__"],
         "lorentz": "FFV9", "expected": "1"},
        {"label": "unknown name", "particles": ["h", "Zp", "Zp"], "expected": "gY"},
    ]))
    assert r["sign"]["status"] == "fail" and abs(r["sign"]["ratio"] + 1) < 1e-12
    assert r["two structures"]["status"] == "ambiguous"
    assert r["no such vertex"]["status"] == "missing"
    assert r["no such structure"]["status"] == "no_structure"
    assert r["unknown name"]["status"] == "error"


def test_overrides_reach_internal_parameters(ufo):
    check = [{"particles": ["Zp", "mu__minus__", "mu__plus__"], "lorentz": "FFV2",
              "expected": "-1j*gX/2*(1 + eps)"}]
    assert check_couplings(str(ufo), check, {"gX": 0.7, "eps": 0.3})[0]["status"] == "pass"
    wrong = [{**check[0], "expected": "-1j*0.2/2*(1 + eps)"}]
    assert check_couplings(str(ufo), wrong, {"gX": 0.7})[0]["status"] == "fail"


def test_tool_reads_checks_inline_or_from_a_file(ufo, tmp_path):
    checks = [{"particles": ["h", "Zp", "Zp"], "expected": "2j*gX**2*MZp"}]
    (tmp_path / "expected.json").write_text(json.dumps(checks))
    for given in (json.dumps(checks), "expected.json"):
        out = json.loads(CheckUFOCouplingsTool(base_directory=str(tmp_path)).execute(
            ufo_dir="UFO", checks=given, overrides='{"MZp": 900}'))
        assert out["status"] == "ok" and out["passed"] == out["total"] == 1
        assert out["results"][0]["ufo"] == {"re": 0.0, "im": 2 * 0.2 ** 2 * 900}


def test_undeclared_order_names_are_warned(ufo, tmp_path):
    from tools.ufo.evaluate import order_name_warnings
    checks = json.dumps([{"particles": ["h", "Zp", "Zp"], "expected": "2j*gX**2*MZp"}])
    # No coupling_orders.py: nothing to compare against, no warning.
    assert order_name_warnings(str(ufo)) == []
    (ufo / "coupling_orders.py").write_text(
        "from object_library import all_orders, CouplingOrder\n"
        "NP = CouplingOrder(name = 'NP', expansion_order = 99, hierarchy = 1)\n"
        "QED = CouplingOrder(name = 'QED', expansion_order = 99, hierarchy = 2)\n")
    tool = CheckUFOCouplingsTool(base_directory=str(tmp_path))
    assert "warnings" not in json.loads(tool.execute(ufo_dir="UFO", checks=checks))
    # FeynRules writes order '1' when every parameter of a coupling has
    # InteractionOrder -> {NP, 0}.
    (ufo / "couplings.py").write_text(COUPLINGS + "GC_5 = Coupling(name = 'GC_5', value = 'gL', order = {'1':1})\n")
    (w,) = json.loads(tool.execute(ufo_dir="UFO", checks=checks))["warnings"]
    assert "GC_5" in w and "'1'" in w and "InteractionOrder -> {X, 0}" in w


def test_tool_refuses_bad_inputs(ufo, tmp_path):
    t = CheckUFOCouplingsTool(base_directory=str(tmp_path))
    assert "particles" in t.execute(ufo_dir="UFO", checks='[{"expected": "1"}]')
    assert "escapes" in t.execute(ufo_dir="../elsewhere", checks="[]")


CASCADE = os.path.join(os.path.dirname(__file__), "test_files", "scalar_cascade")


def test_known_answers_on_a_feynrules_ufo():
    """A FeynRules UFO of the SM with a singlet scalar mixing with the Higgs
    and a lighter scalar pair it decays to: the six couplings the cascade
    depends on, and the missing symmetry factor of two for identical scalars."""
    with open(os.path.join(CASCADE, "expected.json")) as fh:
        checks = json.load(fh)
    ufo_dir = os.path.join(CASCADE, "UFO")
    res = check_couplings(ufo_dir, checks, {"aEWM1": 132.507})
    assert [r["status"] for r in res] == ["pass"] * len(checks)
    wrong = [{"particles": ["axl", "axl", "phl"], "expected": "-0.5j*muSa*cth"}]
    out = check_couplings(ufo_dir, wrong, {"aEWM1": 132.507})[0]
    assert out["status"] == "fail"


def run_all_tests() -> bool:
    return pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
