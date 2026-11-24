"""
# test_generic_couplings.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""GeneraliseCouplings: FeynArts' SM with free bosonic couplings, and the
dictionary that gives back the SM."""
import json

import pytest
import sympy as sp

from tools.oneloop.pvexpr import PVExpr


@pytest.fixture(scope="module")
def env(wolframscript, tmp_path_factory):
    return {"base": str(tmp_path_factory.mktemp("generic")), "ws": wolframscript}


def call(tool, env, **kw):
    out = tool(base_directory=env["base"], wolframscript_path=env["ws"], **kw)._run()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise AssertionError(out) from None


@pytest.fixture(scope="module")
def gsm(env):
    from tools.oneloop.generic_couplings import GeneraliseCouplings
    out = call(GeneraliseCouplings, env, model="SM", name="GSM")
    assert out["status"] == "ok", out
    return out


def test_dictionary_holds_the_sm_couplings(gsm):
    from tools.oneloop.generic_couplings import substitution
    by = {c["symbol"]: c for c in gsm["couplings"]}
    sub = substitution(gsm["couplings"])
    assert all(c["vertex"].count("F[") == 0 for c in gsm["couplings"])
    # H W+ W-: the vertex i e M_W/s_W g^{mu nu}, so g = e M_W/s_W
    e, mW, sinW = sp.symbols("e mW sinW")
    assert sp.simplify(sub[sp.Symbol("gS1bV3V3c1")] - e * mW / sinW) == 0
    # the four-W contact keeps its three Lorentz.gen components
    assert {f"gbV3bV3V3V3c{k}" for k in (1, 2, 3)} <= set(by)
    # ghost couplings carry the gauge parameter; Feynman gauge sets it to 1
    h_uu = by["gS1bU3U3c1"]
    assert "GaugeXiW" in h_uu["value"] and "GaugeXi" not in h_uu["value_feynman_gauge"]


def test_dictionary_gives_back_the_sm_amplitude(env, gsm):
    """The Higgs self-energy's ghost loops in the generalised model, with the
    dictionary substituted, equal those of FeynArts' SM."""
    from tools.oneloop import OneLoopAmplitude
    excl = ["F[_]", "V[_]", "S[_]"]
    kw = dict(process="S[1] -> S[1]", invariants={"p1.p1": "pp"}, exclude_particles=excl)
    gen = call(OneLoopAmplitude, env, model=gsm["model"], name="h_ghost_generic", **kw)
    sm = call(OneLoopAmplitude, env, model="SM", name="h_ghost_sm", **kw)
    assert gen["status"] == "ok" and sm["status"] == "ok", (gen, sm)
    g = PVExpr.read(gen["files"]["pvexpr"]).to_sympy()
    s = PVExpr.read(sm["files"]["pvexpr"]).to_sympy()
    assert any(x.name.startswith("g") for x in g.free_symbols)
    from tools.oneloop.generic_couplings import substitution
    sub = substitution(gsm["couplings"])
    assert sp.simplify(sp.expand(g.xreplace(sub) - s)) == 0
