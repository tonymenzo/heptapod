"""
# test_compare_martin.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

CompareWithMartin: the oneloop pipeline (FeynArts + FeynCalc + Package-X)
against MaRTIn (QGRAF + FORM) on FeynRules' SM.fr -- WriteFeynArtsModel writes
both the FeynArts model and the UFO MaRTIn's model is written from. Needs
Mathematica with FeynCalc, FeynRules, packagex_path, MaRTIn and QGRAF.

References:
  [PS]      M.E. Peskin, D.V. Schroeder, sec. 10.? / the QCD quark self-energy in
            Feynman gauge: Sigma = (alpha_s C_F/(4 pi eps)) (-pslash + 4 m).
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1, hep-ph/0503172:
            A_1/2(tau) = 4/3 + 14 tau/45 + O(tau^2), tau = mH^2/(4 mt^2).
"""

import json
from pathlib import Path

import pytest
import sympy as sp

SM_FR = Path(__file__).resolve().parents[2] / "feynrules" / "test_files" / "models" / "SM.fr"
MARTIN_RULES = {"G": "gs", "nc": "3", "MT": "mt", "eex": "e"}


@pytest.fixture(scope="module")
def setup(packagex, martin_paths, tmp_path_factory):
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    ws, px = packagex
    base = str(tmp_path_factory.mktemp("cmp"))
    model = json.loads(WriteFeynArtsModel(base_directory=base, feynrules_path=fr, wolframscript_path=ws,
                                          model_path=str(SM_FR), lagrangian="LSM", load_sm=False,
                                          name="SMFR")._run())
    assert model["status"] == "ok", model.get("lint")
    return {"base": base, "ws": ws, "px": px, "manifest": model["manifest_file"],
            "martin": martin_paths[0], "qgraf": martin_paths[1]}


def compare(setup, **kw):
    from tools.oneloop import CompareWithMartin
    out = CompareWithMartin(base_directory=setup["base"], wolframscript_path=setup["ws"],
                            packagex_path=setup["px"], martin_path=setup["martin"],
                            qgraf_path=setup["qgraf"], **kw)._run()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise AssertionError(out) from None


def amplitude(setup, **kw):
    from tools.oneloop import OneLoopAmplitude
    out = json.loads(OneLoopAmplitude(base_directory=setup["base"], wolframscript_path=setup["ws"],
                                      model=setup["manifest"], **kw)._run())
    assert out["status"] == "ok", out
    return out


@pytest.fixture(scope="module")
def top_self_energy(setup):
    return amplitude(setup, process="t > t", invariants={"p1.p1": "pp"}, amputate_spinors=True,
                     exclude_particles=["S[_]", "U[_]", "V[1|2|3]"], name="tse")


@pytest.mark.parametrize("structure, martin_structure, textbook", [
    ("GSD[p1]*SDF[Col1, Col2]", "MathDirac[UbarSp[ft,su3col,j1,mom,q1],q1,USp[ft,su3col,j1,mom,q1]]",
     "gs^2/(12 Pi^2)"),
    ("SDF[Col1, Col2]", "MathDirac[UbarSp[ft,su3col,j1,mom,q1],USp[ft,su3col,j1,mom,q1]]",
     "-gs^2 mt/(3 Pi^2)"),
])
def test_top_self_energy_uv_pole_both_ways(setup, top_self_energy, structure, martin_structure, textbook):
    """The QCD top self-energy's UV pole, oneloop (amputated Dirac matrix, M = -Sigma)
    against MaRTIn by infrared rearrangement on the UFO of the same SM.fr, run by
    the tool; both equal [PS]'s C_F g^2/(16 pi^2) (pslash - 4m) with C_F = 4/3."""
    out = compare(setup, oneloop=top_self_energy["files"]["pvexpr"], model=setup["manifest"],
                  martin_problem={"incoming": ["ft"], "outgoing": ["ft"], "quantity": "uv",
                                  "qgraf_extra": "true = iprop[fg, 1, 1];"},
                  name="tse", oneloop_structure=structure, martin_structure=martin_structure,
                  rules=MARTIN_RULES, oneloop_rules={"CF": "4/3"})
    assert out["verdict"] == "equal", out
    from tools.oneloop.pvexpr import from_mathematica
    assert sp.simplify(sp.sympify(out["oneloop"]) - from_mathematica(textbook)) == 0


def test_a_wrong_mapping_is_reported(setup, top_self_energy):
    """Four colours on the MaRTIn side: different, with the constant ratio."""
    run = Path(setup["base"]) / "martin_runs" / "tse"
    out = compare(setup, oneloop=top_self_energy["files"]["pvexpr"], martin=str(run),
                  oneloop_structure="SDF[Col1, Col2]",
                  martin_structure="MathDirac[UbarSp[ft,su3col,j1,mom,q1],USp[ft,su3col,j1,mom,q1]]",
                  rules=dict(MARTIN_RULES, nc="4"), oneloop_rules={"CF": "4/3"})
    assert out["verdict"] == "different" and out["ratio"] is not None


def test_h_to_gamma_gamma_heavy_top_limit(setup):
    """h -> gamma gamma through the top loop: Package-X's series in mH to mH^4 against
    MaRTIn's expansion to fourth order in the external momenta -- the g^{mu nu}
    coefficient, A_1/2 -> 4/3 and its first 1/mt^2 correction. The relative
    correction is 7 mH^2/(120 mt^2) = (14 tau/45)/(4/3) [Djouadi]."""
    amp = amplitude(setup, process="H > a a", incoming_momenta=["p"], outgoing_momenta=["k1", "k2"],
                    invariants={"p.p": "mH^2", "p.k1": "mH^2/2", "k1.k1": "0"}, name="hggt",
                    exclude_particles=["S[2|3]", "U[_]", "V[2|3]", "F[1]", "F[2]", "F[4]", "F[3, {1|2}]"])
    out = compare(setup, oneloop=amp["files"]["pvexpr"], model=setup["manifest"], mode="expansion",
                  martin_problem={"incoming": ["fH"], "outgoing": ["fa", "fa"], "quantity": "expansion",
                                  "order": 4, "qgraf_extra": "true = iprop[ft, 1, 3];"}, name="hgg",
                  oneloop_structure="MTD[mu, nu]",
                  martin_structure="pol[fH,mom,q1,in]*eestar[fa,mom,q2,lorentz,mu4]*eestar[fa,mom,q3,lorentz,mu4]",
                  rules=dict(MARTIN_RULES, **{"SPform[q1,q1]": "mH^2", "SPform[q1,q2]": "mH^2/2",
                                              "SPform[q2,q2]": "0"}),
                  oneloop_rules={"yu[3, 3]": "yt"}, series={"variable": "mH", "point": 0, "order": 4})
    assert out["verdict"] == "equal", out
    mH, mt = sp.symbols("mH mt", positive=True)
    series = sp.sympify(out["martin"]).subs({sp.Symbol("mH"): mH, sp.Symbol("mt"): mt})
    lead = series.coeff(mH, 2)
    nxt = series.coeff(mH, 4)
    assert sp.simplify(nxt / lead - sp.Rational(7, 120) / mt ** 2) == 0
