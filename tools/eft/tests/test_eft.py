"""
# test_eft.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the WCxf / SMEFTsim tools against facts that hold independently of
the implementation:

- the U35 -> Warsaw values for a few coefficients, derived by hand from
  SMEFTsim 3.0 (arXiv:2012.11343) eqs. (3.16)-(3.21) and the Warsaw
  operators' symmetries;
- the same map through a second route, wilson's own SMEFTsim_general
  translator and its multiplicity table, filled from the paper's
  Appendix C dictionary (U35 row -> general-model tensor);
- round trips WCxf -> card -> WCxf, card -> WCxf -> card, and basis
  translations there and back;
- the one-loop running of C_G, whose closed form follows from
  dC_G/dln mu = (12 c_A,3 - 3 b_0,3) g_s^2/(16 pi^2) C_G
  (Alonso, Jenkins, Manohar, Trott, arXiv:1312.2014) with
  dg_s/dln mu = -b_0,3 g_s^3/(16 pi^2), c_A,3 = 3, b_0,3 = 11 - 4 n_g/3 = 7:
  C_G(mu)/C_G(Lambda) = (g_s(mu)^2 / g_s(Lambda)^2)^(-15/14);
- the tree-level matching of C_le onto the WET (Jenkins, Manohar, Stoffer,
  arXiv:1709.04486): L^{V,LR}_{ee} and L^{V,LR}_{nu e} equal C_le.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("wilson")

from wilson import wcxf  # noqa: E402

from tools.eft import smeftsim, wcxf_io  # noqa: E402
from tools.eft import (  # noqa: E402
    CompareSMEFTsimCardWCxfTool,
    InspectWCxfTool,
    RunWCxfTool,
    SMEFTsimCardToWCxfTool,
    TranslateWCxfTool,
    WCxfToSMEFTsimCardTool,
    WriteWCxfTool,
)
from tools.ufo.cards import read_slha  # noqa: E402

LAMBDA = 1500.0  # GeV, deliberately not SMEFTsim's 1 TeV default

# Every fermion massive and the CKM matrix on: then all 85 U35 parameters
# are visible and the flavour structures are not accidentally diagonal.
# Values are the UFO's parameters.py defaults (2012.11343 Table 16).
MASSIVE = {"ymdo": 4.67e-3, "ymup": 2.16e-3, "yms": 0.093, "ymc": 1.27,
           "yme": 5.11e-4, "ymm": 0.10566, "ymtau": 1.777,
           "MD": 4.67e-3, "MU": 2.16e-3, "MS": 0.093, "MC": 1.27,
           "Me": 5.11e-4, "MMU": 0.10566, "MTA": 1.777,
           "CKMlambda": 0.2265, "CKMA": 0.79, "CKMrho": 0.141, "CKMeta": 0.357}


def ok(text):
    assert not text.startswith("Error"), text
    out = json.loads(text)
    assert out["status"] == "ok"
    return out


def random_card(seed=1):
    rng = np.random.default_rng(seed)
    return {n: float(x) for n, x in zip(smeftsim.U35_PARAMS,
                                        rng.uniform(-1, 1, len(smeftsim.U35_PARAMS)))}


# --------------------------------------------------------------------------
# The mapping, by hand
# --------------------------------------------------------------------------
def test_hand_values_of_the_u35_map():
    p = smeftsim.sm_inputs()
    c = {"cHl1": 0.3, "cll": 1.0, "cll1": 0.5, "cee": 0.7, "cHbox": -2.0,
         "cuHRe": 2.0, "cuHIm": -1.0, "cHWBtil": 0.4}
    d = smeftsim.card_to_warsaw_up(c, LAMBDA, p)
    L2 = LAMBDA**2
    yt = math.sqrt(2) * p["ymt"] * math.sqrt(math.sqrt(2) * p["Gf"])  # sqrt2 m/vhat
    # Bosonic: C = c / Lambda^2 (eq. (1.10)); cHWBtil is Warsaw phiWtildeB.
    assert d["phiBox"] == pytest.approx(-2.0 / L2)
    assert d["phiWtildeB"] == pytest.approx(0.4 / L2)
    # Class 7: X = delta_pr, one entry per generation.
    for i in "123":
        assert d[f"phil1_{i}{i}"] == pytest.approx(0.3 / L2)
    assert "phil1_12" not in d
    # Q_ll: (cll d_pr d_st + cll1 d_pt d_sr) summed over all indices.
    # O_1111 once from each term; O_1122 = O_2211 so cll counts twice;
    # O_1221 = O_2112 so cll1 counts twice.
    assert d["ll_1111"] == pytest.approx((1.0 + 0.5) / L2)
    assert d["ll_1122"] == pytest.approx(2 * 1.0 / L2)
    assert d["ll_1221"] == pytest.approx(2 * 0.5 / L2)
    # Q_ee: (cee/2)(d_pr d_st + d_pt d_sr) (Table 13); O_ee is Fierz
    # symmetric, so O_1122, O_2211, O_1221, O_2112 are one operator.
    assert d["ee_1111"] == pytest.approx(0.7 / L2)
    assert d["ee_1122"] == pytest.approx(2 * 0.7 / L2)
    # Class 5: X_uH = Y_u^(d), only the top Yukawa with the massless card.
    assert d["uphi_33"] == pytest.approx((2.0 - 1.0j) * yt / L2)
    assert "uphi_22" not in d


def test_u35_map_agrees_with_wilsons_smeftsim_general_route():
    """Fill wilson's SMEFTsim_general basis (the general-model tensors,
    2012.11343 eqs. (3.6)-(3.7), at Lambda = 1 TeV) from the Appendix C
    U35 rows, translate with wilson to Warsaw up, compare."""
    p = smeftsim.sm_inputs(MASSIVE)
    card = random_card(7)
    Y, V = smeftsim.yukawas(p), smeftsim.ckm(p)
    tensors = {}
    for root, op, kind, is_c in smeftsim.U35_MAP:
        re, im = smeftsim._param_names(root, is_c)
        c = card[re] + (1j * card[im] if im else 0)
        sname = "c" + {"phiBox": "Hbox", "phiD": "HDD", "phiWtildeB": "HWBtil"}.get(
            op, op.replace("tilde", "til").replace("phi", "H"))
        tensors[root] = (sname, c * np.asarray(smeftsim._structure(kind, Y, V)))
    # sum structures that share an operator (cll + cll1 -> cll, ...)
    by_op = {}
    for sname, t in tensors.values():
        by_op[sname] = by_op.get(sname, 0) + t
    general = {}
    for name in wcxf.Basis["SMEFT", "SMEFTsim_general"].all_wcs:
        for sname, t in by_op.items():
            for part in ("Re", "Im", ""):
                stem = sname + part
                rest = name[len(stem):]
                if name.startswith(stem) and rest.isdigit() and len(rest) == np.ndim(t):
                    idx = tuple(int(i) - 1 for i in rest)
                    v = complex(t[idx])
                    general[name] = v.imag if part == "Im" else v.real
            if np.ndim(t) == 0 and name == sname:
                general[name] = complex(t).real
    wc = wcxf.WC("SMEFT", "SMEFTsim_general", 1000.0, general)
    route_b = {k: complex(v) for k, v in wc.translate("Warsaw up").dict.items()}
    route_a = smeftsim.card_to_warsaw_up(card, 1000.0, p)
    keys = set(route_a) | set(route_b)
    scale = max(abs(v) for v in route_a.values())
    worst = max(abs(route_a.get(k, 0) - route_b.get(k, 0)) for k in keys)
    assert worst < 1e-10 * scale, worst / scale


# --------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------
def test_card_values_round_trip_through_wcxf_with_all_masses():
    p = smeftsim.sm_inputs(MASSIVE)
    card = random_card(3)
    up = smeftsim.card_to_warsaw_up(card, LAMBDA, p)
    res = smeftsim.warsaw_up_to_card(up, LAMBDA, p)
    assert res["undetermined"] == [] and res["degenerate"] == []
    assert res["residual"]["norm"] < 1e-10
    for k, v in card.items():
        assert res["coefficients"][k] == pytest.approx(v, rel=1e-9, abs=1e-12), k


def test_massless_restriction_reports_what_it_cannot_see():
    p = smeftsim.sm_inputs()  # ymb, ymt only
    up = smeftsim.card_to_warsaw_up({"ceHRe": 1.0, "cquqd1Re": 1.0, "cquqd11Re": 0.5}, LAMBDA, p)
    res = smeftsim.warsaw_up_to_card(up, LAMBDA, p)
    assert "ceHRe" in res["undetermined"] and "clequ3Im" in res["undetermined"]
    assert ["cquqd1Re", "cquqd11Re"] in res["degenerate"]
    # The degenerate pair is fixed in sum and given to the first.
    assert res["coefficients"]["cquqd1Re"] == pytest.approx(1.5)
    assert res["coefficients"]["cquqd11Re"] == 0.0


def test_wcxf_card_wcxf_round_trip(tmp_path):
    """A U(3)^5 symmetric Warsaw set -> card -> Warsaw, all through the tools."""
    p = smeftsim.sm_inputs()
    card = {k: v for k, v in random_card(11).items()}
    up = smeftsim.card_to_warsaw_up(card, LAMBDA, p)
    wc = wcxf.WC("SMEFT", "Warsaw up", 2000.0, wcxf.WC.dict2values(up))
    wcxf_io.dump(wc, str(tmp_path / "in.yaml"))

    out = ok(WCxfToSMEFTsimCardTool(base_directory=str(tmp_path), wcxf_path="in.yaml",
                                    lambda_gev=LAMBDA, output_path="cards/param_card.dat")._run())
    assert out["residual"]["relative"] < 1e-9
    assert out["warnings"] == []
    back = ok(SMEFTsimCardToWCxfTool(base_directory=str(tmp_path), card_path="cards/param_card.dat",
                                     scale_gev=2000.0, output_path="back.json")._run())
    assert back["basis"] == "Warsaw up" and back["lambda_gev"] == LAMBDA
    again = {k: complex(v) for k, v in wcxf_io.load(str(tmp_path / "back.json")).dict.items()}
    assert set(again) == set(up)
    for k, v in up.items():
        assert abs(again[k] - v) <= 1e-9 * abs(v), k
    cmp = ok(CompareSMEFTsimCardWCxfTool(base_directory=str(tmp_path), card_path="cards/param_card.dat",
                                         wcxf_path="in.yaml")._run())
    assert cmp["agree"] and cmp["n_mismatches"] == 0


def test_card_is_complete_and_in_the_ufo_layout(tmp_path):
    path = tmp_path / "c.dat"
    smeftsim.write_card(str(path), {"cHl3": 0.25, "cuHIm": -0.5}, 2000.0)
    card = read_slha(str(path))
    assert len(card) == 118  # every external parameter of the UFO
    assert card[("SMEFTCUTOFF", (1,))] == 2000.0
    assert card[("SMEFT", (22,))] == 0.25        # cHl3
    assert card[("SMEFTCPV", (17,))] == -0.5     # cuHIm
    assert card[("SMINPUTS", (1,))] == pytest.approx(80.387)   # MW: MwScheme
    assert card[("MASS", (23,))] == pytest.approx(91.1876)     # MZ
    assert card[("SMINPUTS", (2,))] == pytest.approx(1.166379e-5)


def test_basis_translation_round_trips(tmp_path):
    rng = np.random.default_rng(5)
    names = ["phiq3_12", "lq1_1123", "qu8_2311", "dphi_23", "uG_31", "ll_1123", "phiBox"]
    vals = {n: {"Re": float(a), "Im": float(b)} if not n.startswith("phiBox") else float(a)
            for n, a, b in zip(names, rng.normal(size=7) * 1e-7, rng.normal(size=7) * 1e-7)}
    ok(WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw", scale_gev=1000.0,
                     values=json.dumps(vals), output_path="w.json")._run())
    ok(TranslateWCxfTool(base_directory=str(tmp_path), wcxf_path="w.json", to_basis="Warsaw up",
                         output_path="wu.json")._run())
    ok(TranslateWCxfTool(base_directory=str(tmp_path), wcxf_path="wu.json", to_basis="Warsaw",
                         output_path="w2.json")._run())
    a = wcxf_io.load(str(tmp_path / "w.json")).dict
    b = wcxf_io.load(str(tmp_path / "w2.json")).dict
    big = max(abs(complex(v)) for v in a.values())
    for k in set(a) | set(b):
        assert abs(complex(a.get(k, 0)) - complex(b.get(k, 0))) < 1e-9 * big, k
    # The quark rotation really acted: Warsaw up differs from Warsaw.
    wu = wcxf_io.load(str(tmp_path / "wu.json")).dict
    assert abs(complex(wu.get("dphi_23", 0)) - complex(a["dphi_23"])) > 1e-3 * big


def test_smeftsim_u35_basis_translates_both_ways(tmp_path):
    vals = {"cHl3": 0.3, "cll1": 0.5, "cuHRe": 0.2, "cHq3": -0.1}
    ok(WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="SMEFTsim_U35", scale_gev=1000.0,
                     values=json.dumps(vals), output_path="u.json")._run())
    out = ok(TranslateWCxfTool(base_directory=str(tmp_path), wcxf_path="u.json", to_basis="Warsaw",
                               output_path="w.json")._run())
    assert out["path"] == ["SMEFTsim_U35", "Warsaw up", "Warsaw"]
    w = wcxf_io.load(str(tmp_path / "w.json")).dict
    # The basis is defined at Lambda = 1 TeV: C = c / (1 TeV)^2.
    assert complex(w["phil3_22"]).real == pytest.approx(0.3e-6)
    back = ok(TranslateWCxfTool(base_directory=str(tmp_path), wcxf_path="w.json", to_basis="SMEFTsim_U35",
                                output_path="u2.json")._run())
    assert back["projection"]["residual"]["norm"] < 1e-9
    u2 = wcxf_io.load(str(tmp_path / "u2.json")).dict
    for k, v in vals.items():
        assert complex(u2[k]).real == pytest.approx(v, rel=1e-9)


def test_projection_reports_a_non_u35_part(tmp_path):
    ok(WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw up", scale_gev=1000.0,
                     values=json.dumps({"phil1_11": 1e-7, "phil1_12": {"Re": 2e-8, "Im": 0.0}}),
                     output_path="w.json")._run())
    out = ok(WCxfToSMEFTsimCardTool(base_directory=str(tmp_path), wcxf_path="w.json",
                                    lambda_gev=1000.0, output_path="c.dat")._run())
    # phil1_11 alone is not delta_pr: the projection is the average over
    # generations, and phil1_12 has no U35 image at all.
    assert out["coefficients"]["cHl1"] == pytest.approx(0.1 / 3)
    assert out["residual"]["relative"] > 0.1
    assert any(r["wcxf"] == "phil1_12" for r in out["residual"]["largest"])
    assert out["warnings"]
    cmp = ok(CompareSMEFTsimCardWCxfTool(base_directory=str(tmp_path), card_path="c.dat",
                                         wcxf_path="w.json")._run())
    assert not cmp["agree"]
    assert any(m["wcxf"] == "phil1_12" for m in cmp["mismatches"])


# --------------------------------------------------------------------------
# Running and matching
# --------------------------------------------------------------------------
def test_cg_runs_with_its_one_loop_anomalous_dimension(tmp_path):
    from wilson.run.smeft.classes import SMEFT

    scale_in, scale_out = 1000.0, 100.0
    ok(WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw", scale_gev=scale_in,
                     values=json.dumps({"G": 1e-6}), output_path="g.json")._run())
    out = ok(RunWCxfTool(base_directory=str(tmp_path), wcxf_path="g.json", scale_out_gev=scale_out,
                         output_path="g100.json")._run())
    assert out["eft_out"] == "SMEFT" and out["warnings"] == []
    ratio = complex(wcxf_io.load(str(tmp_path / "g100.json")).dict["G"]).real / 1e-6

    # g_s at both scales from wilson's own SM running.
    sm = SMEFT(wcxf.WC("SMEFT", "Warsaw", scale_in, {"G": 1e-6}))
    gs_in = abs(sm.C_in["gs"])
    gs_out = abs(sm._rgevolve(scale_out)["gs"])
    b0, ca = 11 - 4 * 3 / 3, 3
    gamma = 12 * ca - 3 * b0                                      # = 15
    expected = (gs_out**2 / gs_in**2) ** (-gamma / (2 * b0))      # ^(-15/14)
    assert ratio == pytest.approx(expected, rel=1e-4)
    # and it is a real effect: about -25 % over a decade
    assert 0.70 < ratio < 0.80


def test_cle_matches_onto_the_wet_at_tree_level(tmp_path):
    mz = 91.1876
    ok(WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw", scale_gev=mz,
                     values=json.dumps({"le_1122": 1e-7}), output_path="le.json")._run())
    out = ok(RunWCxfTool(base_directory=str(tmp_path), wcxf_path="le.json", scale_out_gev=mz,
                         eft_out="WET", output_path="wet.json")._run())
    assert out["basis_out"] == "JMS"
    d = wcxf_io.load(str(tmp_path / "wet.json")).dict
    assert complex(d["VeeLR_1122"]).real == pytest.approx(1e-7, rel=1e-10)
    assert complex(d["VnueLR_1122"]).real == pytest.approx(1e-7, rel=1e-10)


# --------------------------------------------------------------------------
# Inputs and errors
# --------------------------------------------------------------------------
def test_inspect_lists_and_validates(tmp_path):
    cat = ok(InspectWCxfTool(base_directory=str(tmp_path))._run())["catalogue"]
    assert "SMEFTsim_U35" in cat["bases"]["SMEFT"] and "JMS" in cat["bases"]["WET"]
    assert ["SMEFTsim_U35", "Warsaw up"] in cat["translators"]["SMEFT"]
    (tmp_path / "bad.json").write_text(json.dumps(
        {"eft": "SMEFT", "basis": "Warsaw", "scale": 1000, "values": {"phil1_11": 1e-7, "nope_1": 1}}))
    text = InspectWCxfTool(base_directory=str(tmp_path), wcxf_path="bad.json")._run()
    assert text.startswith("Error") and "nope_1" in text
    (tmp_path / "good.json").write_text(json.dumps(
        {"eft": "SMEFT", "basis": "Warsaw", "scale": 1000, "values": {"phil1_11": 1e-7}}))
    out = ok(InspectWCxfTool(base_directory=str(tmp_path), wcxf_path="good.json")._run())
    assert out["valid"] and out["n_nonzero"] == 1 and "SMEFTsim_U35" in out["translatable_to"]


def test_errors_are_reported(tmp_path):
    t = WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw", scale_gev=1000.0,
                      values='{"phiBox": {"Re": 1e-7, "Im": 1e-7}}', output_path="x.json")._run()
    assert t.startswith("Error")  # phiBox is real
    assert not (tmp_path / "x.json").exists()
    t = WriteWCxfTool(base_directory=str(tmp_path), eft="SMEFT", basis="Warsaw", scale_gev=1000.0,
                      values='{"phiBox": 1e-7}', output_path="../escape.json")._run()
    assert t.startswith("Error") and "Access Denied" in t
    (tmp_path / "w.json").write_text(json.dumps(
        {"eft": "SMEFT", "basis": "Warsaw", "scale": 1000, "values": {"phiBox": 1e-7}}))
    t = WCxfToSMEFTsimCardTool(base_directory=str(tmp_path), wcxf_path="w.json", lambda_gev=0.0,
                               output_path="c.dat")._run()
    assert t.startswith("Error") and "lambda_gev" in t
    # An alphaScheme card has 1/alpha in SMINPUTS 1.
    alpha = tmp_path / "alpha.dat"
    smeftsim.write_card(str(alpha), {}, 1000.0)
    alpha.write_text(alpha.read_text().replace(" 8.0387000000e+01 # MW", " 1.2795000000e+02 # aEWM1"))
    t = SMEFTsimCardToWCxfTool(base_directory=str(tmp_path), card_path="alpha.dat", scale_gev=1000.0,
                               output_path="o.json")._run()
    assert t.startswith("Error") and "alphaScheme" in t
    t = SMEFTsimCardToWCxfTool(base_directory=str(tmp_path), card_path="alpha.dat", scale_gev=0.0,
                               output_path="o.json")._run()
    assert t.startswith("Error")
    with pytest.raises(ValueError):
        smeftsim.sm_inputs({"MTOP": 1.0})
