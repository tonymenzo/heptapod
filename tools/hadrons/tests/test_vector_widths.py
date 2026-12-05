"""
# test_vector_widths.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of VectorBosonDecaysFromHadronDataTool against facts that hold independently of the
implementation: the closed-form leptonic width, isospin (an isoscalar boson
has no rho contribution), the measured pi+pi- cross section at the rho peak
and R between 1 and 2 GeV, the scaling with the coupling, and the matching of
the data onto perturbative QCD at 2 GeV.
"""
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import vector_widths as vw                       # noqa: E402
from tools.hadrons.vector_widths_tool import VectorBosonDecaysFromHadronDataTool  # noqa: E402

ALPHA = 1 / 137.035999084


def preset(name, g=1.0):
    scale = g * (vw.E_CHARGE if name == "dark_photon" else 1.0)
    return {f: scale * x for f, x in vw.PRESETS[name].items()}


def r_of(width, m, eps=1.0):
    """A width in units of the massless e+e- -> mu+mu- width of a dark photon."""
    return width / ((eps * vw.E_CHARGE) ** 2 * m / (12 * math.pi))


def run(**kw):
    with tempfile.TemporaryDirectory() as d:
        tool = VectorBosonDecaysFromHadronDataTool(base_directory=d, **kw)
        text = tool._run()
        if text.startswith("Error"):
            return {"status": "error", "text": text}
        out = json.loads(text)
        if kw.get("output_path"):
            out["_file"] = json.loads((Path(d) / kw["output_path"]).read_text())
        return out


def test_dark_photon_leptonic_width_is_alpha_eps2_m_over_3():
    m, eps = 1.5, 1e-3
    w = vw.widths(m, preset("dark_photon", eps))
    r = vw.LEPTON_MASS["mu"] ** 2 / m ** 2
    exact = ALPHA * eps ** 2 * m / 3 * (1 + 2 * r) * math.sqrt(1 - 4 * r)
    assert w["channels"]["mu+_mu-"] == pytest.approx(exact, rel=1e-9)


def test_widths_scale_with_the_coupling_squared():
    a = vw.widths(1.0, preset("b_minus_l", 1e-4))
    b = vw.widths(1.0, preset("b_minus_l", 2e-4))
    assert b["total"] == pytest.approx(4 * a["total"], rel=1e-12)


@pytest.mark.parametrize("m", [0.5, 0.775, 1.2, 1.8])
def test_an_isoscalar_boson_has_no_rho_contribution(m):
    w = vw.widths(m, preset("b_minus_l"))
    for ch in ("pi+_pi-", "pi+_pi-_pi+_pi-", "pi+_pi-_pi0_pi0"):
        assert w["channels"][ch] == 0.0
    assert w["components"]["other"]["rho0"] == 0.0


def test_pi_pi_at_the_rho_peak_matches_the_measured_cross_section():
    # sigma(e+e- -> pi+pi-) at the rho peak is about 1.3-1.4 microbarn and
    # sigma(e+e- -> mu+mu-) = 86.85 nb / s[GeV^2] = 145 nb there, so R is 9-10.
    w = vw.widths(0.775, preset("dark_photon"))
    assert 8.0 < r_of(w["channels"]["pi+_pi-"], 0.775) < 11.0


@pytest.mark.parametrize("m", [1.2, 1.5, 1.9])
def test_dark_photon_r_between_1_and_2_gev_is_near_its_measured_value(m):
    w = vw.widths(m, preset("dark_photon"))
    assert 0.8 < r_of(w["hadronic"], m) < 3.0


def test_data_and_perturbative_qcd_agree_at_2_gev():
    below = r_of(vw.widths(1.999, preset("dark_photon"))["hadronic"], 1.999)
    above = r_of(vw.widths(2.001, preset("dark_photon"))["hadronic"], 2.001)
    assert above == pytest.approx(2 * (1 + vw.alpha_s(2.001) / math.pi), rel=1e-9)
    assert abs(above / below - 1) < 0.10


def test_hold_keeps_the_2_gev_curves():
    held = vw.widths(2.5, preset("dark_photon"), above_data="hold")
    edge = vw.widths(2.0, preset("dark_photon"))
    assert r_of(held["hadronic"], 2.5) == pytest.approx(r_of(edge["hadronic"], 2.0), rel=1e-9)
    assert held["light_quark_regime"] == "held at the data edge"


def test_heavy_quarks_wait_for_open_flavour():
    assert vw.widths(3.5, preset("dark_photon"))["channels"]["c_cbar"] == 0.0
    assert vw.widths(4.0, preset("dark_photon"))["channels"]["c_cbar"] > 0.0


def test_axial_light_quark_couplings_are_refused():
    with pytest.raises(ValueError, match="axial"):
        vw.widths(1.0, preset("dark_photon"), axial={"u": 0.1})


def test_alpha_s_runs_from_mz():
    assert vw.alpha_s(vw.MZ_GEV) == pytest.approx(vw.ALPHA_S_MZ)
    assert 0.2 < vw.alpha_s(2.0) < 0.35


def test_tool_reports_r_lifetime_and_data_hashes():
    out = run(model="dark_photon", coupling=1e-3, masses=[0.3, 1.5, 2.5])
    assert out["status"] == "ok"
    rows = out["rows"]
    assert [r["light_quark_regime"] for r in rows] == ["data", "data", "perturbative"]
    for r in rows:
        assert r["ctau_m"] == pytest.approx(vw.HBARC_GEV_M / r["total_width_gev"])
        assert sum(r["branching_fractions"].values()) == pytest.approx(1.0)
    assert 1.2 < rows[1]["R"] < 3.0
    for f in out["sources"]["data"]["files"]:
        path = Path(vw.__file__).parent / f["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == f["sha256"]


def test_custom_couplings_match_the_preset():
    v = {f: x for f, x in vw.PRESETS["b_minus_l"].items()}
    a = run(model="custom", coupling=1e-4, vector_couplings=v, masses=[1.0])
    b = run(model="b_minus_l", coupling=1e-4, masses=[1.0])
    assert a["rows"][0]["total_width_gev"] == pytest.approx(b["rows"][0]["total_width_gev"])


def test_tool_refuses_unknown_fermions_and_writes_its_file():
    bad = run(model="custom", vector_couplings={"top": 1.0}, masses=[1.0])
    assert bad["status"] == "error" and "top" in bad["text"]
    out = run(model="lmu_minus_ltau", coupling=1e-3, masses=[0.5], output_path="w/x.json")
    assert out["_file"]["rows"][0]["branching_fractions"]


def test_slha_blocks_read_back_and_sum_to_one(tmp_path):
    from tools.ufo import read_slha
    out = run(model="dark_photon", coupling=1e-4, masses=[0.775, 1.7], pdg=9900022,
              slha_path="x.slha", output_path="x.json")
    assert out["slha_path"] == "x.slha"
    rows = out["_file"]["rows"]
    with tempfile.TemporaryDirectory() as d:
        tool = VectorBosonDecaysFromHadronDataTool(base_directory=d, model="dark_photon",
                                                   coupling=1e-4, masses=[1.7], pdg=9900022,
                                                   slha_path="x.slha")
        tool._run()
        text = (Path(d) / "x.slha").read_text()
        assert read_slha(str(Path(d) / "x.slha"))[("DECAY", (9900022,))] == \
            pytest.approx(rows[1]["total_width_gev"], rel=1e-8)
    brs = [float(l.split()[0]) for l in text.splitlines()[2:] if l.strip()]
    assert sum(brs) == pytest.approx(1.0, rel=1e-7)
    assert "321      -321" in text and "310       130" in text


def test_slha_needs_the_pdg():
    assert run(model="dark_photon", masses=[1.0], slha_path="x.slha")["status"] == "error"


def test_rows_warn_where_the_calculation_is_incomplete():
    rows = run(model="dark_photon", coupling=1e-4, masses=[0.5, 3.1, 25.0])["rows"]
    assert "warnings" not in rows[0]
    assert "J/psi" in rows[1]["warnings"][0]
    assert "Z" in rows[2]["warnings"][0]
    bl = run(model="b_minus_l", coupling=1e-4, masses=[1.0])["rows"][0]
    assert "rho, omega or phi" in bl["warnings"][0]
