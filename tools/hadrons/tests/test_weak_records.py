"""
# test_weak_records.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the weak-sector records of phase 3 (decay constants and Standard
Model inputs, heptapod-hadronic/2), the charged mesons and the tau in
pdg_masses.json, and the leptonic rates of weak.py:

- every record passes records.check (with its sources where they are present);
- every alternative a record names exists, and points back;
- the rates reduce to the Standard Model rates, written here independently, for
  a massless neutrino, and show the helicity behaviour for a massive one;
- each validation entry of a decay-constant record is reproduced within its
  tolerance by the rate and the parent's lifetime from pdg_masses.json.
"""
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import records as rec                            # noqa: E402
from tools.hadrons import weak                                      # noqa: E402

RECORDS = rec.DATA_DIR
VERSION = "1.0.0"
DECAY_CONSTANTS = ["fpi", "fk", "fk-nf21", "fd", "fd-nf21", "fds", "fds-nf21", "fb", "fb-nf21", "fbs",
                   "fbs-nf21", "fbc", "fbc-hpqcd15"]
SM_INPUTS = ["ckm-vud", "ckm-vud-beta", "ckm-vus", "ckm-vus-average", "ckm-vcd", "ckm-vcd-average", "ckm-vcs",
             "ckm-vcs-average", "ckm-vcb", "ckm-vcb-inclusive", "ckm-vcb-exclusive", "ckm-vcb-average",
             "ckm-vub", "ckm-vub-average", "g-fermi", "s-ew"]
ALL = DECAY_CONSTANTS + SM_INPUTS
NEW_MASSES = ["piplus", "kplus", "k0", "k0l", "k0s", "dplus", "d0", "dsplus", "bplus", "b0", "bs0", "bcplus",
              "tau", "dstarplus", "dstar0", "dsstarplus", "kstarplus", "kstarplus-tau", "kstar0", "rhoplus"]


def _entry(rid):
    d = RECORDS / f"{rid}@{VERSION}"
    return json.loads((d / "entry.json").read_text()), d


# ------------------------------------------------------------------ the records

@pytest.mark.parametrize("rid", ALL)
def test_record_passes_check(rid):
    data, d = _entry(rid)
    assert data["format"] == rec.FORMAT_2
    assert rec.check(data, d, require_sources=False) == []
    for a in data["alternatives"]:
        other, _ = _entry(a["id"].split("@")[0])
        assert any(b["id"] == f"{rid}@{VERSION}" for b in other["alternatives"]), (rid, a["id"])


@pytest.mark.parametrize("rid", DECAY_CONSTANTS)
def test_decay_constant_shape(rid):
    data, _ = _entry(rid)
    assert data["kind"] == "decay_constant" and data["unit"] == "GeV"
    assert "130 MeV" in data["definition"]["conventions"]
    r = rec.load(f"{rid}@{VERSION}")
    assert 0.1 < r.values["value"] < 0.5 and 0 < r.errors["value"] < 0.05 * r.values["value"]


def test_ckm_unitarity_rows():
    """The first two rows of the fitted magnitudes are unitary to well within their errors."""
    v = {k: rec.load(f"ckm-{k}").values["value"] for k in ("vud", "vus", "vub", "vcd", "vcs", "vcb")}
    assert v["vud"] ** 2 + v["vus"] ** 2 + v["vub"] ** 2 == pytest.approx(1.0, abs=2e-4)
    assert v["vcd"] ** 2 + v["vcs"] ** 2 + v["vcb"] ** 2 == pytest.approx(1.0, abs=2e-4)


def test_new_masses():
    m = weak.masses()
    for key in NEW_MASSES:
        v = m[key]
        assert v.get("mass_gev") or v.get("lifetime_s"), key
        if v.get("lifetime_s"):
            assert v["width_gev"] == pytest.approx(weak.HBAR_GEV_S / v["lifetime_s"], rel=1e-10)
    assert m["tau"]["mass_gev"] == pytest.approx(1.77693, rel=1e-6)


# ------------------------------------------------------------------ the rates

def _sm_leptonic(f, v, g, mp, ml):
    return g * g * f * f * v * v * mp * ml * ml * (1 - ml * ml / (mp * mp)) ** 2 / (8 * math.pi)


def _sm_tau(f, v, g, mt, mp):
    return g * g * f * f * v * v * mt ** 3 * (1 - mp * mp / (mt * mt)) ** 2 / (16 * math.pi)


@pytest.mark.parametrize("parent", sorted(weak.PARENTS))
@pytest.mark.parametrize("lepton", ["e", "mu", "tau"])
def test_massless_limit_is_the_standard_model(parent, lepton):
    m = weak.masses()
    mp, ml = m[parent]["mass_gev"], m[lepton]["mass_gev"]
    fid, vid = weak.PARENTS[parent]
    f, v, g = (rec.load(x).values["value"] for x in (fid, vid, "g-fermi"))
    got = weak.leptonic_width(parent, lepton)
    if ml >= mp:
        assert got["closed"] and got["width_gev"] == 0.0
    else:
        assert got["width_gev"] == pytest.approx(_sm_leptonic(f, v, g, mp, ml), rel=1e-12)


@pytest.mark.parametrize("meson", ["piplus", "kplus"])
def test_tau_massless_limit(meson):
    m = weak.masses()
    fid, vid = weak.PARENTS[meson]
    f, v, g = (rec.load(x).values["value"] for x in (fid, vid, "g-fermi"))
    got = weak.tau_to_meson_width(meson)["width_gev"]
    assert got == pytest.approx(_sm_tau(f, v, g, m["tau"]["mass_gev"], m[meson]["mass_gev"]), rel=1e-12)


def test_heavy_lepton_lifts_helicity_suppression():
    """For an electron, a massive N removes the m_e^2 suppression: at m_N = 0.3 m_K the
    rate is of order y_N^2 (1 - y_N^2)^2 times the unsuppressed scale, not y_e^2."""
    mk = weak.masses()["kplus"]["mass_gev"]
    sm = weak.leptonic_width("kplus", "e")["width_gev"]
    heavy = weak.leptonic_width("kplus", "e", m_n=0.3 * mk, u2=1.0)["width_gev"]
    ye2, yn2 = (weak.masses()["e"]["mass_gev"] / mk) ** 2, 0.09
    assert heavy / sm == pytest.approx(yn2 * (1 - yn2) ** 2 / (ye2 * (1 - ye2) ** 2), rel=1e-3)
    assert weak.leptonic_width("kplus", "mu", m_n=0.5, u2=1e-6)["closed"]


def test_mixing_scales_the_rate():
    a = weak.leptonic_width("dsplus", "mu", m_n=0.5, u2=1.0)["width_gev"]
    b = weak.leptonic_width("dsplus", "mu", m_n=0.5, u2=1e-7)["width_gev"]
    assert b == pytest.approx(1e-7 * a, rel=1e-12)


def test_results_name_their_records():
    out = weak.leptonic_width("piplus", "mu", s_ew=True)
    assert out["records"] == ["fpi@1.0.0", "ckm-vud@1.0.0", "g-fermi@1.0.0", "s-ew@1.0.0"]
    assert "not included" in out["corrections"]
    alt = weak.leptonic_width("piplus", "mu", ckm="ckm-vud-beta")
    assert "ckm-vud-beta@1.0.0" in alt["records"]


# ------------------------------------------------------------------ the validation

# Each validation entry: how the measured branching fraction is predicted. The CKM inputs
# are those the entry names (an independent determination where the entry says so).
PREDICT = {
    "BR(pi+ -> mu+ nu_mu)": lambda: weak.leptonic_width("piplus", "mu", ckm="ckm-vud-beta", s_ew=True),
    "BR(tau- -> pi- nu_tau)": lambda: weak.tau_to_meson_width("piplus", ckm="ckm-vud-beta", s_ew=True),
    "BR(K+ -> mu+ nu_mu)": lambda: weak.leptonic_width("kplus", "mu", ckm="ckm-vus-average", s_ew=True),
    "BR(tau- -> K- nu_tau)": lambda: weak.tau_to_meson_width("kplus", ckm="ckm-vus-average", s_ew=True),
    "BR(D+ -> mu+ nu_mu)": lambda: weak.leptonic_width("dplus", "mu", s_ew=True),
    "BR(D_s+ -> mu+ nu_mu)": lambda: weak.leptonic_width("dsplus", "mu", s_ew=True),
    "BR(D_s+ -> tau+ nu_tau)": lambda: weak.leptonic_width("dsplus", "tau", s_ew=True),
    "BR(B+ -> tau+ nu_tau)": lambda: weak.leptonic_width("bplus", "tau", s_ew=True),
}


def _validation_cases():
    out = []
    for rid in DECAY_CONSTANTS:
        data, _ = _entry(rid)
        for i, v in enumerate(data.get("validation", [])):
            out.append(pytest.param(rid, i, id=f"{rid}-{i}"))
    return out


@pytest.mark.parametrize("rid, i", _validation_cases())
def test_validation(rid, i):
    data, _ = _entry(rid)
    v = data["validation"][i]
    assert v["kind"] in ("independent", "consistency")
    predicted = PREDICT[v["quantity"]]()["branching_fraction"]
    assert predicted / v["value"] - 1 == pytest.approx(0.0, abs=v["tolerance"]), (v["quantity"], predicted, v["value"])


def test_every_check_has_a_prediction():
    names = {data["validation"][i]["quantity"]
             for rid in DECAY_CONSTANTS for data in [_entry(rid)[0]] for i in range(len(data["validation"]))}
    assert names == set(PREDICT)


# ------------------------------------------------------------------ semileptonic form factors

FORM_FACTORS = ["kpi-ff", "dk-ff", "bpi-ff", "bsk-ff", "bd-ff", "bsds-ff"]


@pytest.mark.parametrize("rid", FORM_FACTORS)
def test_form_factor_record(rid):
    data, d = _entry(rid)
    assert data["kind"] == "meson_meson_ff" and rec.check(data, d, require_sources=False) == []
    r = rec.load(f"{rid}@{VERSION}")
    assert r.components == ["f_plus", "f_zero"]
    assert r.value(0.0, component="f_zero") == pytest.approx(r.value(0.0, component="f_plus"), rel=1e-12)
    top = data["variable"]["max"]
    for q2 in (0.0, 0.5 * top, top):
        for c in r.components:
            assert 0 < r.value(q2, component=c).real < 10
    # f_+ rises towards the vector pole, and is larger than f_0 at the endpoint
    assert r.value(top, component="f_plus").real > r.value(0.0, component="f_plus").real
    assert r.value(top, component="f_plus").real > r.value(top, component="f_zero").real


def test_d_to_k_reproduces_the_flag_average():
    """FLAG's D -> K fit gives f_+(0) consistent with its own f_+(0) average, 0.7430(27) (Eq. 138)."""
    out = rec.load("dk-ff").evaluate(0.0, component="f_plus")
    assert out["value"] == pytest.approx(0.7430, abs=out["uncertainty"])


def test_kl3_dispersive_against_its_formula():
    r = rec.load("kpi-ff")
    s = r._components["f_plus"].settings
    mk, mpi = s["m_K"], s["m_pi"]
    p = {k: r.parameter(k, component="f_plus") for k in ("norm", "Lambda_plus", "H_1", "H_2")}
    z = {k: r.parameter(k, component="f_zero") for k in ("norm", "lnC", "d", "D", "k")}
    for t in (0.01, 0.05, 0.1):
        x = t / (mk - mpi) ** 2
        fp = p["norm"] * math.exp(t / mpi ** 2 * (p["Lambda_plus"] + p["H_1"] * x + p["H_2"] * x * x))
        g = x * z["D"] + (1 - x) * z["d"] + x * (1 - x) * z["k"]
        f0 = z["norm"] * math.exp(t / (mk * mk - mpi * mpi) * (z["lnC"] - g))
        assert r.value(t, component="f_plus").real == pytest.approx(fp, rel=1e-12)
        assert r.value(t, component="f_zero").real == pytest.approx(f0, rel=1e-12)


def test_semileptonic_integral_against_a_fine_grid():
    """The Simpson integral of FLAG's dGamma/dq^2 against a 20000-point trapezoid written here."""
    m = weak.masses()
    r = rec.load("dk-ff")
    mp, md, ml = m["d0"]["mass_gev"], m["kplus"]["mass_gev"], m["mu"]["mass_gev"]
    g, v = rec.load("g-fermi").values["value"], rec.load("ckm-vcs").values["value"]
    lo, hi, n = ml * ml, (mp - md) ** 2, 20000

    def f(q2):
        p = math.sqrt(max(weak.kallen(mp * mp, md * md, q2), 0)) / (2 * mp)
        return (g * g * v * v / (24 * math.pi ** 3) * (1 - ml * ml / q2) ** 2
                * ((1 + ml * ml / (2 * q2)) * p ** 3 * abs(r.value(q2, component="f_plus")) ** 2
                   + 3 * ml * ml / (8 * q2) * p * (mp * mp - md * md) ** 2 / (mp * mp)
                   * abs(r.value(q2, component="f_zero")) ** 2))
    h = (hi - lo) / n
    trap = h * (0.5 * f(lo) + 0.5 * f(hi) + sum(f(lo + k * h) for k in range(1, n)))
    assert weak.semileptonic_width("d0-k", "mu")["width_gev"] == pytest.approx(trap, rel=1e-5)


def test_lepton_mass_and_endpoint():
    e = weak.semileptonic_width("d0-k", "e")["width_gev"]
    mu = weak.semileptonic_width("d0-k", "mu")["width_gev"]
    assert 0.9 < mu / e < 1.0                                   # the muon mass suppresses the rate a little
    out = weak.semileptonic_width("bs-k", "mu")
    assert "q2_max_note" in out                                 # PDG masses reach beyond FLAG's own endpoint


PREDICT_FF = {
    "BR(K0L -> pi+- e-+ nu_e)": lambda: weak.semileptonic_width("k0-pi", "e", ckm="ckm-vus-average", s_ew=True),
    "BR(D0 -> K- e+ nu_e)": lambda: weak.semileptonic_width("d0-k", "e", s_ew=True),
    "BR(B0 -> pi- l+ nu_l)": lambda: weak.semileptonic_width("b0-pi", "e", s_ew=True),
    "BR(B0 -> D- l+ nu_l)": lambda: weak.semileptonic_width("b0-d", "e", ckm="ckm-vcb-exclusive", s_ew=True),
}


def _ff_cases():
    return [pytest.param(rid, i, id=f"{rid}-{i}") for rid in FORM_FACTORS
            for i in range(len(_entry(rid)[0].get("validation", [])))]


@pytest.mark.parametrize("rid, i", _ff_cases())
def test_ff_validation(rid, i):
    v = _entry(rid)[0]["validation"][i]
    predicted = PREDICT_FF[v["quantity"]]()["branching_fraction"]
    assert predicted / v["value"] - 1 == pytest.approx(0.0, abs=v["tolerance"]), (v["quantity"], predicted, v["value"])


def test_every_ff_check_has_a_prediction():
    names = {_entry(rid)[0]["validation"][i]["quantity"] for rid, i in
             [(p.values[0], p.values[1]) for p in _ff_cases()]}
    assert names == set(PREDICT_FF)


def test_b_to_dstar_record():
    data, d = _entry("bdstar-ff")
    assert rec.check(data, d, require_sources=False) == []
    r = rec.load("bdstar-ff")
    assert r.components == ["V", "A0", "A1", "A12"]
    m = weak.masses()
    mb, mv = m["b0"]["mass_gev"], m["dstarplus"]["mass_gev"]
    assert r.value(0.0, component="A12").real == pytest.approx(
        (mb * mb - mv * mv) / (8 * mb * mv) * r.value(0.0, component="A0").real, rel=1e-8)
    # the correlation matrix is a correlation matrix: symmetric, unit diagonal, positive definite
    n = len(r.names)
    c = r.corr
    assert all(abs(c[i][j] - c[j][i]) < 1e-12 for i in range(n) for j in range(n))
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = c[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                assert s > 0
                chol[i][i] = math.sqrt(s)
            else:
                chol[i][j] = s / chol[j][j]


# ------------------------------------------------------------------ the tool

def _tool(**kw):
    from tools.hadrons.weak_tool import WeakMesonDecaysTool
    text = WeakMesonDecaysTool(base_directory=str(REPO_ROOT), **kw)._run()
    return json.loads(text) if text.lstrip().startswith("{") else {"error": text}


def test_tool_matches_the_module():
    out = _tool(mode="leptonic", parents=["dsplus"], leptons=["mu", "tau"], s_ew=True)
    assert out["status"] == "ok" and "Eq. (A.11)" in out["formula"]
    direct = weak.leptonic_width("dsplus", "tau", s_ew=True)
    assert out["rows"][1]["width_gev"] == pytest.approx(direct["width_gev"], rel=1e-12)
    assert set(out["records_used"]) == {"fds@1.0.0", "ckm-vcs@1.0.0", "g-fermi@1.0.0", "s-ew@1.0.0"}


def test_tool_modes_and_refusals():
    assert _tool(mode="tau", parents=["kplus"], ckm="ckm-vus-average")["rows"][0]["branching_fraction"] > 0
    semi = _tool(mode="semileptonic", parents=["d0-k"], leptons=["e"])
    assert semi["rows"][0]["records"][0] == "dk-ff@1.0.0"
    assert "error" in _tool(mode="semileptonic", parents=["d0-k"], m_n=0.1)
    assert "error" in _tool(mode="hadronic")
    assert "error" in _tool(mode="leptonic", parents=["etaplus"])
