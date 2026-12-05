"""
# test_bremsstrahlung.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the proton form-factor records and the proton-bremsstrahlung flux.

Published curves are read from the figure files saved with the record
proton-f1-timelike-vmd@1.0.0: the figures are vector PDFs, so each curve is
the drawn path itself (its points mapped to data through the axis tick marks
in the same file), not a reading by eye.
"""
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import bremsstrahlung as br                      # noqa: E402
from tools.hadrons import records as rec                            # noqa: E402

RECORDS = ["proton-ge-spacelike@1.0.0", "proton-gm-spacelike@1.0.0",
           "proton-ge-spacelike-borah2020@1.0.0", "proton-gm-spacelike-borah2020@1.0.0",
           "proton-f1-timelike-vmd@1.0.0"]
TL_DIR = rec.DATA_DIR.parent / "sources" / "arxiv"          # figures beside the cited TeX


def _need(path):
    """A paper's file is not in the repository: skip unless `python scripts/citations.py fetch` got it."""
    if not Path(path).is_file():
        pytest.skip(f"{Path(path).name} is not fetched (python scripts/citations.py fetch)")
HBARC_GEV_FM = rec.HBARC_GEV_FM
WORK = Path(__file__).resolve().parent / "test_files_brem"


def _validation(ref, test_name):
    d = rec.load(ref).data
    return [v for v in d["validation"] if v["test"].endswith("::" + test_name)]


# ------------------------------------------------------------------ figure reading

def _curve(pdf, color, dashed, min_items=5):
    """Points (page coordinates) of the stroked path of this colour and dash."""
    fitz = pytest.importorskip("fitz")
    page = fitz.open(str(pdf))[0]
    for d in page.get_drawings():
        col = d.get("color")
        has_dash = bool(d.get("dashes")) and d.get("dashes") not in ("[] 0",)
        if d["type"] == "s" and col and tuple(round(c, 3) for c in col) == color \
                and len(d["items"]) >= min_items and has_dash == dashed:
            pts = []
            for it in d["items"]:
                pts += [it[1], it[-1]]
            return sorted({(p.x, p.y) for p in pts})
    raise AssertionError(f"no curve of colour {color} in {pdf}")


def _ticks(pdf, axis, min_width=0.79):
    """Major tick positions: x of the bottom-axis ticks, or y of the left-axis ticks."""
    fitz = pytest.importorskip("fitz")
    page = fitz.open(str(pdf))[0]
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("width") is None or d.get("width") < min_width:
            continue
        if axis == "x" and abs(r.x0 - r.x1) < 0.01 and 3.0 < r.y1 - r.y0 < 4.5 and r.y0 > 240:
            out.append(r.x0)
        if axis == "y" and abs(r.y0 - r.y1) < 0.01 and 3.0 < r.x1 - r.x0 < 4.5 and r.x0 < 60:
            out.append(r.y0)
    return sorted(set(round(v, 2) for v in out))


# ------------------------------------------------------------------ records

@pytest.mark.parametrize("ref", RECORDS)
def test_records_pass_check(ref):
    r = rec.load(ref)
    assert rec.check(r.data, r.path.parent, require_sources=False) == [], ref


def _radius(r, x_scale=1.0):
    h = 1e-6
    g0 = r.value(0.0).real
    slope_q2 = -(r.value(0.0).real - r.value(-h).real) / h        # dG/dQ2 at 0 (Q2 = -q2)
    return math.sqrt(-6.0 * slope_q2 / g0) * HBARC_GEV_FM


def test_spacelike_records_reproduce_validation():
    for ref in RECORDS[:4]:
        r = rec.load(ref)
        for v in _validation(ref, "test_spacelike_records_reproduce_validation"):
            q = v["quantity"]
            got = _radius(r) if q.startswith("r_") else r.value(0.0).real
            assert abs(got - v["value"]) <= v["tolerance"], (ref, q, got, v["value"])
    # G_M(0) = mu_p and G_E(0) = 1 for both fits
    assert abs(rec.load("proton-gm-spacelike").value(0).real - 2.79284356) < 1e-8
    assert abs(rec.load("proton-gm-spacelike-borah2020").value(0).real - 2.7928473508) < 1e-8
    assert abs(rec.load("proton-ge-spacelike").value(0).real - 1.0) < 1e-9
    # the two fits agree at the few-percent level where both apply (Q2 <= 1 GeV^2)
    for q2 in (-0.1, -0.5, -1.0):
        a = rec.load("proton-ge-spacelike").value(q2).real
        b = rec.load("proton-ge-spacelike-borah2020").value(q2).real
        assert abs(a / b - 1) < 0.05, (q2, a, b)
    with pytest.raises(rec.RecordError):
        rec.load("proton-ge-spacelike-borah2020").value(-2.0)


def test_timelike_record_normalisation_and_fkm_partial_fractions():
    r = rec.load("proton-f1-timelike-vmd")
    v = r.values
    assert abs(sum(v[f"c_{i}"] for i in range(1, 7)) - 1.0) < 0.002
    f0 = r.value(0.0)
    assert abs(abs(f0) - 1.0) <= _validation("proton-f1-timelike-vmd@1.0.0",
                                             "test_timelike_record_normalisation_and_fkm_partial_fractions")[0]["tolerance"]
    # FAR's coefficients are the residues of FKM's multiplicative F_1^N = (F(0) + c^N Q^2)/prod(1 + Q^2/m^2)
    cp, cn = 0.463, -0.297
    m2 = [0.770 ** 2, 1.250 ** 2, 1.450 ** 2]
    for fam, c, idx in (("rho", cp - cn, (1, 2, 3)), ("omega", cp + cn, (4, 5, 6))):
        for k, i in enumerate(idx):
            res = 0.5 * (1 - c * m2[k])
            for j in range(3):
                if j != k:
                    res *= m2[j] / (m2[j] - m2[k])
            assert abs(res - v[f"c_{i}"]) < 0.002, (fam, i, res, v[f"c_{i}"])
    # with zero widths the vmd sum is exactly the coefficient sum at q2 = 0
    static = {k: (0.0 if k.startswith("Gamma") else x) for k, x in v.items()}
    assert abs(r.value(0.0, static).real - sum(v[f"c_{i}"] for i in range(1, 7))) < 1e-12
    with pytest.raises(rec.RecordError):
        r.value(4.5)


def test_timelike_record_reproduces_deniverville_curve():
    """|F_1^p(q^2)| against deNiverville et al. 2017 (arXiv:1609.01770), the
    figure brem_form.pdf ("The timelike form factor F_{1,p}(q^2) from
    [Faessler:2009tn]"): the blue path, x linear 0..1 GeV^2, y log 1..100."""
    pdf = TL_DIR / "1609.01770" / "brem_form.pdf"
    _need(pdf)
    pts = _curve(pdf, (0.368, 0.507, 0.71), dashed=False, min_items=100)
    xt = _ticks(pdf, "x", 0.15)           # 0.0, 0.2, ..., 1.0
    yt = _ticks(pdf, "y", 0.05)           # labelled 1, 5, 10, 50, 100
    x0, x1 = xt[0], xt[-1]
    # the labelled decades are at y = 255.27 (1), 133.10 (10), 10.93 (100) in the file
    y1, y100 = max(yt), min(yt)
    to_q2 = lambda x: (x - x0) / (x1 - x0)
    to_f = lambda y: 10 ** (2 * (y1 - y) / (y1 - y100))
    r = rec.load("proton-f1-timelike-vmd")
    v = _validation("proton-f1-timelike-vmd@1.0.0", "test_timelike_record_reproduces_deniverville_curve")[0]
    n, worst = 0, 0.0
    for x, y in pts:
        q2 = to_q2(x)
        if not 0.0 <= q2 <= 1.0:
            continue
        dev = abs(r.value(q2)) / to_f(y) - 1
        worst = max(worst, abs(dev))
        n += 1
    assert n > 500
    assert worst < v["tolerance"], worst
    peak = max(pts, key=lambda p: -p[1])
    assert abs(to_f(peak[1]) / v["value"] - 1) < 0.002


# ------------------------------------------------------------------ the flux physics

def test_bb_pt_integral_matches_closed_form():
    """The numerical pT^2 integral of 1311.3870 eq. MAT1 equals its eq. MAT1pt."""
    for m in (0.1, 0.5, 1.0):
        for z in (0.1, 0.5, 0.9):
            n, x = 4000, 1.0
            A = (1 - z) * m * m + z * z * br.M_PROTON ** 2
            u0, u1 = math.log(A), math.log(A + x)
            du = (u1 - u0) / n
            num = sum(br.bracket_bb(z, math.exp(u0 + (j + 0.5) * du) - A, m) * math.exp(u0 + (j + 0.5) * du) * du
                      for j in range(n))
            ana = br.bb_pt_integral(z, m, x)
            assert abs(num / ana - 1) < 1e-5, (m, z, num, ana)


def test_quasi_real_bracket_matches_appendix_vertex_function():
    """2108.05900 eq. SplittingVector equals (z/H^2)(1 - z) I_V / 2 with I_V from
    the same paper's appendix (w = g^2 (z/H)^2 I_V (1-z)/(16 pi^2 z))."""
    M = br.M_PROTON
    for m in (0.3, 0.8):
        for z in (0.2, 0.6):
            for pt2 in (0.01, 0.5, 2.0):
                H = br.h_function(z, pt2, m)
                iv = 2 / (1 - z) * ((1 + (1 - z) ** 2) / z ** 2 * pt2 + z * z * M * M
                                    + (pt2 + z * z * M * M - (1 - z) * m * m) ** 2 / (2 * z * z * m * m))
                w_app = (z / H) ** 2 * iv * (1 - z) / (2 * z)        # per alpha/(2 pi)
                assert abs(br.bracket_qr(z, pt2, m) / w_app - 1) < 1e-12


def test_proton_couplings_follow_from_quarks():
    e = br.vw.E_CHARGE
    pc = br.proton_couplings(br.quark_couplings("dark_photon", 1.0))
    assert abs(pc["charge"] - e) < 1e-12
    assert abs(pc["isovector"] - e) < 1e-12 and abs(pc["isoscalar"] - e) < 1e-12
    ff = br.TimelikeFormFactor()
    # dark photon: G = e F_1^p
    assert abs(ff.coupling(0.3, pc) - e * ff.f1p(0.3)) < 1e-12
    for model in ("b_minus_l", "baryon_number"):
        pc = br.proton_couplings(br.quark_couplings(model, 1.0))
        assert abs(pc["charge"] - 1.0) < 1e-12 and abs(pc["isovector"]) < 1e-12
        assert abs(ff.coupling(0.3, pc) - 2 * ff.components(0.3)["isoscalar"]) < 1e-12
    # a pure isovector vector (g_u = -g_d) has G(0) = g_u but only the rho family
    pc = br.proton_couplings({"u": 1.0, "d": -1.0})
    assert abs(pc["charge"] - 1.0) < 1e-12 and abs(pc["isoscalar"]) < 1e-12
    # near the omega the baryonic coupling is resonant, away from it the rho dominates the photon's
    bar = br.Bremsstrahlung(br.Beam(120.), 0.770, br.quark_couplings("baryon_number", 1.0))
    assert bar.form_factor_abs2() > 1000


def test_flux_scales_as_coupling_squared():
    beam = br.Beam(400.0)
    a = br.Bremsstrahlung(beam, 0.6, br.quark_couplings("dark_photon", 1e-3))
    b = br.Bremsstrahlung(beam, 0.6, br.quark_couplings("dark_photon", 2e-3))
    for z, pt2 in ((0.2, 0.1), (0.7, 0.5)):
        assert abs(b.d2n(z, pt2) / a.d2n(z, pt2) - 4.0) < 1e-12
    ta, tb = a.total(n_z=40, n_pt=20), b.total(n_z=40, n_pt=20)
    assert abs(tb / ta - 4.0) < 1e-12


def test_flux_reproduces_far2022_splitting_curve():
    """FAR 2022 (arXiv:2108.05900) Fig. diffsplitVector, top-left panel: dP/(dE_V
    dcos theta_V)/eps^2 for E_beam = 120 GeV, m_V = 0.5 GeV, theta_V = 5 mrad.
    The grey dashed curve is the modified WW approximation (Blumlein-Brunner
    splitting, timelike form factor, sigma_tot(s')); its 20 drawn points are
    compared with blumlein_brunner + far2022_total + the record."""
    pdf = TL_DIR / "2108.05900" / "Brem_Prob_Vector_Elastic_120GeV_0.5GeV_5mrad.pdf"
    _need(pdf)
    pts = _curve(pdf, (0.498, 0.498, 0.498), dashed=True)
    xt, yt = _ticks(pdf, "x"), _ticks(pdf, "y")             # x: 20..100 GeV; y: 1e0 .. 1e-3
    to_e = lambda x: 20 + (x - xt[0]) * 80 / (xt[-1] - xt[0])
    to_p = lambda y: 10 ** (-3 + 3 * (max(yt) - y) / (max(yt) - min(yt)))
    v = _validation("proton-f1-timelike-vmd@1.0.0", "test_flux_reproduces_far2022_splitting_curve")[0]
    calc = br.Bremsstrahlung(br.Beam(120.0), 0.5, br.quark_couplings("dark_photon", 1.0),
                             splitting="blumlein_brunner", cross_section="far2022_total")
    n, worst = 0, 0.0
    for x, y in pts:
        e = to_e(x)
        dev = calc.d2n_dE_dcos(e, 0.005) / to_p(y) - 1
        worst = max(worst, abs(dev))
        n += 1
        if abs(e - 54.56) < 0.05:
            assert abs(to_p(y) / v["value"] - 1) < 0.003
    assert n == 20
    assert worst < v["tolerance"], worst


def test_quasi_real_against_far2022_splitting_curve():
    """The red dash-dotted 'Quasi-real Approx. ISR' curve of the same panel
    (off-shell form factor with Lambda_p = 1.5 GeV, sigma_NSD). Agreement is
    3% below E_V = 20 GeV and degrades to 17% at E_V = 89 GeV and 24% at
    100 GeV (z = 0.74, 0.83), the tool being higher; the
    cause is not identified (it is inside the paper's Lambda_p = 1-2 GeV band).
    The tolerance records that state rather than a validation."""
    pdf = TL_DIR / "2108.05900" / "Brem_Prob_Vector_Elastic_120GeV_0.5GeV_5mrad.pdf"
    _need(pdf)
    pts = _curve(pdf, (0.839, 0.153, 0.157), dashed=True)
    xt, yt = _ticks(pdf, "x"), _ticks(pdf, "y")
    to_e = lambda x: 20 + (x - xt[0]) * 80 / (xt[-1] - xt[0])
    to_p = lambda y: 10 ** (-3 + 3 * (max(yt) - y) / (max(yt) - min(yt)))
    calc = br.Bremsstrahlung(br.Beam(120.0), 0.5, br.quark_couplings("dark_photon", 1.0),
                             splitting="quasi_real")
    for x, y in pts:
        e = to_e(x)
        dev = calc.d2n_dE_dcos(e, 0.005) / to_p(y) - 1
        assert abs(dev) < (0.03 if e < 20 else 0.25), (e, dev)
    # the Lambda_p band brackets the curve
    lo = br.Bremsstrahlung(br.Beam(120.0), 0.5, br.quark_couplings("dark_photon", 1.0),
                           splitting="quasi_real", lambda_p=1.0)
    hi = br.Bremsstrahlung(br.Beam(120.0), 0.5, br.quark_couplings("dark_photon", 1.0),
                           splitting="quasi_real", lambda_p=2.0)
    for x, y in pts:
        e = to_e(x)
        assert lo.d2n_dE_dcos(e, 0.005) < to_p(y) < hi.d2n_dE_dcos(e, 0.005)


def test_flux_reproduces_far2022_cross_section_curve():
    """FAR 2022 Fig. Production120GeV, left: sigma/eps^2 (mb) for E_beam = 120
    GeV, theta_V < 50 mrad, modified WW with pT < 1 GeV (grey dashed). The
    tool's rate per interaction times sigma_tot(s) is compared at all 45 drawn
    masses from 0.25 to 1.95 GeV (the figure's z range is not stated; the
    tool's 20% validity conditions are used)."""
    pdf = TL_DIR / "2108.05900" / "DarkVector_CrossSection_Comparison_120GeV_50mrad.pdf"
    _need(pdf)
    pts = _curve(pdf, (0.498, 0.498, 0.498), dashed=True, min_items=30)
    xt, yt = _ticks(pdf, "x"), _ticks(pdf, "y")             # x: 0..2 GeV; y: 1e3 .. 1e-3
    to_m = lambda x: 2.0 * (x - xt[0]) / (xt[-1] - xt[0])
    to_s = lambda y: 10 ** (-3 + 6 * (max(yt) - y) / (max(yt) - min(yt)))
    v = _validation("proton-f1-timelike-vmd@1.0.0", "test_flux_reproduces_far2022_cross_section_curve")[0]
    curve = sorted((to_m(x), to_s(y)) for x, y in pts)
    beam = br.Beam(120.0)
    gq = br.quark_couplings("dark_photon", 1.0)
    checked = 0
    for m, sig in curve:
        if not 0.24 < m < 1.99:
            continue
        calc = br.Bremsstrahlung(beam, m, gq, splitting="blumlein_brunner", cross_section="far2022_total")
        mine = calc.total(n_z=150, n_pt=40, pt_max=1.0, theta_max=0.05) * calc.sigma_s
        assert abs(mine / sig - 1) < v["tolerance"], (m, mine, sig)
        checked += 1
    assert checked >= 40
    peak = max(curve, key=lambda t: t[1])
    assert abs(peak[0] - 0.770) < 0.002 and abs(peak[1] / v["value"] - 1) < 0.01


# ------------------------------------------------------------------ the tool

def _tool(**kw):
    from tools.hadrons.bremsstrahlung_tool import ProtonBremsstrahlungFluxTool
    WORK.mkdir(parents=True, exist_ok=True)
    kw.setdefault("base_directory", str(WORK))
    t = ProtonBremsstrahlungFluxTool(**kw)
    t._setup()
    return t


def _read(path):
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def test_tool_writes_llp_records_that_scale_and_load_in_decay_in_volume():
    shutil.rmtree(WORK, ignore_errors=True)
    common = dict(beam_energy_gev=400.0, masses=[0.5, 0.78], n_z=30, n_pt=12, n_phi=2)
    r1 = json.loads(_tool(coupling=1e-6, output_dir="a", **common)._run())
    r2 = json.loads(_tool(coupling=2e-6, output_dir="b", **common)._run())
    assert r1["status"] == "ok" and r1["form_factor_record"] == "proton-f1-timelike-vmd@1.0.0"
    for a, b in zip(r1["masses"], r2["masses"]):
        assert abs(b["n_per_interaction"] / a["n_per_interaction"] - 4.0) < 1e-12
        assert a["sum_weights"] == b["sum_weights"]
        assert a["n_samples"] > 0
    recs = _read(WORK / r1["masses"][0]["path"])
    assert {"E", "px", "py", "pz", "vx", "vy", "vz", "event_weight_g2_stripped",
            "parent_channel", "production_mode"} <= set(recs[0])
    m = 0.5
    for x in recs[:50]:
        assert abs(x["E"] ** 2 - x["px"] ** 2 - x["py"] ** 2 - x["pz"] ** 2 - m * m) < 1e-6
    assert abs(sum(x["event_weight_g2_stripped"] for x in recs) - r1["masses"][0]["sum_weights"]) < 1e-12
    # the rho/omega resonance is visible in the flux
    assert r1["masses"][1]["sum_weights"] > 5 * r1["masses"][0]["sum_weights"]
    man = json.loads((WORK / r1["manifest_path"]).read_text())
    assert man["form_factor_record"] == "proton-f1-timelike-vmd@1.0.0"
    assert man["weight_convention"] == "g2_stripped_per_primary_interaction"

    # the records feed DecayInVolumeVsCoupling unchanged
    from tools.llp.decay_in_volume import DecayInVolumeVsCouplingTool
    (WORK / "geometry.yaml").write_text(
        "geometry:\n  z_min_m: 30.0\n  z_max_m: 80.0\n  r_volume_m: 2.0\n  z_det_m: 82.0\n  r_det_m: 2.0\n")
    width_ref = (1 / 137.035999084) / 3 * m          # Gamma(e+e-)/eps^2, enough for a load test
    t = DecayInVolumeVsCouplingTool(base_directory=str(WORK), events_path=r1["masses"][0]["path"],
                                    geometry_path="geometry.yaml", m_phi_gev=m, n_int=1e18,
                                    width_ref_gev=width_ref, g_grid=[1e-7, 1e-6],
                                    daughter_masses_gev=[0.000511, 0.000511], acceptance="none",
                                    output_path="yields/out.json", response_verbosity="full")
    t._setup()
    res = json.loads(t._run())
    assert res["status"] == "ok", res
    assert res["n_events"] == len(recs)
    assert abs(res["sum_weights"] / r1["masses"][0]["sum_weights"] - 1) < 1e-9
    assert res["n_pass_geometry"] > 0
    assert all(y["n_sig"] >= 0 for y in res["yields"])
    shutil.rmtree(WORK, ignore_errors=True)


def test_tool_collider_mode_and_refusals():
    shutil.rmtree(WORK, ignore_errors=True)
    res = json.loads(_tool(beam_energy_gev=6800.0, beam_mode="collider", masses=[0.8],
                           theta_max_rad=0.001, n_z=20, n_pt=10, n_phi=1, output_dir="lhc")._run())
    assert res["status"] == "ok" and res["beam"]["frame"] == "centre of mass"
    recs = _read(WORK / res["masses"][0]["path"])
    assert recs and all(x["theta_lab"] <= 0.001 * 1.0001 for x in recs)
    bad = _tool(beam_energy_gev=120.0, masses=[0.5], output_dir="../../evil")._run()
    assert "denied" in bad.lower()
    assert "error" in _tool(beam_energy_gev=120.0, masses=[2.5])._run().lower()
    assert "error" in _tool(beam_energy_gev=0.0, masses=[0.5])._run().lower()
    shutil.rmtree(WORK, ignore_errors=True)
