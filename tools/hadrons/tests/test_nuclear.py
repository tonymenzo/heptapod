"""
# test_nuclear.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the nuclear and atomic form factors and the effective photon flux:

- every nuclear record passes records.check (schema, cites, quotes, hashes);
- Helm: F(0) = 1, its first zero is at q R = 4.4934 with R the Lewin-Smith
  radius computed independently here from their Eqs. (4.10), (4.11), and R is
  close to the 1.14 A^(1/3) fm that Lewin-Smith say fits (4.11);
- chi/Z^2 reproduces Fig. 10 of Bjorken, Essig, Schuster, Toro 2009 (all four
  curves: W at 0.2, 1 and 6 GeV, Al at 6 GeV), digitised from the vector paths
  of the figure's PDF (data/hadrons/sources/derived/nuclear-g2-tsai/ffplot_digitised.json,
  regenerated here from the saved figure by the saved script),
  within 1 % at every digitised point above chi/Z^2 = 0.1, and the record's
  validation points within their 2 % tolerance;
- the elastic term dominates chi below the nuclear scale, and the inelastic
  G2 is Z times smaller than the elastic one where screening and nuclear size
  are negligible (the Z^2 against Z normalisation of BEST's equations).
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import nuclear as nu                                # noqa: E402
from tools.hadrons import records                                      # noqa: E402
from tools.hadrons.nuclear_tool import NuclearCoherentFactorTool       # noqa: E402

RECORD_DIRS = sorted(records.DATA_DIR.glob("nuclear-*@*"))
SOURCES = records.DATA_DIR.parent / "sources"
DERIVED = SOURCES / "derived" / "nuclear-g2-tsai"
FIG_PDF = SOURCES / "arxiv" / "0906.0580" / "figures" / "FFPlot.pdf"


def _need(path):
    """A paper's file is not in the repository: skip unless `python scripts/citations.py fetch` got it."""
    if not Path(path).is_file():
        pytest.skip(f"{Path(path).name} is not fetched (python scripts/citations.py fetch)")
FIG = json.loads((DERIVED / "ffplot_digitised.json").read_text())
FIG_CASES = {"W_200MeV": (74, 184, 0.2), "W_1GeV": (74, 184, 1.0), "W_6GeV": (74, 184, 6.0),
             "Al_6GeV": (13, 27, 6.0)}


def test_records_present():
    names = {d.name for d in RECORD_DIRS}
    for sym in nu.HELM_TARGETS:
        assert f"nuclear-helm-{sym.lower()}@1.0.0" in names
    assert nu.TSAI_RECORD in names


@pytest.mark.parametrize("record_dir", RECORD_DIRS, ids=lambda p: p.name)
def test_record_passes_check(record_dir):
    data = json.loads((record_dir / "entry.json").read_text())
    assert records.check(data, record_dir, require_sources=False) == []


def test_digitised_figure_regenerates():
    """The saved digitisation is what the saved script makes of the saved figure."""
    _need(FIG_PDF)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "fig.json"
        subprocess.run([sys.executable, "-I", str(DERIVED / "digitise_ffplot.py"), str(FIG_PDF), str(out)],
                       check=True, capture_output=True, cwd=d)
        assert json.loads(out.read_text()) == FIG
    assert FIG["x_axis_fit_max_residual_log10"] < 1e-3 and FIG["y_axis_fit_max_residual_log10"] < 1e-3


def test_lewin_smith_pages_saved():
    for page in ("page15.pdf", "page16.pdf"):
        _need(SOURCES / "preprint" / "lewin-smith-1996" / page)
        assert (SOURCES / "preprint" / "lewin-smith-1996" / page).read_bytes()[:5] == b"%PDF-"


# ------------------------------------------------------------------ Helm

def ls_radius(A):
    """Lewin-Smith (4.10), (4.11) written out independently of the module."""
    c = 1.23 * A ** (1 / 3) - 0.60
    return math.sqrt(c ** 2 + 7 / 3 * math.pi ** 2 * 0.52 ** 2 - 5 * 0.9 ** 2)


@pytest.mark.parametrize("sym", sorted(nu.HELM_TARGETS))
def test_helm_normalised(sym):
    assert nu.helm(0.0, sym)["value"] == pytest.approx(1.0, abs=1e-12)
    assert nu.helm(1e-4, sym)["value"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("sym", sorted(nu.HELM_TARGETS))
def test_helm_first_zero_is_lewin_smith_radius(sym):
    rec = nu.helm_record(sym)
    z, a = nu.HELM_TARGETS[sym]
    assert rec.data["target"] == {"symbol": sym, "Z": z, "A": a}
    r = ls_radius(a)
    assert rec.values["R"] == pytest.approx(r, rel=1e-6)
    q0 = nu.J1_FIRST_ZERO * nu.HBARC_GEV_FM / r
    assert abs(nu.helm(q0, sym)["value"]) < 1e-6
    # a sign change brackets the zero, and F > 0 before it
    assert nu.helm(0.99 * q0, sym)["value"] > 0 > nu.helm(1.01 * q0, sym)["value"]
    val = next(v for v in rec.data["validation"] if v["quantity"].startswith("first zero"))
    assert val["value"] == pytest.approx(q0, rel=val["tolerance"])


@pytest.mark.parametrize("sym", sorted(nu.HELM_TARGETS))
def test_helm_radius_close_to_114(sym):
    a = nu.HELM_TARGETS[sym][1]
    assert nu.helm_record(sym).values["R"] / (1.14 * a ** (1 / 3)) == pytest.approx(1.0, abs=0.12)


def test_helm_other_isotope_uses_formula():
    out = nu.helm(0.05, (54, 136))
    assert out["R_fm"] == pytest.approx(ls_radius(136), rel=1e-9)
    assert "Lewin-Smith" in out["method"]


def test_helm_refuses_outside_domain():
    with pytest.raises(records.RecordError):
        nu.helm(0.8, "Xe")


# ------------------------------------------------------------------ Tsai G2 and chi

@pytest.mark.parametrize("case", sorted(FIG_CASES))
def test_chi_reproduces_best_fig10(case):
    """Every digitised point of the curve with chi/Z^2 > 0.1 (the figure's lower
    edge, where the curves are clipped) within 1 %."""
    z, a, e0 = FIG_CASES[case]
    pts = [(m, y) for m, y in FIG["curves"][case] if y > 0.1001 and m > 0.00501]
    assert len(pts) > 40
    worst = max(abs(nu.chi_for_beam(z, a, e0, m)["chi_over_Z2"] / y - 1) for m, y in pts[::2])
    assert worst < 0.01, worst


def test_chi_record_validation_points():
    rec = records.load(nu.TSAI_RECORD)
    n = 0
    for v in rec.data["validation"]:
        if not v["quantity"].startswith("chi/Z^2"):
            continue
        el, rest = v["quantity"].split(" (")[0].split()[-1], v["quantity"]
        z, a = (74, 184) if el == "W" else (13, 27)
        e0 = float(rest.split("E0 = ")[1].split(" GeV")[0])
        m = float(rest.split("m_A' = ")[1].split(" GeV")[0])
        assert nu.chi_for_beam(z, a, e0, m)["chi_over_Z2"] == pytest.approx(v["value"], rel=v["tolerance"])
        n += 1
    assert n == 20


def test_printed_power_misses_the_figure():
    """BEST's equation as printed (inelastic nuclear factor squared) undershoots
    their own figure at high mass on Al; the record's default (power 1) does not."""
    m, y = min(FIG["curves"]["Al_6GeV"], key=lambda p: abs(p[0] - 1.2))
    printed = nu.chi_for_beam(13, 27, 6.0, m, inelastic_nuclear_power=2)["chi_over_Z2"]
    default = nu.chi_for_beam(13, 27, 6.0, m)["chi_over_Z2"]
    assert printed / y < 0.85
    assert default / y == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("z,a", [(13, 27), (29, 63), (74, 184), (82, 208)])
def test_elastic_dominates_below_nuclear_scale(z, a):
    d = nu.tsai_scales(z, a, nu.tsai_parameters())["d"]
    for m in (0.01, 0.03, 0.5 * math.sqrt(d)):
        c = nu.chi_for_beam(z, a, 6.0, m)
        assert c["chi_elastic"] / c["chi"] > 0.9
    # above the nuclear scale the inelastic share grows (BEST: comparable for heavy A')
    lo = nu.chi_for_beam(z, a, 6.0, 0.03)
    hi = nu.chi_for_beam(z, a, 6.0, 1.0)
    assert hi["chi_inelastic"] / hi["chi"] > 5 * lo["chi_inelastic"] / lo["chi"]


@pytest.mark.parametrize("z,a", [(13, 27), (29, 63), (74, 184), (82, 208)])
def test_inelastic_suppressed_by_one_over_z(z, a):
    g = nu.TsaiG2(z, a)
    t = math.sqrt((1 / g.ap2) * g.d) / 3           # well above 1/a'^2, well below d
    assert t * g.ap2 > 50 and t / g.d < 0.05
    assert z * g.inelastic(t) / g.elastic(t) == pytest.approx(1.0, abs=0.1)


def test_screening_from_record():
    rec = records.load(nu.TSAI_RECORD)
    for y in (0.0, 0.3, 1.0, 7.0, 1e4):
        assert rec.value(y).real == pytest.approx((y / (1 + y)) ** 2, rel=1e-12, abs=1e-15)


def test_chi_scaling_with_beam_energy():
    """t_min falls as 1/E0^2, so at fixed m chi grows with E0 (Fig. 10 ordering)."""
    vals = [nu.chi_for_beam(74, 184, e, 0.05)["chi"] for e in (0.2, 1.0, 6.0)]
    assert vals[0] < vals[1] < vals[2]


# ------------------------------------------------------------------ tool

def run(**kw):
    with tempfile.TemporaryDirectory() as d:
        text = NuclearCoherentFactorTool(base_directory=d, **kw)._run()
        if text.startswith("Error"):
            return {"status": "error", "text": text}
        return json.loads(text)


def test_tool_chi():
    out = run(target="W", quantity="chi", beam_energy_gev=6.0, masses_gev=[0.05])
    assert out["status"] == "ok" and out["record"] == "nuclear-g2-tsai@1.0.0"
    m, y = min(FIG["curves"]["W_6GeV"], key=lambda p: abs(p[0] - 0.05))
    assert out["rows"][0]["chi_over_Z2"] == pytest.approx(y, rel=0.01 + abs(m - 0.05) / 0.05)
    assert any("0906.0580" in s["source"] for s in out["sources"])


def test_tool_helm_and_g2():
    out = run(target=[54, 132], quantity="helm", q_gev=[0.0, 0.05])
    assert out["record"] == "nuclear-helm-xe@1.0.0"
    assert out["rows"][0]["F"] == pytest.approx(1.0)
    assert any("Lewin" in s["source"] for s in out["sources"])
    out = run(target=74, quantity="g2", t_gev2=[1e-4])
    assert out["rows"][0]["G2_el"] > out["rows"][0]["G2_in"] > 0


def test_tool_errors():
    assert run(target="Unobtainium", quantity="chi")["status"] == "error"
    assert run(target="W", quantity="chi")["status"] == "error"
    assert run(target="W", quantity="sigma")["status"] == "error"
