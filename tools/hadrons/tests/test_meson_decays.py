"""
# test_meson_decays.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The meson-decay formulas, on stand-in records so they are tested apart from
the shipped data: the Kroll-Wada integral gives the measured pi0 Dalitz rate
from BR(pi0 -> gamma gamma) and a linear form factor, the dark photon's
two-body rate is 2 eps^2 (1 - m^2/M^2)^3 BR(gamma gamma), a massive pair is
suppressed against a massless one as the phase space says, and the exported
spectra load in MesonDecayToLLP's spectrum class.
"""
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import meson_decays as md          # noqa: E402
from tools.hadrons import records as rec               # noqa: E402

MPI = 0.1349768
META = {"citations": [{"id": "t", "source": "test", "locator": "-", "quote": "-"}]}


def _record(root, rid, kind, form, params, variable=None, **settings):
    d = {"format": rec.FORMAT, "id": rid, "version": "1.0.0", "kind": kind, "process": rid,
         "parametrisation": {"form": form, **settings},
         "parameters": {k: {"value": v[0], "error": v[1], "cite": "t"} for k, v in params.items()},
         **META}
    if variable:
        d["variable"] = variable
    p = root / f"{rid}@1.0.0"
    p.mkdir(parents=True)
    (p / "entry.json").write_text(json.dumps(d))


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    root = tmp_path / "records"
    q2 = {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": 1.0, "outside": "refuse"}
    _record(root, "pi0-tff", "transition_ff", "linear", {"a": (0.0307, 0.0006)}, q2, mass=MPI)
    _record(root, "eta-tff", "transition_ff", "slope", {"b": (1.87, 0.05)}, q2)
    _record(root, "pdg-pi0-gammagamma", "branching_fraction", "constant", {"value": (0.98823, 0.00034)})
    _record(root, "pdg-eta-gammagamma", "branching_fraction", "constant", {"value": (0.3936, 0.0018)})
    _record(root, "pdg-omega-ee", "branching_fraction", "constant", {"value": (7.38e-5, 0.22e-5)})
    masses = tmp_path / "pdg_masses.json"
    masses.write_text(json.dumps({"values": {"pi0": {"mass_gev": MPI}, "eta": {"mass_gev": 0.547862},
                                             "omega": {"mass_gev": 0.78266}}}))
    monkeypatch.setattr(rec, "DATA_DIR", root)
    monkeypatch.setattr(md, "MASSES_FILE", masses)
    return root


def test_pi0_dalitz_rate_from_kroll_wada(stand_in):
    r = md.p_to_gamma_pair("pi0", 0.51099895e-3, 1.0, n=4000)
    # PDG: BR(pi0 -> e+ e- gamma) = (1.174 +- 0.035) %
    assert r["branching_fraction"] == pytest.approx(1.174e-2, rel=0.02)
    assert r["records"] == ["pi0-tff@1.0.0", "pdg-pi0-gammagamma@1.0.0"]


def test_dark_photon_two_body_rate(stand_in):
    eps, m = 1e-3, 0.05
    r = md.p_to_gamma_x("pi0", m, {"u": eps * 0.30282212 * 2 / 3, "d": -eps * 0.30282212 / 3, "s": -eps * 0.30282212 / 3})
    f2 = (1 + 0.0307 * m * m / MPI ** 2) ** 2
    assert r["anomaly_ratio"] == pytest.approx(eps, rel=1e-3)
    assert r["branching_fraction"] == pytest.approx(2 * eps ** 2 * (1 - m * m / MPI ** 2) ** 3 * f2 * 0.98823, rel=2e-3)
    assert "warning" not in r


def test_a_massive_pair_is_suppressed_as_kroll_wada_says(stand_in):
    light = md.p_to_gamma_pair("pi0", 1e-3, 1e-3, n=3000)["branching_fraction"]
    ten = md.p_to_gamma_pair("pi0", 0.010, 1e-3, n=3000)["branching_fraction"]
    twenty = md.p_to_gamma_pair("pi0", 0.020, 1e-3, n=3000)["branching_fraction"]
    assert light > ten > twenty
    # the 1/q2 weight: the rate falls by about 2.7 from 10 to 20 MeV (not the few percent a
    # phase-space factor alone gives)
    assert 2.0 < ten / twenty < 3.5
    assert md.p_to_gamma_pair("pi0", 0.07, 1e-3) is None


def test_vector_meson_to_pair_and_threshold(stand_in):
    r = md.v_to_pair("omega", 0.1, 1e-2)
    b = 1e-4 * 7.38e-5 * math.sqrt(1 - 4 * 0.01 / 0.78266 ** 2) * (1 + 2 * 0.01 / 0.78266 ** 2)
    assert r["branching_fraction"] == pytest.approx(b, rel=1e-3)
    assert md.v_to_pair("omega", 0.4, 1e-2) is None


def test_spectra_load_in_the_llp_tools(stand_in, tmp_path):
    from tools.llp.llp_physics import read_spectrum_header
    chans = md.light_state_decays("pair", 0.02, eps=1e-3, parents=["pi0", "omega"], n=500)
    grid = md.write_llp_spectra(chans, 0.02, 1e-3, str(tmp_path / "spec"))
    assert {g["parent"] for g in grid} == {"pi0", "omega"}
    for g in grid:
        meta = read_spectrum_header(g["spectrum_spec"])
        assert float(meta["B_hat"]) == pytest.approx(g["B_hat"])
        assert g["multiplicity"] == 2
    csv = next(g for g in grid if g["parent"] == "pi0")["spectrum_spec"]
    rows = [l.split(",") for l in Path(csv).read_text().splitlines()[2:]]
    xs = [float(a) for a, _ in rows]
    assert 0 < min(xs) and max(xs) <= 1.0 + 1e-6      # x = 2E/M of one chi never exceeds 1
