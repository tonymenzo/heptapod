"""
# test_meson_records.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the meson transition-form-factor and PDG branching-fraction records
(data/hadrons/records/) and of data/hadrons/pdg_masses.json:

- every record passes records.check with its saved sources (schema, a cite or
  rationale on every value, every quote in its file, every hash);
- every alternative named by a record exists;
- each validation entry of a transition form factor is reproduced, within its
  relative tolerance, by a Kroll-Wada (P -> gamma l+ l-) or Landsberg
  (V -> pi0 l+ l-) integration written here, independently of the tools that
  use the records, or by the slope F'(0) of the record.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.hadrons import records as rec                            # noqa: E402

ALPHA = 1 / 137.035999084                        # CODATA 2018, the Thomson limit
HADRONS = REPO_ROOT / "data" / "hadrons"
RECORDS = HADRONS / "records"
VERSION = "1.0.0"

TFF_IDS = ["pi0-tff", "pi0-tff-na62", "pi0-tff-pdg",
           "eta-tff", "eta-tff-a2", "eta-tff-na60", "eta-tff-besiii-2025",
           "etaprime-tff", "etaprime-tff-pdg-slope", "etaprime-tff-dispersive",
           "omega-pi0-tff", "omega-pi0-tff-a2", "omega-pi0-tff-vmd",
           "phi-pi0-tff"]
BR_IDS = ["pdg-pi0-gammagamma", "pdg-eta-gammagamma", "pdg-etaprime-gammagamma",
          "pdg-pi0-gammaee", "pdg-eta-gammaee", "pdg-eta-gammamumu",
          "pdg-etaprime-gammaee", "pdg-etaprime-gammamumu",
          "pdg-rho-ee", "pdg-omega-ee", "pdg-phi-ee", "pdg-jpsi-ee", "pdg-psi2s-ee", "pdg-upsilon1s-ee",
          "pdg-omega-pi0gamma", "pdg-omega-pi0ee", "pdg-omega-pi0mumu",
          "pdg-phi-pi0gamma", "pdg-phi-pi0ee"]
ALL_IDS = TFF_IDS + BR_IDS
LEPTON = {"e": "e", "mu": "mu"}


def _entry(rid):
    d = RECORDS / f"{rid}@{VERSION}"
    return json.loads((d / "entry.json").read_text()), d


def _masses():
    return json.loads((HADRONS / "pdg_masses.json").read_text())


def _mass(key):
    return _masses()["values"][key]["mass_gev"]


# ------------------------------------------------------------------ the integrals

def _integrate(f, lo, hi, n=4000):
    """int_lo^hi f(q2) dq2 with q2 = lo exp(t^2): removes the sqrt(q2 - lo)
    threshold and resolves the 1/q2 rise; Gauss-Legendre in t, n points."""
    tmax = math.sqrt(math.log(hi / lo))
    xs, ws = _gauss_legendre(n)
    total = 0.0
    for x, w in zip(xs, ws):
        t = 0.5 * tmax * (x + 1.0)
        q2 = lo * math.exp(t * t)
        total += w * 0.5 * tmax * f(q2) * q2 * 2.0 * t
    return total


_GL = {}


def _gauss_legendre(n):
    if n not in _GL:
        xs, ws = [], []
        for i in range(1, n + 1):
            x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
            for _ in range(100):
                p0, p1 = 1.0, x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1.0)
                dx = p1 / dp
                x -= dx
                if abs(dx) < 1e-15:
                    break
            xs.append(x)
            ws.append(2.0 / ((1 - x * x) * dp * dp))
        _GL[n] = (xs, ws)
    return _GL[n]


def kroll_wada_ratio(M, m, f2):
    """Gamma(P -> gamma l+ l-) / Gamma(P -> gamma gamma) at leading order:
    (2 alpha / 3 pi) int dq2 (1/q2) (1 - q2/M^2)^3 (1 + 2m^2/q2) sqrt(1 - 4m^2/q2) |F(q2)|^2."""
    def f(q2):
        return (2 * ALPHA / (3 * math.pi) / q2 * (1 - q2 / M ** 2) ** 3 * (1 + 2 * m * m / q2)
                * math.sqrt(max(0.0, 1 - 4 * m * m / q2)) * f2(q2))
    return _integrate(f, 4 * m * m, M * M)


def landsberg_ratio(M, mp, m, f2):
    """Gamma(V -> P l+ l-) / Gamma(V -> P gamma) at leading order:
    (alpha / 3 pi) int dq2 (1/q2) (1 + 2m^2/q2) sqrt(1 - 4m^2/q2)
    [(1 + q2/(M^2 - mp^2))^2 - 4 M^2 q2/(M^2 - mp^2)^2]^(3/2) |F(q2)|^2."""
    d = M * M - mp * mp

    def f(q2):
        k = max(0.0, (1 + q2 / d) ** 2 - 4 * M * M * q2 / d ** 2)
        return (ALPHA / (3 * math.pi) / q2 * (1 + 2 * m * m / q2) * math.sqrt(max(0.0, 1 - 4 * m * m / q2))
                * k ** 1.5 * f2(q2))
    return _integrate(f, 4 * m * m, (M - mp) ** 2)


def test_integrals_against_closed_forms():
    """The pointlike pi0 Dalitz ratio (Hoferichter et al. 2014 quote 1.18514e-2
    with no form factor) and a constant integrand over the threshold."""
    mpi, me = _mass("pi0"), _mass("e")
    assert kroll_wada_ratio(mpi, me, lambda q2: 1.0) == pytest.approx(1.18514e-2, rel=2e-5)
    assert _integrate(lambda q2: 1.0, 0.1, 0.5) == pytest.approx(0.4, rel=1e-12)


# ------------------------------------------------------------------ the check

@pytest.mark.parametrize("rid", ALL_IDS)
def test_record_passes_check(rid):
    data, d = _entry(rid)
    assert rec.check(data, d, require_sources=False) == []    # a saved file that is present matches
    assert data["id"] == rid and data["version"] == VERSION
    for a in data.get("alternatives", []):
        assert (RECORDS / a["id"] / "entry.json").is_file(), a["id"]
    for c in data["citations"]:                               # every quote names its file in data/hadrons/sources/
        f = (d / c["file"]).resolve()
        assert "sources" in f.parts, c["file"]
        assert c.get("sha256")


@pytest.mark.parametrize("rid", TFF_IDS)
def test_tff_record_shape(rid):
    data, _ = _entry(rid)
    assert data["kind"] == "transition_ff"
    var = data["variable"]
    assert var["name"] == "q2" and var["unit"] == "GeV^2" and var["outside"] in ("refuse", "hold", "extrapolate")
    r = rec.load(f"{rid}@{VERSION}")
    assert abs(r.value(0.0)) == pytest.approx(1.0, abs=1e-9)                 # F(0) = 1
    with pytest.raises(rec.RecordError):
        r.value(var["max"] * 1.01)


@pytest.mark.parametrize("rid", BR_IDS)
def test_br_record_shape(rid):
    data, _ = _entry(rid)
    assert data["kind"] == "branching_fraction" and data["parametrisation"]["form"] == "constant"
    p = data["parameters"]["value"]
    assert 0 < p["value"] < 1 and 0 < p["error"] < p["value"]


def test_pdg_masses():
    m = _masses()
    assert "2026" in m["edition"]
    cites = {c["id"]: c for c in m["citations"]}
    for c in m["citations"]:
        f = HADRONS / c["file"]
        raw = f.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == c["sha256"], c["id"]
        assert rec._norm_ws(c["quote"]) in rec._norm_ws(raw.decode()), c["id"]
    for key in ("pi0", "eta", "etaprime", "rho0", "omega", "phi", "jpsi", "psi2s", "upsilon1s"):
        v = m["values"][key]
        assert v["mass_gev"] > 0 and v["width_gev"] > 0
        assert all(c in cites for c in v["cite"])
    for key in ("e", "mu"):
        assert m["values"][key]["mass_gev"] > 0
    # the pi0 width is hbar / tau
    assert m["values"]["pi0"]["width_gev"] == pytest.approx(6.582119569e-25 / m["values"]["pi0"]["lifetime_s"],
                                                            rel=1e-5)


# ------------------------------------------------------------------ the validation

def _validation_cases():
    out = []
    for rid in TFF_IDS:
        data, _ = _entry(rid)
        for i, v in enumerate(data.get("validation", [])):
            out.append(pytest.param(rid, i, id=f"{rid}-{i}"))
    return out


def _br(ref):
    return rec.load(ref).values["value"]


def _slope(r, scale):
    """scale^2 d|F|/dq2 at 0 (one-sided, second order)."""
    h = 1e-6 * min(r.data["variable"]["max"], 1.0)
    f = [abs(r.value(k * h)) for k in range(3)]
    return scale ** 2 * (-3 * f[0] + 4 * f[1] - f[2]) / (2 * h)


@pytest.mark.parametrize("rid,i", _validation_cases())
def test_validation(rid, i):
    data, _ = _entry(rid)
    v = data["validation"][i]
    r = rec.load(f"{rid}@{VERSION}")
    comp = v["computation"]
    f2 = lambda q2: abs(r.value(q2)) ** 2                              # noqa: E731
    kind = comp["kind"]
    if kind in ("pseudoscalar_dalitz", "pseudoscalar_dalitz_ratio"):
        M, m = _mass(comp["parent"]), _mass(LEPTON[comp["lepton"]])
        pred = kroll_wada_ratio(M, m, f2)
        if kind == "pseudoscalar_dalitz":
            pred *= _br(comp["normalised_to"])
    elif kind == "vector_dalitz":
        M, mp, m = _mass(comp["parent"]), _mass(comp["daughter"]), _mass(LEPTON[comp["lepton"]])
        pred = landsberg_ratio(M, mp, m, f2) * _br(comp["normalised_to"])
    elif kind == "slope":
        pred = _slope(r, comp["scale_gev"])
    else:
        pytest.fail(f"unknown validation kind {kind}")
    assert abs(pred - v["value"]) <= v["tolerance"] * v["value"], (
        f"{rid}: {v['quantity']} = {pred:.6g}, measured {v['value']:.6g} +- {v['error']:.2g}, "
        f"tolerance {v['tolerance']}")


def test_every_tff_with_full_domain_is_validated():
    """A record whose domain covers its whole Dalitz region carries at least one
    measured rate; the restricted-domain ones say why they carry none."""
    for rid in TFF_IDS:
        data, _ = _entry(rid)
        if data["validation"]:
            assert any(v["computation"]["kind"] != "slope" for v in data["validation"])
        else:
            assert re.search(r"[Nn]o validation entry", data["notes"]), rid


def test_omega_puzzle_is_visible():
    """The alternatives for omega -> pi0 gamma* differ near the endpoint by tens of
    percent, and only the mu+mu- (NA60) record approaches BR(omega -> pi0 mu+ mu-)."""
    M, mp, mmu = _mass("omega"), _mass("pi0"), _mass("mu")
    bg = _br(f"pdg-omega-pi0gamma@{VERSION}")
    meas = _br(f"pdg-omega-pi0mumu@{VERSION}")
    preds = {}
    for rid in ("omega-pi0-tff", "omega-pi0-tff-a2", "omega-pi0-tff-vmd"):
        r = rec.load(f"{rid}@{VERSION}")
        preds[rid] = landsberg_ratio(M, mp, mmu, lambda q2: abs(r.value(q2)) ** 2) * bg
    assert preds["omega-pi0-tff"] > preds["omega-pi0-tff-a2"] > preds["omega-pi0-tff-vmd"]
    assert preds["omega-pi0-tff-vmd"] < 0.6 * meas
