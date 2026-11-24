"""
# weak.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Leptonic decays of charged pseudoscalar mesons, P -> l N, and tau -> P N, for
a neutral lepton N of any mass: a Standard Model neutrino (m_N = 0, |U|^2 = 1)
or a heavy neutral lepton with mixing |U_alpha|^2. The decay constants, CKM
elements and G_F come from cited records (records.py), the masses and
lifetimes from data/hadrons/pdg_masses.json.

  Gamma(P -> l_alpha N) = G_F^2 f_P^2 m_P^3 |V_UD|^2 |U_alpha|^2 / (8 pi)
                          [y_N^2 + y_l^2 - (y_N^2 - y_l^2)^2] sqrt(lambda(1, y_N^2, y_l^2)),
                          y = m / m_P                       (Bondarenko et al. 2018, Eq. (A.11))
  Gamma(tau -> P N)     = G_F^2 f_P^2 m_tau^3 |V_UD|^2 |U_tau|^2 / (16 pi)
                          [(1 - y_N^2)^2 - y_P^2 (1 + y_N^2)] sqrt(lambda(1, y_N^2, y_P^2)),
                          y = m / m_tau                     (Bondarenko et al. 2018, Eq. (2.6))

with lambda(a, b, c) = a^2 + b^2 + c^2 - 2ab - 2ac - 2bc and f_P in the
normalisation f_pi ~ 130 MeV. For m_N = 0 and |U|^2 = 1 they are the Standard
Model rates G_F^2 f_P^2 |V|^2 m_P m_l^2 (1 - m_l^2/m_P^2)^2 / (8 pi) and
G_F^2 f_P^2 |V|^2 m_tau^3 (1 - m_P^2/m_tau^2)^2 / (16 pi).

The rates are at tree level. With s_ew=True they are multiplied by the
short-distance electroweak factor S_EW (record s-ew); the long-distance
electromagnetic corrections, which depend on the final state, are never
included, and a result says so. A width for a Majorana N counts one charge
state of the lepton; the conjugate mode of the antiparticle parent is the
same.

The uncertainty is that of f_P, |V_UD| and (with s_ew) S_EW, combined in
quadrature; the masses' uncertainties are negligible here and not included.

Semileptonic decays P -> P' l nu of a pseudoscalar to a pseudoscalar, with a
massless neutrino (FLAG 2024, Eq. (eq:DtoPiKFull), with eta_EW^2 -> S_EW):

  dGamma/dq^2 = G_F^2 |V|^2 / (24 pi^3) (1 - m_l^2/q^2)^2
                [ (1 + m_l^2/(2 q^2)) |p|^3 |f_+(q^2)|^2
                  + 3 m_l^2/(8 q^2) |p| (m_P^2 - m_P'^2)^2/m_P^2 |f_0(q^2)|^2 ],
  |p| = sqrt(lambda(m_P^2, m_P'^2, q^2)) / (2 m_P),

integrated over m_l^2 < q^2 < (m_P - m_P')^2 by Simpson's rule. f_+ and f_0
are the components of a form-factor record; the uncertainty of the width
propagates the record's parameter errors and correlations (numerical
derivatives), and adds those of |V| and S_EW in quadrature.
"""
from __future__ import annotations

import json
import math
from typing import Dict, Optional

from . import records as rec

MASSES_FILE = rec.DATA_DIR.parent / "pdg_masses.json"
HBAR_GEV_S = 6.582119569e-25

# Parent: (decay-constant record, CKM record); each default can be replaced by an alternative record id.
PARENTS = {
    "piplus": ("fpi", "ckm-vud"),
    "kplus": ("fk", "ckm-vus"),
    "dplus": ("fd", "ckm-vcd"),
    "dsplus": ("fds", "ckm-vcs"),
    "bplus": ("fb", "ckm-vub"),
    "bcplus": ("fbc", "ckm-vcb"),
}
LEPTONS = ("e", "mu", "tau")


def masses() -> Dict[str, Dict]:
    return json.loads(MASSES_FILE.read_text())["values"]


def kallen(a: float, b: float, c: float) -> float:
    return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c


def _constant(ref: str):
    r = rec.load(ref)
    return r.values["value"], r.errors.get("value", 0.0), r.id


def _inputs(parent: str, decay_constant: Optional[str], ckm: Optional[str], s_ew: bool):
    if parent not in PARENTS:
        raise rec.RecordError(f"unknown parent {parent!r}; one of {sorted(PARENTS)}")
    fid, vid = PARENTS[parent]
    f, df, fref = _constant(decay_constant or fid)
    v, dv, vref = _constant(ckm or vid)
    g, _, gref = _constant("g-fermi")
    used = [fref, vref, gref]
    rel2 = (2 * df / f) ** 2 + (2 * dv / v) ** 2
    factor = 1.0
    if s_ew:
        s, ds, sref = _constant("s-ew")
        factor, rel2 = s, rel2 + (ds / s) ** 2
        used.append(sref)
    return f, v, g, factor, math.sqrt(rel2), used


def _result(width, rel, used, s_ew, closed=False, **extra):
    out = {"width_gev": width, "uncertainty_gev": width * rel, "records": used,
           "corrections": ("tree level times S_EW" if s_ew else "tree level")
           + "; long-distance electromagnetic corrections not included"}
    if closed:
        out["closed"] = True
    out.update(extra)
    return out


def leptonic_width(parent: str, lepton: str, m_n: float = 0.0, u2: float = 1.0,
                   decay_constant: Optional[str] = None, ckm: Optional[str] = None,
                   s_ew: bool = False) -> Dict:
    """Gamma(P -> l N) in GeV for parent in PARENTS, lepton in e, mu, tau, and the branching
    fraction from the parent's lifetime where it is known."""
    if lepton not in LEPTONS:
        raise rec.RecordError(f"unknown lepton {lepton!r}; one of {LEPTONS}")
    m = masses()
    mp, ml = m[parent]["mass_gev"], m[lepton]["mass_gev"]
    f, v, g, factor, rel, used = _inputs(parent, decay_constant, ckm, s_ew)
    if ml + m_n >= mp:
        return _result(0.0, 0.0, used, s_ew, closed=True)
    yl2, yn2 = (ml / mp) ** 2, (m_n / mp) ** 2
    width = (g * g * f * f * mp ** 3 * v * v * u2 / (8 * math.pi)
             * (yn2 + yl2 - (yn2 - yl2) ** 2) * math.sqrt(kallen(1.0, yn2, yl2))) * factor
    out = _result(width, rel, used, s_ew)
    gam = m[parent].get("width_gev")
    if gam:
        out["branching_fraction"] = width / gam
    return out


def tau_to_meson_width(meson: str, m_n: float = 0.0, u2: float = 1.0,
                       decay_constant: Optional[str] = None, ckm: Optional[str] = None,
                       s_ew: bool = False) -> Dict:
    """Gamma(tau -> P N) in GeV for P = piplus or kplus, and the branching fraction."""
    if meson not in ("piplus", "kplus"):
        raise rec.RecordError("tau -> P N is defined here for P = piplus, kplus")
    m = masses()
    mt, mp = m["tau"]["mass_gev"], m[meson]["mass_gev"]
    f, v, g, factor, rel, used = _inputs(meson, decay_constant, ckm, s_ew)
    if mp + m_n >= mt:
        return _result(0.0, 0.0, used, s_ew, closed=True)
    yp2, yn2 = (mp / mt) ** 2, (m_n / mt) ** 2
    width = (g * g * f * f * mt ** 3 * v * v * u2 / (16 * math.pi)
             * ((1 - yn2) ** 2 - yp2 * (1 + yn2)) * math.sqrt(kallen(1.0, yn2, yp2))) * factor
    out = _result(width, rel, used, s_ew)
    out["branching_fraction"] = width / m["tau"]["width_gev"]
    return out


# Process: (form-factor record, parent, daughter, CKM record). The parent and daughter are keys
# of pdg_masses.json; the form factors are those of the record's own flavour assignment.
SEMILEPTONIC = {
    "k0-pi": ("kpi-ff", "k0", "piplus", "ckm-vus"),
    "d0-k": ("dk-ff", "d0", "kplus", "ckm-vcs"),
    "b0-pi": ("bpi-ff", "b0", "piplus", "ckm-vub"),
    "b0-d": ("bd-ff", "b0", "dplus", "ckm-vcb"),
    "bs-k": ("bsk-ff", "bs0", "kplus", "ckm-vub"),
    "bs-ds": ("bsds-ff", "bs0", "dsplus", "ckm-vcb"),
}
# The lifetime that turns a width into a branching fraction, where it is not the parent's own: the
# K_L -> pi+- l-+ nu rate equals Gamma(K0 -> pi- l+ nu), since K_L is half K0 and half K0bar.
LIFETIME_OF = {"k0": "k0l"}


def _simpson(f, a, b, n):
    n += n % 2
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + sum((4 if k % 2 else 2) * f(a + k * h) for k in range(1, n)))


def semileptonic_width(process: str, lepton: str, form_factors: Optional[str] = None,
                       ckm: Optional[str] = None, s_ew: bool = False, n: int = 400) -> Dict:
    """Gamma(P -> P' l nu) in GeV for a process in SEMILEPTONIC (massless neutrino), and the
    branching fraction from the parent's lifetime where it is known."""
    if process not in SEMILEPTONIC:
        raise rec.RecordError(f"unknown process {process!r}; one of {sorted(SEMILEPTONIC)}")
    if lepton not in LEPTONS:
        raise rec.RecordError(f"unknown lepton {lepton!r}; one of {LEPTONS}")
    fid, parent, daughter, vid = SEMILEPTONIC[process]
    r = rec.load(form_factors or fid)
    m = masses()
    mp, md, ml = m[parent]["mass_gev"], m[daughter]["mass_gev"], m[lepton]["mass_gev"]
    v, dv, vref = _constant(ckm or vid)
    g, _, gref = _constant("g-fermi")
    used = [r.id, vref, gref]
    factor, rel2 = 1.0, (2 * dv / v) ** 2
    if s_ew:
        se, dse, sref = _constant("s-ew")
        factor, rel2 = se, rel2 + (dse / se) ** 2
        used.append(sref)
    lo, hi = ml * ml, (mp - md) ** 2
    if lo >= hi:
        return _result(0.0, 0.0, used, s_ew, closed=True)
    # The record's range is the physical region with its own masses; PDG masses can put the endpoint a
    # little beyond it. Within 0.1% the integral stops at the record's edge; beyond that it is refused.
    edge = (r.data.get("variable") or {}).get("max", math.inf)
    capped = None
    if hi > edge:
        if (hi - edge) / hi > 1e-3:
            raise rec.RecordError(f"{r.id}: q2 up to {hi} is beyond the record's range ({edge})")
        capped, hi = hi, edge
    pref = g * g * v * v / (24 * math.pi ** 3) * factor

    def width(params):
        def dgdq2(q2):
            p = math.sqrt(max(kallen(mp * mp, md * md, q2), 0.0)) / (2 * mp)
            fp = abs(r.value(q2, params, "f_plus")) ** 2
            f0 = abs(r.value(q2, params, "f_zero")) ** 2 if ml > 0 else 0.0
            return (1 - lo / q2) ** 2 * ((1 + lo / (2 * q2)) * p ** 3 * fp
                                         + 3 * lo / (8 * q2) * p * (mp * mp - md * md) ** 2 / (mp * mp) * f0)
        return pref * _simpson(dgdq2, lo, hi, n)

    central = width(r.values)
    grads = []
    for name in r.names:
        h = (abs(r.values[name]) or 1.0) * 1e-5
        up = dict(r.values, **{name: r.values[name] + h})
        dn = dict(r.values, **{name: r.values[name] - h})
        grads.append((width(up) - width(dn)) / (2 * h))
    var_ff = sum(grads[i] * grads[j] * r.corr[i][j] * r.errors[a] * r.errors[b]
                 for i, a in enumerate(r.names) for j, b in enumerate(r.names))
    rel = math.sqrt(max(var_ff, 0.0) / central ** 2 + rel2)
    out = _result(central, rel, used, s_ew)
    if capped is not None:
        out["q2_max_note"] = (f"the kinematic endpoint {capped:.6g} GeV^2 from the PDG masses is beyond the record's "
                              f"range; the integral stops at {edge:.6g} GeV^2")
    gam = m[LIFETIME_OF.get(parent, parent)].get("width_gev")
    if gam:
        out["branching_fraction"] = central / gam
    return out
