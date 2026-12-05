"""
# nuclear.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Nuclear and atomic form factors for coherent production on nuclei, from the
cited records in data/hadrons/records (records.py).

Helm nuclear form factor (records nuclear-helm-<element>@1.0.0), Lewin and
Smith, Astropart. Phys. 6 (1996) 87, Eqs. (4.7), (4.10), (4.11):

  F(q) = 3 j1(q R)/(q R) exp(-q^2 s^2/2)
  R^2  = c^2 + (7/3) pi^2 a^2 - 5 s^2,   c = 1.23 A^(1/3) - 0.60 fm,  a = 0.52 fm,  s = 0.9 fm

Atomic G2 of Tsai / Kim-Tsai as written in Bjorken, Essig, Schuster, Toro,
Phys. Rev. D 80 (2009) 075018 (arXiv:0906.0580), Appendix A (record
nuclear-g2-tsai@1.0.0), with t = -q^2 > 0 in GeV^2:

  G2_el(t) = (a^2 t/(1 + a^2 t))^2 (1/(1 + t/d))^2 Z^2,
             a = 111 Z^(-1/3)/m_e,  d = 0.164 GeV^2 A^(-2/3)
  G2_in(t) = (a'^2 t/(1 + a'^2 t))^2 [(1 + t (mu_p^2 - 1)/(4 m_p^2)) / (1 + t/0.71 GeV^2)^4]^n Z,
             a' = 773 Z^(-2/3)/m_e,  mu_p = 2.79

and the effective photon flux (BEST Appendix A, the equation labelled ChiExp)

  chi = int_{t_min}^{t_max} dt (t - t_min)/t^2 G2(t),

with, for an electron of energy E0 radiating an A' of mass m (as BEST use for
their Fig. 10), t_min = (m^2/2 E0)^2 and t_max = m^2. The effective photon
flux of the Weizsacker-Williams approximation is alpha chi/pi.

The power n of the inelastic nuclear factor: BEST print n = 2, but their own
Fig. 10 is reproduced (to 0.5 %) only with n = 1, which is the record's
default (see the record's parameter inelastic_nuclear_power). The G2 product
forms are implemented here because records.FORMS has no form for them; the
record's own (rational) form is the screening factor (y/(1 + y))^2 they share.

Not implemented: the Weizsacker-Williams cross section for e Z -> e Z A'
(BEST Appendix A gives it; no independent value was available to validate it
against), the G1 form factor (negligible, BEST), and Fermi or Fourier-Bessel
charge densities (de Vries et al. 1987, not transcribed).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import records

HBARC_GEV_FM = records.HBARC_GEV_FM
J1_FIRST_ZERO = 4.493409457909064            # first positive zero of the spherical Bessel j1
TSAI_RECORD = "nuclear-g2-tsai@1.0.0"

# Element symbol -> (Z, A of the most abundant stable isotope) for the Helm records.
HELM_TARGETS: Dict[str, Tuple[int, int]] = {
    "C": (6, 12), "Al": (13, 27), "Si": (14, 28), "Ar": (18, 40), "Fe": (26, 56),
    "Cu": (29, 63), "Ge": (32, 74), "Xe": (54, 132), "W": (74, 184), "Pb": (82, 208),
}
BY_Z = {z: (sym, a) for sym, (z, a) in HELM_TARGETS.items()}


# ------------------------------------------------------------------ targets

def resolve_target(target) -> Tuple[Optional[str], int, int]:
    """(symbol, Z, A) from an element symbol ("W"), a Z (74), or a pair (Z, A).
    A symbol or a bare Z resolves only for the elements with a Helm record."""
    if isinstance(target, str):
        key = target.strip()
        key = key[:1].upper() + key[1:].lower()
        if key not in HELM_TARGETS:
            raise ValueError(f"unknown target {target!r}; one of {sorted(HELM_TARGETS)} or give (Z, A)")
        z, a = HELM_TARGETS[key]
        return key, z, a
    if isinstance(target, (list, tuple)):
        if len(target) != 2:
            raise ValueError("a target pair must be (Z, A)")
        z, a = int(target[0]), int(target[1])
        if z < 1 or a < z:
            raise ValueError(f"invalid nucleus Z = {z}, A = {a}")
        known = BY_Z.get(z)
        return (known[0] if known and known[1] == a else None), z, a
    z = int(target)
    if z not in BY_Z:
        raise ValueError(f"no default A for Z = {z}; give (Z, A)")
    return BY_Z[z][0], z, BY_Z[z][1]


# ------------------------------------------------------------------ Helm

def lewin_smith_radius(A: float, c_slope: float = 1.23, c_offset: float = -0.60,
                       a: float = 0.52, s: float = 0.9) -> float:
    """Helm radius R in fm, Lewin-Smith Eqs. (4.10), (4.11). The defaults are the
    Lewin-Smith values; helm() passes the ones read from a record."""
    c = c_slope * A ** (1.0 / 3.0) + c_offset
    return math.sqrt(c * c + 7.0 / 3.0 * math.pi ** 2 * a * a - 5.0 * s * s)


def helm_record(symbol: str, data_dir: Optional[Path] = None) -> records.Record:
    return records.load(f"nuclear-helm-{symbol.lower()}", data_dir)


def helm(q_gev: float, target, data_dir: Optional[Path] = None) -> Dict:
    """Helm F(q) for a target. A target with its own record uses the record; another
    (Z, A) uses the Lewin-Smith formula with the parameters of the nearest record
    in A, and says so."""
    sym, z, a_num = resolve_target(target)
    if sym is not None:
        rec = helm_record(sym, data_dir)
        out = rec.evaluate(q_gev)
        out.update(R_fm=rec.values["R"], s_fm=rec.values["s"], Z=z, A=a_num, method="record")
        return out
    near = min(HELM_TARGETS, key=lambda k: abs(HELM_TARGETS[k][1] - a_num))
    rec = helm_record(near, data_dir)
    v = rec.values
    r = lewin_smith_radius(a_num, v["c_slope"], v["c_offset"], v["a"], v["s"])
    var = rec.data.get("variable", {})
    if not var.get("min", 0.0) <= q_gev <= var.get("max", math.inf):
        raise records.RecordError(f"q = {q_gev} GeV outside the Helm records' range "
                                  f"[{var.get('min')}, {var.get('max')}] GeV")
    f = records.evaluate_form("helm", {}, {"R": r, "s": v["s"]}, q_gev).real
    return {"record": rec.id, "x": q_gev, "value": f, "uncertainty": 0.0, "R_fm": r, "s_fm": v["s"],
            "Z": z, "A": a_num,
            "method": f"Lewin-Smith Eqs. (4.10), (4.11) at A = {a_num} with the parameters of {rec.id}"}


# ------------------------------------------------------------------ Tsai G2

def tsai_parameters(record: Optional[records.Record] = None) -> Dict[str, float]:
    rec = record or records.load(TSAI_RECORD)
    return dict(rec.values)


def _screening(y: float, record: records.Record) -> float:
    """(y/(1+y))^2 through the record's rational form; written out for large y
    (above the record's domain, where it is 1 to within 2/y)."""
    if y <= record.data["variable"]["max"]:
        return record.value(y).real
    return (y / (1.0 + y)) ** 2


def tsai_scales(Z: int, A: float, p: Dict[str, float]) -> Dict[str, float]:
    """a and a' in GeV^-1, d in GeV^2."""
    return {"a": p["a_el_coeff"] * Z ** (-1.0 / 3.0) / p["m_e"],
            "a_prime": p["a_in_coeff"] * Z ** (-2.0 / 3.0) / p["m_e"],
            "d": p["d_coeff"] * A ** (-2.0 / 3.0)}


class TsaiG2:
    """G2_el and G2_in of BEST Appendix A for one atom (Z, A), t in GeV^2."""

    def __init__(self, Z: int, A: float, record: Optional[records.Record] = None,
                 inelastic_nuclear_power: Optional[float] = None):
        self.record = record or records.load(TSAI_RECORD)
        self.p = dict(self.record.values)
        self.Z, self.A = Z, A
        self.n = (self.p["inelastic_nuclear_power"] if inelastic_nuclear_power is None
                  else float(inelastic_nuclear_power))
        s = tsai_scales(Z, A, self.p)
        self.a2, self.ap2, self.d = s["a"] ** 2, s["a_prime"] ** 2, s["d"]

    def elastic(self, t: float) -> float:
        return _screening(self.a2 * t, self.record) / (1.0 + t / self.d) ** 2 * self.Z ** 2

    def inelastic(self, t: float) -> float:
        p = self.p
        nuc = (1.0 + t * (p["mu_p"] ** 2 - 1.0) / (4.0 * p["m_p"] ** 2)) / (1.0 + t / p["lambda2_in"]) ** 4
        return _screening(self.ap2 * t, self.record) * nuc ** self.n * self.Z

    def breakpoints(self) -> List[float]:
        """The t scales where the integrand changes behaviour."""
        return [1.0 / self.a2, 1.0 / self.ap2, self.d, self.p["lambda2_in"]]


_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def _integrate_log(f, lo: float, hi: float, breaks: List[float], per_decade: int = 4) -> float:
    """int_lo^hi f(t) dt in u = ln t, Gauss-Legendre on panels split at the
    breakpoints and at most 1/per_decade decade wide."""
    if hi <= lo:
        return 0.0
    edges = sorted({math.log(lo), math.log(hi)} | {math.log(b) for b in breaks if lo < b < hi})
    total = 0.0
    for u0, u1 in zip(edges, edges[1:]):
        n = max(1, int(math.ceil((u1 - u0) / math.log(10.0) * per_decade)))
        h = (u1 - u0) / n
        for k in range(n):
            a = u0 + k * h
            u = a + 0.5 * h * (_GL_X + 1.0)
            t = np.exp(u)
            total += 0.5 * h * float(np.dot(_GL_W, [f(ti) * ti for ti in t]))
    return total


def chi(Z: int, A: float, t_min: float, t_max: float, record: Optional[records.Record] = None,
        inelastic_nuclear_power: Optional[float] = None) -> Dict:
    """chi = int dt (t - t_min)/t^2 G2(t) from t_min to t_max (GeV^2), split into the
    elastic and inelastic parts. BEST Appendix A, equation ChiExp."""
    if not 0.0 < t_min < t_max:
        raise ValueError("need 0 < t_min < t_max")
    g = TsaiG2(Z, A, record, inelastic_nuclear_power)
    kern = lambda t: (t - t_min) / (t * t)              # noqa: E731
    el = _integrate_log(lambda t: kern(t) * g.elastic(t), t_min, t_max, g.breakpoints())
    inel = _integrate_log(lambda t: kern(t) * g.inelastic(t), t_min, t_max, g.breakpoints())
    return {"record": g.record.id, "Z": Z, "A": A, "t_min": t_min, "t_max": t_max,
            "inelastic_nuclear_power": g.n,
            "chi_elastic": el, "chi_inelastic": inel, "chi": el + inel, "chi_over_Z2": (el + inel) / Z ** 2}


def best_t_limits(beam_energy: float, mass: float) -> Tuple[float, float]:
    """t_min = (m^2/2E0)^2 and t_max = m^2 (BEST Appendix A, as used for their Fig. 10)."""
    if not 0.0 < mass < beam_energy:
        raise ValueError("need 0 < m_A' < E0")
    return (mass * mass / (2.0 * beam_energy)) ** 2, mass * mass


def chi_for_beam(Z: int, A: float, beam_energy: float, mass: float,
                 record: Optional[records.Record] = None,
                 inelastic_nuclear_power: Optional[float] = None) -> Dict:
    """chi for an electron (or photon) of energy E0 producing a state of mass m."""
    t_min, t_max = best_t_limits(beam_energy, mass)
    out = chi(Z, A, t_min, t_max, record, inelastic_nuclear_power)
    out.update(beam_energy_gev=beam_energy, mass_gev=mass)
    return out
