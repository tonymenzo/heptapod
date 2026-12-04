"""
# bremsstrahlung.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Light vectors radiated by a proton beam (proton bremsstrahlung), p -> p' V,
in the quasi-real (Fermi-Weizsacker-Williams) approximation.

The rate per primary pp interaction factorises into a splitting function w
and the ratio of the pp cross section after and before the emission,

    d^2N/(dz dpT^2) = w(z, pT^2) * sigma(s') / sigma(s),

where V carries the fraction z of the beam momentum P and transverse momentum
pT (Blumlein and Brunner, arXiv:1311.3870, eqs. MAT1 and MAT5;
Foroughi-Abari and Ritz, arXiv:2108.05900, eq. diffSplit).  With
H = pT^2 + z^2 m_p^2 + (1 - z) m_V^2 two splitting functions are provided.

Why `blumlein_brunner` is the default although the literature collection
recommends the quasi-real prescription of 2108.05900: with the timelike form
factor and the cross section of 2108.05900 it reproduces that paper's own
splitting curve (Fig. 5) within 1.4% and its cross-section curve (Fig. 1)
within 9% (tests/test_bremsstrahlung.py), while this implementation of
`quasi_real` is 17-24% high against the same paper's curve at E_V of 90-100
GeV for a reason not yet found (it lies inside the Lambda_p = 1-2 GeV band).
The default returns to `quasi_real` once that difference is understood. The
reduced invariant s' used here is 2108.05900's; 1311.3870's eq. MAT3 differs
by terms of order m_V^2/s.

`blumlein_brunner` (default; the "modified WW approximation", 1311.3870 eq.
MAT1, used with a timelike form factor and pT < 1 GeV as described in
2108.05900 Sec. "Versions of the WW approximation"):

    w = alpha_V/(2 pi) |F(m_V^2)|^2 (1/H) { [1 + (1-z)^2]/z
          - 2z(1-z) [ (2 m_p^2 + m_V^2)/H - z^2 2 m_p^4/H^2 ]
          + 2z(1-z) [1 + (1-z)^2] m_p^2 m_V^2/H^2 + 2z(1-z)^2 m_V^4/H^2 },

with the form factor at k^2 = m_V^2 only, and pT <= pT_max (1 GeV by
default, the cut of 1311.3870, "p_perp^2 < 1 GeV^2", and of 2108.05900).
The pp cross section is the parametrisation quoted in 1311.3870,

    sigma_pp(s) = Z + B ln^2(s/s0) + Y1 (s1/s)^eta1 - Y2 (s1/s)^eta2,
    Z = 35.45 mb, B = 0.308 mb, Y1 = 42.53 mb, Y2 = 33.34 mb,
    sqrt(s0) = 5.38 GeV, sqrt(s1) = 1 GeV, eta1 = 0.458, eta2 = 0.545.

`quasi_real` (the quasi-real ISR approximation, 2108.05900 eqs.
SplitVectorMain / SplittingVector, FormFactor and FFoffshell):

    w = alpha_V/(2 pi) |F(m_V^2)|^2 F_off^2 (1/H) [ z - z(1-z)(2 m_p^2 + m_V^2)/H
          + H/(2 z m_V^2) ],
    F_off = Lambda_p^4 / (Lambda_p^4 + (H/z)^2),   Lambda_p = 1.5 GeV (1-2 GeV band),

with the non-single-diffractive cross section of 2108.05900 (eq. after
"Likhoded"), sigma_NSD(s) = 1.76 + 19.8 (s/GeV^2)^0.057 mb.  The bracket was
checked against the vertex function I_V of the same paper's appendix (eq.
MatElemSum and the line defining I_V): the two agree term by term.  There is
no pT cut in this approximation; F_off suppresses large virtuality.  The
2108.05900 total cross section sigma_tot(s) = 34.4 + 0.3 ln^2(s/s0) +
13.1 (s/s0)^-0.45 + 7.4 (s/s0)^-0.55 mb, s0 = 15.98 GeV^2, is available as
cross_section="far2022_total" (transcribed as written, with the + sign on the
last term).

The reduced invariant: for a fixed target s = 2 m_p (E + m_p) and
s' = 2 m_p ((1 - z) P + m_p) (2108.05900 Sec. "ISR in non-single diffractive
scattering", "s' = 2m_p(p(1-z)+m_p)"; 1311.3870 eq. MAT5 writes
s' = 2M(E_p - E_V), which differs by O(m/E)).  For colliding beams of energy
E each, s = 4E^2 and s' = (1 - z) s, the same reduced-momentum rule applied to
the radiating beam; only the beam moving towards +z radiates into the record.

Kinematic validity (1311.3870 eq. "Eq:approx": E_p, E_V, E_p - E_V >> M,
m_V, pT; 2108.05900 eqs. KinConditions and kin2) is imposed as in
2108.05900: "we demand that the variable on the left of each inequality ...
be at most 20% of the right hand side".  For both splittings we require
max(m_p, m_V, pT) <= 0.2 E_V, 0.2 (E_p - E_V) and 0.2 E_p, and for
quasi_real also H/(4 z (1-z)^2 P^2) <= 0.2.  `validity_fraction` changes the
20%; z_min and z_max restrict z further.

The vector's couplings.  For L = X_mu sum_q g_q qbar gamma^mu q, the proton
current is split into isovector and isoscalar parts,

    sum_q g_q qbar gamma q = (g_u - g_d) (ubar u - dbar d)/2
                           + 3 (g_u + g_d) (ubar u + dbar d)/6,

and the extended-VMD fit of Faessler, Krivoruchenko, Martemyanov
(arXiv:0910.5589) writes F_1^p = F^rho + F^omega with F^rho the matrix
element of (ubar u - dbar d)/2 (charge 1/2) and F^omega that of
(ubar u + dbar d)/6 (charge 1/2).  The coupling of X to the proton at
k^2 = m_V^2 is therefore

    G(k^2) = (g_u - g_d) F^rho(k^2) + 3 (g_u + g_d) F^omega(k^2),

G(0) = 2 g_u + g_d, and alpha_V |F|^2 above means |G(m_V^2)|^2/(4 pi).  For
the photon (g_q = e Q_q) G = e F_1^p; for baryon number (g_u = g_d = g/3)
only the omega family contributes, as in deNiverville et al.
(arXiv:1609.01770, "For the baryonic portal, we retain only the isoscalar
components").  The strange-quark coupling is not used: the proton has no net
strangeness and the fit has no phi family.  F^rho and F^omega are the
isovector and isoscalar terms of the record proton-f1-timelike-vmd (FKM
masses and widths, coefficients as written in 2108.05900).

Not included: radiation from the target, single-diffractive and elastic
topologies (suppressed by ISR-FSR interference, 2108.05900), the
second-order (Pauli, F_2) coupling, and nuclear effects beyond the ratio
sigma(s')/sigma(s), in which the nuclear factor cancels (1311.3870, below
eq. MAT3).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from . import records as rec
from . import vector_widths as vw

# PDG 2026 (pdgapi.lbl.gov/summaries/S016M, "2022 CODATA"): 938.27208943 MeV
M_PROTON = 0.93827208943
DEFAULT_FF_RECORD = "proton-f1-timelike-vmd@1.0.0"
SPLITTINGS = ("blumlein_brunner", "quasi_real")
CROSS_SECTIONS = ("bb2014", "far2022_nsd", "far2022_total")
DEFAULT_CROSS_SECTION = {"blumlein_brunner": "bb2014", "quasi_real": "far2022_nsd"}
LAMBDA_P_GEV = 1.5            # 2108.05900: "central value of 1.5 GeV", band [1, 2]
PT_MAX_BB_GEV = 1.0           # 1311.3870 "p_perp^2 < 1 GeV^2"; 2108.05900 "p_T < 1 GeV"
VALIDITY_FRACTION = 0.2       # 2108.05900: "at most 20% of the right hand side"


# ------------------------------------------------------------------ couplings

def quark_couplings(model: str, coupling: float = 1.0,
                    vector: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """g_u, g_d, g_s for a preset of vector_widths (times its gauge coupling;
    epsilon e for the dark photon) or for custom couplings times `coupling`."""
    if model == "custom":
        v = vector or {}
        return {q: coupling * float(v.get(q, 0.0)) for q in ("u", "d", "s")}
    if model not in vw.PRESETS:
        raise ValueError(f"unknown model {model!r}; one of {sorted(vw.PRESETS)} or custom")
    g = coupling * (vw.E_CHARGE if model == "dark_photon" else 1.0)
    return {q: g * vw.PRESETS[model][q] for q in ("u", "d", "s")}


def proton_couplings(gq: Dict[str, float]) -> Dict[str, float]:
    """Isovector and isoscalar weights of F^rho and F^omega, and G(0)."""
    gu, gd = gq.get("u", 0.0), gq.get("d", 0.0)
    return {"isovector": gu - gd, "isoscalar": 3.0 * (gu + gd), "charge": 2.0 * gu + gd}


# ------------------------------------------------------------------ form factor

class TimelikeFormFactor:
    """The isovector and isoscalar parts of a vmd record of F_1^p."""

    def __init__(self, ref: str = DEFAULT_FF_RECORD, data_dir=None):
        self.record = rec.load(ref, data_dir)
        if self.record.form != "vmd":
            raise ValueError(f"{self.record.id}: need a vmd record, got {self.record.form}")
        iso = self.record.settings.get("isospin")
        if not iso:
            raise ValueError(f"{self.record.id}: the record does not split isovector/isoscalar")
        self.parts = {k: [int(i) for i in v] for k, v in iso.items()}
        self.id = self.record.id

    def _subset(self, idx: List[int]) -> Dict[str, float]:
        out = {}
        for new, i in enumerate(idx, start=1):
            for stem in ("c_", "m_", "Gamma_"):
                if f"{stem}{i}" in self.record.values:
                    out[f"{stem}{new}"] = self.record.values[f"{stem}{i}"]
        return out

    def components(self, k2: float) -> Dict[str, complex]:
        k2 = self.record._check_domain(k2)
        return {k: rec.evaluate_form("vmd", {}, self._subset(idx), k2) for k, idx in self.parts.items()}

    def f1p(self, k2: float) -> complex:
        c = self.components(k2)
        return c["isovector"] + c["isoscalar"]

    def coupling(self, k2: float, pc: Dict[str, float]) -> complex:
        """G(k^2) = (g_u - g_d) F^rho + 3 (g_u + g_d) F^omega."""
        c = self.components(k2)
        return pc["isovector"] * c["isovector"] + pc["isoscalar"] * c["isoscalar"]


# ------------------------------------------------------------------ pp cross sections (mb)

def sigma_bb2014(s: float) -> float:
    """1311.3870, the parametrisation below eq. MAT3 (PDG 2010 values)."""
    Z, B, Y1, Y2 = 35.45, 0.308, 42.53, 33.34
    s0, s1, e1, e2 = 5.38 ** 2, 1.0, 0.458, 0.545
    return Z + B * math.log(s / s0) ** 2 + Y1 * (s1 / s) ** e1 - Y2 * (s1 / s) ** e2


def sigma_far2022_nsd(s: float) -> float:
    """2108.05900, sigma_NSD(s) = 1.76 + 19.8 (s/GeV^2)^0.057 mb."""
    return 1.76 + 19.8 * s ** 0.057


def sigma_far2022_total(s: float) -> float:
    """2108.05900, sigma_tot(s) as written (s0 = 15.98 GeV^2, eta = 0.45, 0.55)."""
    s0 = 15.98
    return 34.4 + 0.3 * math.log(s / s0) ** 2 + 13.1 * (s / s0) ** -0.45 + 7.4 * (s / s0) ** -0.55


SIGMA = {"bb2014": sigma_bb2014, "far2022_nsd": sigma_far2022_nsd, "far2022_total": sigma_far2022_total}


# ------------------------------------------------------------------ kinematics

class Beam:
    """A proton beam of energy E (GeV): on a fixed target (lab frame) or one
    of two colliding beams of energy E each (centre-of-mass frame)."""

    def __init__(self, energy_gev: float, mode: str = "fixed_target"):
        if mode not in ("fixed_target", "collider"):
            raise ValueError("beam mode must be 'fixed_target' or 'collider'")
        if energy_gev <= M_PROTON:
            raise ValueError("beam energy must exceed the proton mass")
        self.E, self.mode = float(energy_gev), mode
        self.P = math.sqrt(self.E ** 2 - M_PROTON ** 2)

    def s(self) -> float:
        if self.mode == "fixed_target":
            return 2.0 * M_PROTON * (self.E + M_PROTON)
        return 4.0 * self.E ** 2

    def s_prime(self, z: float) -> float:
        if self.mode == "fixed_target":
            return 2.0 * M_PROTON * ((1.0 - z) * self.P + M_PROTON)
        return (1.0 - z) * self.s()


def h_function(z: float, pt2: float, m: float) -> float:
    return pt2 + z * z * M_PROTON ** 2 + (1.0 - z) * m * m


def bracket_bb(z: float, pt2: float, m: float) -> float:
    """(1/H){...} of 1311.3870 eq. MAT1, per unit alpha'/(2 pi)."""
    M2, m2 = M_PROTON ** 2, m * m
    H = h_function(z, pt2, m)
    t = ((1 + (1 - z) ** 2) / z
         - 2 * z * (1 - z) * ((2 * M2 + m2) / H - z * z * 2 * M2 * M2 / H ** 2)
         + 2 * z * (1 - z) * (1 + (1 - z) ** 2) * M2 * m2 / H ** 2
         + 2 * z * (1 - z) ** 2 * m2 * m2 / H ** 2)
    return t / H


def bb_pt_integral(z: float, m: float, pt2_max: float) -> float:
    """1311.3870 eq. MAT1pt: the pT^2 integral of eq. MAT1, per unit alpha'/(2 pi)."""
    M2, m2 = M_PROTON ** 2, m * m
    A = (1 - z) * m2 + z * z * M2
    x = pt2_max
    return ((1 + (1 - z) ** 2) / z * math.log(1 + x / A)
            - 2 * z * (1 - z) * (2 * M2 + m2) * x / (A * (x + A))
            + 2 * z * (1 - z) * (2 * z * z * M2 * M2 + (1 + (1 - z) ** 2) * M2 * m2 + (1 - z) * m2 * m2)
            * x * (x + 2 * A) / (2 * (x + A) ** 2 * A ** 2))


def bracket_qr(z: float, pt2: float, m: float) -> float:
    """(1/H)[...] of 2108.05900 eq. SplitVectorMain, per unit alpha/(2 pi)."""
    H = h_function(z, pt2, m)
    return (z - z * (1 - z) * (2 * M_PROTON ** 2 + m * m) / H + H / (2 * z * m * m)) / H


def offshell_ff(z: float, pt2: float, m: float, lam: float = LAMBDA_P_GEV) -> float:
    """2108.05900 eq. FFoffshell with p'^2 - m_p^2 = -H/z."""
    v = h_function(z, pt2, m) / z
    return lam ** 4 / (lam ** 4 + v * v)


# ------------------------------------------------------------------ the flux

class Bremsstrahlung:
    """d^2N/(dz dpT^2) per primary pp interaction for one vector and beam."""

    def __init__(self, beam: Beam, mass_gev: float, gq: Dict[str, float],
                 splitting: str = "blumlein_brunner", cross_section: str = "",
                 ff: Optional[TimelikeFormFactor] = None, lambda_p: float = LAMBDA_P_GEV,
                 validity_fraction: float = VALIDITY_FRACTION):
        if splitting not in SPLITTINGS:
            raise ValueError(f"splitting must be one of {SPLITTINGS}")
        cross_section = cross_section or DEFAULT_CROSS_SECTION[splitting]
        if cross_section not in SIGMA:
            raise ValueError(f"cross_section must be one of {CROSS_SECTIONS}")
        if mass_gev <= 0:
            raise ValueError("the vector mass must be positive")
        self.beam, self.m, self.splitting = beam, float(mass_gev), splitting
        self.cross_section, self.lambda_p = cross_section, float(lambda_p)
        self.validity_fraction = float(validity_fraction)
        self.ff = ff if ff is not None else TimelikeFormFactor()
        self.pc = proton_couplings(gq)
        G = self.ff.coupling(self.m ** 2, self.pc)
        self.coupling_abs2 = abs(G) ** 2                  # |G(m_V^2)|^2
        self.alpha_eff = self.coupling_abs2 / (4 * math.pi)
        self.sigma = SIGMA[cross_section]
        self.sigma_s = self.sigma(beam.s())

    def form_factor_abs2(self) -> float:
        """|G(m^2)/G(0)|^2, the effective |F|^2 (None-safe when G(0) = 0)."""
        g0 = self.pc["charge"]
        return self.coupling_abs2 / g0 ** 2 if g0 else float("nan")

    def valid(self, z: float, pt2: float) -> bool:
        f = self.validity_fraction
        if f <= 0:
            return 0.0 < z < 1.0
        P = self.beam.P
        ev = math.sqrt((z * P) ** 2 + pt2 + self.m ** 2)
        scale = max(M_PROTON, self.m, math.sqrt(pt2))
        if not (scale <= f * ev and scale <= f * (self.beam.E - ev) and scale <= f * self.beam.E):
            return False
        if self.splitting == "quasi_real":
            H = h_function(z, pt2, self.m)
            if H / (4 * z * (1 - z) ** 2 * P * P) > f:
                return False
        return True

    def d2n(self, z: float, pt2: float) -> float:
        """d^2N/(dz dpT^2) (GeV^-2) per primary interaction, no cuts applied."""
        if not 0.0 < z < 1.0:
            return 0.0
        if self.splitting == "blumlein_brunner":
            w = self.alpha_eff / (2 * math.pi) * bracket_bb(z, pt2, self.m)
        else:
            w = (self.alpha_eff / (2 * math.pi) * bracket_qr(z, pt2, self.m)
                 * offshell_ff(z, pt2, self.m, self.lambda_p) ** 2)
        return w * self.sigma(self.beam.s_prime(z)) / self.sigma_s

    def d2n_dE_dcos(self, energy: float, theta: float) -> float:
        """d^2N/(dE_V dcos theta_V) with the Jacobian 2|k|E_V/P (2108.05900,
        "The Jacobian ... = 2kE_k/p_p")."""
        if energy <= self.m:
            return 0.0
        k = math.sqrt(energy ** 2 - self.m ** 2)
        z = k * math.cos(theta) / self.beam.P
        pt2 = (k * math.sin(theta)) ** 2
        return self.d2n(z, pt2) * 2 * k * energy / self.beam.P

    def cells(self, n_z: int = 120, n_pt: int = 60, z_min: float = 0.0, z_max: float = 1.0,
              pt_max: Optional[float] = None, theta_min: float = 0.0,
              theta_max: Optional[float] = None, apply_validity: bool = True
              ) -> List[Tuple[float, float, float]]:
        """(z, pT^2, weight) on a grid: z uniform, pT^2 uniform in ln H (so
        dpT^2 = H du); weight = d2n * dz * dpT^2 for cells passing the cuts.
        The cuts are applied at each cell's centre."""
        if pt_max is None:
            pt_max = PT_MAX_BB_GEV if self.splitting == "blumlein_brunner" else 10.0
        lo, hi = max(z_min, 1e-6), min(z_max, 1 - 1e-6)
        if hi <= lo:
            return []
        out = []
        dz = (hi - lo) / n_z
        for i in range(n_z):
            z = lo + (i + 0.5) * dz
            pt2_hi = pt_max ** 2
            if theta_max is not None:
                pt2_hi = min(pt2_hi, (z * self.beam.P * math.tan(theta_max)) ** 2)
            pt2_lo = (z * self.beam.P * math.tan(theta_min)) ** 2 if theta_min > 0 else 0.0
            if pt2_hi <= pt2_lo:
                continue
            A = z * z * M_PROTON ** 2 + (1 - z) * self.m ** 2
            u0, u1 = math.log(A + pt2_lo), math.log(A + pt2_hi)
            du = (u1 - u0) / n_pt
            for j in range(n_pt):
                H = math.exp(u0 + (j + 0.5) * du)
                pt2 = H - A
                if apply_validity and not self.valid(z, pt2):
                    continue
                w = self.d2n(z, pt2) * dz * H * du
                if w > 0:
                    out.append((z, pt2, w))
        return out

    def total(self, **kw) -> float:
        return sum(c[2] for c in self.cells(**kw))
