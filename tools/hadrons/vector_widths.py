"""
# vector_widths.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Partial widths of a massive vector boson X with vector couplings to the
Standard Model fermions, with its hadronic decays below 2 GeV taken from
e+e- -> hadrons data through vector-meson dominance.

    L = X_mu sum_f fbar gamma^mu (v_f + a_f gamma^5) f      (charged fermions)
      + X_mu sum_l g_nu_l  nubar_l gamma^mu P_L nu_l          (neutrinos)

Charged leptons and the c and b quarks decay perturbatively,

    Gamma(X -> f fbar) = N_c m/(12 pi) [v^2 (1 + 2r) + a^2 (1 - 4r)] sqrt(1 - 4r),
    r = m_f^2/m^2,

with N_c = 3 for quarks, and a neutrino flavour gives g_nu^2 m/(24 pi).

The light-quark (u, d, s) decays are hadronic.  Below 2 GeV each exclusive
final state F is a sum over the rho, omega and phi contributions measured in
e+e- -> F (Ilten, Soreq, Williams, Xue, arXiv:1801.04847, eqs. 2.15-2.18),

    Gamma(X -> F) = m/(12 pi) sum_V c_V(X)^2 R_V^F(m)
                  + m/(12 pi) 2 c_omega(X) c_phi(X) R_{omega phi}^F(m),
    c_V(X) = r_V Tr[Q_X T_V],

where Q_X = diag(v_u, v_d, v_s), T_V is the meson's U(3) generator and r_V
a fixed prefactor, so that for the photon (v_q = e Q_q) the sum returns
R^F(m) = sigma(e+e- -> F)/sigma(e+e- -> mu+mu-).  The curves R_V^F are the
DarkCast data files in data/darkcast/ (see its README); between their points
they are interpolated linearly, as DarkCast does.

Above the data (2 GeV by default) the light quarks are perturbative with the
O(alpha_s) correction, N_c v_q^2 m/(12 pi) (1 + alpha_s(m)/pi), and alpha_s
runs at one loop from alpha_s(m_Z).  DarkCast instead holds every curve at its
2 GeV value; `above_data="hold"` reproduces that.

Axial couplings to the light quarks are not supported (DarkCast treats them
through tau-decay spectral functions, arXiv:2206.08563); a model with
non-zero a_u, a_d or a_s is refused rather than computed wrongly.
"""
from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data" / "darkcast"
DARKCAST_COMMIT = "5a2a53a8984827be06e2939e6c3705f79d180048"
DARKCAST_REPO = "https://gitlab.com/darkcast/releases"
DATA_MAX_GEV = 2.0

HBARC_GEV_M = 1.973269804e-16
E_CHARGE = math.sqrt(4 * math.pi / 137.035999084)   # e at q^2 = 0
ALPHA_S_MZ = 0.1180
MZ_GEV = 91.1876

# Masses for the perturbative channels (GeV): lepton masses, heavy-quark
# pole masses in the width, and the open-flavour thresholds 2 m_D0 and 2 m_B+,
# below which a heavy-quark pair cannot hadronize (the J/psi, psi(2S) and
# Upsilon resonances are not modelled).
LEPTON_MASS = {"e": 0.51099895e-3, "mu": 0.1056583755, "tau": 1.77686}
HEAVY_QUARK_MASS = {"c": 1.67, "b": 4.78}
OPEN_FLAVOUR_THRESHOLD = {"c": 2 * 1.86484, "b": 2 * 5.27934}
LIGHT_QUARKS = ("u", "d", "s")
CHARGED = ("e", "mu", "tau", "u", "d", "s", "c", "b")
NEUTRINOS = ("nue", "numu", "nutau")

# U(3) generators (diagonal in u, d, s) and the prefactors r_V of 1801.04847.
GENERATOR = {
    "rho0": (0.5, -0.5, 0.0),
    "omega": (0.5, 0.5, 0.0),
    "phi": (0.0, 0.0, 1 / math.sqrt(2)),
}
PREFACTOR = {"rho0": 2.0, "omega": 6.0, "phi": 3.0 * math.sqrt(2)}

# Exclusive final states and the meson contributions measured for each.
CHANNELS: Dict[str, List[Tuple[str, ...]]] = {
    "pi+_pi-": [("rho0",)],
    "pi+_pi-_pi+_pi-": [("rho0",)],
    "pi+_pi-_pi0_pi0": [("rho0",)],
    "pi+_pi-_pi0": [("omega",), ("phi",), ("omega", "phi")],
    "pi0_gamma": [("omega",)],
    "K_K": [("phi",)],
    "K_K_pi": [("phi",)],
    "other": [("rho0",), ("omega",), ("phi",)],
}

# Couplings of each built-in model, in units of its gauge coupling g:
# vector couplings v_f to the charged fermions and g_nu to the left-handed
# neutrinos.  The dark photon's g is epsilon times e.
PRESETS: Dict[str, Dict[str, float]] = {
    "dark_photon": {"e": -1, "mu": -1, "tau": -1, "u": 2 / 3, "d": -1 / 3,
                    "s": -1 / 3, "c": 2 / 3, "b": -1 / 3,
                    "nue": 0, "numu": 0, "nutau": 0},
    "b_minus_l": {"e": -1, "mu": -1, "tau": -1, "u": 1 / 3, "d": 1 / 3,
                  "s": 1 / 3, "c": 1 / 3, "b": 1 / 3,
                  "nue": -1, "numu": -1, "nutau": -1},
    "baryon_number": {"e": 0, "mu": 0, "tau": 0, "u": 1 / 3, "d": 1 / 3,
                      "s": 1 / 3, "c": 1 / 3, "b": 1 / 3,
                      "nue": 0, "numu": 0, "nutau": 0},
    "lmu_minus_ltau": {"e": 0, "mu": 1, "tau": -1, "u": 0, "d": 0, "s": 0,
                       "c": 0, "b": 0, "nue": 0, "numu": 1, "nutau": -1},
}


class Curve:
    """One DarkCast curve R(m), linear between points and held at its edges."""

    def __init__(self, path: Path):
        self.path = path
        xs, ys = [], []
        for line in path.read_text().splitlines():
            line = line.split("#")[0].split()
            if len(line) >= 2:
                xs.append(float(line[0]))
                ys.append(float(line[1]))
        if not xs:
            raise ValueError(f"no data in {path}")
        self.xs, self.ys = xs, ys

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def __call__(self, m: float) -> float:
        xs, ys = self.xs, self.ys
        if m <= xs[0]:
            return ys[0]
        if m >= xs[-1]:
            return ys[-1]
        i = bisect_left(xs, m)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (m - x0) / (x1 - x0)


# Final states for an SLHA DECAY block, by PDG id.  Exclusive channels map
# one to one; K Kbar is split into K+K- and K_S K_L (C = -1) by isospin with
# P-wave phase space, beta^3; K Kbar pi and "other", which are not single
# final states, become the quark pair of their meson (rho0 and omega half
# u ubar and half d dbar, phi s sbar) for the shower to hadronize.
PDG = {"e": 11, "mu": 13, "tau": 15, "u": 2, "d": 1, "s": 3, "c": 4, "b": 5,
       "nue": 12, "numu": 14, "nutau": 16}
EXCLUSIVE_PDG = {
    "pi+_pi-": (211, -211),
    "pi+_pi-_pi0": (211, -211, 111),
    "pi+_pi-_pi+_pi-": (211, -211, 211, -211),
    "pi+_pi-_pi0_pi0": (211, -211, 111, 111),
    "pi0_gamma": (111, 22),
}
KAON_MASS = {"charged": 0.493677, "neutral": 0.497611}
MESON_QUARKS = {"rho0": ((0.5, (2, -2)), (0.5, (1, -1))),
                "omega": ((0.5, (2, -2)), (0.5, (1, -1))),
                "phi": ((1.0, (3, -3)),)}

# Quarkonia the data do not describe: (mass, width) in GeV, and the quark
# that couples the boson to them.
QUARKONIA = {"J/psi": (3.0969, 9.26e-5, "c"), "psi(2S)": (3.6861, 2.94e-4, "c"),
             "Upsilon(1S)": (9.4603, 5.4e-5, "b"), "Upsilon(2S)": (10.0233, 3.2e-5, "b"),
             "Upsilon(3S)": (10.3552, 2.0e-5, "b"), "Upsilon(4S)": (10.5794, 2.05e-2, "b")}
HEAVY_LIMIT_GEV = 20.0


_CURVES: Dict[Tuple[str, Tuple[str, ...]], Curve] = {}


def curve(channel: str, mesons: Tuple[str, ...]) -> Curve:
    key = (channel, mesons)
    if key not in _CURVES:
        _CURVES[key] = Curve(DATA_DIR / f"rf.{channel}.{'_'.join(mesons)}.dat")
    return _CURVES[key]


def data_files() -> List[Dict[str, str]]:
    """The DarkCast files this module reads, with their SHA-256."""
    out = []
    for ch, parts in CHANNELS.items():
        for mesons in parts:
            c = curve(ch, mesons)
            out.append({"file": f"data/darkcast/{c.path.name}", "sha256": c.sha256})
    return out


def alpha_s(m: float) -> float:
    """One-loop alpha_s(m) from alpha_s(m_Z), with n_f changing at m_b and m_c."""
    def run(a, q_from, q_to, nf):
        b0 = (33 - 2 * nf) / (12 * math.pi)
        return a / (1 + a * b0 * math.log(q_to ** 2 / q_from ** 2))
    mc, mb = 1.27, 4.18   # MSbar masses as the n_f thresholds
    if m >= mb:
        return run(ALPHA_S_MZ, MZ_GEV, m, 5)
    a_mb = run(ALPHA_S_MZ, MZ_GEV, mb, 5)
    if m >= mc:
        return run(a_mb, mb, m, 4)
    return run(run(a_mb, mb, mc, 4), mc, m, 3)


def fermion_width(m: float, mf: float, v: float, a: float, nc: float) -> float:
    if m <= 2 * mf:
        return 0.0
    r = mf ** 2 / m ** 2
    beta = math.sqrt(1 - 4 * r)
    return nc * m / (12 * math.pi) * (v ** 2 * (1 + 2 * r) + a ** 2 * (1 - 4 * r)) * beta


def meson_coupling(vector: Dict[str, float], meson: str) -> float:
    t = GENERATOR[meson]
    return PREFACTOR[meson] * (t[0] * vector["u"] + t[1] * vector["d"] + t[2] * vector["s"])


def widths(m: float, vector: Dict[str, float], axial: Optional[Dict[str, float]] = None,
           above_data: str = "perturbative", data_max: float = DATA_MAX_GEV) -> Dict:
    """Partial widths (GeV) at mass m for couplings already multiplied by g.

    `vector` maps each charged fermion to v_f and each neutrino flavour to
    its left-handed coupling; `axial` maps charged fermions to a_f.
    """
    axial = axial or {}
    if any(axial.get(q, 0.0) for q in LIGHT_QUARKS):
        raise ValueError("axial couplings to u, d or s are not supported")
    if above_data not in ("perturbative", "hold"):
        raise ValueError("above_data must be 'perturbative' or 'hold'")

    channels: Dict[str, float] = {}
    components: Dict[str, Dict[str, float]] = {}
    for lep, ml in LEPTON_MASS.items():
        channels[f"{lep}+_{lep}-"] = fermion_width(m, ml, vector.get(lep, 0.0), axial.get(lep, 0.0), 1)
    for nu in NEUTRINOS:
        channels[f"{nu}_{nu}bar"] = vector.get(nu, 0.0) ** 2 * m / (24 * math.pi)
    for q, mq in HEAVY_QUARK_MASS.items():
        open_ = m > OPEN_FLAVOUR_THRESHOLD[q]
        channels[f"{q}_{q}bar"] = fermion_width(m, mq, vector.get(q, 0.0), axial.get(q, 0.0), 3) if open_ else 0.0

    if m <= data_max or above_data == "hold":
        regime = "data" if m <= data_max else "held at the data edge"
        for ch, parts in CHANNELS.items():
            comp = {}
            for mesons in parts:
                cs = [meson_coupling(vector, x) for x in mesons]
                weight = cs[0] ** 2 if len(cs) == 1 else 2 * cs[0] * cs[1]
                comp["_".join(mesons)] = m / (12 * math.pi) * weight * curve(ch, mesons)(m)
            components[ch] = comp
            channels[ch] = sum(comp.values())
    else:
        regime = "perturbative"
        k = 1 + alpha_s(m) / math.pi
        for q in LIGHT_QUARKS:
            channels[f"{q}_{q}bar"] = 3 * vector.get(q, 0.0) ** 2 * m / (12 * math.pi) * k

    hadronic = sum(w for ch, w in channels.items()
                   if ch in CHANNELS or ch in ("u_ubar", "d_dbar", "s_sbar", "c_cbar", "b_bbar"))
    total = sum(channels.values())
    return {"mass_gev": m, "light_quark_regime": regime, "channels": channels,
            "components": components, "hadronic": hadronic, "total": total}


def photon_like(vector: Dict[str, float]) -> bool:
    """True when the light-quark couplings are proportional to the charges."""
    q = [vector.get(f, 0.0) for f in LIGHT_QUARKS]
    scale = q[0] / (2 / 3) if q[0] else 0.0
    return bool(scale) and all(abs(x - scale * c) <= 1e-9 * abs(scale)
                               for x, c in zip(q, (2 / 3, -1 / 3, -1 / 3)))


def warnings(m: float, vector: Dict[str, float]) -> List[str]:
    """What the calculation leaves out at mass m for these couplings."""
    out = []
    for name, (mv, width, q) in QUARKONIA.items():
        if vector.get(q, 0.0) and abs(m - mv) < max(10 * width, 0.01):
            out.append(f"within {abs(m - mv) * 1e3:.1f} MeV of the {name}, whose mixing "
                       f"with the boson is not modelled")
    if m > HEAVY_LIMIT_GEV:
        out.append("above 20 GeV: mixing with the Z, decays to top quarks and to "
                   "bosons are not included")
    if m <= DATA_MAX_GEV and any(vector.get(q, 0.0) for q in LIGHT_QUARKS) \
            and not photon_like(vector):
        out.append("the split into exclusive hadronic channels for couplings not "
                   "proportional to the quark charges rests on assigning each channel "
                   "to the rho, omega or phi (arXiv:1801.04847)")
    return out


def hadronic_final_states(m: float, channel: str, components: Dict[str, float]
                          ) -> List[Tuple[float, Tuple[int, ...], str]]:
    """(width, PDG ids, comment) of one data channel's SLHA entries."""
    total = sum(components.values())
    if channel in EXCLUSIVE_PDG:
        return [(total, EXCLUSIVE_PDG[channel], channel)]
    if channel == "K_K":
        w = {k: (1 - 4 * mk ** 2 / m ** 2) ** 1.5 if m > 2 * mk else 0.0
             for k, mk in KAON_MASS.items()}
        norm = sum(w.values())
        if not norm:
            return []
        return [(total * w["charged"] / norm, (321, -321), "K+ K- (isospin, P-wave)"),
                (total * w["neutral"] / norm, (310, 130), "K_S K_L (isospin, P-wave)")]
    out = []
    for key, width in components.items():
        for frac, pair in MESON_QUARKS[key]:
            out.append((width * frac, pair, f"{channel} via {key}, hadronized by the shower"))
    return out


def final_states(result: Dict) -> List[Tuple[float, Tuple[int, ...], str]]:
    """(width, PDG ids, comment) for every channel of a widths() result."""
    m, out = result["mass_gev"], []
    for ch, width in result["channels"].items():
        if width <= 0:
            continue
        if ch in result["components"]:
            out += hadronic_final_states(m, ch, result["components"][ch])
            continue
        f = ch.split("_")[0].rstrip("+-")
        out.append((width, (PDG[f], -PDG[f]), ch))
    merged: Dict[Tuple[int, ...], List] = {}
    for width, ids, comment in out:
        if width > 0:
            entry = merged.setdefault(ids, [0.0, []])
            entry[0] += width
            entry[1].append(comment)
    return [(w, ids, "; ".join(c)) for ids, (w, c) in merged.items()]


def slha_block(pdg: int, result: Dict, label: str = "X") -> str:
    """An SLHA DECAY block for a widths() result."""
    total = result["total"]
    lines = [f"DECAY {pdg:>9d} {total:.8e}   # {label}, m = {result['mass_gev']:.6g} GeV; "
             f"hadrons {result['light_quark_regime']} (arXiv:1801.04847 below 2 GeV)"]
    if total > 0:
        lines.append("#        BR         NDA      ID1       ID2  ...")
        for width, ids, comment in final_states(result):
            lines.append(f"   {width / total:.8e}   {len(ids)}   "
                         + "  ".join(f"{i:>8d}" for i in ids) + f"   # {comment}")
    return "\n".join(lines)
