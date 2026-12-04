"""
# meson_decays.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Light new states from meson decays, with the hadronic matrix elements taken
from cited records (records.py) and the masses, widths and branching
fractions from the PDG records.

A light vector X with couplings v_q to the quarks (in the convention of
vector_widths.py, couplings already multiplied by the gauge coupling):

  P -> gamma X    BR = 2 R_P^2 (1 - m^2/M^2)^3 |F_P(m^2)|^2 BR(P -> gamma gamma)
                  (Batell, Pospelov, Ritz, arXiv:0906.5614, for the dark photon,
                  where R_P = epsilon), with R_P the ratio of the P -> gamma X
                  and P -> gamma gamma anomaly couplings,
                  R_P = sum_q c_q Q_q v_q w_q / (e sum_q c_q Q_q^2 w_q),
                  c the flavour content of P and w_q the inverse decay
                  constants of the flavour basis. For couplings proportional
                  to the charges (a dark photon) R_P = epsilon exactly; for other
                  couplings the eta and eta' values use the quark-flavour mixing
                  scheme (MIXING below), which is flagged as uncited.

A fermion pair chi chibar of charge eps e and mass m (a millicharged
particle, or any pair produced through the photon's coupling):

  P -> gamma chi chibar   (Kroll, Wada, Phys. Rev. 98 (1955) 1355; Landsberg,
                           Phys. Rept. 128 (1985) 301), with the mass kept everywhere:
     dBR/dq2 = (2 alpha eps^2 / 3 pi) BR(P -> gamma gamma) (1/q2) (1 - q2/M^2)^3
               (1 + 2 m^2/q2) sqrt(1 - 4 m^2/q2) |F_P(q2)|^2,   4 m^2 < q2 < M^2
  V -> chi chibar         BR = eps^2 BR(V -> e+e-) beta (1 + 2m^2/M^2) / [beta_e (1 + 2m_e^2/M^2)]
  V -> pi0 chi chibar     (omega, phi; Landsberg 1985)
     dBR/dq2 = (alpha eps^2 / 3 pi) BR(V -> pi0 gamma) (1/q2) (1 + 2m^2/q2) sqrt(1 - 4m^2/q2)
               [ (1 + q2/(M^2 - m_pi^2))^2 - 4 M^2 q2/(M^2 - m_pi^2)^2 ]^(3/2) |F_V(q2)|^2

Each result names the records (id@version) it used. The form-factor and
branching-fraction uncertainties are propagated by evaluating at the record's
one-sigma band (fully correlated in q2), which is conservative.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import records as rec
from . import vector_widths as vw

ALPHA = 1 / 137.035999084
M_E = 0.51099895e-3
MASSES_FILE = Path(__file__).resolve().parents[2] / "data" / "hadrons" / "pdg_masses.json"

# Record ids, as written by the meson-record set (data/hadrons/records/).
TFF = {"pi0": "pi0-tff", "eta": "eta-tff", "etaprime": "etaprime-tff",
       "omega_pi0": "omega-pi0-tff", "phi_pi0": "phi-pi0-tff"}
BR_GG = {"pi0": "pdg-pi0-gammagamma", "eta": "pdg-eta-gammagamma", "etaprime": "pdg-etaprime-gammagamma"}
BR_EE = {"rho0": "pdg-rho-ee", "omega": "pdg-omega-ee", "phi": "pdg-phi-ee", "jpsi": "pdg-jpsi-ee",
         "psi2s": "pdg-psi2s-ee", "upsilon1s": "pdg-upsilon1s-ee"}
BR_PI0G = {"omega": "pdg-omega-pi0gamma", "phi": "pdg-phi-pi0gamma"}

# Flavour content in (u, d, s) and the weights 1/f_q, 1/f_s of the quark-flavour
# basis. MIXING is the quark-flavour scheme's angle and decay constants
# (Feldmann, Kroll, Stech): NOT YET IN THE LITERATURE COLLECTION; used only for
# eta and eta' with couplings not proportional to the charges, and flagged.
MIXING = {"phi_deg": 39.3, "fq_over_fpi": 1.07, "fs_over_fpi": 1.34, "cite": None}
Q = {"u": 2 / 3, "d": -1 / 3, "s": -1 / 3}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("'", "prime").replace("′", "prime"))


def masses() -> Dict[str, Dict]:
    """PDG masses and widths, keyed pi0, eta, etaprime, rho0, omega, phi, jpsi, psi2s, upsilon1s."""
    if not MASSES_FILE.is_file():
        raise rec.RecordError(f"{MASSES_FILE} is missing")
    data = json.loads(MASSES_FILE.read_text())
    return {_norm(k): v for k, v in data["values"].items()}


def _flavour(parent: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(flavour content c_q, weights w_q) for pi0, eta, eta'."""
    if parent == "pi0":
        return {"u": 1 / math.sqrt(2), "d": -1 / math.sqrt(2), "s": 0.0}, {"u": 1.0, "d": 1.0, "s": 1.0}
    phi = math.radians(MIXING["phi_deg"])
    w = {"u": 1 / MIXING["fq_over_fpi"], "d": 1 / MIXING["fq_over_fpi"], "s": 1 / MIXING["fs_over_fpi"]}
    if parent == "eta":
        return {"u": math.cos(phi) / math.sqrt(2), "d": math.cos(phi) / math.sqrt(2), "s": -math.sin(phi)}, w
    if parent == "etaprime":
        return {"u": math.sin(phi) / math.sqrt(2), "d": math.sin(phi) / math.sqrt(2), "s": math.cos(phi)}, w
    raise ValueError(parent)


def anomaly_ratio(parent: str, vector: Dict[str, float]) -> Tuple[float, bool]:
    """(R_P, uses_uncited_mixing) for a vector with quark couplings v_q (times g)."""
    c, w = _flavour(parent)
    num = sum(c[q] * Q[q] * vector.get(q, 0.0) * w[q] for q in Q)
    den = vw.E_CHARGE * sum(c[q] * Q[q] ** 2 * w[q] for q in Q)
    r = num / den
    k = vector.get("u", 0.0) / Q["u"]
    scale = max(abs(vector.get(q, 0.0)) for q in Q) or 1.0
    charge_like = all(abs(vector.get(q, 0.0) - k * Q[q]) <= 1e-9 * scale for q in Q)
    return r, (parent != "pi0" and not charge_like)


def _ff_abs2(ref: str, q2: float) -> Tuple[float, float, str]:
    r = rec.load(ref)
    out = r.evaluate(q2, of="abs2")
    return out["value"], out["uncertainty"], r.id


def _ff_max(ref: str) -> float:
    """The largest q2 the form-factor record is valid for (inf if unbounded)."""
    var = rec.load(ref).data.get("variable") or {}
    return float(var.get("max", math.inf)) if var.get("outside", "refuse") == "refuse" else math.inf


def _const(ref: str) -> Tuple[float, float, str]:
    r = rec.load(ref)
    return r.values["value"], r.errors.get("value", 0.0), r.id


def p_to_gamma_x(parent: str, m: float, vector: Dict[str, float]) -> Optional[Dict]:
    """BR(P -> gamma X) for a vector X of mass m."""
    M = masses()[parent]["mass_gev"]
    if m >= M:
        return None
    R, uncited = anomaly_ratio(parent, vector)
    f2, df2, fid = _ff_abs2(TFF[parent], m * m)
    bgg, dbgg, bid = _const(BR_GG[parent])
    ps = (1 - m * m / (M * M)) ** 3
    br = 2 * R * R * ps * f2 * bgg
    err = br * math.hypot(df2 / f2 if f2 else 0.0, dbgg / bgg)
    out = {"parent": parent, "process": f"{parent} -> gamma X", "branching_fraction": br, "uncertainty": br and err,
           "records": [fid, bid], "anomaly_ratio": R}
    if uncited:
        out["warning"] = ("eta/eta' mixing (quark-flavour scheme, phi = 39.3 deg, f_q, f_s) is not yet cited "
                          "in the hadrons literature collection")
    return out


def _grid(lo: float, hi: float, n: int) -> List[float]:
    """Points in q2, logarithmic from lo to hi (lo > 0)."""
    return [lo * (hi / lo) ** (k / (n - 1)) for k in range(n)]


def _integrate(xs: List[float], ys: List[float]) -> float:
    return sum((xs[k + 1] - xs[k]) * (ys[k + 1] + ys[k]) / 2 for k in range(len(xs) - 1))


def p_to_gamma_pair(parent: str, m: float, eps: float, n: int = 400) -> Optional[Dict]:
    """BR(P -> gamma chi chibar) and its dBR/dq2, for a pair of charge eps e and mass m."""
    M = masses()[parent]["mass_gev"]
    lo, hi = 4 * m * m, M * M
    if lo >= hi:
        return None
    full = hi
    hi = min(hi, _ff_max(TFF[parent]))
    if lo >= hi:
        return {"parent": parent, "process": f"{parent} -> gamma chi chibar",
                "skipped": f"the form factor {TFF[parent]} is not available above q2 = {hi} GeV^2"}
    bgg, dbgg, bid = _const(BR_GG[parent])
    q2s = _grid(lo * (1 + 1e-9), hi * (1 - 1e-9), n)
    dens, up, dn, fid = [], [], [], None
    for q2 in q2s:
        f2, df2, fid = _ff_abs2(TFF[parent], q2)
        k = (2 * ALPHA * eps ** 2 / (3 * math.pi)) * bgg / q2 * (1 - q2 / hi) ** 3 \
            * (1 + 2 * m * m / q2) * math.sqrt(max(0.0, 1 - 4 * m * m / q2))
        dens.append(k * f2)
        up.append(k * (f2 + df2))
        dn.append(k * max(f2 - df2, 0.0))
    br = _integrate(q2s, dens)
    band = (_integrate(q2s, up) - _integrate(q2s, dn)) / 2
    out = {"parent": parent, "process": f"{parent} -> gamma chi chibar", "branching_fraction": br,
           "uncertainty": math.hypot(band, br * dbgg / bgg), "records": [fid, bid],
           "spectrum": {"q2_gev2": q2s, "dbr_dq2": dens}}
    if hi < full * (1 - 1e-6):
        out["truncated"] = {"q2_max_gev2": hi, "kinematic_q2_max_gev2": full,
                            "note": "integrated only where the form factor record is valid; a lower bound"}
    return out


def v_to_pair(parent: str, m: float, eps: float) -> Optional[Dict]:
    """BR(V -> chi chibar) for a pair of charge eps e and mass m."""
    M = masses()[parent]["mass_gev"]
    if 2 * m >= M:
        return None
    bee, dbee, bid = _const(BR_EE[parent])
    kin = math.sqrt(1 - 4 * m * m / M ** 2) * (1 + 2 * m * m / M ** 2)
    kin_e = math.sqrt(1 - 4 * M_E ** 2 / M ** 2) * (1 + 2 * M_E ** 2 / M ** 2)
    br = eps ** 2 * bee * kin / kin_e
    return {"parent": parent, "process": f"{parent} -> chi chibar", "branching_fraction": br,
            "uncertainty": br * dbee / bee, "records": [bid]}


def v_to_pi0_pair(parent: str, m: float, eps: float, n: int = 400) -> Optional[Dict]:
    """BR(V -> pi0 chi chibar) for omega and phi."""
    ms = masses()
    M, mpi = ms[parent]["mass_gev"], ms["pi0"]["mass_gev"]
    lo, hi = 4 * m * m, (M - mpi) ** 2
    if lo >= hi:
        return None
    full = hi
    hi = min(hi, _ff_max(TFF[f"{parent}_pi0"]))
    if lo >= hi:
        return {"parent": parent, "process": f"{parent} -> pi0 chi chibar",
                "skipped": f"the form factor {TFF[f'{parent}_pi0']} is not available above q2 = {hi} GeV^2"}
    bpg, dbpg, bid = _const(BR_PI0G[parent])
    d = M * M - mpi * mpi
    q2s = _grid(lo * (1 + 1e-9), hi * (1 - 1e-9), n)
    dens, up, dn, fid = [], [], [], None
    for q2 in q2s:
        f2, df2, fid = _ff_abs2(TFF[f"{parent}_pi0"], q2)
        lam = max(0.0, (1 + q2 / d) ** 2 - 4 * M * M * q2 / d ** 2)
        k = (ALPHA * eps ** 2 / (3 * math.pi)) * bpg / q2 * (1 + 2 * m * m / q2) \
            * math.sqrt(max(0.0, 1 - 4 * m * m / q2)) * lam ** 1.5
        dens.append(k * f2)
        up.append(k * (f2 + df2))
        dn.append(k * max(f2 - df2, 0.0))
    br = _integrate(q2s, dens)
    band = (_integrate(q2s, up) - _integrate(q2s, dn)) / 2
    out = {"parent": parent, "process": f"{parent} -> pi0 chi chibar", "branching_fraction": br,
           "uncertainty": math.hypot(band, br * dbpg / bpg), "records": [fid, bid],
           "spectrum": {"q2_gev2": q2s, "dbr_dq2": dens}}
    if hi < full * (1 - 1e-6):
        out["truncated"] = {"q2_max_gev2": hi, "kinematic_q2_max_gev2": full,
                            "note": "integrated only where the form factor record is valid; a lower bound"}
    return out


def light_state_decays(state: str, m: float, vector: Optional[Dict[str, float]] = None, eps: float = 0.0,
                       parents: Optional[List[str]] = None, n: int = 400) -> List[Dict]:
    """Every open meson decay to the light state at mass m.

    state "vector": a vector X with quark couplings `vector` (two-body P -> gamma X).
    state "pair": a fermion pair of charge eps e (Dalitz-type and vector-meson decays).
    """
    out = []
    if state == "vector":
        for p in parents or ["pi0", "eta", "etaprime"]:
            r = p_to_gamma_x(p, m, vector or {})
            if r:
                out.append(r)
    elif state == "pair":
        for p in parents or ["pi0", "eta", "etaprime", "rho0", "omega", "phi", "jpsi", "psi2s", "upsilon1s"]:
            if p in BR_GG:
                r = p_to_gamma_pair(p, m, eps, n)
            elif p in BR_EE:
                r = v_to_pair(p, m, eps)
            else:
                raise ValueError(f"unknown parent {p}")
            if r:
                out.append(r)
            if p in BR_PI0G:
                try:
                    r2 = v_to_pi0_pair(p, m, eps, n)
                except rec.RecordError as exc:
                    r2 = {"parent": p, "process": f"{p} -> pi0 chi chibar", "skipped": str(exc)}
                if r2:
                    out.append(r2)
    else:
        raise ValueError("state must be 'vector' or 'pair'")
    return out


# ------------------------------------------------- spectra for MesonDecayToLLP

def energy_table(channel: Dict, m: float, bins: int = 80, samples: int = 200000, seed: int = 1
                 ) -> Tuple[List[float], List[float]]:
    """The parent-rest-frame energy spectrum of ONE chi from a three-body decay,
    as (x, pdf) with x = 2 E*/M_parent, for MesonDecayToLLP's `table` type.

    q2 is sampled from the channel's dBR/dq2; the virtual photon recoils
    against the photon (P -> gamma chi chibar) or the pi0 (V -> pi0 chi chibar),
    and chi is emitted in its rest frame with the distribution
    1 + cos^2 theta + (4 m^2/q2) sin^2 theta about the virtual photon's
    direction (the transverse virtual photon of a Dalitz decay; Landsberg 1985).
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    ms = masses()
    M = ms[channel["parent"]]["mass_gev"]
    recoil = ms["pi0"]["mass_gev"] if "pi0 chi" in channel["process"] else 0.0
    q2s = np.asarray(channel["spectrum"]["q2_gev2"])
    dens = np.asarray(channel["spectrum"]["dbr_dq2"])
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(q2s))])
    cdf /= cdf[-1]
    q2 = np.interp(rng.random(samples), cdf, q2s)
    # cos(theta) from 1 + c^2 + r (1 - c^2), r = 4 m^2 / q2, by rejection
    r = 4 * m * m / q2
    c = np.empty(samples)
    todo = np.arange(samples)
    while todo.size:
        cand = rng.uniform(-1, 1, todo.size)
        w = (1 + cand ** 2 + r[todo] * (1 - cand ** 2)) / 2.0 / np.maximum(1.0, r[todo])
        ok = rng.random(todo.size) < w
        c[todo[ok]] = cand[ok]
        todo = todo[~ok]
    sq = np.sqrt(q2)
    e_gs = (M * M + q2 - recoil ** 2) / (2 * M)                   # virtual photon energy, parent frame
    p_gs = np.sqrt(np.maximum(e_gs ** 2 - q2, 0.0))
    gam, bet = e_gs / sq, p_gs / e_gs
    k = np.sqrt(np.maximum(q2 / 4 - m * m, 0.0))
    e_chi = gam * (sq / 2 + bet * k * c)
    x = 2 * e_chi / M
    hist, edges = np.histogram(x, bins=bins, range=(0.0, float(x.max()) * (1 + 1e-9)), density=True)
    centres = 0.5 * (edges[1:] + edges[:-1])
    return [float(v) for v in centres], [float(v) for v in hist]


def write_llp_spectra(channels: List[Dict], m: float, coupling: float, out_dir: str, tag: str = "") -> List[Dict]:
    """Write one spectrum file per channel for MesonDecayToLLP, and return its
    grid entries {parent, m_phi_gev, spectrum_spec, B_hat}.

    B_hat is the branching fraction divided by coupling^2 and multiplied by the
    number of new particles per decay (2 for a pair), so a flux built with it
    counts every chi. Two-body decays are written as `two_body` spectra.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    ms = masses()
    grid = []
    for ch in channels:
        if "branching_fraction" not in ch or not ch["branching_fraction"]:
            continue
        p = ch["parent"]
        pair = "chi chibar" in ch["process"]
        mult = 2 if pair else 1
        b_hat = ch["branching_fraction"] / coupling ** 2 * mult
        name = f"{p}_{ch['process'].split('-> ')[1].replace(' ', '')}_m{m:.6g}{tag}"
        if "spectrum" in ch:
            x, pdf = energy_table(ch, m)
            path = os.path.join(out_dir, f"{name}.csv")
            with open(path, "w") as fh:
                fh.write(f"# parent={p} m_phi={m} B_hat={b_hat:.8e} multiplicity={mult} "
                         f"process={ch['process'].replace(' ', '_')} records={','.join(ch['records'])}\n")
                fh.write("x,pdf\n")
                for xi, yi in zip(x, pdf):
                    fh.write(f"{xi:.8e},{yi:.8e}\n")
        else:
            other = m if pair else 0.0                               # V -> chi chibar; P -> gamma X
            path = os.path.join(out_dir, f"{name}.yaml")
            with open(path, "w") as fh:
                fh.write(f"# parent={p} m_phi={m} B_hat={b_hat:.8e} multiplicity={mult} "
                         f"records={','.join(ch['records'])}\ntype: two_body\nm_other_gev: {other}\n")
        grid.append({"parent": p, "parent_mass_gev": ms[p]["mass_gev"], "m_phi_gev": m,
                     "spectrum_spec": path, "B_hat": b_hat, "multiplicity": mult})
    return grid
