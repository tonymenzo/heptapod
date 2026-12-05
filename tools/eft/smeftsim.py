"""
# smeftsim.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

SMEFTsim U35 parameter cards <-> WCxf, in the {m_W, m_Z, G_F} input scheme.

The target is the UFO ``SMEFTsim_U35_MwScheme_UFO`` of SMEFTsim 3.0
(I. Brivio, arXiv:2012.11343; UFO tag v3.0.2, github.com/SMEFTsim/SMEFTsim
commit db7d4a8). Every convention below was read from that paper and that
UFO, not from memory; the sources are quoted next to each one.

Normalisation
-------------
SMEFTsim writes the dimension-6 Lagrangian as

    L_6 = (1/Lambda^2) sum_a C_a Q_a            (2012.11343 eq. (1.10))

with Lambda the card parameter ``LambdaSMEFT`` (block SMEFTcutoff, default
1 TeV; 2012.11343 Sec. 8.1, and L6cl1..L6cl8 in
FeynRules_source/SMEFTsim_d6_lagrangian.fr, each divided by LambdaSMEFT^2).
The card value of a coefficient is the dimensionless C_a. WCxf's Warsaw
bases are dimensionful (GeV^-2) with L = sum_i C_i O_i, summed over the
non-redundant operators only. Under U(3)^5 the flavour structure is factored
out of each coefficient (2012.11343 Sec. 3.2, eqs. (3.16)-(3.17)):

    (C_a)_{pr(st)} = C_a X_{a,pr(st)}

so a Warsaw coefficient is ``C_card * X / Lambda^2`` with X built from the
tables in 2012.11343 Appendix C (Tables 10-15, the U35 rows), summed over
all flavour indices as in eqs. (3.6)-(3.7) (the "general" convention), and then
reduced to WCxf's non-redundant entries by ``wilson``'s own
``arrays2wcxf_nonred`` (which divides out the symmetry factors).

Flavour basis
-------------
SMEFTsim's fields are in the mass basis of the up quarks and charged leptons,
Y_d = Y_d^(d) V^dagger, Y_u = Y_u^(d), Y_l = Y_l^(d) (2012.11343 eq. (3.1)).
That is WCxf's ``Warsaw up`` basis, which is the basis wilson's own
SMEFTsim_general translator identifies with SMEFTsim
(wilson/translate/smeft_smeftsim.py). The diagonal Yukawas are
Y^(d) = sqrt(2) m / vhat with vhat = (sqrt(2) G_F)^(-1/2) and m the
``ym*`` entries of block YUKAWA (2012.11343 Table 16, ymt = y_t vhat/sqrt2;
FeynRules_source/SMEFTsim_parameters.fr: yu, yd, yl and
vevhat = 1/Sqrt[Sqrt[2] Gf]; UFO parameters.py ``yt = ymt*sqrt(2)/vevhat``).
The CKM matrix is SMEFTsim's Wolfenstein form (2012.11343 eq. (3.5),
SMEFTsim_parameters.fr ``CKM``).

Limits of the mapping
---------------------
- Only the U(3)^5-symmetric part of a general Warsaw set has a U35 card.
  ``warsaw_up_to_card`` projects onto it by least squares and reports the part
  it drops; RG running and EW-scale effects break U(3)^5, so that residual
  is expected to be non-zero after running.
- Yukawa-weighted coefficients (classes 5, 6, 8d and C_Hud) are only
  visible through non-zero Yukawas. With the ``massless`` restrictions
  (ymb, ymt non-zero only) ceH, ceW, ceB, cledq, clequ1, clequ3 have no
  effect, and cquqd1 / cquqd11 (and the 8 pair) fill the same entry
  quqd_3333, so only their sum is determined. Both cases are reported;
  a degenerate sum is given to the unprimed coefficient.
- With a non-trivial CKM matrix the paper's spurion X_dH = V Y_d^(d)
  (eq. (3.18)) is followed. The UFO implements the class-5/6 down-type
  operators with an unrotated doublet (``QLmbar`` in
  FeynRules_source/SMEFTsim_operators.fr), which agrees with the paper for
  V = 1 only, so a warning is raised when V != 1 and those coefficients are
  non-zero. The shipped restriction cards set V = 1.
"""

from __future__ import annotations

import functools
import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from wilson import wcxf
from wilson.util import smeftutil

MODEL = "SMEFTsim_U35_MwScheme_UFO"
SMEFTSIM_VERSION = "3.0.2"
SMEFTSIM_COMMIT = "db7d4a80bdcff424eee27dde71f1eb09ac894039"
PAPER = "arXiv:2012.11343"

# ---------------------------------------------------------------------------
# Card layout. Blocks, codes, names and defaults are those of
# restrict_SMlimit_massless.dat in SMEFTsim_U35_MwScheme_UFO v3.0.2 (all
# fermion masses and Yukawas zero except b and t, CKM = 1; 2012.11343
# Sec. 8.1). In this scheme SMINPUTS holds MW, Gf and aS and MZ sits in
# MASS (2012.11343 Sec. 8.1: "SMINPUTS contains G_F, alpha_s and either
# alpha_em or m_W depending on the input scheme").
# ---------------------------------------------------------------------------
SM_CARD: List[Tuple[str, int, str, float]] = [
    ("SMINPUTS", 1, "MW", 80.387),
    ("SMINPUTS", 2, "Gf", 1.166379e-05),
    ("SMINPUTS", 3, "aS", 0.1179),
    ("MASS", 1, "MD", 0.0),
    ("MASS", 2, "MU", 0.0),
    ("MASS", 3, "MS", 0.0),
    ("MASS", 4, "MC", 0.0),
    ("MASS", 5, "MB", 4.18),
    ("MASS", 6, "MT", 172.76),
    ("MASS", 11, "Me", 0.0),
    ("MASS", 13, "MMU", 0.0),
    ("MASS", 15, "MTA", 0.0),
    ("MASS", 23, "MZ", 91.1876),
    ("MASS", 25, "MH", 125.09),
    ("SWITCHES", 1, "linearPropCorrections", 0.0),
    ("CKMBLOCK", 2, "CKMlambda", 0.0),
    ("CKMBLOCK", 3, "CKMA", 0.0),
    ("CKMBLOCK", 4, "CKMrho", 0.0),
    ("CKMBLOCK", 5, "CKMeta", 0.0),
    ("YUKAWA", 1, "ymdo", 0.0),
    ("YUKAWA", 2, "ymup", 0.0),
    ("YUKAWA", 3, "yms", 0.0),
    ("YUKAWA", 4, "ymc", 0.0),
    ("YUKAWA", 5, "ymb", 4.18),
    ("YUKAWA", 6, "ymt", 172.76),
    ("YUKAWA", 11, "yme", 0.0),
    ("YUKAWA", 13, "ymm", 0.0),
    ("YUKAWA", 15, "ymtau", 0.0),
]
SM_DECAYS: List[Tuple[int, str, float]] = [
    (6, "WT", 1.33),
    (23, "WZ", 2.4952),
    (24, "WW", 2.085),
    (25, "WH", 4.07e-03),
]
SM_DEFAULTS: Dict[str, float] = {n: v for _, _, n, v in SM_CARD}
SM_DEFAULTS.update({n: v for _, n, v in SM_DECAYS})

# Block SMEFT (CP-even) and SMEFTcpv (CP-odd), in UFO order
# (parameters.py of the UFO; the names of 2012.11343 Tables 17 and 20).
SMEFT_BLOCK = [
    "cG", "cW", "cH", "cHbox", "cHDD", "cHG", "cHW", "cHB", "cHWB",
    "ceHRe", "cuHRe", "cdHRe", "ceWRe", "ceBRe", "cuGRe", "cuWRe", "cuBRe",
    "cdGRe", "cdWRe", "cdBRe", "cHl1", "cHl3", "cHe", "cHq1", "cHq3", "cHu",
    "cHd", "cHudRe", "cll", "cll1", "cqq1", "cqq11", "cqq3", "cqq31",
    "clq1", "clq3", "cee", "cuu", "cuu1", "cdd", "cdd1", "ceu", "ced",
    "cud1", "cud8", "cle", "clu", "cld", "cqe", "cqu1", "cqu8", "cqd1",
    "cqd8", "cledqRe", "cquqd1Re", "cquqd11Re", "cquqd8Re", "cquqd81Re",
    "clequ1Re", "clequ3Re",
]
SMEFTCPV_BLOCK = [
    "cGtil", "cWtil", "cHGtil", "cHWtil", "cHBtil", "cHWBtil", "ceWIm",
    "ceBIm", "cuGIm", "cuWIm", "cuBIm", "cdGIm", "cdWIm", "cdBIm", "cHudIm",
    "ceHIm", "cuHIm", "cdHIm", "cledqIm", "cquqd1Im", "cquqd8Im",
    "cquqd11Im", "cquqd81Im", "clequ1Im", "clequ3Im",
]
U35_PARAMS = SMEFT_BLOCK + SMEFTCPV_BLOCK  # 85 real card parameters

# ---------------------------------------------------------------------------
# U35 coefficient -> Warsaw operator and flavour structure X.
#
# Each entry: (root, Warsaw-up name, structure, complex?). The structure
# names are evaluated in _structure(); their definitions are the U35 rows of
# 2012.11343 Tables 10-15 (Appendix C), equivalently eqs. (3.18)-(3.21):
#   "1"        bosonic, no flavour index                    (Table 17)
#   "Yl","Yu"  (Y^dagger)_pr = Y^(d)_pr                     (eq. (3.18))
#   "Yd"       (Y_d^dagger)_pr = (V Y_d^(d))_pr             (eq. (3.18))
#   "d2"       delta_pr                                     (Sec. 3.2, class 7)
#   "Hud"      (Y_u Y_d^dagger)_pr = (Y_u^(d) V Y_d^(d))_pr (eq. (3.19))
#   "dd"       delta_pr delta_st                            (eq. (3.20))
#   "dx"       delta_pt delta_sr  (the primed contraction)  (eq. (3.20))
#   "ee"       (delta_pr delta_st + delta_pt delta_sr)/2    (Table 13, C_ee)
#   "ledq"     (Y_l^(d))_pr (Y_d^(d) V^dagger)_st          (eq. (3.21))
#   "quqd"     (Y_u^(d))_pr (V Y_d^(d))_st                  (eq. (3.21))
#   "quqdx"    (Y_u^(d))_sr (V Y_d^(d))_pt                  (eq. (3.21))
#   "lequ"     (Y_l^(d))_pr (Y_u^(d))_st                    (eq. (3.21))
# The root names are the UFO parameter names (2012.11343 Tables 17, 20); the
# Warsaw names are WCxf's, matched as wilson's SMEFTsim translator matches
# them (cHbox <-> phiBox, cHDD <-> phiD, cHWBtil <-> phiWtildeB, H <-> phi,
# til <-> tilde).
# ---------------------------------------------------------------------------
U35_MAP: List[Tuple[str, str, str, bool]] = [
    ("cG", "G", "1", False), ("cGtil", "Gtilde", "1", False),
    ("cW", "W", "1", False), ("cWtil", "Wtilde", "1", False),
    ("cH", "phi", "1", False), ("cHbox", "phiBox", "1", False),
    ("cHDD", "phiD", "1", False), ("cHG", "phiG", "1", False),
    ("cHGtil", "phiGtilde", "1", False), ("cHW", "phiW", "1", False),
    ("cHWtil", "phiWtilde", "1", False), ("cHB", "phiB", "1", False),
    ("cHBtil", "phiBtilde", "1", False), ("cHWB", "phiWB", "1", False),
    ("cHWBtil", "phiWtildeB", "1", False),
    # class 5
    ("ceH", "ephi", "Yl", True), ("cuH", "uphi", "Yu", True),
    ("cdH", "dphi", "Yd", True),
    # class 6
    ("ceW", "eW", "Yl", True), ("ceB", "eB", "Yl", True),
    ("cuG", "uG", "Yu", True), ("cuW", "uW", "Yu", True),
    ("cuB", "uB", "Yu", True), ("cdG", "dG", "Yd", True),
    ("cdW", "dW", "Yd", True), ("cdB", "dB", "Yd", True),
    # class 7
    ("cHl1", "phil1", "d2", False), ("cHl3", "phil3", "d2", False),
    ("cHe", "phie", "d2", False), ("cHq1", "phiq1", "d2", False),
    ("cHq3", "phiq3", "d2", False), ("cHu", "phiu", "d2", False),
    ("cHd", "phid", "d2", False), ("cHud", "phiud", "Hud", True),
    # class 8a
    ("cll", "ll", "dd", False), ("cll1", "ll", "dx", False),
    ("cqq1", "qq1", "dd", False), ("cqq11", "qq1", "dx", False),
    ("cqq3", "qq3", "dd", False), ("cqq31", "qq3", "dx", False),
    ("clq1", "lq1", "dd", False), ("clq3", "lq3", "dd", False),
    # class 8b
    ("cee", "ee", "ee", False), ("cuu", "uu", "dd", False),
    ("cuu1", "uu", "dx", False), ("cdd", "dd", "dd", False),
    ("cdd1", "dd", "dx", False), ("ceu", "eu", "dd", False),
    ("ced", "ed", "dd", False), ("cud1", "ud1", "dd", False),
    ("cud8", "ud8", "dd", False),
    # class 8c
    ("cle", "le", "dd", False), ("cqe", "qe", "dd", False),
    ("clu", "lu", "dd", False), ("cld", "ld", "dd", False),
    ("cqu1", "qu1", "dd", False), ("cqu8", "qu8", "dd", False),
    ("cqd1", "qd1", "dd", False), ("cqd8", "qd8", "dd", False),
    # class 8d
    ("cledq", "ledq", "ledq", True),
    ("cquqd1", "quqd1", "quqd", True), ("cquqd11", "quqd1", "quqdx", True),
    ("cquqd8", "quqd8", "quqd", True), ("cquqd81", "quqd8", "quqdx", True),
    ("clequ1", "lequ1", "lequ", True), ("clequ3", "lequ3", "lequ", True),
]
YUKAWA_WEIGHTED = {r for r, _, s, _ in U35_MAP if s not in ("1", "d2", "dd", "dx", "ee")}
DOWN_CLASS56 = {"cdH", "cdG", "cdW", "cdB"}


def _param_names(root: str, is_complex: bool) -> Tuple[str, Optional[str]]:
    """The card parameter(s) of a U35 coefficient: (real part, imag part)."""
    if is_complex:
        return root + "Re", root + "Im"
    return root, None


# Check that the map covers the card exactly once.
assert sorted(p for r, _, _, c in U35_MAP for p in _param_names(r, c) if p) \
    == sorted(U35_PARAMS)


# ---------------------------------------------------------------------------
# SM inputs: Yukawa matrices and CKM
# ---------------------------------------------------------------------------
def sm_inputs(overrides: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """SM inputs by SMEFTsim parameter name: restriction defaults + overrides.

    Raises:
        ValueError: an override names no SMEFTsim U35 MwScheme SM parameter.
    """
    p = dict(SM_DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in SM_DEFAULTS:
            raise ValueError(f"unknown SMEFTsim SM input {k!r}; known: {sorted(SM_DEFAULTS)}")
        p[k] = float(v)
    return p


def vev_hat(p: Dict[str, float]) -> float:
    """vhat = 1/sqrt(sqrt(2) G_F) (SMEFTsim_parameters.fr ``vevhat``;
    2012.11343 eq. (4.24))."""
    return 1.0 / math.sqrt(math.sqrt(2.0) * p["Gf"])


def yukawas(p: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Diagonal Yukawas Y^(d) = sqrt(2) ym / vhat (2012.11343 Table 16;
    SMEFTsim_parameters.fr ``yu``, ``yd``, ``yl``)."""
    v = vev_hat(p)
    f = math.sqrt(2.0) / v
    return {
        "Yu": np.diag([f * p["ymup"], f * p["ymc"], f * p["ymt"]]),
        "Yd": np.diag([f * p["ymdo"], f * p["yms"], f * p["ymb"]]),
        "Yl": np.diag([f * p["yme"], f * p["ymm"], f * p["ymtau"]]),
    }


def ckm(p: Dict[str, float]) -> np.ndarray:
    """SMEFTsim's Wolfenstein CKM matrix (2012.11343 eq. (3.5))."""
    lam, a, rho, eta = p["CKMlambda"], p["CKMA"], p["CKMrho"], p["CKMeta"]
    return np.array([
        [1 - lam**2 / 2, lam, a * lam**3 * (rho - 1j * eta)],
        [-lam, 1 - lam**2 / 2, a * lam**2],
        [a * lam**3 * (1 - rho - 1j * eta), -a * lam**2, 1],
    ], dtype=complex)


def wilson_ckm_parameters(p: Dict[str, float]) -> Dict[str, float]:
    """wilson's CKM inputs (Vus, Vub, Vcb, gamma) from SMEFTsim's Wolfenstein
    parameters, at the order SMEFTsim's matrix is written: |V_us| = lambda,
    |V_cb| = A lambda^2, |V_ub| = A lambda^3 sqrt(rho^2 + eta^2),
    gamma = atan2(eta, rho). Used only for Warsaw <-> Warsaw up."""
    lam, a, rho, eta = p["CKMlambda"], p["CKMA"], p["CKMrho"], p["CKMeta"]
    return {
        "Vus": lam,
        "Vcb": a * lam**2,
        "Vub": a * lam**3 * math.hypot(rho, eta),
        "gamma": math.atan2(eta, rho) if (rho or eta) else 0.0,
    }


def _structure(kind: str, Y: Dict[str, np.ndarray], V: np.ndarray):
    """The flavour tensor X of one U35 structure (see U35_MAP)."""
    d = np.eye(3)
    Yu, Yd, Yl = Y["Yu"], Y["Yd"], Y["Yl"]
    VYd = V @ Yd                   # Y_d^dagger in the up basis
    YdVd = Yd @ V.conj().T         # Y_d in the up basis
    if kind == "1":
        return 1.0
    if kind == "Yl":
        return Yl.astype(complex)
    if kind == "Yu":
        return Yu.astype(complex)
    if kind == "Yd":
        return VYd
    if kind == "d2":
        return d.astype(complex)
    if kind == "Hud":
        return Yu @ V @ Yd
    if kind == "dd":
        return np.einsum("pr,st->prst", d, d).astype(complex)
    if kind == "dx":
        return np.einsum("pt,sr->prst", d, d).astype(complex)
    if kind == "ee":
        return 0.5 * (np.einsum("pr,st->prst", d, d)
                      + np.einsum("pt,sr->prst", d, d)).astype(complex)
    if kind == "ledq":
        return np.einsum("pr,st->prst", Yl, YdVd)
    if kind == "quqd":
        return np.einsum("pr,st->prst", Yu, VYd)
    if kind == "quqdx":
        return np.einsum("sr,pt->prst", Yu, VYd)
    if kind == "lequ":
        return np.einsum("pr,st->prst", Yl, Yu).astype(complex)
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# U35 card values -> WCxf Warsaw up
# ---------------------------------------------------------------------------
def card_to_warsaw_up(coeffs: Dict[str, float], lambda_gev: float,
                      p: Optional[Dict[str, float]] = None) -> Dict[str, complex]:
    """Warsaw-up WCxf values (GeV^-2) of a set of U35 card coefficients.

    Args:
        coeffs: card parameters by UFO name (cHl1, cuHRe, cuHIm, ...);
            missing ones are zero.
        lambda_gev: LambdaSMEFT in GeV.
        p: SM inputs (``sm_inputs()``); defaults to the restriction values.

    Returns:
        ``{wcxf_name: value}`` with zeros dropped.
    """
    if not lambda_gev or lambda_gev <= 0:
        raise ValueError("LambdaSMEFT must be a positive number of GeV")
    unknown = sorted(set(coeffs) - set(U35_PARAMS))
    if unknown:
        raise ValueError(f"not SMEFTsim U35 parameters: {unknown}")
    p = p or sm_inputs()
    Y, V = yukawas(p), ckm(p)
    arrays: Dict[str, object] = {}
    for root, op, kind, is_complex in U35_MAP:
        re, im = _param_names(root, is_complex)
        c = float(coeffs.get(re, 0.0)) + (1j * float(coeffs.get(im, 0.0)) if im else 0.0)
        if c == 0:
            continue
        term = c * _structure(kind, Y, V) / lambda_gev**2
        arrays[op] = arrays.get(op, 0) + term
    if not arrays:
        return {}
    full = smeftutil.add_missing({k: (np.real(v) if np.ndim(v) == 0 else v)
                                  for k, v in arrays.items()})
    out = smeftutil.arrays2wcxf_nonred(full)
    return {k: complex(v) for k, v in out.items() if abs(v) > 0}


# ---------------------------------------------------------------------------
# WCxf Warsaw up -> U35 card values (projection)
# ---------------------------------------------------------------------------
def _response_matrix(p: Dict[str, float]):
    """Columns: the Warsaw-up vector (Re and Im of every entry) of a unit
    value of each U35 card parameter, at Lambda = 1 GeV."""
    return _response_matrix_cached(tuple(sorted(p.items())))


@functools.lru_cache(maxsize=16)
def _response_matrix_cached(items):
    p = dict(items)
    keys = set()
    per_param = []
    for name in U35_PARAMS:
        d = card_to_warsaw_up({name: 1.0}, 1.0, p)
        per_param.append(d)
        keys |= set(d)
    keys = sorted(keys)
    index = {k: i for i, k in enumerate(keys)}
    M = np.zeros((2 * len(keys), len(U35_PARAMS)))
    for j, d in enumerate(per_param):
        for k, v in d.items():
            M[2 * index[k], j] = v.real
            M[2 * index[k] + 1, j] = v.imag
    return M, keys, index


def warsaw_up_to_card(values: Dict[str, complex], lambda_gev: float,
                      p: Optional[Dict[str, float]] = None, *,
                      max_residual_listed: int = 20) -> Dict[str, object]:
    """Project Warsaw-up WCxf values onto the U35 card parameters.

    The U(3)^5-symmetric part is found by least squares in the space of
    WCxf entries (real and imaginary parts, in units of Lambda^-2). The rest
    is returned as the residual.

    Returns:
        {"coefficients": {param: value}, "residual": {"max_abs", "norm",
         "relative", "largest": [...]}, "undetermined": [params with no
         effect at these SM inputs], "degenerate": [[params whose sum only
         is fixed; the first takes the whole value], ...]}
    """
    if not lambda_gev or lambda_gev <= 0:
        raise ValueError("LambdaSMEFT must be a positive number of GeV")
    p = p or sm_inputs()
    M, keys, index = _response_matrix(p)
    lam2 = lambda_gev**2
    w = np.zeros(2 * len(keys))
    outside: Dict[str, complex] = {}
    for k, v in values.items():
        v = complex(v) * lam2
        if k in index:
            w[2 * index[k]] = v.real
            w[2 * index[k] + 1] = v.imag
        elif v != 0:
            outside[k] = v
    # Parameters with no effect at these SM inputs, and groups whose columns
    # are parallel (only their sum is fixed). Of each group the first
    # parameter, in card order, takes the whole value; the rest are zero.
    n = len(U35_PARAMS)
    norms = np.linalg.norm(M, axis=0)
    undetermined = [U35_PARAMS[j] for j in range(n) if norms[j] == 0]
    degenerate, dropped = [], set()
    for j in range(n):
        if norms[j] == 0 or j in dropped:
            continue
        group = [j] + [k for k in range(j + 1, n) if norms[k] and k not in dropped
                       and abs(M[:, j] @ M[:, k]) / (norms[j] * norms[k]) > 1 - 1e-12]
        if len(group) > 1:
            dropped |= set(group[1:])
            degenerate.append([U35_PARAMS[g] for g in group])
    active = [j for j in range(n) if norms[j] and j not in dropped]

    # Least squares on unit-normalised columns: the Yukawa-weighted columns
    # are smaller by y_b ~ 0.02, which otherwise costs digits.
    c = np.zeros(n)
    if active:
        A = M[:, active] / norms[active]
        sol, *_ = np.linalg.lstsq(A, w, rcond=None)
        c[active] = sol / norms[active]
    resid_vec = w - M @ c
    scale = float(np.max(np.abs(w))) if w.size else 0.0
    tol = 1e-10 * max(scale, 1e-300)
    residual: Dict[str, complex] = dict(outside)
    for k, i in index.items():
        r = complex(resid_vec[2 * i], resid_vec[2 * i + 1])
        if abs(r) > tol:
            residual[k] = r
    total = math.sqrt(sum(abs(complex(v)) ** 2 * lam2**2 for v in values.values()))
    rnorm = math.sqrt(sum(abs(v) ** 2 for v in residual.values()))
    largest = sorted(residual.items(), key=lambda kv: -abs(kv[1]))[:max_residual_listed]

    cmax = float(np.max(np.abs(c))) if n else 0.0
    coeffs = {name: (0.0 if abs(x) <= 1e-12 * cmax else float(x))
              for name, x in zip(U35_PARAMS, c)}
    return {
        "coefficients": coeffs,
        "residual": {
            "norm": rnorm,
            "relative": rnorm / total if total else 0.0,
            "max_abs": abs(largest[0][1]) if largest else 0.0,
            "units": "dimensionless (C * Lambda^2), like the card",
            "largest": [{"wcxf": k, "value": _cjson(v)} for k, v in largest],
            "n_entries": len(residual),
        },
        "undetermined": undetermined,
        "degenerate": degenerate,
    }


def ckm_warnings(coeffs: Dict[str, float], p: Dict[str, float]) -> List[str]:
    """Warnings about conventions that matter only away from V = 1."""
    if np.allclose(ckm(p), np.eye(3)):
        return []
    on = {r for r, _, _, c in U35_MAP if r in DOWN_CLASS56
          and any(coeffs.get(x) for x in _param_names(r, c) if x)}
    if not on:
        return []
    return [f"CKM != 1 with {sorted(on)} non-zero: the mapping follows "
            f"2012.11343 eq. (3.18) (X_dH = V Y_d^(d)); the UFO implements "
            f"these operators with the unrotated doublet QLmbar "
            f"(SMEFTsim_operators.fr), which agrees only for V = 1."]


def _cjson(v: complex):
    v = complex(v)
    if v.imag == 0:
        return v.real
    return {"Re": v.real, "Im": v.imag}


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------
def write_card(path: str, coeffs: Dict[str, float], lambda_gev: float,
               p: Optional[Dict[str, float]] = None,
               header: Iterable[str] = ()) -> None:
    """Write a complete param_card for SMEFTsim_U35_MwScheme_UFO.

    Every external parameter of the UFO is written (118), so MadGraph needs
    no defaults. Values use 10 significant digits.
    """
    p = p or sm_inputs()
    fmt = "{:>6d} {: .10e} # {}"
    lines = [f"# param_card for {MODEL} (SMEFTsim {SMEFTSIM_VERSION}, {PAPER})"]
    lines += [f"# {h}" for h in header]
    lines.append("# L_6 = (1/LambdaSMEFT^2) sum_a c_a Q_a  (2012.11343 eq. (1.10))")
    lines.append("")

    def block(name, rows):
        lines.append(f"Block {name}")
        lines.extend(fmt.format(code, val, n) for code, val, n in rows)
        lines.append("")

    for b in ("SMINPUTS", "MASS"):
        block(b, [(c, p[n], n) for bb, c, n, _ in SM_CARD if bb == b])
    for pdg, n, _ in SM_DECAYS:
        lines.append(f"DECAY {pdg:>6d} {p[n]: .10e} # {n}")
    lines.append("")
    block("SWITCHES", [(c, p[n], n) for bb, c, n, _ in SM_CARD if bb == "SWITCHES"])
    block("SMEFTcutoff", [(1, float(lambda_gev), "LambdaSMEFT")])
    block("SMEFT", [(i + 1, float(coeffs.get(n, 0.0)), n) for i, n in enumerate(SMEFT_BLOCK)])
    block("SMEFTcpv", [(i + 1, float(coeffs.get(n, 0.0)), n) for i, n in enumerate(SMEFTCPV_BLOCK)])
    for b in ("CKMBLOCK", "YUKAWA"):
        block(b, [(c, p[n], n) for bb, c, n, _ in SM_CARD if bb == b])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def read_card(path: str) -> Dict[str, object]:
    """Read a SMEFTsim U35 MwScheme param_card.

    Returns:
        {"lambda_gev", "coefficients": {param: value}, "sm": {name: value},
         "missing_sm": [...], "warnings": [...]}

    Raises:
        ValueError: the card has no SMEFTcutoff block, or is not a U35
            MwScheme card (an alphaScheme SMINPUTS 1, or a SMEFT block with
            entries beyond the U35 model's 60).
    """
    from tools.ufo.cards import read_slha

    card = read_slha(path)
    if ("SMEFTCUTOFF", (1,)) not in card:
        raise ValueError("no Block SMEFTcutoff (LambdaSMEFT): not a SMEFTsim card")
    lam = card[("SMEFTCUTOFF", (1,))]
    if lam <= 0:
        raise ValueError(f"LambdaSMEFT = {lam} is not positive")
    n_smeft = sum(1 for (b, _) in card if b == "SMEFT")
    if n_smeft > len(SMEFT_BLOCK):
        raise ValueError(f"Block SMEFT has {n_smeft} entries; the U35 model has "
                         f"{len(SMEFT_BLOCK)} (general, MFV or top model card?)")
    mw = card.get(("SMINPUTS", (1,)))
    if mw is not None and not (50.0 < mw < 110.0):
        raise ValueError(f"SMINPUTS 1 = {mw} is not m_W: an alphaScheme card "
                         f"(1/alpha) cannot be read as MwScheme")
    coeffs = {}
    for i, n in enumerate(SMEFT_BLOCK):
        coeffs[n] = card.get(("SMEFT", (i + 1,)), 0.0)
    for i, n in enumerate(SMEFTCPV_BLOCK):
        coeffs[n] = card.get(("SMEFTCPV", (i + 1,)), 0.0)
    sm, missing = {}, []
    for b, c, n, default in SM_CARD:
        if (b, (c,)) in card:
            sm[n] = card[(b, (c,))]
        else:
            sm[n] = default
            missing.append(n)
    for pdg, n, default in SM_DECAYS:
        sm[n] = card.get(("DECAY", (pdg,)), default)
    return {"lambda_gev": lam, "coefficients": coeffs, "sm": sm,
            "missing_sm": missing, "warnings": []}


# ---------------------------------------------------------------------------
# WCxf: the SMEFTsim_U35 basis wcxf already ships, and translators for it
# ---------------------------------------------------------------------------
# wcxf's own SMEFTsim_U35 basis file (wilson/wcxf/bases/
# smeft.smeftsim-u35.basis.json) states that its values are the card
# coefficients at a fixed LambdaSMEFT = 1 TeV ("/TeV^2" in every operator)
# and uses the same parameter names. wcxf ships no translator for it; the
# ones below make it a first-class basis: U35 -> Warsaw up is exact, and the
# reverse is the projection above (whose residual the tools report).
U35_WCXF_LAMBDA = 1000.0


def u35_wcxf_to_card(values: Dict[str, complex]) -> Dict[str, float]:
    """WCxf SMEFTsim_U35 values -> card coefficients at LambdaSMEFT = 1 TeV."""
    return {k: float(complex(v).real) for k, v in values.items()}


@wcxf.translator("SMEFT", "SMEFTsim_U35", "Warsaw up")
def _u35_to_warsaw_up(C, scale, parameters=None, sectors=None):
    p = sm_inputs({k: v for k, v in (parameters or {}).items() if k in SM_DEFAULTS})
    return card_to_warsaw_up(u35_wcxf_to_card(C), U35_WCXF_LAMBDA, p)


@wcxf.translator("SMEFT", "Warsaw up", "SMEFTsim_U35")
def _warsaw_up_to_u35(C, scale, parameters=None, sectors=None):
    p = sm_inputs({k: v for k, v in (parameters or {}).items() if k in SM_DEFAULTS})
    res = warsaw_up_to_card(C, U35_WCXF_LAMBDA, p)
    return {k: v for k, v in res["coefficients"].items() if v != 0}
