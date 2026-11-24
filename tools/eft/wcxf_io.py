"""
# wcxf_io.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

WCxf files through ``wilson``: reading, writing, validation, basis
translation, RG running and matching.

The Wilson coefficient exchange format (WCxf, Aebischer et al.,
arXiv:1712.05298) is the object everything here passes around; the
EFTs, bases and translators are those ``wilson`` (Aebischer, Kumar,
Straub, arXiv:1804.05033) registers, which ship the WCxf definitions
(``wilson.wcxf``), plus the SMEFTsim_U35 translators that
``tools.eft.smeftsim`` adds. Later pieces (UV matching, likelihoods) are
meant to consume and produce the same ``wcxf.WC`` objects.
"""

from __future__ import annotations

import collections
import os
from typing import Dict, List, Optional, Tuple

import wilson
from wilson import wcxf

from . import smeftsim  # noqa: F401  (registers the SMEFTsim_U35 translators)

# The basis wilson runs each EFT in, and the scale at which it matches
# SMEFT onto the WET (its default option, 91.1876 GeV).
RUN_BASIS = {"SMEFT": "Warsaw", "WET": "JMS", "WET-4": "JMS",
             "WET-3": "JMS", "WET-2": "JMS"}


def versions() -> Dict[str, str]:
    return {"wilson": getattr(wilson, "__version__", "unknown")}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def load(path: str) -> "wcxf.WC":
    """Read a WCxf file (JSON or YAML)."""
    with open(path, encoding="utf-8") as fh:
        return wcxf.WC.load(fh)


def dump(wc: "wcxf.WC", path: str) -> None:
    """Write a WCxf file (after ``clean``); YAML for .yml/.yaml, JSON otherwise."""
    wc = clean(wc)
    fmt = "yaml" if path.lower().endswith((".yml", ".yaml")) else "json"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        wc.dump(fh, fmt=fmt)


# Translations through flavour rotations leave rounding-level imaginary parts
# on coefficients that must be real; below this fraction of the largest
# coefficient they are rounding, and ``clean`` drops them.
IMAG_RTOL = 1e-10


def _real_names(eft: str, basis: str) -> set:
    try:
        b = wcxf.Basis[eft, basis]
    except (KeyError, AttributeError):
        return set()
    return {k for sec in b.sectors.values() for k, d in sec.items() if (d or {}).get("real")}


def clean(wc: "wcxf.WC") -> "wcxf.WC":
    """Drop zeros, and rounding-level imaginary parts of real coefficients."""
    real = _real_names(wc.eft, wc.basis)
    d = {k: complex(v) for k, v in wc.dict.items()}
    tol = IMAG_RTOL * max((abs(v) for v in d.values()), default=0.0)
    out = {}
    for k, v in d.items():
        if k in real and abs(v.imag) <= tol:
            v = complex(v.real, 0.0)
        if v != 0:
            out[k] = v
    return wcxf.WC(wc.eft, wc.basis, wc.scale, wcxf.WC.dict2values(out))


def validate(wc: "wcxf.WC") -> List[str]:
    """Problems with a WC object, empty when it is valid.

    ``wcxf.WC.validate`` checks that the EFT and basis exist and that every
    coefficient is in the basis. The basis files also mark coefficients
    that must be real (``"real": true``); wcxf does not check that, so it
    is checked here, together with a positive scale.
    """
    problems = []
    try:
        basis = wcxf.Basis[wc.eft, wc.basis]
    except (KeyError, AttributeError):
        return [f"unknown EFT/basis ({wc.eft!r}, {wc.basis!r})"]
    known = set(basis.all_wcs)
    unknown = sorted(k for k in wc.values if k not in known)
    if unknown:
        problems.append(f"{len(unknown)} names not in {wc.eft}/{wc.basis}: {unknown[:20]}")
    real = _real_names(wc.eft, wc.basis)
    try:
        d = {k: complex(v) for k, v in wc.dict.items()}
    except Exception as exc:
        return problems + [f"cannot read values: {exc}"]
    tol = IMAG_RTOL * max((abs(v) for v in d.values()), default=0.0)
    complex_on_real = sorted(k for k, v in d.items() if k in real and abs(v.imag) > tol)
    if complex_on_real:
        problems.append(f"imaginary part on real coefficients: {complex_on_real[:20]}")
    try:
        float(wc.scale)
        if float(wc.scale) <= 0:
            problems.append(f"scale {wc.scale} is not positive")
    except (TypeError, ValueError):
        problems.append(f"scale {wc.scale!r} is not a number")
    if not problems:
        try:
            wc.validate()
        except Exception as exc:  # wcxf raises AssertionError/ValueError/KeyError
            problems.append(f"{type(exc).__name__}: {exc}")
    return problems


def to_json_value(v) -> object:
    v = complex(v)
    if v.imag == 0:
        return v.real
    return {"Re": v.real, "Im": v.imag}


def summary(wc: "wcxf.WC", max_listed: int = 50) -> Dict[str, object]:
    """EFT, basis, scale and the non-zero coefficients, largest first."""
    d = {k: complex(v) for k, v in wc.dict.items() if complex(v) != 0}
    top = sorted(d.items(), key=lambda kv: -abs(kv[1]))[:max_listed]
    sectors = collections.Counter()
    try:
        basis = wcxf.Basis[wc.eft, wc.basis]
        where = {k: s for s, wcs in basis.sectors.items() for k in wcs}
        for k in d:
            sectors[where.get(k, "?")] += 1
    except (KeyError, AttributeError):
        pass
    return {
        "eft": wc.eft,
        "basis": wc.basis,
        "scale_gev": float(wc.scale),
        "n_nonzero": len(d),
        "nonzero_by_sector": dict(sectors),
        "coefficients": {k: to_json_value(v) for k, v in top},
        "listed": len(top),
    }


# ---------------------------------------------------------------------------
# Catalogue and translation
# ---------------------------------------------------------------------------
def catalogue() -> Dict[str, object]:
    """Every EFT, basis and translator wcxf knows in this installation."""
    bases = collections.defaultdict(list)
    for eft, basis in wcxf.Basis.instances:
        bases[eft].append(basis)
    translators = collections.defaultdict(list)
    for eft, a, b in wcxf.Translator.instances:
        translators[eft].append([a, b])
    matchers = [list(k) for k in wcxf.Matcher.instances]
    return {"bases": {k: sorted(v) for k, v in sorted(bases.items())},
            "translators": {k: sorted(v) for k, v in sorted(translators.items())},
            "matchers": sorted(matchers)}


def translation_path(eft: str, a: str, b: str) -> Optional[List[str]]:
    """The shortest chain of registered translators from basis a to b."""
    if a == b:
        return [a]
    graph = collections.defaultdict(list)
    for e, x, y in wcxf.Translator.instances:
        if e == eft:
            graph[x].append(y)
    prev = {a: None}
    queue = collections.deque([a])
    while queue:
        x = queue.popleft()
        for y in graph[x]:
            if y not in prev:
                prev[y] = x
                if y == b:
                    path = [b]
                    while prev[path[-1]] is not None:
                        path.append(prev[path[-1]])
                    return path[::-1]
                queue.append(y)
    return None


def _identity_ckm(parameters: Optional[Dict[str, float]]) -> bool:
    return bool(parameters) and all(parameters.get(k, 1) == 0 for k in ("Vus", "Vub", "Vcb"))


def _hop(wc: "wcxf.WC", to_basis: str, parameters: Optional[Dict[str, float]]) -> "wcxf.WC":
    """One translator step. With V = 1, Warsaw and Warsaw up are the same
    basis; wilson's CKM builder (ckmutil.ckm_tree) divides by the mixing
    angles and returns NaN there, so the step is a relabelling."""
    if {wc.basis, to_basis} == {"Warsaw", "Warsaw up"} and _identity_ckm(parameters):
        return wcxf.WC(wc.eft, to_basis, wc.scale, wc.values)
    return wc.translate(to_basis, parameters=parameters)


def translate(wc: "wcxf.WC", to_basis: str,
              parameters: Optional[Dict[str, float]] = None
              ) -> Tuple["wcxf.WC", List[str], Optional[Dict[str, object]]]:
    """Translate to ``to_basis`` along the shortest chain of translators.

    A target of ``SMEFTsim_U35`` is a projection, not a change of basis: it
    goes through ``Warsaw up`` and returns the dropped (non-U(3)^5) part as
    the third element. Otherwise that element is None.

    Returns:
        (WC, path, projection_report)

    Raises:
        ValueError: no chain of translators connects the two bases.
    """
    if to_basis == "SMEFTsim_U35" and wc.eft == "SMEFT" and wc.basis != to_basis:
        up, path = translate(wc, "Warsaw up", parameters)[:2]
        p = smeftsim.sm_inputs({k: v for k, v in (parameters or {}).items()
                                if k in smeftsim.SM_DEFAULTS})
        res = smeftsim.warsaw_up_to_card(up.dict, smeftsim.U35_WCXF_LAMBDA, p)
        values = {k: v for k, v in res["coefficients"].items() if v != 0}
        out = wcxf.WC("SMEFT", "SMEFTsim_U35", wc.scale, wcxf.WC.dict2values(values))
        return out, path + ["SMEFTsim_U35"], res
    path = translation_path(wc.eft, wc.basis, to_basis)
    if path is None:
        raise ValueError(f"no translator chain from {wc.eft}/{wc.basis} to {to_basis}")
    out = wc
    for b in path[1:]:
        out = _hop(out, b, parameters)
    return out, path, None


# ---------------------------------------------------------------------------
# Running and matching
# ---------------------------------------------------------------------------
# A one-loop run multiplies no coefficient by more than a few, and tree-level
# matching keeps C_WET of the order of C_SMEFT (both GeV^-2 in Warsaw/JMS).
# Growth beyond this factor is a numerical failure, not physics.
GROWTH_LIMIT = 1e3


def run(wc: "wcxf.WC", scale_out: float, eft_out: str, basis_out: Optional[str] = None,
        accuracy: str = "integrate", parameters: Optional[Dict[str, float]] = None,
        qcd_order: Optional[int] = None, qed_order: Optional[int] = None
        ) -> Tuple["wcxf.WC", Dict[str, object]]:
    """RG-evolve (and match below the EW scale) with ``wilson.Wilson``.

    The input is first translated to the basis wilson runs in (Warsaw for
    SMEFT, JMS for the WET); the output comes back in that basis and is
    then translated to ``basis_out`` if one is given.

    The size of the result is checked against the input: wilson's WET QED
    evolution (qed_order=1, its default) builds the evolution matrix from
    an eigen-decomposition of the QCD anomalous-dimension matrix, and for
    the 323-dimensional dF=0 sector that matrix is defective (eigenvector
    condition number ~1e18 with numpy on Accelerate), so four-quark
    coefficients can come out wrong by many orders of magnitude.
    ``info["warnings"]`` says so when the largest output exceeds the
    largest input by GROWTH_LIMIT; ``qed_order=0`` avoids that path.

    Returns:
        (WC, info) with info naming the bases used and wilson's options.
    """
    in_basis = RUN_BASIS.get(wc.eft)
    if in_basis is None:
        raise ValueError(f"wilson does not run {wc.eft}; it runs {sorted(RUN_BASIS)}")
    if eft_out not in RUN_BASIS:
        raise ValueError(f"eft_out must be one of {sorted(RUN_BASIS)}")
    wc_in, path_in, proj = translate(wc, in_basis, parameters)
    if proj is not None:
        raise ValueError("cannot run in the SMEFTsim_U35 basis")
    w = wilson.Wilson.from_wc(wc_in)
    w.set_option("smeft_accuracy", accuracy)
    if qcd_order is not None:
        w.set_option("qcd_order", int(qcd_order))
    if qed_order is not None:
        w.set_option("qed_order", int(qed_order))
    if parameters:
        w.set_option("parameters", {k: v for k, v in parameters.items()
                                    if k not in smeftsim.SM_DEFAULTS})
    out = w.match_run(float(scale_out), eft_out, RUN_BASIS[eft_out])
    path_out = [RUN_BASIS[eft_out]]
    warnings = []
    big_in = max((abs(complex(v)) for v in wc_in.dict.values()), default=0.0)
    big_out = max((abs(complex(v)) for v in out.dict.values()), default=0.0)
    growth = big_out / big_in if big_in else 0.0
    if growth > GROWTH_LIMIT:
        warnings.append(
            f"largest output coefficient is {growth:.3g} x the largest input: wilson's "
            f"evolution is numerically unstable here (known for the WET QED running "
            f"of the dF=0 sector); rerun with qed_order=0 to compare")
    if basis_out and basis_out != out.basis:
        out, path_out, proj = translate(out, basis_out, parameters)
    info = {
        "translated_in": path_in,
        "run_basis": RUN_BASIS[eft_out],
        "translated_out": path_out,
        "smeft_accuracy": accuracy,
        "smeft_matchingscale_gev": w.get_option("smeft_matchingscale"),
        "smeft_matching_order": w.get_option("smeft_matching_order"),
        "qcd_order": w.get_option("qcd_order"),
        "qed_order": w.get_option("qed_order"),
        "projection": proj,
        "growth": growth,
        "warnings": warnings,
    }
    return out, info
