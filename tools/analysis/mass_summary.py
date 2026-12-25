"""
# mass_summary.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).

Summary of a mass distribution: median, central 68% width, and the fraction
within a window around a reference mass. Shared by the reconstruction and
invariant-mass tools, so a reconstructed and a truth mass are summarised the
same way.
"""
from typing import Any, Dict, Optional

import numpy as np


def mass_summary(values, reference_mass: Optional[float] = None,
                 window: float = 0.1) -> Dict[str, Any]:
    """
    Summarise the positive, finite entries of `values` (0 marks an event the
    reconstruction could not do, so it is left out and counted in n_failed).

    Returns n, n_failed, median, p16, p84, width_68 (half the 16-84% range,
    the sigma of a Gaussian), mean and std. With reference_mass: n_in_window
    and fraction_in_window, the fraction of the n entries with
    |m - reference_mass| <= window * reference_mass.
    """
    v = np.asarray(values, dtype=float).ravel()
    ok = v[np.isfinite(v) & (v > 0)]
    out: Dict[str, Any] = {"n": int(ok.size), "n_failed": int(v.size - ok.size)}
    if ok.size:
        p16, p50, p84 = np.percentile(ok, [16, 50, 84])
        out.update(median=float(p50), p16=float(p16), p84=float(p84),
                   width_68=float((p84 - p16) / 2), mean=float(ok.mean()),
                   std=float(ok.std()))
    if reference_mass is not None:
        lo, hi = reference_mass * (1 - window), reference_mass * (1 + window)
        n_in = int(np.sum((ok >= lo) & (ok <= hi)))
        out.update(reference_mass=float(reference_mass), window=float(window),
                   n_in_window=n_in,
                   fraction_in_window=(n_in / ok.size) if ok.size else None)
    return out
