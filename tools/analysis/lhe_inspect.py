"""
# lhe_inspect.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Summarize Les Houches event files without converting them: the <init> block,
the event weights, the scales, the resonance line shapes and the final-state
content, plus a cross-check of the resonance masses against a Pythia card.
"""

from __future__ import annotations

import gzip
import math
from array import array
from typing import Any, Dict, List

# Names for the summary only; anything else is reported by number.
_NAMES = {
    1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e", 12: "nu_e",
    13: "mu", 14: "nu_mu", 15: "tau", 16: "nu_tau", 21: "g", 22: "gamma",
    23: "Z", 24: "W", 25: "h",
}


def _name(pid: int) -> str:
    return _NAMES.get(abs(pid), str(abs(pid)))


def _open(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _fortran_float(text: str) -> float:
    return float(text.lower().replace("d", "e"))


# ====================================================================== #
# ============================ <init> block ============================ #
# ====================================================================== #

def _init_process(row: List[str]) -> Dict[str, Any]:
    """One process line of <init>: XSECUP XERRUP XMAXUP LPRUP."""
    return {
        "id": int(row[3]),
        "xsec_pb": float(row[0]),
        "xerr_pb": float(row[1]),
        "xmax": float(row[2]),
    }


def parse_init(lines: List[str]) -> Dict[str, Any]:
    """The <init> block: beams, PDFs, weighting strategy and processes."""
    rows = [
        ln.split() for ln in lines
        if ln.strip() and not ln.lstrip().startswith(("<", "#"))
    ]
    if not rows or len(rows[0]) < 10:
        raise ValueError("malformed <init> block")
    head = rows[0]
    procs = [_init_process(row) for row in rows[1:1 + int(head[9])]]
    return {
        "beams": [
            {"id": int(head[0]), "energy_GeV": float(head[2])},
            {"id": int(head[1]), "energy_GeV": float(head[3])},
        ],
        "pdf_group": [int(head[4]), int(head[5])],
        "pdf_set": [int(head[6]), int(head[7])],
        "idwtup": int(head[8]),
        "processes": procs,
        "xsec_pb": sum(p["xsec_pb"] for p in procs),
        "xerr_pb": math.sqrt(sum(p["xerr_pb"] ** 2 for p in procs)),
    }


def _quantiles(values: array, probs=(0.0, 0.1, 0.5, 0.9, 1.0)) -> Dict[str, Any]:
    """n, mean and linearly interpolated quantiles, keyed p0, p10, ..."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    data = sorted(values)
    out: Dict[str, Any] = {"n": n, "mean": sum(data) / n}
    for p in probs:
        x = p * (n - 1)
        lo = int(math.floor(x))
        hi = min(lo + 1, n - 1)
        out[f"p{round(100 * p)}"] = data[lo] + (data[hi] - data[lo]) * (x - lo)
    return out
