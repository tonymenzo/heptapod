"""
# powheg.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

POWHEG-BOX-V2 event generation with the parallel-stage ("manyseeds")
workflow: stage 1 (importance-sampling grids, several xgrid iterations),
stage 2 (integral and upper bounds), stage 3 (radiation upper bound) and
stage 4 (events), each run as n_seeds concurrent pwhg_main processes in
one directory, as the POWHEG-BOX manual's "Manyseeds" note describes.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from tools.analysis.lhe_inspect import LHEAccumulator, scan_file

# Keys the tool owns: the user's card values for these are overwritten.
_MANAGED_KEYS = ("manyseeds", "parallelstage", "xgriditeration", "numevts")


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

def resolve_pwhg_main(powheg_box_path: str, process: str) -> str:
    """Path of <powheg_box_path>/<process>/pwhg_main; ValueError if missing."""
    if not powheg_box_path or not powheg_box_path.strip():
        raise ValueError("powheg_box_path was not provided")
    if not process or "/" in process or process in (".", ".."):
        raise ValueError(f"invalid process name {process!r}")
    exe = os.path.join(os.path.abspath(powheg_box_path), process, "pwhg_main")
    if not os.path.isfile(exe):
        raise ValueError(
            f"pwhg_main not found at {exe}; build it with "
            f"`make -C {os.path.dirname(exe)} pwhg_main`"
        )
    if not os.access(exe, os.X_OK):
        raise ValueError(f"pwhg_main is not executable at {exe}")
    return exe


def set_powheg_param(card: str, key: str, value) -> str:
    """Set `key value` in a powheg.input text: replace the first active line
    for key (commented-out lines starting with ! or # are left alone and
    later duplicates are dropped), or append it."""
    out: List[str] = []
    done = False
    pattern = re.compile(r"^\s*" + re.escape(key) + r"(\s|$)")
    for line in card.splitlines():
        if pattern.match(line):
            if not done:
                out.append(f"{key} {value}")
                done = True
            continue
        out.append(line)
    if not done:
        out.append(f"{key} {value}")
    return "\n".join(out) + "\n"


def get_powheg_param(card: str, key: str) -> Optional[str]:
    """The value of the first active `key` line, or None."""
    pattern = re.compile(r"^\s*" + re.escape(key) + r"\s+(\S+)")
    for line in card.splitlines():
        m = pattern.match(line)
        if m:
            return m.group(1)
    return None


def stage_plan(xgrid_iterations: int) -> List[Tuple[str, int, Optional[int]]]:
    """(label, parallelstage, xgriditeration) for the whole run."""
    plan: List[Tuple[str, int, Optional[int]]] = [
        (f"stage1_it{i}", 1, i) for i in range(1, xgrid_iterations + 1)
    ]
    plan += [("stage2", 2, None), ("stage3", 3, None), ("stage4", 4, None)]
    return plan


def scan_lhe(path: str) -> Dict[str, float]:
    """Event count, negative-weight count and the <init> cross section
    (XSECUP, XERRUP in pb, summed over processes) of one LHE file."""
    acc = LHEAccumulator()
    init = scan_file(path, acc)["init"] or {}
    return {"n_events": acc.n_events, "n_negative": acc.n_neg,
            "xsec_pb": init.get("xsec_pb", 0.0),
            "xsec_err_pb": init.get("xerr_pb", 0.0)}


def _tail(path: str, n: int = 15) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            return "".join(fp.readlines()[-n:])
    except OSError:
        return ""
