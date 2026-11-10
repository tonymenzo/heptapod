"""
# lhe.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Reading Les Houches event files, and summarising what a sample holds.

Reading goes through pylhe's ``LHEFile.fromfile``, the interface pylhe 1.x and
2.x share, and hands back plain dicts so callers never depend on pylhe's own
classes. ``summarize`` answers whether a generated sample contains what was
asked for: the final states, the decayed intermediates, the cross section and
the weights. A nested decay chain that MadGraph writes only partly, with
intermediates left undecayed, shows up here as the wrong final state.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, Iterator, List, Optional


def _pylhe() -> Any:
    import pylhe  # deferred: the bundle that needs it declares it

    return pylhe


def read_init(path: str) -> Dict[str, Any]:
    """The <init> block: the beams and each subprocess's cross section (pb)."""
    init = _pylhe().LHEFile.fromfile(path).init
    info = init.initInfo
    return {
        "beams": [
            {"id": int(info.beamA), "energy_gev": float(info.energyA)},
            {"id": int(info.beamB), "energy_gev": float(info.energyB)},
        ],
        "weighting_strategy": int(info.weightingStrategy),
        "processes": [
            {
                "proc_id": int(p.procId),
                "xsec_pb": float(p.xSection),
                "error_pb": float(p.error),
            }
            for p in init.procInfo
        ],
    }


def iter_events(path: str) -> Iterator[Dict[str, Any]]:
    """Events as ``{"weight", "proc_id", "scale", "aqed", "aqcd", "weights",
    "particles": [...]}``: XWGTUP, IDPRUP, SCALUP, AQEDUP, AQCDUP, and the
    named weights of <rwgt> (id -> value, in file order; empty without).

    Particles are dicts with id, status, mother1 and mother2 (1-based, 0 for
    none), px, py, pz, e and m.
    """
    for ev in _pylhe().LHEFile.fromfile(path).events:
        info = ev.eventinfo
        yield {
            "weight": float(info.weight),
            "proc_id": int(info.pid),
            "scale": float(info.scale),
            "aqed": float(info.aqed),
            "aqcd": float(info.aqcd),
            "weights": {
                str(k): float(v)
                for k, v in (getattr(ev, "weights", None) or {}).items()
            },
            "particles": [
                {
                    "id": int(p.id),
                    "status": int(p.status),
                    "mother1": int(p.mother1),
                    "mother2": int(p.mother2),
                    "px": float(p.px),
                    "py": float(p.py),
                    "pz": float(p.pz),
                    "e": float(p.e),
                    "m": float(p.m),
                }
                for p in ev.particles
            ],
        }


def summarize(
    path: str, top: int = 8, max_events: Optional[int] = None
) -> Dict[str, Any]:
    """What a sample holds.

    Returns the event count and weights, the rate from <init>, the
    final-state compositions (|PDG id| multiplicities, most common first,
    with their fraction of events), the decayed intermediates (status 2) per
    event by signed PDG id, and the median transverse momentum of final-state
    particles by |PDG id|.

    A decay sample (one incoming particle: the second beam's id is 0, as
    MadGraph writes `generate X > ...`) is reported with ``kind: decay``, the
    decaying particle and its partial width in GeV (``width_gev``), since the
    number in <init> is then a width and not a cross section. Any other
    sample has ``kind: scattering`` and ``xsec_pb``.
    """
    comps: Counter = Counter()
    inters: Counter = Counter()
    pts: Dict[int, List[float]] = defaultdict(list)
    n = 0
    wsum = 0.0
    nneg = 0
    for ev in iter_events(path):
        if max_events is not None and n >= max_events:
            break
        n += 1
        wsum += ev["weight"]
        nneg += ev["weight"] < 0
        final = [p for p in ev["particles"] if p["status"] == 1]
        comps[tuple(sorted(Counter(abs(p["id"]) for p in final).items()))] += 1
        for p in ev["particles"]:
            if p["status"] == 2:
                inters[p["id"]] += 1
        for p in final:
            pts[abs(p["id"])].append(math.hypot(p["px"], p["py"]))
    init = read_init(path)
    rate = sum(p["xsec_pb"] for p in init["processes"])
    error = math.sqrt(sum(p["error_pb"] ** 2 for p in init["processes"]))
    beams = init["beams"]
    if beams[1]["id"] == 0:
        kind = {
            "kind": "decay",
            "decaying": beams[0]["id"],
            "width_gev": rate,
            "width_error_gev": error,
        }
    else:
        kind = {"kind": "scattering", "xsec_pb": rate, "xsec_error_pb": error}
    return {
        "n_events": n,
        "weights": {"sum": wsum, "negative_fraction": nneg / n if n else 0.0},
        **kind,
        "processes": init["processes"],
        "beams": init["beams"],
        "n_compositions": len(comps),
        "final_states": [
            {
                "multiplicity": {str(pid): k for pid, k in comp},
                "events": c,
                "fraction": c / n,
            }
            for comp, c in comps.most_common(top)
        ],
        "intermediates_per_event": {
            str(pid): c / n for pid, c in sorted(inters.items())
        }
        if n
        else {},
        "median_pt_gev": {
            str(pid): statistics.median(v) for pid, v in sorted(pts.items())
        },
    }
