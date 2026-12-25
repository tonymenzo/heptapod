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

import gzip
import io
import math
import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, Iterator, List, Optional


def _pylhe() -> Any:
    import pylhe  # deferred: the bundle that needs it declares it

    return pylhe


# Bytes XML forbids. MadGraph can leave terminal colour codes (ESC) in the
# banner it copies into <header>, and the XML parser then rejects the file.
_CONTROL = bytes(b for b in range(32) if b not in (9, 10, 13))


class _NoControl(io.RawIOBase):
    """A file read with the bytes XML forbids dropped, as a stream."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        while True:
            chunk = self._raw.read(size)
            clean = chunk.translate(None, _CONTROL)
            if clean or not chunk:
                return clean

    def close(self) -> None:
        self._raw.close()
        super().close()


def _open(path: str) -> Any:
    """The file as pylhe reads it. Through ``frombuffer`` where pylhe has it
    (2.x), so control bytes can be dropped; else pylhe's own reader."""
    lhe = _pylhe().LHEFile
    if not hasattr(lhe, "frombuffer"):
        return lhe.fromfile(path)
    with open(path, "rb") as f:
        zipped = f.read(2) == b"\x1f\x8b"
    return lhe.frombuffer(_NoControl(gzip.open(path, "rb") if zipped else open(path, "rb")))


def read_init(path: str) -> Dict[str, Any]:
    """The <init> block: the beams and each subprocess's cross section (pb)."""
    init = _open(path).init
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
    """Events as ``{"weight", "proc_id", "particles": [...]}``.

    Particles are dicts with id, status, mother1 and mother2 (1-based, 0 for
    none), px, py, pz, e and m.
    """
    for ev in _open(path).events:
        info = ev.eventinfo
        yield {
            "weight": float(info.weight),
            "proc_id": int(info.pid),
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


def _quantile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted, non-empty list."""
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _mass(p: Dict[str, Any]) -> float:
    """The particle's mass column, or its invariant mass if that is 0."""
    if p["m"] > 0:
        return p["m"]
    m2 = p["e"] ** 2 - p["px"] ** 2 - p["py"] ** 2 - p["pz"] ** 2
    return math.sqrt(max(m2, 0.0))


def summarize(
    path: str, top: int = 8, max_events: Optional[int] = None
) -> Dict[str, Any]:
    """What a sample holds.

    Returns the event count and weights, the rate from <init>, the
    final-state compositions (|PDG id| multiplicities, most common first,
    with their fraction of events), the decayed intermediates (status 2) per
    event by signed PDG id, the mass distribution of those intermediates by
    |PDG id| (``intermediate_mass_gev``: median, the central 68% interval and
    the count), and the median transverse momentum of final-state particles
    by |PDG id|.

    MadGraph writes each intermediate's generated (Breit-Wigner) mass in the
    LHE mass column, so the median sits at the pole mass the sample was
    generated with. A gridpack built with the model's default mass instead
    of the one asked for shows up there, and nowhere else in this summary.

    A decay sample (one incoming particle: the second beam's id is 0, as
    MadGraph writes `generate X > ...`) is reported with ``kind: decay``, the
    decaying particle and its partial width in GeV (``width_gev``), since the
    number in <init> is then a width and not a cross section. Any other
    sample has ``kind: scattering`` and ``xsec_pb``.
    """
    comps: Counter = Counter()
    inters: Counter = Counter()
    pts: Dict[int, List[float]] = defaultdict(list)
    masses: Dict[int, List[float]] = defaultdict(list)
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
                masses[abs(p["id"])].append(_mass(p))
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
        "intermediate_mass_gev": {
            str(pid): {
                "median": statistics.median(v),
                "interval_68": [_quantile(v, 0.16), _quantile(v, 0.84)],
                "n": len(v),
            }
            for pid, v in ((pid, sorted(v)) for pid, v in sorted(masses.items()))
        },
        "median_pt_gev": {
            str(pid): statistics.median(v) for pid, v in sorted(pts.items())
        },
    }
