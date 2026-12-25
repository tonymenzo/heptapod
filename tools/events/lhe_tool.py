"""
# lhe_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

SummarizeLHETool: what a generated LHE sample holds, before it is
showered or analysed.
"""

import json
import os
from typing import Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.events.lhe import summarize

SCHEMA_VERSION = "lhe-summary-1.0"


class SummarizeLHETool(BaseTool):
    """
    Summarise an LHE file: the event count and weights, the cross section of
    each subprocess (for a decay sample, the partial width in GeV), the
    final-state compositions with their fraction of events, the decayed
    intermediates per event and their masses, and the median transverse
    momentum of each final-state species.

    Read it before showering or analysing a sample, to confirm the sample is
    what the process asked for. The median mass of each intermediate is the
    pole mass the sample was generated at: compare it with the mass you set,
    since a parameter card that was never applied changes nothing else here.
    A decay chain MadGraph wrote only partly shows
    up as intermediates left in the final state and the wrong compositions; a
    sample with negative weights shows up in the weights; a wrong beam or
    energy shows up in the beams.

    Input:
        lhe_path: The LHE file (.lhe or .lhe.gz), relative to base_directory.
        top: How many final-state compositions to list, most common first
            (default 8). The number of distinct compositions is always given.
        max_events: Read at most this many events (default: all).

    Returns JSON:
        {"status": "ok", "schema": "lhe-summary-1.0", "lhe_path", "n_events",
         "weights": {"sum", "negative_fraction"}, "kind": "scattering" with
         "xsec_pb", "xsec_error_pb", or "decay" with "decaying" (its PDG id),
         "width_gev", "width_error_gev" (a sample with one incoming particle,
         whose <init> rate is a partial width),
         "processes": [{"proc_id", "xsec_pb", "error_pb"}], "beams",
         "n_compositions", "final_states": [{"multiplicity": {"|PDG id|": n},
         "events", "fraction"}], "intermediates_per_event": {"PDG id": rate},
         "intermediate_mass_gev": {"|PDG id|": {"median", "interval_68":
         [16th, 84th percentile], "n"}},
         "median_pt_gev": {"|PDG id|": pT}}
    """

    lhe_path: str = RuntimeField(
        description="LHE file (.lhe or .lhe.gz), relative to base_directory"
    )
    top: Optional[int] = RuntimeField(
        default=8, description="How many final-state compositions to list"
    )
    max_events: Optional[int] = RuntimeField(
        default=None, description="Read at most this many events"
    )

    base_directory: str = StateField(description="Base sandbox directory")

    def _run(self) -> str:
        base = os.path.realpath(self.base_directory)
        path = os.path.realpath(os.path.join(base, self.lhe_path or ""))
        if not self.lhe_path or not (
            path == base or path.startswith(base + os.sep)
        ):
            return self.format_error(
                error="Access Denied",
                reason="lhe_path escapes base_directory",
                context=self.lhe_path,
            )
        if not os.path.isfile(path):
            return self.format_error(
                error="File Not Found",
                reason="LHE file does not exist",
                context=self.lhe_path,
            )
        try:
            import pylhe  # noqa: F401
        except ImportError as exc:
            return self.format_error(
                error="Dependency Missing",
                reason="pylhe is not importable",
                suggestion="pip install pylhe",
                context=str(exc),
            )
        try:
            out = summarize(
                path, top=int(self.top or 8), max_events=self.max_events
            )
        except Exception as exc:  # a truncated or malformed file
            return self.format_error(
                error="Read Error",
                reason=f"could not read the LHE file: {exc}",
                context=self.lhe_path,
                suggestion="Check that the file is complete",
            )
        return json.dumps(
            {
                "status": "ok",
                "schema": SCHEMA_VERSION,
                "lhe_path": self.lhe_path,
                **out,
            },
            indent=2,
        )
