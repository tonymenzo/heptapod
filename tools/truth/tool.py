"""
# tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The summary of a sample's truth-level objects: TruthObjectsTool.
"""

import json
import os
from typing import List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.truth import objects


class TruthObjectsTool(BaseTool):
    """
    Summarise the truth-level objects of a generated sample: how many prompt
    electrons, muons, taus, photons, jets and b-jets each event has, the taus'
    decay modes, how many leptons come from tau decays, and the median
    missing pT. Use it before writing a truth-level selection, to check that
    the sample holds what was asked for (the leptons of a forced decay, the
    taus' modes) and that the record keeps its genealogy; a file without it
    is refused with the reason.

    The definitions follow Rivet's projections: prompt means no hadron among
    the ancestors; electrons and muons are dressed with the prompt photons
    within 0.1; taus carry their decay mode, prongs and visible momentum;
    jets are anti-kt on the visible final state without the dressed leptons
    and prompt photons, b-labelled by weakly decaying b hadrons within 0.3.
    A selection uses the same objects through tools.truth.objects (events,
    Response).

    Input:
        events_path: HepMC3 or JSONL written with store "full" (or an LHE
            file, at parton level), relative to base_directory.
        n_events: How many events to read (default 1000).
        R: The jet radius (default 0.4).
        invisible: Extra PDG ids to count as invisible (a stable BSM state).

    Output (JSON): events read, multiplicity of each object (count: events),
    tau decay modes, leptons from tau decays, and the median missing pT in
    GeV.
    """

    events_path: str = RuntimeField(
        description="Generator file with its genealogy (HepMC3 or JSONL "
        "written with store 'full', or LHE), relative to base_directory"
    )
    n_events: Optional[int] = RuntimeField(
        default=1000, description="Events to read"
    )
    R: Optional[float] = RuntimeField(default=0.4, description="Jet radius")
    invisible: Optional[List[int]] = RuntimeField(
        default=None, description="Extra invisible PDG ids"
    )
    base_directory: str = StateField(
        default=".", description="Base directory for safe path resolution"
    )

    def _run(self) -> str:
        base = os.path.realpath(self.base_directory)
        path = os.path.realpath(os.path.join(base, self.events_path))
        if path != base and not path.startswith(base + os.sep):
            return self.format_error(
                error="Access Denied",
                reason="events_path escapes base_directory",
            )
        try:
            out = objects.summary(
                path,
                self.n_events or 1000,
                R=self.R or 0.4,
                invisible=tuple(self.invisible or ()),
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            return self.format_error(
                error="Truth Objects Failed", reason=str(exc)
            )
        return json.dumps(out)
