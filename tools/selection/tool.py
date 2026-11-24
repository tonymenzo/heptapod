"""
# tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Applying a declared selection to events: ApplySelectionTool.
"""

import json
import os
from typing import List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.selection import engine


class ApplySelectionTool(BaseTool):
    """
    Apply a declared selection to generated events and return its cut flow:
    the weighted and raw events after every cut, each beside the source or
    rationale it gives, then each category's efficiency and binned
    observable; with a cross section and a luminosity, the expected events.

    The selection is a JSON file in the format heptapod-selection/1 (the
    selection skill, and tools.selection.engine): object definitions (type
    and cuts: pT, |eta|, isolation, charge, prompt, from_tau, a tau's decay
    and prongs), event cuts in order (object counts, invariant masses,
    flavour and charge of pairs, delta R, missing pT, HT or S_T over
    several collections and the missing pT, transverse mass, a pair of a
    given charge and flavour in a mass window or its veto), categories
    with their bins, and the observable. Every object and cut may cite a
    source (listed in the file's sources, with the quote) or give a
    rationale; with require_justification a selection missing one is
    refused, which is how a designed selection should be run.

    The events are a generator's complete record (HepMC3 or JSONL written
    with store "full", or LHE at parton level), read as truth-level objects
    with Rivet's definitions (tools.truth); or the Delphes ROOT file that
    DelphesFromHepMC writes, read as the reconstructed objects
    (tools.delphes.events): electrons, muons and photons with the isolation
    variable Delphes records (iso_max cuts on IsolationVar, in the card's
    cone), jets with the b-tag (b-jet), tau-tagged jets (tau_h) and
    MissingET. On Delphes output the truth-only cuts (prompt, from_tau,
    decay, prongs, iso_cone, type tau) are refused, and the JSONL of
    DelphesROOTToJSONL is refused because it drops isolation and weights.
    Weighted samples are handled: every efficiency is a weighted sum over
    the total weight.

    Input:
        events_path, selection_path, relative to base_directory.
        selection_paths: several selections (with the same truth options)
            applied in one read of the events; the result is a list, one per
            selection, and output_path holds them all.
        output_path: where to write the full result (optional).
        n_events: read at most this many events.
        cross_section_pb, luminosity_fb: the sample's cross section and the
            exposure, for expected events.
        require_justification: refuse objects and cuts with no cite or
            rationale.

    Reading a generator's complete record dominates the time (a 3 GB sample
    of 30000 events takes minutes). The first complete read writes the
    events' objects to a cache beside the sample (.heptapod-objects/, keyed
    by the file and the truth options), and later selections on the same
    sample read the cache, unless they need isolation in a cone other than
    0.3. Apply several selections to one sample with selection_paths.

    Output (JSON): the cut flow, the categories and the objects with their
    justifications (a list of these with selection_paths).
    """

    events_path: str = RuntimeField(
        description="Generator file (HepMC3 or JSONL with store 'full', or "
        "LHE) or Delphes ROOT output, relative to base_directory"
    )
    selection_path: Optional[str] = RuntimeField(
        default=None,
        description="Selection file (heptapod-selection/1), relative to "
        "base_directory",
    )
    selection_paths: Optional[List[str]] = RuntimeField(
        default=None,
        description="Several selection files to apply in one read of the "
        "events, instead of selection_path",
    )
    output_path: Optional[str] = RuntimeField(
        default=None, description="Where to write the result JSON"
    )
    n_events: Optional[int] = RuntimeField(
        default=None, description="Read at most this many events"
    )
    cross_section_pb: Optional[float] = RuntimeField(
        default=None, description="The sample's cross section in pb"
    )
    luminosity_fb: Optional[float] = RuntimeField(
        default=None, description="The exposure in fb^-1"
    )
    require_justification: Optional[bool] = RuntimeField(
        default=False,
        description="Refuse objects and cuts without a cite or rationale",
    )
    base_directory: str = StateField(
        default=".", description="Base directory for safe path resolution"
    )

    def _inside(self, rel):
        base = os.path.realpath(self.base_directory)
        full = os.path.realpath(os.path.join(base, rel))
        if full != base and not full.startswith(base + os.sep):
            return None
        return full

    def _run(self) -> str:
        if bool(self.selection_path) == bool(self.selection_paths):
            return self.format_error(
                error="Selection Failed",
                reason="give selection_path or selection_paths, not both or neither",
            )
        rels = [self.selection_path] if self.selection_path else list(self.selection_paths)
        events = self._inside(self.events_path)
        sels = [self._inside(r) for r in rels]
        out_path = self._inside(self.output_path) if self.output_path else ""
        if events is None or None in sels or out_path is None:
            return self.format_error(
                error="Access Denied", reason="a path escapes base_directory"
            )
        try:
            loaded = [engine.load(p) for p in sels]
            results = engine.apply_many(
                events,
                loaded,
                n_events=self.n_events,
                cross_section_pb=self.cross_section_pb,
                luminosity_fb=self.luminosity_fb,
                require_justification=bool(self.require_justification),
            )
        except (OSError, ValueError, KeyError, ImportError) as exc:
            return self.format_error(
                error="Selection Failed",
                reason=str(exc),
                suggestion="Fix the selection file; the selection skill "
                "describes the format",
            )
        for rel, res in zip(rels, results):
            res["selection_path"] = rel
        out = results[0] if self.selection_path else results
        if out_path:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w") as fh:
                json.dump(out, fh, indent=1)
            if isinstance(out, dict):
                out["output_path"] = self.output_path
        return json.dumps(out)
