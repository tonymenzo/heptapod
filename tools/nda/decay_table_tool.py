"""
# decay_table_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import os
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import decay_table, width_results


class DecayTableToLaTeXTool(BaseTool):
    """
    Typeset a decay table in LaTeX from a decay census (EnumerateProcesses
    catalogue.json, one per multiplicity), its NDA estimates
    (EstimateCatalogueNDA nda.json) and, optionally, exact widths computed
    afterwards.

    Each channel is a row: its leading diagram drawn with TikZ-Feynman (the
    decaying particle on the left, the final state on the right, line styles
    by spin and charge) with the process written beneath; the NDA estimate as
    its formula with the definitions of its symbols; the estimated width; the
    exact width with its ratio to the estimate, where given; and the branching
    fraction within the parent's channels in the census (from the exact width
    where there is one, else the estimate). The leading channels of the new
    particles (`leading`, else a branching fraction of at least br_min) form
    the main table, which spans the line width; every channel, of Standard
    Model parents too, is listed in the appendix table without a diagram. A
    parent is new when its PDG code is not a Standard Model one (from the
    census process's initial_pdgs, else its model particle list); a census
    with Standard Model parents only keeps them in the main table. Rerun as
    exact widths are computed.

    Exact widths are read from the files of the tools that computed them
    (`width_results`), never copied by hand: every channel of a
    ComputeUFODecayTable table (its result_file, scripts/<stem>_table.json),
    and the width and error of each MadGraph decay run (a MadGraphFromRunCard
    data_dir or its manifest.json, each process directory its card names, or
    one MG5 process directory; the process, e.g. `generate N1 > mu- e+ ve`,
    is read from the process directory's proc card). A MadGraph run that is
    not a decay width is refused with the reason: not a decay (2 -> n),
    generator cuts in its run card, a decay chain, excluded particles,
    `add process`, or a scan. Each width is matched to the census channel
    with the same parent and final state (in any order) and its row records
    the file and tool it came from.

    A width covering several census channels is a group: a MadGraph final
    state with multiparticle labels (`define qu = u c`, or MadGraph's j, l+,
    vl, ...) covers every channel it expands to, and a ComputeUFODecayTable
    table's measured hadronic channels are summed into one `hadrons` width
    for the quark channels they replace, with or without gluons or photons
    added (the measurement is inclusive). The group has a row of its own
    listing its members; the members keep their estimates but no exact width
    or branching fraction, and the parent's total counts the group's width
    once. A channel whose estimate is the on-shell part of a lower-multiplicity
    channel in the table (h' -> A' e+ e- through h' -> A' A', a narrow-width
    estimate), or a soft-collinear emission off one (A' -> e+ e- gamma), is
    listed "in" that channel with no branching fraction, and the parent's
    total does not count it again. A channel given two widths (a group and a channel of it, two
    results, or a result and widths_path) takes neither: a conflict. An
    exact width shows its error when that exceeds 1%.

    The fragments build with pdfLaTeX and need amsmath, booktabs, graphicx,
    longtable and tikz-feynman; \\input them where the table goes.

    Input:
        catalogue_paths: the census catalogue.json files.
        nda_paths: the NDA nda.json files (optional; a channel without one shows
            its status).
        width_results: tool results to read exact widths from (optional):
            ComputeUFODecayTable result files, MadGraphFromRunCard data_dirs or
            manifest.json files, MG5 process directories, or a directory of
            ComputeUFODecayTable result files.
        widths_path: exact widths given by hand (optional; for a width no tool
            here computes), a JSON list of {"process": census process id} or
            {"parent", "final": [names]}, with "width_gev" and "source". A
            channel given two different widths, by two results or by a result
            and this file, takes neither and is reported as a conflict.
        output_dir: where to write decay-table.tex (main), decay-table-
            appendix.tex and decay-table.json (the rows).
        br_min: the branching fraction a channel needs for the main table
            (default 0.01).
        leading: census process ids for the main table, in place of br_min.
        parents: only these parents.
        labels: LaTeX for particle names, e.g. {"Zp": "Z'"}.

    Output (JSON): the files written, the number of channels and of leading
    ones, per parent whether it is new, its total width and leading channels,
    and `exact_widths`: how many rows have one, the widths no census channel
    takes (unmatched), the conflicts, and the results refused with reasons.
    """

    catalogue_paths: List[str] = RuntimeField(description="Census catalogue.json files, relative to base_directory")
    nda_paths: List[str] = RuntimeField(default=[], description="NDA nda.json files, relative to base_directory")
    width_results: List[str] = RuntimeField(default=[], description=(
        "Tool results to read exact widths from, relative to base_directory: ComputeUFODecayTable result files, "
        "MadGraphFromRunCard data_dirs or manifest.json, MG5 process directories"))
    widths_path: Optional[str] = RuntimeField(default=None, description=(
        "Exact widths JSON given by hand, relative to base_directory (for widths no tool here computes)"))
    output_dir: str = RuntimeField(description="Directory for the LaTeX fragments, relative to base_directory")
    br_min: float = RuntimeField(default=0.01, description="Branching fraction for the main table")
    leading: List[str] = RuntimeField(default=[], description="Census process ids for the main table")
    parents: List[str] = RuntimeField(default=[], description="Only these parents")
    labels: Dict[str, str] = RuntimeField(default={}, description="LaTeX for particle names")
    base_directory: str = StateField(default=".", description="Base directory for safe path resolution")

    def _inside(self, rel):
        base = os.path.realpath(self.base_directory)
        full = os.path.realpath(os.path.join(base, rel))
        return full if full == base or full.startswith(base + os.sep) else None

    def _run(self) -> str:
        paths = list(self.catalogue_paths) + list(self.nda_paths) + list(self.width_results) + (
            [self.widths_path] if self.widths_path else []) + [self.output_dir]
        if any(self._inside(p) is None for p in paths):
            return self.format_error(error="Access Denied", reason="a path escapes base_directory")
        if not self.catalogue_paths:
            return self.format_error(error="Missing Input", reason="catalogue_paths: at least one census")
        try:
            cats = [json.load(open(self._inside(p))) for p in self.catalogue_paths]
            ndas = [json.load(open(self._inside(p))) for p in self.nda_paths]
            exact = []
            if self.widths_path:
                for w in json.load(open(self._inside(self.widths_path))):
                    w = dict(w)
                    w.setdefault("provenance", {"tool": None, "file": self.widths_path})
                    exact.append(w)
            refused = []
            if self.width_results:
                read, refused = width_results.read([self._inside(p) for p in self.width_results],
                                                   os.path.realpath(self.base_directory))
                exact += read
            result = decay_table.build(cats, ndas, exact, dict(self.labels), self.br_min, list(self.leading) or None,
                                       list(self.parents) or None, refused)
            files = decay_table.write(self._inside(self.output_dir), result)
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            return self.format_error(error="Decay Table Failed", reason=str(exc))
        base = os.path.realpath(self.base_directory)
        per_parent = {}
        for r in result["rows"]:
            p = per_parent.setdefault(r["parent"], {"new": r["new_parent"], "total_width_gev": 0.0, "channels": 0,
                                                    "leading": []})
            if not r["covered_by"]:
                p["total_width_gev"] += r["width_gev"] or 0.0
            p["channels"] += not r.get("members")
            if r["id"] in result["leading"]:
                p["leading"].append(" ".join(r["final"]))
        return json.dumps({"files": {k: os.path.relpath(v, base) for k, v in files.items()},
                           "channels": sum(not r.get("members") for r in result["rows"]), "leading": len(result["leading"]),
                           "parents": per_parent, "exact_widths": result["exact_widths"]}, indent=1)
