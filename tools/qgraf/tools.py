"""
# tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
GenerateDiagrams and CountDiagrams -- QGRAF on a process of a UFO model.
"""

import json
import os
import re
import shutil
from typing import Dict, List, Optional, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import model as qmodel
from . import run as qrun

#: Diagrams written to diagrams.json, and listed in the reply.
JSON_LIMIT = 20000


class _QgrafTool(BaseTool):
    """The process fields every QGRAF tool takes, and the model and binary behind them."""

    model: str = RuntimeField(
        description="UFO model: a directory path, or a name in MadGraph's models/ such as 'sm'")
    incoming: List[str] = RuntimeField(description="Incoming particles, UFO names, e.g. ['e-', 'e+'] or ['H']")
    outgoing: List[str] = RuntimeField(description="Outgoing particles, UFO names, e.g. ['t', 't~', 'H']")
    options: Optional[List[str]] = RuntimeField(
        default=None, description="QGRAF options, e.g. ['onepi'], ['notadpole', 'nosnail']; default none")
    gauge: str = RuntimeField(
        default="unitary", description="'unitary' (no Goldstone bosons or ghosts) or 'feynman' (with them)")
    exclude: Optional[List[str]] = RuntimeField(
        default=None, description="Particles (UFO names) left out of the model, with their vertices")
    filters: Optional[List[str]] = RuntimeField(
        default=None, description="QGRAF filters with QGRAF field names (f + UFO name; ~ + - spelled "
                                  "bar p m), e.g. 'true = iprop[ft, 1, 3]'")

    base_directory: str = StateField(description="Working directory")
    qgraf_path: Optional[str] = StateField(default=None, description="QGRAF executable")
    mg5_path: Optional[str] = StateField(default=None, description="MadGraph, for a model named and not given as a path")

    def _abs(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_directory, path)

    def _load_model(self) -> Tuple[qmodel.QgrafModel, str]:
        from config_resolve import resolve_path
        from tools.ufoform.amplitude_tools import _resolve_model
        from tools.ufoform.model import ModelError
        qgraf = self.qgraf_path or resolve_path("qgraf_path")
        if not qgraf:
            raise qrun.QgrafError("qgraf_path is not set")
        try:
            ufo = _resolve_model(self.model, self.base_directory, self.mg5_path or resolve_path("mg5_path"))
        except ModelError as exc:
            raise qmodel.QgrafModelError(str(exc)) from exc
        return qmodel.load(ufo, gauge=self.gauge, exclude=self.exclude or ()), qgraf

    def _process(self) -> str:
        return " ".join(self.incoming) + " -> " + " ".join(self.outgoing)


class GenerateDiagrams(_QgrafTool):
    """
    Generate every Feynman diagram of a process with QGRAF, at a given
    number of loops, for any UFO model.

    The diagrams go to <runs_dir>/<name>/: diagrams.json (each diagram's
    legs and propagators, with particles, vertices and momenta, its sign
    and symmetry factor), QGRAF's own listing (diagrams.out), the model as
    QGRAF read it (model.lag) and qgraf.dat. With `style`, a QGRAF style
    file of the caller's, diagrams.out is in that style instead (for FORM
    or another program) and there is no diagrams.json.

    The diagrams are topologies with particles: no Feynman rules, no
    amplitude. For an amplitude use the ufoform tools at tree level and
    RunMartin beyond. Draw them with DrawDiagrams.

    QGRAF is free for academic research and teaching; cite P. Nogueira,
    J. Comput. Phys. 105 (1993) 279 in work that uses it.

    Output: {"status", "process", "loops", "diagrams": n, "topologies": n,
    "directory", "files", "listed": [the first max_inline diagrams]}.
    """

    loops: int = RuntimeField(default=0, description="Number of loops, 0 to 6")
    name: str = RuntimeField(description="Run name: letters, digits, _ and -")
    style: Optional[str] = RuntimeField(default=None, description="A QGRAF style file of your own, for its output format")
    runs_dir: str = RuntimeField(default="qgraf_runs", description="Directory for runs, relative to base_directory")
    overwrite: bool = RuntimeField(default=False, description="Replace an existing run of this name")
    max_inline: int = RuntimeField(default=5, description="Diagrams listed in the reply")
    timeout: int = RuntimeField(default=600, description="Seconds before QGRAF is stopped")

    def _run(self) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name or ""):
            return self.format_error(error="Bad Name", reason="name takes letters, digits, _ and -")
        directory = os.path.join(self._abs(self.runs_dir), self.name)
        if os.path.exists(directory):
            if not self.overwrite:
                return self.format_error(error="Run Exists", reason=f"{directory} exists",
                                         suggestion="Choose another name, or pass overwrite=true")
            shutil.rmtree(directory)
        try:
            model, qgraf = self._load_model()
            style = None
            if self.style:
                with open(self._abs(self.style), "r", encoding="utf-8") as fh:
                    style = fh.read()
            result = qrun.run(qgraf, model, self.incoming, self.outgoing, self.loops, directory,
                              options=self.options or (), extra=self.filters or (), style=style, timeout=self.timeout)
        except (qmodel.QgrafModelError, qrun.QgrafError, OSError) as exc:
            shutil.rmtree(directory, ignore_errors=True)
            return self.format_error(error="QGRAF Error", reason=str(exc))
        report: Dict[str, object] = {
            "status": "ok", "process": self._process(), "loops": self.loops, "gauge": model.gauge,
            "diagrams": result.count, "directory": directory,
            "files": {"qgraf_output": result.output, "model": os.path.join(directory, "model.lag"),
                      "statements": os.path.join(directory, "qgraf.dat")},
        }
        if result.count == 0:
            report["hint"] = ("no diagram: the process is forbidden in this model at this order, or the options "
                              "and filters remove them all. A 1 -> 1 process needs loops >= 1.")
        if result.listing and 0 < result.count <= JSON_LIMIT:
            diagrams = list(qrun.read(result, model))
            report["topologies"] = len({d.topology() for d in diagrams})
            path = os.path.join(directory, "diagrams.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"process": self._process(), "loops": self.loops, "gauge": model.gauge,
                           "fields": {f.ufo: f.name for f in model.fields.values()},
                           "diagrams": [d.as_dict(model) for d in diagrams]}, fh, indent=1)
            report["files"]["diagrams"] = path
            report["listed"] = [d.as_dict(model) for d in diagrams[:max(0, self.max_inline)]]
        elif result.listing and result.count > JSON_LIMIT:
            report["note"] = (f"more than {JSON_LIMIT} diagrams: diagrams.json is not written; QGRAF's listing is "
                              "in qgraf_output, one D line per diagram, V lines for vertices, M for momenta")
        return json.dumps(report, indent=2)


class CountDiagrams(_QgrafTool):
    """
    Count the Feynman diagrams of a process with QGRAF at one or more loop
    orders, writing none of them: a check on a model (a vertex that is
    missing or should not be there changes the count) and on another
    generator's diagram set, and the way to see how large a process is
    before generating it.

    Counts depend on the gauge (Feynman gauge adds Goldstone and ghost
    diagrams), on the options (onepi keeps one-particle-irreducible
    diagrams only) and on what the model's restriction card sets to zero.

    Output: {"status", "process", "gauge", "counts": {"0": n, "1": n}}.
    """

    loops: List[int] = RuntimeField(default=[0, 1], description="Loop orders to count, each 0 to 6")
    timeout: int = RuntimeField(default=300, description="Seconds per loop order before QGRAF is stopped")

    def _run(self) -> str:
        scratch = None
        try:
            model, qgraf = self._load_model()
            counts: Dict[str, object] = {}
            for order in self.loops:
                scratch = qrun.scratch(os.path.join(self.base_directory, ".qgraf"))
                try:
                    counts[str(order)] = qrun.run(qgraf, model, self.incoming, self.outgoing, order, os.path.join(scratch, "run"),
                                                  options=self.options or (), extra=self.filters or (),
                                                  count_only=True, timeout=self.timeout).count
                except qrun.QgrafError as exc:
                    counts[str(order)] = f"not counted: {exc}"
                finally:
                    qrun.discard(scratch)
        except (qmodel.QgrafModelError, qrun.QgrafError, OSError) as exc:
            return self.format_error(error="QGRAF Error", reason=str(exc))
        finally:
            try:
                os.rmdir(os.path.join(self.base_directory, ".qgraf"))
            except OSError:
                pass
        return json.dumps({"status": "ok", "process": self._process(), "gauge": model.gauge,
                           "options": self.options or [], "counts": counts}, indent=2)
