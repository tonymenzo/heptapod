"""
# tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
DrawDiagrams, RandomDiagram and SketchDiagram -- Feynman diagrams typeset
with TikZ-Feynman: a process's diagrams from a generator, or one diagram
described by hand.
"""

import json
import os
import random
import re
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

from orchestral.tools.base.field_utils import RuntimeField, StateField
from orchestral.tools.base.tool import BaseTool

from tools.qgraf import model as qmodel
from tools.qgraf import run as qrun
from tools.qgraf.tools import _QgrafTool

from . import layout, sketch, tikz


def _draw(diagrams: Sequence, model, directory: str, style: tikz.Style, formats: Sequence[str],
          columns: int, title: str) -> Dict[str, object]:
    """Typeset the diagrams into `directory`: one file set per diagram and a
    sheet of them all. Returns the files and what could not be made."""
    os.makedirs(directory, exist_ok=True)
    layouts = [layout.place(d) for d in diagrams]
    pictures = [tikz.picture(d, model, lay, style) for d, lay in zip(diagrams, layouts)]
    files: Dict[str, object] = {"diagrams": []}
    notes: List[str] = []
    each = os.path.join(directory, "diagrams.tex")
    with open(each, "w", encoding="utf-8") as fh:
        fh.write(tikz.document(pictures))
    sheet = os.path.join(directory, "sheet.tex")
    with open(sheet, "w", encoding="utf-8") as fh:
        fh.write(tikz.sheet(pictures, [f"({d.index})" for d in diagrams], max(1, min(columns, len(pictures))), title))
    files["tex"] = each
    files["sheet_tex"] = sheet
    try:
        pdf = tikz.typeset(each)
        sheet_pdf = tikz.typeset(sheet)
    except tikz.TypesetError as exc:
        notes.append(str(exc))
        return {"files": files, "notes": notes, "crossings": [l.crossings for l in layouts]}
    files["sheet"] = [sheet_pdf]
    for ext in formats:
        if ext != "pdf":
            target = os.path.join(directory, "sheet." + ext)
            if tikz.convert(sheet_pdf, 1, target):
                files["sheet"].append(target)
    for page, d in enumerate(diagrams, 1):
        made = []
        for ext in formats:
            target = os.path.join(directory, f"d{d.index:04d}.{ext}")
            if len(diagrams) == 1 and ext == "pdf":
                shutil.copyfile(pdf, target)
                made.append(target)
            elif tikz.convert(pdf, page, target):
                made.append(target)
        files["diagrams"].append({"index": d.index, "files": made})
    os.remove(pdf)
    return {"files": files, "notes": notes, "crossings": [l.crossings for l in layouts]}


class _DrawingTool(_QgrafTool):
    labels: str = RuntimeField(default="all", description="'all' (every line), 'external' (the legs only) or 'none'")
    momenta: bool = RuntimeField(default=False, description="Draw a momentum arrow on each leg (p1.. in, q1.. out); internal momenta are in GenerateDiagrams' diagrams.json")
    dots: bool = RuntimeField(default=False, description="Draw a dot at every vertex")
    charged_arrows: bool = RuntimeField(default=False, description="Put an arrow on charged vector bosons (W)")
    formats: List[str] = RuntimeField(default=["pdf", "svg"], description="Any of pdf, svg, png")
    output_dir: str = RuntimeField(default="diagrams", description="Directory for drawings, relative to base_directory")
    name: str = RuntimeField(description="Name of this drawing: letters, digits, _ and -")
    overwrite: bool = RuntimeField(default=False, description="Replace an existing drawing of this name")

    def _style(self) -> tikz.Style:
        if self.labels not in ("all", "external", "none"):
            raise qmodel.QgrafModelError("labels is 'all', 'external' or 'none'")
        bad = [f for f in self.formats if f not in ("pdf", "svg", "png")]
        if bad:
            raise qmodel.QgrafModelError(f"formats are pdf, svg and png, not {', '.join(bad)}")
        return tikz.Style(labels=self.labels, momenta=self.momenta, dots=self.dots, charged_arrows=self.charged_arrows)

    def _target(self) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name or ""):
            raise qmodel.QgrafModelError("name takes letters, digits, _ and -")
        directory = os.path.join(self._abs(self.output_dir), self.name)
        if os.path.exists(directory):
            if not self.overwrite:
                raise qmodel.QgrafModelError(f"{directory} exists; choose another name or pass overwrite=true")
            shutil.rmtree(directory)
        return directory


class DrawDiagrams(_DrawingTool):
    """
    Draw the Feynman diagrams of a process, publication quality, typeset
    with TikZ-Feynman: incoming legs on the left, outgoing on the right,
    particles labelled in LaTeX.

    The diagrams come from one of three generators (`source`):
      qgraf      QGRAF on a UFO model, any number of loops (needs
                 qgraf_path). Options, gauge, exclude and filters apply.
      madgraph   MadGraph's own diagrams, numbered as MadGraph numbers
                 them: give `process` in its syntax ('p p > t t~ h',
                 'g g > h [noborn=QCD]'), and the model it should import
                 (needs mg5_path). Draw these in a note about a MadGraph
                 run, so that the figure is the calculation.
      feyngraph  FeynGraph, with no external program: model 'SM' is its
                 built-in Standard Model (Feynman gauge, particle labels
                 such as 'gamma' and 'bbar' accepted), anything else a UFO
                 directory.
      auto       (default) madgraph when `process` is given, else qgraf
                 where QGRAF is configured, else feyngraph.
    Diagram numbers belong to the generator: they differ between sources.

    Written to <output_dir>/<name>/: sheet.pdf, every drawn diagram on one
    page with its number under it; dNNNN.pdf and .svg, one diagram each;
    and the TikZ source (diagrams.tex, sheet.tex), which has explicit
    coordinates and is meant to be pasted into a paper and adjusted by
    hand. Without LaTeX here the source is still written, and with
    source feyngraph its own plain SVG drawings as well.

    `diagrams` picks numbers; by default the first max_diagrams are drawn.
    A process has many diagrams beyond tree level (H -> a a: 9 at one loop
    in unitary gauge, 2713 at two); with qgraf use options (onepi,
    notadpole, nosnail), exclude and filters to get the set you mean, and
    CountDiagrams to see its size first. Diagrams above two loops are laid
    out without overlap being guaranteed; check the sheet.

    Output: {"status", "source", "process", "loops", "diagrams": n in all,
    "drawn": [numbers], "files", "notes"}.
    """

    incoming: Optional[List[str]] = RuntimeField(default=None, description="Incoming particles, e.g. ['e-', 'e+']; not needed with `process`")
    outgoing: Optional[List[str]] = RuntimeField(default=None, description="Outgoing particles, e.g. ['t', 't~', 'H']; not needed with `process`")
    source: str = RuntimeField(default="auto", description="'auto', 'qgraf', 'madgraph' or 'feyngraph'")
    process: Optional[str] = RuntimeField(default=None, description="For madgraph: the process in its syntax, e.g. 'g g > t t~ h'")
    listing: Optional[str] = RuntimeField(default=None, description="For madgraph: a file holding the output of 'display diagrams_text', in place of running it")
    loops: int = RuntimeField(default=0, description="Number of loops, 0 to 6 (qgraf, feyngraph)")
    diagrams: Optional[List[int]] = RuntimeField(default=None, description="Diagram numbers to draw; default the first max_diagrams")
    max_diagrams: int = RuntimeField(default=12, description="Diagrams drawn when `diagrams` is not given")
    columns: int = RuntimeField(default=3, description="Diagrams per row of the sheet")
    timeout: int = RuntimeField(default=600, description="Seconds before the generator is stopped")

    def _source(self) -> str:
        from config_resolve import resolve_path
        if self.source not in ("auto", "qgraf", "madgraph", "feyngraph"):
            raise qmodel.QgrafModelError("source is 'auto', 'qgraf', 'madgraph' or 'feyngraph'")
        if self.source != "auto":
            return self.source
        if self.process or self.listing:
            return "madgraph"
        if self.model == "SM":                       # FeynGraph's built-in model, not a UFO
            return "feyngraph"
        return "qgraf" if (self.qgraf_path or resolve_path("qgraf_path")) else "feyngraph"

    def _run(self) -> str:
        from . import sources
        scratch, native, said = None, [], ""
        root = os.path.join(self.base_directory, ".qgraf")
        limit = None if self.diagrams else max(1, self.max_diagrams)
        try:
            source = self._source()
            style, directory = self._style(), self._target()
            if source != "madgraph" and not (self.incoming or self.outgoing):
                return self.format_error(error="No Process", reason="give incoming and outgoing particles")
            if source == "qgraf":
                model, qgraf = self._load_model()
                scratch = qrun.scratch(root)
                result = qrun.run(qgraf, model, self.incoming or [], self.outgoing or [], self.loops,
                                  os.path.join(scratch, "run"), options=self.options or (),
                                  extra=self.filters or (), timeout=self.timeout)
                count, unread = result.count, []
                picked = list(qrun.read(result, model, pick=self.diagrams, limit=limit)) if count else []
                said = self._process()
            elif source == "madgraph":
                from config_resolve import resolve_path
                from tools.ufoform.amplitude_tools import _resolve_model
                mg5 = self.mg5_path or resolve_path("mg5_path")
                ufo = _resolve_model(self.model, self.base_directory, mg5)
                model = qmodel.load(ufo, gauge="feynman", restriction=None)
                if self.listing:
                    with open(self._abs(self.listing), "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                else:
                    if not self.process:
                        if self.loops:
                            return self.format_error(error="No Process", reason="a loop process needs `process` in "
                                                     "MadGraph's syntax, e.g. 'g g > h [noborn=QCD]' with model loop_sm")
                        self.process = " ".join(self.incoming or []) + " > " + " ".join(self.outgoing or [])
                    scratch = qrun.scratch(root)
                    text = sources.run_madgraph(mg5, self.model, self.process, scratch, timeout=self.timeout)
                listed = sources.parse_madgraph(text, {f.pdg: f.name for f in model.fields.values()}, model.fields,
                                                pick=self.diagrams, limit=limit)
                picked, count, unread = listed.diagrams, listed.count, listed.unread
                said = "; ".join(g[0] for g in listed.groups) or (self.process or "")
            else:
                listed, model, native = sources.feyngraph(self.model, self.base_directory, self.incoming or [],
                                                          self.outgoing or [], self.loops, pick=self.diagrams, limit=limit)
                picked, count, unread = listed.diagrams, listed.count, listed.unread
                said = self._process()
            if count == 0:
                return self.format_error(
                    error="No Diagrams", reason=f"{source} finds no diagram for {said} at {self.loops} loop(s)",
                    suggestion="Check the particles and the loop order (a 1 -> 1 process needs loops >= 1); "
                               "gauge, exclude, options and filters all remove diagrams")
            missing = [i for i in (self.diagrams or []) if not 1 <= i <= count]
            if missing:
                return self.format_error(error="No Such Diagram", reason=f"numbers {missing} are outside 1..{count}")
            if not picked:
                return self.format_error(error="Unreadable Diagrams", reason=f"none of the diagrams could be read: {unread[:3]}")
            drawn = _draw(picked, model, directory, style, self.formats, self.columns, "")
            if "sheet" not in drawn["files"] and native:
                # No LaTeX here: FeynGraph's own plain drawings, so that there is a picture.
                plain = []
                for d, fg in zip(picked, native):
                    target = os.path.join(directory, f"d{d.index:04d}.plain.svg")
                    try:
                        fg.draw_svg(target)
                        plain.append(target)
                    except Exception:                       # its drawing is a courtesy; the source is the result
                        pass
                drawn["files"]["plain_svg"] = plain
        except (qmodel.QgrafModelError, qrun.QgrafError, sources.SourceError, OSError) as exc:
            return self.format_error(error="Diagram Error", reason=str(exc))
        except Exception as exc:                            # tools.ufoform's ModelError, without importing it up front
            if type(exc).__name__ != "ModelError":
                raise
            return self.format_error(error="Diagram Error", reason=str(exc))
        finally:
            if scratch:
                qrun.discard(scratch)
            try:
                os.rmdir(root)
            except OSError:
                pass
        report = {"status": "ok" if "sheet" in drawn["files"] else "source only", "source": source, "process": said,
                  "loops": max(d.loops for d in picked), "diagrams": count, "drawn": [d.index for d in picked],
                  "directory": directory, "files": drawn["files"], "notes": drawn["notes"]}
        if getattr(model, "gauge", ""):
            report["gauge"] = model.gauge
        crossed = [d.index for d, c in zip(picked, drawn["crossings"]) if c]
        if crossed:
            report["notes"].append(f"lines cross in diagram(s) {crossed}: non-planar, or the layout found no better")
        if unread:
            report["notes"].append(f"not drawn, diagram(s) {[i for i, _ in unread]}: {unread[0][1]}")
        if not self.diagrams and count > len(picked) + len(unread):
            report["notes"].append(f"{count - len(picked) - len(unread)} more diagram(s) not drawn; pick them with `diagrams`")
        return json.dumps(report, indent=2)


def random_process(model: qmodel.QgrafModel, rng: random.Random, legs: int, loops: int) -> Tuple[List[str], List[str]]:
    """A process the model allows at tree level, as UFO names: vertices are
    joined into a tree with `legs` free lines, which become the legs. A
    line that enters the tree is an incoming particle, or the outgoing
    antiparticle."""
    free = list(rng.choice(model.vertices))
    for _ in range(40):
        if len(free) >= legs:
            break
        k = rng.randrange(len(free))
        partners = [v for v in model.vertices if model.fields[free[k]].anti in v and len(free) - 1 + len(v) - 1 <= legs]
        if not partners:
            continue
        v = list(rng.choice(partners))
        v.remove(model.fields[free[k]].anti)
        free[k:k + 1] = v
    rng.shuffle(free)
    n_in = 1 if len(free) <= 3 or rng.random() < 0.35 else 2
    if len(free) == 2:
        n_in = 1
    incoming = [model.fields[f].ufo for f in free[:n_in]]
    outgoing = [model.fields[model.fields[f].anti].ufo for f in free[n_in:]]
    return incoming, outgoing


class RandomDiagram(_DrawingTool):
    """
    Draw one Feynman diagram chosen at random: a random process the model
    allows, a random loop order in the range given, and one of QGRAF's
    diagrams for it, uniformly. The same seed gives the same diagram.

    For illustration, teaching and test material; the diagram has no
    weight in any amplitude. Give `incoming` and `outgoing` to fix the
    process and randomise only the loop order and the diagram.

    Written to <output_dir>/<name>/ as DrawDiagrams writes one diagram.

    Output: {"status", "process", "loops", "index", "diagrams": n in all,
    "seed", "diagram": its legs and propagators, "files"}.
    """

    incoming: Optional[List[str]] = RuntimeField(default=None, description="Fix the incoming particles (with outgoing)")
    outgoing: Optional[List[str]] = RuntimeField(default=None, description="Fix the outgoing particles (with incoming)")
    min_loops: int = RuntimeField(default=0, description="Fewest loops")
    max_loops: int = RuntimeField(default=2, description="Most loops, up to 4")
    max_legs: int = RuntimeField(default=4, description="Most external legs of a random process, 2 to 6")
    seed: Optional[int] = RuntimeField(default=None, description="Seed; default a new one, returned in the output")
    max_count: int = RuntimeField(default=200000, description="A process with more diagrams than this is drawn again")
    timeout: int = RuntimeField(default=120, description="Seconds before QGRAF is stopped, per try")

    def _run(self) -> str:
        seed = self.seed if self.seed is not None else random.SystemRandom().randrange(2 ** 31)
        rng = random.Random(seed)
        if not 0 <= self.min_loops <= self.max_loops <= 4 or not 2 <= self.max_legs <= 6:
            return self.format_error(error="Bad Range", reason="0 <= min_loops <= max_loops <= 4 and 2 <= max_legs <= 6")
        if bool(self.incoming) != bool(self.outgoing):
            return self.format_error(error="Bad Process", reason="give both incoming and outgoing, or neither")
        if not self.options:
            self.options = ["notadpole", "nosnail"]
        root = os.path.join(self.base_directory, ".qgraf")
        try:
            style, directory = self._style(), self._target()
            model, qgraf = self._load_model()
            chosen, tried = None, []
            for _ in range(30):
                loops = rng.randint(self.min_loops, self.max_loops)
                if self.incoming:
                    incoming, outgoing = list(self.incoming), list(self.outgoing)
                else:
                    legs = rng.randint(2 if loops else 3, max(self.max_legs, 3 if not loops else 2))
                    incoming, outgoing = random_process(model, rng, legs, loops)
                if len(incoming) + len(outgoing) == 2 and loops == 0:
                    continue
                scratch = qrun.scratch(root)
                try:
                    counted = qrun.run(qgraf, model, incoming, outgoing, loops, os.path.join(scratch, "count"),
                                       options=self.options, extra=self.filters or (), count_only=True,
                                       timeout=self.timeout).count
                    tried.append((" ".join(incoming) + " -> " + " ".join(outgoing), loops, counted))
                    if not 0 < counted <= self.max_count:
                        continue
                    index = rng.randint(1, counted)
                    result = qrun.run(qgraf, model, incoming, outgoing, loops, os.path.join(scratch, "list"),
                                      options=self.options, extra=self.filters or (), timeout=self.timeout)
                    diagram = next(iter(qrun.read(result, model, pick=[index])))
                    chosen = (incoming, outgoing, loops, counted, diagram)
                    break
                except qrun.QgrafError as exc:
                    tried.append((" ".join(incoming) + " -> " + " ".join(outgoing), loops, str(exc)[:80]))
                finally:
                    qrun.discard(scratch)
            if chosen is None:
                return self.format_error(error="No Diagram", reason=f"no usable process in 30 tries: {tried[-3:]}",
                                         suggestion="Widen the loop range or the number of legs, or drop filters")
            incoming, outgoing, loops, counted, diagram = chosen
            drawn = _draw([diagram], model, directory, style, self.formats, 1, "")
        except (qmodel.QgrafModelError, qrun.QgrafError, OSError) as exc:
            return self.format_error(error="Diagram Error", reason=str(exc))
        finally:
            try:
                os.rmdir(root)
            except OSError:
                pass
        return json.dumps({
            "status": "ok" if "sheet" in drawn["files"] else "source only",
            "process": " ".join(incoming) + " -> " + " ".join(outgoing), "loops": loops, "index": diagram.index,
            "diagrams": counted, "seed": seed, "gauge": model.gauge, "options": self.options,
            "diagram": diagram.as_dict(model), "directory": directory, "files": drawn["files"], "notes": drawn["notes"],
        }, indent=2)


class SketchDiagram(BaseTool):
    """
    Draw one Feynman diagram from a description of its lines, in the same
    style as DrawDiagrams. No model and no generator: for a schematic
    diagram in a note or a talk, a new particle before its model exists, an
    effective vertex or an operator insertion.

    Nothing is checked: a sketch may break charge conservation or use a
    vertex no theory has. It is an illustration and never evidence that a
    process exists; the diagrams a model really gives come from
    DrawDiagrams.

    Each line joins two named points and has a type:
      fermion (arrow from -> to), antifermion (arrow to -> from), plain,
      photon or boson (wavy), gluon, scalar (dashed), charged scalar
      (dashed, with an arrow), ghost (dotted, with an arrow)
    A point listed in `incoming` is a leg's end on the left, one in
    `outgoing` on the right, top to bottom in the order given; any other
    point is a vertex. Two lines between the same two vertices open into a
    loop, and a line from a vertex to itself is a tadpole.

      lines=[{"from": "a", "to": "v", "type": "fermion", "label": "\\mu^-"},
             {"from": "v", "to": "b", "type": "fermion", "label": "e^-"},
             {"from": "v", "to": "c", "type": "photon", "label": "\\gamma", "momentum": "q"}],
      incoming=["a"], outgoing=["b", "c"],
      vertices={"v": "blob"}, vertex_labels={"v": "\\mathcal{O}_{e\\gamma}"}

    The vertices are placed automatically; `positions` puts any point
    where you want it (x to the right, y up, one unit about 1.5 cm). The
    output gives every point's position, to adjust from.

    Written to <output_dir>/<name>.pdf, .svg and .tex. The .tex is
    TikZ-Feynman with explicit coordinates, compiles with pdflatex and can
    be pasted into a paper. Without LaTeX here only the .tex is written.

    Output: {"status", "files", "loops", "crossings", "positions", "notes"}.
    """

    lines: List[Dict[str, Any]] = RuntimeField(
        description="The lines: each {'from', 'to', 'type', and optionally 'label' (LaTeX, no dollars), "
                    "'arrow' ('forward', 'backward' or 'none'), 'momentum' (LaTeX; an arrow beside the line, along from -> to)}")
    incoming: Optional[List[str]] = RuntimeField(default=None, description="Points that are the ends of incoming legs, top to bottom")
    outgoing: Optional[List[str]] = RuntimeField(default=None, description="Points that are the ends of outgoing legs, top to bottom")
    vertices: Optional[Dict[str, str]] = RuntimeField(
        default=None, description="A vertex's mark, by name: 'dot', 'blob' (an effective vertex), 'cross' (an insertion or "
                                  "counterterm), 'square', 'circle' or 'none'")
    vertex_labels: Optional[Dict[str, str]] = RuntimeField(default=None, description="A name written beside a vertex, in LaTeX, by vertex")
    positions: Optional[Dict[str, List[float]]] = RuntimeField(
        default=None, description="Where to put a point, [x, y], by name; the others are placed around them")
    dots: bool = RuntimeField(default=False, description="Draw a dot at every vertex not given a mark")
    formats: List[str] = RuntimeField(default=["pdf", "svg"], description="Any of pdf, svg, png")
    output_dir: str = RuntimeField(default="diagrams", description="Directory for drawings, relative to base_directory")
    name: str = RuntimeField(description="Name of this drawing: letters, digits, _ and -")
    overwrite: bool = RuntimeField(default=False, description="Replace an existing drawing of this name")

    base_directory: str = StateField(description="Working directory")

    def _run(self) -> str:
        bad = [f for f in self.formats if f not in ("pdf", "svg", "png")]
        if bad:
            return self.format_error(error="Bad Format", reason=f"formats are pdf, svg and png, not {', '.join(bad)}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name or ""):
            return self.format_error(error="Bad Name", reason="name takes letters, digits, _ and -")
        folder = self.output_dir if os.path.isabs(self.output_dir) else os.path.join(self.base_directory, self.output_dir)
        stem = os.path.join(folder, self.name)
        old = [stem + ext for ext in (".tex", ".pdf", ".svg", ".png") if os.path.exists(stem + ext)]
        if old and not self.overwrite:
            return self.format_error(error="Exists", reason=f"{old[0]} exists",
                                     suggestion="Choose another name or pass overwrite=true")
        try:
            drawing, strokes = sketch.read(self.lines, self.incoming or [], self.outgoing or [], self.vertices,
                                           self.vertex_labels, self.positions)
        except sketch.SketchError as exc:
            return self.format_error(error="Bad Sketch", reason=str(exc))
        placed = layout.place(drawing)
        source = tikz.document([tikz.picture(drawing, strokes, placed, tikz.Style(dots=self.dots, charged_arrows=True))])
        try:
            os.makedirs(folder, exist_ok=True)
            for path in old:
                os.remove(path)
            with open(stem + ".tex", "w", encoding="utf-8") as fh:
                fh.write(source)
        except OSError as exc:
            return self.format_error(error="Write Error", reason=str(exc))
        files, notes = [stem + ".tex"], []
        try:
            pdf = tikz.typeset(stem + ".tex")
            for ext in self.formats:
                if ext == "pdf":
                    files.append(pdf)
                elif tikz.convert(pdf, 1, f"{stem}.{ext}"):
                    files.append(f"{stem}.{ext}")
                else:
                    notes.append(f"no .{ext}: pdftocairo (poppler) is not here")
            if "pdf" not in self.formats:
                os.remove(pdf)
        except tikz.TypesetError as exc:
            notes.append(str(exc))
            if "LaTeX failed" in str(exc):
                return self.format_error(error="LaTeX Error", reason=str(exc),
                                         suggestion=f"Check the labels' LaTeX; the source is {stem}.tex")
        if placed.crossings:
            notes.append(f"{placed.crossings} pair(s) of lines cross; move a point with `positions` if that is not meant")
        where = {name: list(placed.points[key]) for name, key in drawing.keys.items()}
        return json.dumps({"status": "ok" if len(files) > 1 else "source only", "files": files, "loops": drawing.loops,
                           "crossings": placed.crossings, "positions": where, "notes": notes}, indent=2)
