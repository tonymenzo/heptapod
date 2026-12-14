"""
# sketch.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A Feynman diagram described by hand, as the drawing code reads one.

The caller names the lines: what each looks like, what it is called, and
the two points it joins. A point listed as incoming or outgoing is the end
of a leg; every other point is a vertex. No model is involved and nothing
is checked against one: a sketch is a picture, not a calculation.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tools.qgraf.run import Diagram, Leg, Propagator

from .tikz import SHAPES

#: A line's type: how it is drawn, and which way its arrow points by default.
TYPES = {
    "fermion": ("fermion", "forward"), "antifermion": ("fermion", "backward"),
    "plain": ("fermion", "none"), "majorana": ("fermion", "none"),
    "photon": ("vector", "none"), "boson": ("vector", "none"), "gluon": ("gluon", "none"),
    "scalar": ("scalar", "none"), "charged scalar": ("scalar", "forward"), "ghost": ("ghost", "forward"),
}
ARROWS = ("forward", "backward", "none")
MAX_LINES = 40
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_LINE_KEYS = {"from", "to", "type", "label", "arrow", "momentum"}
#: TeX that reads or writes files, or redefines what follows: a label is a formula.
_UNSAFE = re.compile(r"\\(input|include|write|openout|openin|read|immediate|catcode|def|let|csname|usepackage|special)\b")


class SketchError(ValueError):
    """The description is not a diagram that can be drawn."""


@dataclass(frozen=True)
class Stroke:
    """What tikz.picture asks of a field: how the line looks and what it is called."""
    kind: str
    is_anti: bool
    self_conjugate: bool         # drawn without an arrow
    tex: str
    verbatim: bool = True        # the name is the caller's, kept as written


@dataclass
class Strokes:
    fields: Dict[str, Stroke]
    gauge: str = ""


@dataclass
class Sketch(Diagram):
    shapes: Dict[int, str] = field(default_factory=dict)
    vertex_labels: Dict[int, str] = field(default_factory=dict)
    flow: Dict[Tuple[str, int], bool] = field(default_factory=dict)
    fixed: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    keys: Dict[str, str] = field(default_factory=dict)       # the caller's name -> the layout's key


def _tex(text: object, what: str) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        raise SketchError(f"{what} is LaTeX in a string, without the dollars")
    text = text.strip()
    if text.startswith("$") and text.endswith("$") and len(text) > 1:
        text = text.strip("$").strip()
    bad = _UNSAFE.search(text)
    if bad:
        raise SketchError(f"{what} is a formula; {bad.group(0)} is not allowed in it")
    depth = 0
    for ch in re.sub(r"\\.", "", text):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    if depth or "$" in text or "\n" in text or "%" in re.sub(r"\\%", "", text):
        raise SketchError(f"{what} {text!r} is not one formula: check its braces, and leave out $ and %")
    return text


def read(lines: Sequence[Mapping], incoming: Sequence[str] = (), outgoing: Sequence[str] = (),
         vertices: Optional[Mapping[str, str]] = None, vertex_labels: Optional[Mapping[str, str]] = None,
         positions: Optional[Mapping[str, Sequence[float]]] = None) -> Tuple[Sketch, Strokes]:
    """The sketch and the fields its lines stand for."""
    if not lines:
        raise SketchError("a sketch needs at least one line")
    if len(lines) > MAX_LINES:
        raise SketchError(f"at most {MAX_LINES} lines")
    incoming, outgoing = list(incoming or ()), list(outgoing or ())
    ends = incoming + outgoing
    twice = sorted({n for n in ends if ends.count(n) > 1})
    if twice:
        raise SketchError(f"{', '.join(twice)} is listed more than once among incoming and outgoing")
    seen: List[str] = []
    for i, line in enumerate(lines, 1):
        if not isinstance(line, Mapping) or "from" not in line or "to" not in line:
            raise SketchError(f"line {i} needs 'from' and 'to'")
        unknown = sorted(set(line) - _LINE_KEYS)
        if unknown:
            raise SketchError(f"line {i} has {', '.join(unknown)}; a line takes {', '.join(sorted(_LINE_KEYS))}")
        for end in (line["from"], line["to"]):
            if not isinstance(end, str) or not _NAME.fullmatch(end):
                raise SketchError(f"line {i}: a point's name is letters, digits and _, starting with a letter, not {end!r}")
            if end not in seen:
                seen.append(end)
    unused = [n for n in ends if n not in seen]
    if unused:
        raise SketchError(f"no line ends at {', '.join(unused)}, listed as incoming or outgoing")
    inner = [n for n in seen if n not in ends]
    if not inner:
        raise SketchError("no vertex: every point is listed as incoming or outgoing")
    number = {n: i for i, n in enumerate(inner, 1)}
    keys = {n: f"v{number[n]}" for n in inner}
    keys.update({n: f"in{i}" for i, n in enumerate(incoming, 1)})
    keys.update({n: f"out{i}" for i, n in enumerate(outgoing, 1)})

    fields: Dict[str, Stroke] = {}
    legs: Dict[str, Leg] = {}
    leg_flow: Dict[str, bool] = {}
    propagators: List[Propagator] = []
    flow: Dict[Tuple[str, int], bool] = {}
    for i, line in enumerate(lines, 1):
        kind_arrow = TYPES.get(str(line.get("type", "plain")).strip().lower())
        if not kind_arrow:
            raise SketchError(f"line {i}: type is one of {', '.join(TYPES)}, not {line.get('type')!r}")
        kind, arrow = kind_arrow
        if line.get("arrow") is not None:
            arrow = str(line["arrow"]).strip().lower()
            if arrow not in ARROWS:
                raise SketchError(f"line {i}: arrow is forward (from -> to), backward or none")
            if kind == "gluon" and arrow != "none":
                raise SketchError(f"line {i}: a gluon line carries no arrow")
        tex = _tex(line.get("label"), f"line {i}'s label")
        momentum = _tex(line.get("momentum"), f"line {i}'s momentum")
        a, b = line["from"], line["to"]
        outer = [n for n in (a, b) if n in ends]
        name = f"s{i}"
        if len(outer) == 2:
            raise SketchError(f"line {i} joins {a} and {b}, both ends of legs; a line needs a vertex at one end")
        if outer:
            end, vertex = outer[0], (b if outer[0] == a else a)
            if end in legs:
                raise SketchError(f"{end} is the end of a leg, and two lines reach it; give the vertex a name of its own")
            is_in = end in incoming
            # tikz.picture draws a leg inward where `incoming != is_anti`.
            inward = (a == end) if arrow != "backward" else (b == end)
            fields[name] = Stroke(kind, is_in != inward, arrow == "none", tex)
            legs[end] = Leg((incoming if is_in else outgoing).index(end) + 1, is_in, name, number[vertex], momentum)
            leg_flow[end] = inward == (a == end)
        else:
            start, stop = (a, b) if arrow != "backward" else (b, a)
            fields[name] = Stroke(kind, False, arrow == "none", tex)
            flow["propagator", len(propagators)] = arrow != "backward"
            propagators.append(Propagator(len(propagators) + 1, name, number[start], number[stop], momentum))
    ordered = [legs[n] for n in ends]
    flow.update({("leg", k): leg_flow[n] for k, n in enumerate(ends)})

    reached, frontier = {inner[0]}, [inner[0]]
    while frontier:
        here = frontier.pop()
        for line in lines:
            if here in (line["from"], line["to"]):
                there = line["to"] if line["from"] == here else line["from"]
                if there not in reached:
                    reached.add(there)
                    frontier.append(there)
    if len(reached) < len(seen):
        raise SketchError(f"the lines do not hang together: {', '.join(n for n in seen if n not in reached)} "
                          f"is not joined to {inner[0]}")

    shapes: Dict[int, str] = {}
    for n, shape in (vertices or {}).items():
        shape = str(shape).strip().lower()
        if n not in number:
            raise SketchError(f"vertices names {n}, which is not a vertex of the lines given")
        if shape not in SHAPES and shape != "none":
            raise SketchError(f"vertex {n}: a vertex is {', '.join(SHAPES)} or none, not {shape!r}")
        shapes[number[n]] = shape
    named: Dict[int, str] = {}
    for n, text in (vertex_labels or {}).items():
        if n not in number:
            raise SketchError(f"vertex_labels names {n}, which is not a vertex of the lines given")
        named[number[n]] = _tex(text, f"vertex {n}'s label")
    fixed: Dict[str, Tuple[float, float]] = {}
    for n, at in (positions or {}).items():
        if n not in keys:
            raise SketchError(f"positions names {n}, which no line reaches")
        try:
            x, y = (float(c) for c in at)
        except (TypeError, ValueError):
            raise SketchError(f"position of {n} is [x, y]") from None
        if not (abs(x) <= 50 and abs(y) <= 50):
            raise SketchError(f"position of {n} is out of range: one unit is about 1.5 cm")
        fixed[keys[n]] = (x, y)
    spots = list(fixed.values())
    if any(abs(p[0] - q[0]) + abs(p[1] - q[1]) < 1e-6 for i, p in enumerate(spots) for q in spots[i + 1:]):
        raise SketchError("two points are given the same position")

    sketch = Sketch(1, 1, "1", list(number.values()), ordered, propagators, shapes=shapes, vertex_labels=named,
                    flow=flow, fixed=fixed, keys=keys)
    return sketch, Strokes(fields)
