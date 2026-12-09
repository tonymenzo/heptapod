"""
# sources.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Diagrams from generators other than QGRAF, as the graphs the drawing code
takes (tools.qgraf.run.Diagram): MadGraph's, read from its text listing,
and FeynGraph's, read from its objects. A diagram keeps the number its
generator gave it.

MadGraph's listing (`display diagrams_text`) names a diagram by its
vertices. Each leg is number(PDG code), every leg written as outgoing: an
incoming e+ is 1(11). A vertex "(a, b > c, id:n)" joins legs a and b into
a line that goes on as leg c; the last vertex has no ">". A loop diagram
is cut open at one loop line, whose two ends are extra legs marked with a
star and joined again by a two-leg vertex with id -1.
"""

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tools.qgraf.model import Field, QgrafModelError, _clean_tex, _sm_tex
from tools.qgraf.run import Diagram, Leg, Propagator


class SourceError(RuntimeError):
    """The generator could not be run, or its diagrams could not be read."""


@dataclass
class FieldSet:
    """What the drawing code needs of a model: its fields by name."""
    fields: Dict[str, Field]
    gauge: str = ""


@dataclass
class Listing:
    """The diagrams of one generator run."""
    diagrams: List[Diagram]
    count: int                                   # diagrams in all, drawn or not
    groups: List[Tuple[str, int, int]] = field(default_factory=list)    # (process, first index, last index)
    unread: List[Tuple[int, str]] = field(default_factory=list)         # (index, why it could not be read)


def _join(ends: Sequence[Tuple[int, str]], fields: Dict[str, Field], index: int) -> Tuple[str, int, int]:
    """(particle, start, end) for a line whose ends are (vertex, field entering it)."""
    (va, fa), (vb, fb) = ends
    if fields[fa].is_anti and not fields[fa].self_conjugate:
        return fb, va, vb                        # fb, the particle, flows out of va into vb
    return fa, vb, va


# -- MadGraph ----------------------------------------------------------------------------------

_LEG = re.compile(r"(\d+)\((-?\d+)(\*?)\)")
_VERTEX = re.compile(r"\(((?:\d+\(-?\d+\*?\),?)+)(?:>(\d+\(-?\d+\*?\)))?,id:(-?\d+)\)")


def parse_madgraph(text: str, by_pdg: Dict[int, str], fields: Dict[str, Field],
                   pick: Optional[Sequence[int]] = None, limit: Optional[int] = None) -> Listing:
    """The diagrams of `display diagrams_text`, numbered through all its processes."""
    wanted = set(pick) if pick else None
    out = Listing([], 0)
    process, n_in, n_legs, first = "", 1, 0, 1
    pending: Optional[int] = None

    def anti(pdg: int) -> str:
        name = by_pdg.get(pdg)
        if name is None:
            raise SourceError(f"PDG code {pdg} is not a particle of the model given")
        return fields[name].anti

    def build(index: int, body: str) -> Diagram:
        vertices: List[int] = []
        ends: Dict[Tuple[int, bool], List[Tuple[int, str]]] = {}      # live line -> its ends so far
        live: Dict[int, int] = {}                                     # leg number -> pdg of the line it now names
        legs: List[Leg] = []
        props: List[Tuple[str, int, int]] = []
        cut: List[Tuple[int, str]] = []                               # the two ends of the opened loop line
        joins: List[int] = []
        seen_external = set()
        for k, m in enumerate(_VERTEX.finditer(body), 1):
            vertices.append(k)
            if m.group(3) == "-1":
                joins.append(k)
            for number, pdg, star in _LEG.findall(m.group(1)):
                number, pdg = int(number), int(pdg)
                entering = anti(pdg)                                   # a leg is written as outgoing
                if number in live:                                     # a line made by an earlier vertex
                    start = ends.pop((number, True))
                    props.append(_join([start[0], (k, entering)], fields, index))
                    del live[number]
                elif star:
                    cut.append((k, entering))
                elif number not in seen_external:
                    seen_external.add(number)
                    incoming = number <= n_in
                    particle = entering if incoming else fields[entering].anti
                    legs.append(Leg(number if incoming else number - n_in, incoming, particle, k,
                                    ("p" if incoming else "q") + str(number if incoming else number - n_in)))
                else:
                    raise SourceError(f"leg {number} is used twice")
            if m.group(2):
                number, pdg, _ = _LEG.match(m.group(2)).groups()
                live[int(number)] = int(pdg)
                ends[(int(number), True)] = [(k, by_pdg_field(int(pdg)))]
        if live or len(cut) not in (0, 2) or not vertices:
            raise SourceError("the vertices do not close into a diagram")
        if len(legs) != n_legs:
            # MadGraph lists a loop diagram by its loop alone: a tree hanging off the loop (the
            # H* -> H H of a triangle in g g > H H) is not in the listing.
            raise SourceError("MadGraph's listing gives only the loop of this diagram, not the tree attached to it")
        if cut:
            props.append(_join(cut, fields, index))
        for j in joins:                                                # the vertex that closes the loop is no vertex
            through = [p for p in props if j in (p[1], p[2])]
            if len(through) != 2:
                raise SourceError("the loop does not close on one line")
            a, b = through
            for p in through:
                props.remove(p)
            head = a if a[2] == j else b                               # the line that flows into the join
            tail = b if head is a else a
            if head[2] == j and tail[1] == j:
                props.append((head[0], head[1], tail[2]))
            else:                                                      # a line with no direction (a boson)
                far = [v for p in through for v in (p[1], p[2]) if v != j]
                props.append((head[0], far[0], far[1]))
            vertices.remove(j)
        legs.sort(key=lambda l: (not l.incoming, l.number))
        return Diagram(index, 1, "1", vertices, legs,
                       [Propagator(i, f, s, e, "") for i, (f, s, e) in enumerate(props, 1)])

    def by_pdg_field(pdg: int) -> str:
        name = by_pdg.get(pdg)
        if name is None:
            raise SourceError(f"PDG code {pdg} is not a particle of the model given")
        return name

    offset = 0
    last_local = 0
    for raw in text.splitlines():
        line = raw.strip()
        head = re.match(r"Process:\s*(.+?)(?:\s+(?:WEIGHTED|QCD|QED|@|\[).*)?$", line)
        if head:
            if out.count >= first and process:
                out.groups.append((process, first, out.count))
            process = head.group(1).strip()
            n_in = len(process.split(">")[0].split())
            n_legs = len(process.replace(">", " ").split())
            first, offset, last_local, pending = out.count + 1, out.count, 0, None
            continue
        numbered = re.match(r"(\d+)\s+(.*)$", line)
        body = None
        if numbered and ("((" in numbered.group(2) or "canonical tag" in numbered.group(2)):
            local = int(numbered.group(1))
            if local == last_local + 1:
                last_local = local
                out.count = offset + local
                pending = out.count
                body = numbered.group(2) if "((" in numbered.group(2) else None
        elif line.startswith("Loop vertices:") and pending is not None:
            body = line.split(":", 1)[1]
        if body is None or pending is None:
            continue
        index, pending = pending, None
        if (wanted is not None and index not in wanted) or (limit is not None and wanted is None and len(out.diagrams) >= limit):
            continue
        try:
            out.diagrams.append(build(index, body.replace(" ", "")))
        except SourceError as exc:
            out.unread.append((index, str(exc)))
    if process and out.count >= first:
        out.groups.append((process, first, out.count))
    return out


def run_madgraph(mg5_path: str, model: str, process: str, directory: str, timeout: int = 600) -> str:
    """MadGraph's diagram listing for a process; nothing is written but the listing."""
    exe = os.path.join(mg5_path or "", "bin", "mg5_aMC")
    if not os.path.isfile(exe):
        raise SourceError("MadGraph not found; set mg5_path")
    if re.search(r"[\n;]|^\s*(?:output|launch|import|install|set|shell|!)", process):
        raise SourceError("give one process, in MadGraph's syntax: 'p p > t t~ h'")
    if not re.fullmatch(r"[A-Za-z0-9_./+\-]+", model):
        raise SourceError(f"not a model name or path: {model!r}")
    os.makedirs(directory, exist_ok=True)
    card = os.path.join(directory, "diagrams.mg5")
    lines = [f"import model {model}"]
    lines += [("generate " if i == 0 else "add process ") + p.strip() for i, p in enumerate(process.split(",,"))]
    with open(card, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines + ["display diagrams_text", "quit"]) + "\n")
    try:
        proc = subprocess.run([sys.executable, exe, card], cwd=directory, capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise SourceError(f"MadGraph did not finish in {timeout} s") from None
    text = re.sub(r"\x1b\[[0-9;]*m", "", (proc.stdout or "") + (proc.stderr or ""))
    with open(os.path.join(directory, "madgraph.log"), "w", encoding="utf-8") as fh:
        fh.write(text)
    if "diagrams:" not in text:
        said = re.search(r"(?:Error detected.*\n(?:.*\n){0,4}|NoDiagramException.*|No (?:amplitudes|diagrams).*)", text)
        raise SourceError("MadGraph gave no diagrams: " + (" ".join(said.group(0).split())[:300] if said else text.strip()[-300:]))
    return text[text.index("display diagrams_text"):] if "display diagrams_text" in text else text


# -- FeynGraph ---------------------------------------------------------------------------------

def _fg_field(p) -> Field:
    spin, charged = abs(p.spin()), not p.self_anti()
    kind = ("ghost" if p.is_fermi() and spin == 2 else "fermion" if p.is_fermi()
            else ("gluon" if abs(p.color()) == 8 else "vector") if spin == 2 else "scalar" if spin == 0 else "tensor")
    return Field(name=p.name(), anti=p.anti_name(), ufo=p.name(), kind=kind, is_anti=p.is_anti(),
                 self_conjugate=not charged, massive=True, pdg=p.pdg(), tex=_sm_tex(p.pdg()) or _clean_tex("", p.name()))


def feyngraph(model: str, base_directory: str, incoming: Sequence[str], outgoing: Sequence[str], loops: int,
              pick: Optional[Sequence[int]] = None, limit: Optional[int] = None):
    """(Listing, FieldSet, the FeynGraph diagrams drawn) for a process, with FeynGraph's own
    Standard Model for model 'SM' and a UFO directory otherwise. No external program."""
    from tools.feyngraph.feyngraph_interface import FeynGraphInterface
    try:
        fg = FeynGraphInterface(model=model, base_directory=base_directory)
        found = fg.enumerate_diagrams(initial_particles=list(incoming), final_particles=list(outgoing), max_loop_order=loops)
    except ImportError as exc:
        raise SourceError(f"FeynGraph is not installed: {exc}") from exc
    except (ValueError, RuntimeError) as exc:
        raise QgrafModelError(str(exc).splitlines()[0]) from exc
    fields = {p.name(): _fg_field(p) for p in fg._model_obj.particles()}
    out, kept = Listing([], len(found), [(" ".join(incoming) + " -> " + " ".join(outgoing), 1, len(found))]), []
    wanted = set(pick) if pick else None
    for index, d in enumerate(found, 1):
        if (wanted is not None and index not in wanted) or (limit is not None and wanted is None and len(out.diagrams) >= limit):
            continue
        number = {v.id(): k for k, v in enumerate(d.vertices(), 1)}
        legs = [Leg(k, True, l.particle().name(), number[l.vertex().id()], f"p{k}") for k, l in enumerate(d.incoming(), 1)]
        legs += [Leg(k, False, l.particle().name(), number[l.vertex().id()], f"q{k}") for k, l in enumerate(d.outgoing(), 1)]
        props = []
        for k, p in enumerate(d.propagators(), 1):
            a, b = [number[v.id()] for v in p.vertices()]
            f = fields[p.particle().name()]
            # FeynGraph's propagator carries its particle from the first vertex to the second.
            props.append(Propagator(k, f.anti, b, a, "") if f.is_anti and not f.self_conjugate
                         else Propagator(k, f.name, a, b, ""))
        out.diagrams.append(Diagram(index, int(d.sign()) if hasattr(d, "sign") else 1,
                                    str(d.symmetry_factor()) if hasattr(d, "symmetry_factor") else "1",
                                    sorted(number.values()), legs, props))
        kept.append(d)
    return out, FieldSet(fields, "feynman" if model == "SM" else ""), kept
