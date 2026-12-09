"""
# run.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
QGRAF run on one process, and its diagrams read back as graphs.

QGRAF reads qgraf.dat from its working directory and refuses to overwrite
its output, so each run gets a directory of its own. The diagrams are
written in a plain listing style (LISTING below): one line per diagram,
one per vertex with the fields that enter it, one per propagator with its
momentum. A caller's own style file gives QGRAF's output in that style
instead, for FORM or another program to read.
"""

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .model import QgrafModel, QgrafModelError, wrap

#: A ray is "<field> <field index>": QGRAF numbers the two ends of
#: propagator i as 2i-1 and 2i, incoming leg j as -(2j-1), outgoing leg j
#: as -2j.
LISTING = """<prologue>
<diagram>
D <diagram_index> <sign> <symmetry_factor>
<vertex_loop>
V <vertex_index><ray_loop> <field> <field_index><end>
<end>
<propagator_loop>
M <propagator_index> <momentum>
<end>
<epilogue>
<exit>
"""

#: Counts only: nothing is written for a diagram.
SILENT = "<prologue>\n<diagram>\n<epilogue>\n<exit>\n"

OPTIONS = ("onepi", "onshell", "nosigma", "nosnail", "notadpole", "simple", "bipart", "cycli",
           "floop", "onevi", "topol", "nosbridge", "norbridge", "nodiloop", "noparallel",
           "onshellx", "offshell", "noselfloop", "onepr", "tadpole", "snail", "sigma")


class QgrafError(RuntimeError):
    """QGRAF could not be run, or refused the problem."""


@dataclass(frozen=True)
class Leg:
    number: int              # 1-based, among the incoming or the outgoing legs
    incoming: bool
    field: str               # the particle, as named in the process
    vertex: int
    momentum: str


@dataclass(frozen=True)
class Propagator:
    index: int
    field: str               # the particle that flows from `start` to `end`
    start: int               # vertex
    end: int                 # vertex
    momentum: str            # along start -> end


@dataclass
class Diagram:
    index: int
    sign: int
    symmetry: str            # QGRAF's symmetry factor, "1" or "1/2"
    vertices: List[int]
    legs: List[Leg]
    propagators: List[Propagator]

    @property
    def loops(self) -> int:
        return len(self.propagators) - len(self.vertices) + 1

    def as_dict(self, model: Optional[QgrafModel] = None) -> Dict[str, object]:
        name = (lambda f: model.fields[f].ufo) if model else (lambda f: f)
        return {
            "index": self.index, "sign": self.sign, "symmetry_factor": self.symmetry,
            "legs": [{"number": l.number, "side": "in" if l.incoming else "out", "particle": name(l.field),
                      "vertex": l.vertex, "momentum": l.momentum} for l in self.legs],
            "propagators": [{"particle": name(p.field), "from": p.start, "to": p.end, "momentum": p.momentum}
                            for p in self.propagators],
        }

    def topology(self) -> Tuple:
        """A key that is the same for diagrams with the same graph, whatever
        the particles: the sorted degree sequence and the multiset of edges
        between vertices relabelled by degree and distance to the legs. Not a
        full canonical form, so it groups; it does not prove isomorphism."""
        degree = {v: 0 for v in self.vertices}
        for p in self.propagators:
            degree[p.start] += 1
            degree[p.end] += 1
        legs = {v: 0 for v in self.vertices}
        for l in self.legs:
            degree[l.vertex] += 1
            legs[l.vertex] += 1
        label = {v: (degree[v], legs[v]) for v in self.vertices}
        for _ in range(len(self.vertices)):                      # refine by neighbours' labels
            near = {v: [] for v in self.vertices}
            for p in self.propagators:
                near[p.start].append(label[p.end])
                near[p.end].append(label[p.start])
            label = {v: (label[v], tuple(sorted(near[v], key=repr))) for v in self.vertices}
            order = {lab: i for i, lab in enumerate(sorted(set(label.values()), key=repr))}
            label = {v: order[label[v]] for v in self.vertices}
        return tuple(sorted(tuple(sorted((label[p.start], label[p.end]))) for p in self.propagators))


@dataclass
class Run:
    """One QGRAF run: where it ran, what it counted, and its output file."""
    directory: str
    count: int
    output: Optional[str]            # the diagrams, in the style asked for
    listing: bool                    # whether `output` is in LISTING, readable by read()
    log: str
    statements: str                  # qgraf.dat as run
    incoming: List[str] = field(default_factory=list)
    outgoing: List[str] = field(default_factory=list)


def _legs(model: QgrafModel, names: Sequence[str], prefix: str) -> Tuple[List[str], List[str]]:
    fields, text = [], []
    for i, raw in enumerate(names, 1):
        m = re.fullmatch(r"\s*([^\[\]\s]+)\s*(?:\[\s*([A-Za-z][A-Za-z0-9]*)\s*\])?\s*", str(raw))
        if not m:
            raise QgrafModelError(f"cannot read the leg {raw!r}; write a particle name, e.g. 'e-' or 't~'")
        f = model.resolve(m.group(1))
        fields.append(f)
        text.append(f"{f}[{m.group(2) or prefix + str(i)}]")
    return fields, text


def _extra(statements: Sequence[str]) -> List[str]:
    """QGRAF's diagram filters, one per entry: 'true = iprop[ft, 1, 3]'. Anything
    else (output, style, model, the process) is the caller's to set through the
    arguments made for it."""
    out = []
    for raw in statements:
        for s in str(raw).split(";"):
            s = " ".join(s.split())
            if not s:
                continue
            if not re.fullmatch(r"(true|false)\s*=\s*[a-z_]+\s*\[[A-Za-z0-9_,+\-\s]*\]", s):
                raise QgrafModelError(
                    f"not a QGRAF filter: {s!r}. Write 'true = iprop[ft, 1, 3]' or 'false = vsum[...]', "
                    "with QGRAF field names (f in front of the UFO name).")
            out.append(s + " ;")
    return out


def run(qgraf: str, model: QgrafModel, incoming: Sequence[str], outgoing: Sequence[str], loops: int,
        directory: str, options: Sequence[str] = (), extra: Sequence[str] = (), style: Optional[str] = None,
        count_only: bool = False, timeout: int = 600) -> Run:
    """Run QGRAF in `directory` (made here; must not hold a run already).

    style is the text of a QGRAF style file; None gives LISTING. count_only
    writes no diagram, for a process too large to list.
    """
    if not qgraf or not os.path.isfile(qgraf) or not os.access(qgraf, os.X_OK):
        raise QgrafError(f"QGRAF not found at {qgraf!r}; set qgraf_path to its executable")
    if not 0 <= int(loops) <= 6:
        raise QgrafModelError("loops must be between 0 and 6")
    bad = [o for o in options if o not in OPTIONS]
    if bad:
        raise QgrafModelError(f"unknown QGRAF option(s) {', '.join(bad)}; known: {', '.join(OPTIONS)}")
    fin, tin = _legs(model, incoming, "p")
    fout, tout = _legs(model, outgoing, "q")
    if not fin and not fout:
        raise QgrafModelError("a process needs at least one leg")
    filters = _extra(extra)
    os.makedirs(directory, exist_ok=True)
    if os.path.exists(os.path.join(directory, "qgraf.dat")):
        raise QgrafError(f"{directory} already holds a QGRAF run")
    listing = style is None and not count_only
    with open(os.path.join(directory, "model.lag"), "w", encoding="utf-8") as fh:
        fh.write(model.text())
    with open(os.path.join(directory, "style.sty"), "w", encoding="utf-8") as fh:
        fh.write(SILENT if count_only else (style if style is not None else LISTING))
    lines = ["output = 'diagrams.out' ;", "style = 'style.sty' ;", "model = 'model.lag' ;",
             "in = " + ", ".join(tin) + " ;", "out = " + ", ".join(tout) + " ;",
             f"loops = {int(loops)} ;", "loop_momentum = k ;", "options = " + ", ".join(options) + " ;", *filters]
    statements = wrap(lines)
    with open(os.path.join(directory, "qgraf.dat"), "w", encoding="utf-8") as fh:
        fh.write(statements)
    try:
        proc = subprocess.run([qgraf], cwd=directory, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise QgrafError(f"QGRAF did not finish in {timeout} s: the process has too many diagrams at "
                         f"{loops} loop(s). Lower loops, add options (onepi, notadpole, nosnail), or filter.") from None
    log = (proc.stdout or "") + (proc.stderr or "")
    with open(os.path.join(directory, "qgraf.log"), "w", encoding="utf-8") as fh:
        fh.write(log)
    found = re.findall(r"total\s*=\s*(\d+)", log)
    if "error" in log.lower() or not found:
        said = re.search(r"error:\s*(.+)", log)
        raise QgrafError("QGRAF refused the problem: " + (said.group(1).strip() if said else log.strip()[-400:]))
    out = os.path.join(directory, "diagrams.out")
    return Run(directory, int(found[-1]), out if os.path.isfile(out) and not count_only else None, listing,
               log, statements, fin, fout)


def read(result: Run, model: QgrafModel, pick: Optional[Sequence[int]] = None,
         limit: Optional[int] = None) -> Iterator[Diagram]:
    """The diagrams of a run in LISTING, in QGRAF's order; `pick` keeps the
    given 1-based indices, `limit` stops after that many."""
    if not result.listing or not result.output:
        raise QgrafError("this run did not write the listing")
    wanted = set(pick) if pick is not None else None
    last = max(wanted) if wanted else None
    given = 0

    def build(head, rays, momenta) -> Diagram:
        index, sign, symmetry = head
        ends: Dict[int, Tuple[int, str]] = {}
        for vertex, items in rays:
            for name, findex in items:
                ends[findex] = (vertex, name)
        legs, props = [], []
        for findex in sorted((f for f in ends if f < 0), reverse=True):
            vertex, name = ends[findex]
            number, incoming = (-findex + 1) // 2, (-findex) % 2 == 1
            # The vertex holds the field that enters it: an incoming leg's own field, and the
            # antiparticle of an outgoing leg's.
            particle = (result.incoming if incoming else result.outgoing)[number - 1]
            legs.append(Leg(number, incoming, particle, vertex, ("p" if incoming else "q") + str(number)))
        for i in sorted({(f + 1) // 2 for f in ends if f > 0}):
            (va, fa), (vb, fb) = ends[2 * i - 1], ends[2 * i]
            momentum = momenta.get(i, "")
            # fa enters va, fb (its antiparticle) enters vb. The particle of the pair flows
            # into the vertex that holds it, out of the one that holds the antiparticle.
            # QGRAF's momentum is the one that enters va, the end numbered 2i-1.
            if model.fields[fa].is_anti and not model.fields[fa].self_conjugate:
                props.append(Propagator(i, fb, va, vb, _negate(momentum)))    # fb flows va -> vb
            else:
                props.append(Propagator(i, fa, vb, va, momentum))             # fa flows vb -> va
        legs.sort(key=lambda l: (not l.incoming, l.number))
        return Diagram(index, sign, symmetry, [v for v, _ in rays], legs, props)

    head, rays, momenta = None, [], {}
    with open(result.output, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "D":
                if head is not None and (wanted is None or head[0] in wanted):
                    yield build(head, rays, momenta)
                    given += 1
                    if limit is not None and given >= limit:
                        return
                if head is not None and last is not None and head[0] >= last:
                    return
                head = (int(parts[1]), -1 if parts[2].startswith("-") else 1, parts[3] if len(parts) > 3 else "1")
                rays, momenta = [], {}
            elif parts[0] == "V" and head is not None:
                rays.append((int(parts[1]), [(parts[k], int(parts[k + 1])) for k in range(2, len(parts) - 1, 2)]))
            elif parts[0] == "M" and head is not None:
                momenta[int(parts[1])] = "".join(parts[2:])
    if head is not None and (wanted is None or head[0] in wanted):
        yield build(head, rays, momenta)


def _negate(momentum: str) -> str:
    if not momentum:
        return momentum
    text = momentum if momentum[0] in "+-" else "+" + momentum
    flipped = text.translate(str.maketrans("+-", "-+"))
    return flipped[1:] if flipped.startswith("+") else flipped


def scratch(parent: str, prefix: str = "qgraf-") -> str:
    """A new directory under `parent` for one run."""
    os.makedirs(parent, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=parent)


def discard(directory: str) -> None:
    shutil.rmtree(directory, ignore_errors=True)
