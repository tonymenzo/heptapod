"""
# diagrams.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Tree-level Feynman diagrams from a UFO model's vertices.

Every external particle is first made outgoing (an incoming X becomes an
outgoing anti-X), which is the convention UFO vertex legs use, so a vertex
can be matched against lines by name alone.

THE RECURSION. Fix the last external leg n. Every tree diagram is then, in
exactly one way, a vertex attached to leg n whose other legs are subtrees
over a partition of the remaining externals. A subtree over a set S of
externals is a "current": either a single external, or a vertex with one
leg pointing out of S and the others on subtrees over a partition of S.
Currents are memoised by S, so each is built once.

A current records the particle the vertex OUTSIDE it must carry on the
connecting leg: an external outgoing X needs a leg X; a vertex inside S
that emits Y toward the rest needs a leg anti(Y) there.

NO DOUBLE COUNTING. A UFO vertex rule already sums over permutations of
identical legs, so two assignments that differ by swapping identical legs
are the same diagram. The out-pointing leg is the first of any group of
identical legs, and blocks assigned to identical legs are ordered by their
smallest external label.

Diagrams that differ by exchanging identical EXTERNAL particles are
distinct (the t- and u-channels of e+ e- -> gamma gamma) and are all kept.
"""

import itertools
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .model import Model, ModelError

MAX_EXTERNALS = 7


@dataclass(frozen=True)
class External:
    label: int              # 1..n, incoming first
    particle: str           # as named in the process
    incoming: bool
    outgoing_name: str      # the same leg in the all-outgoing convention


@dataclass(frozen=True)
class Current:
    """A subtree over the externals in ``mask``."""
    mask: int
    attach: str                                  # leg name the outside vertex needs
    leaf: Optional[int] = None                   # external label, for a leaf
    vertex: Optional[int] = None                 # index into model.vertices
    out_pos: Optional[int] = None                # vertex leg pointing out of the subtree
    children: Tuple[Tuple[int, "Current"], ...] = ()   # (vertex leg position, child)

    @property
    def is_leaf(self) -> bool:
        return self.leaf is not None


@dataclass(frozen=True)
class Diagram:
    """A tree diagram: ``top`` is the subtree over all externals but the last,
    whose vertex attaches directly to the last external."""
    top: Current
    last: int


def parse_process(process: str, model: Model) -> List[External]:
    """Read "e+ e- > mu+ mu-" into externals, incoming first."""
    if ">" not in process:
        raise ModelError("A process is written 'a b > c d'")
    left, right = process.split(">", 1)
    incoming, outgoing = left.split(), right.split()
    if not incoming or not outgoing:
        raise ModelError("A process needs at least one incoming and one outgoing particle")
    if len(incoming) > 2:
        raise ModelError("At most two incoming particles")
    externals = []
    for label, (name, inc) in enumerate(
            [(n, True) for n in incoming] + [(n, False) for n in outgoing], 1):
        p = model.particle(name)
        if p.ghost:
            raise ModelError(f"{name} is a ghost and cannot be external")
        if p.goldstone and model.gauge == "unitary":
            raise ModelError(f"{name} is a Goldstone boson, absent in unitary gauge")
        externals.append(External(label, p.name, inc, p.antiname if inc else p.name))
    if len(externals) > MAX_EXTERNALS:
        raise ModelError(f"At most {MAX_EXTERNALS} external particles at tree level")
    return externals


def _surjections(elements: Sequence[int], slots: int) -> Iterable[Tuple[Tuple[int, ...], ...]]:
    """Every way to split ``elements`` into ``slots`` non-empty, ordered blocks."""
    for assignment in itertools.product(range(slots), repeat=len(elements)):
        if len(set(assignment)) != slots:
            continue
        blocks = [[] for _ in range(slots)]
        for e, s in zip(elements, assignment):
            blocks[s].append(e)
        yield tuple(tuple(b) for b in blocks)


class DiagramGenerator:
    """Generates the tree diagrams of one process.

    Args:
        model: The loaded model.
        externals: From :func:`parse_process`.
        exclude: Particles that may not appear on an internal line (either
            charge state), as MadGraph's ``/ h``.
        max_orders: Upper bounds on a diagram's coupling orders, as
            MadGraph's ``QED=0``.
        minimal_weighted: Keep only the diagrams of lowest weighted order
            (sum of order x hierarchy), MadGraph's default selection. Off,
            every tree diagram is kept: the complete leading-order
            amplitude, including mixed QCD-electroweak interference.
    """

    def __init__(self, model: Model, externals: List[External],
                 exclude: Optional[Iterable[str]] = None,
                 max_orders: Optional[Dict[str, int]] = None,
                 minimal_weighted: bool = False):
        self.model = model
        self.externals = externals
        self.n = len(externals)
        self.exclude: Set[str] = set()
        for name in exclude or ():
            p = model.particle(name)
            self.exclude |= {p.name, p.antiname}

        # (vertex index, out position) pairs, out position being the first
        # of each group of identical legs.
        self._choices: List[Tuple[int, int]] = []
        for vi, v in enumerate(model.vertices):
            seen = set()
            for pos, leg in enumerate(v.legs):
                if leg not in seen:
                    seen.add(leg)
                    self._choices.append((vi, pos))

        self.max_orders = dict(max_orders or {})
        self.minimal_weighted = minimal_weighted
        self._memo: Dict[int, List[Current]] = {}

    def _leg_label(self, label: int) -> int:
        return 1 << (label - 1)

    def currents(self, mask: int) -> List[Current]:
        if mask in self._memo:
            return self._memo[mask]
        members = [e.label for e in self.externals if mask & self._leg_label(e.label)]
        out: List[Current] = []
        if len(members) == 1:
            e = self.externals[members[0] - 1]
            out.append(Current(mask, e.outgoing_name, leaf=e.label))
        else:
            for vi, pos in self._choices:
                v = self.model.vertices[vi]
                emitted = v.legs[pos]
                if emitted in self.exclude:
                    continue
                out.extend(self._build(mask, members, vi, pos,
                                       attach=self.model.anti(emitted)))
        self._memo[mask] = out
        return out

    def _build(self, mask: int, members: List[int], vi: int, out_pos: int,
               attach: str) -> List[Current]:
        """All currents over ``members`` built on vertex ``vi`` pointing out
        through ``out_pos``."""
        v = self.model.vertices[vi]
        slots = [p for p in range(len(v.legs)) if p != out_pos]
        if len(slots) > len(members):
            return []
        built = []
        for blocks in _surjections(members, len(slots)):
            # Identical legs: blocks in increasing order of smallest label.
            ok = True
            for a, b in itertools.combinations(range(len(slots)), 2):
                if v.legs[slots[a]] == v.legs[slots[b]] and min(blocks[a]) > min(blocks[b]):
                    ok = False
                    break
            if not ok:
                continue
            options = []
            for slot, block in zip(slots, blocks):
                bmask = sum(self._leg_label(l) for l in block)
                matching = [c for c in self.currents(bmask) if c.attach == v.legs[slot]]
                if not matching:
                    break
                options.append([(slot, c) for c in matching])
            else:
                for combo in itertools.product(*options):
                    built.append(Current(mask, attach, vertex=vi, out_pos=out_pos,
                                         children=tuple(combo)))
        return built

    def diagrams(self) -> List[Diagram]:
        last = self.externals[-1]
        rest = sum(self._leg_label(e.label) for e in self.externals[:-1])
        need = self.model.anti(last.outgoing_name)
        found = [Diagram(c, last.label) for c in self.currents(rest)
                 if not c.is_leaf and c.attach == need]
        if self.max_orders:
            found = [d for d in found
                     if all(self.orders(d).get(k, 0) <= v for k, v in self.max_orders.items())]
        if self.minimal_weighted and found:
            weight = lambda d: sum(self.model.order_hierarchy.get(k, 1) * v
                                   for k, v in self.orders(d).items())
            lowest = min(weight(d) for d in found)
            found = [d for d in found if weight(d) == lowest]
        return found

    def orders(self, diagram: Diagram) -> Dict[str, int]:
        """A diagram's coupling orders: the sum over its vertices."""
        total: Dict[str, int] = {}

        def walk(c: Current):
            if c.is_leaf:
                return
            for k, v in self.model.vertices[c.vertex].orders:
                total[k] = total.get(k, 0) + v
            for _, child in c.children:
                walk(child)

        walk(diagram.top)
        return total


def describe(diagram: Diagram, model: Model, externals: List[External]) -> str:
    """A one-line reading of a diagram: its internal lines by channel."""
    lines = []

    def walk(c: Current):
        for _, child in c.children:
            if not child.is_leaf:
                v = model.vertices[child.vertex]
                labels = [e.label for e in externals if child.mask & (1 << (e.label - 1))]
                lines.append(f"{v.legs[child.out_pos]}({','.join(map(str, labels))})")
                walk(child)

    walk(diagram.top)
    return " ".join(lines) if lines else "contact"
