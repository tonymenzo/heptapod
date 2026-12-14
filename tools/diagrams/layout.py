"""
# layout.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Where the vertices of a Feynman diagram go.

Incoming legs start on the left, outgoing legs end on the right, in the
order of the process. The vertices between them are placed by stress
majorisation: every pair of points is pulled to a distance proportional to
the number of lines between them. That has many local minima (a triangle
can come out folded), so it is started from several places and the result
with the fewest crossings, then the least crowding, is kept. The start
points come from a fixed seed: the same diagram is always drawn the same.

Lines between the same two vertices are bent apart (a bubble is a circle),
and a line from a vertex to itself is a loop on the side away from the
rest of the diagram.
"""

import dataclasses
import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

LEG_SPACING = 1.5          # between neighbouring legs on one side, for two legs
RESTARTS = 48
LOOP_SIZE = 0.9           # the diameter of a line from a vertex to itself


@dataclass(frozen=True)
class Line:
    """One line of the drawing, from `start` to `end` (node keys)."""
    kind: str                # "leg" or "propagator"
    ref: int                 # index into the diagram's legs or propagators
    start: str
    end: str
    bend: float              # degrees to the left of start -> end; 0 is straight
    loop_angle: Optional[float] = None       # a self-loop: the direction it points, in degrees
    mark: float = 0.5        # where along the line its arrow and label sit


@dataclass
class Layout:
    points: Dict[str, Point]                 # node key -> position; "v3", "in1", "out2"
    lines: List[Line]
    crossings: int
    box: Tuple[float, float, float, float] = field(default=(0.0, 0.0, 0.0, 0.0))   # xmin, ymin, xmax, ymax


def _spread(n: int, wide: bool = False) -> List[float]:
    if n <= 1:
        return [0.0] * n
    gap = (2.0 if wide else LEG_SPACING) if n == 2 else max(1.0, 2.4 / (n - 1))
    top = gap * (n - 1) / 2
    return [top - gap * i for i in range(n)]


def _distances(nodes: Sequence[str], edges: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, int]]:
    near: Dict[str, set] = {n: set() for n in nodes}
    for a, b in edges:
        if a != b:
            near[a].add(b)
            near[b].add(a)
    out = {}
    for s in nodes:
        seen, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for u in frontier:
                for w in near[u]:
                    if w not in seen:
                        seen[w] = seen[u] + 1
                        nxt.append(w)
            frontier = nxt
        out[s] = seen
    return out


def open_angle(angles: Sequence[float]) -> float:
    """The middle of the widest gap between directions (degrees): where there is room at a
    vertex. Of equal gaps, the one nearest straight up."""
    if not angles:
        return 90.0
    turn = sorted(a % 360 for a in angles)
    gaps = [((turn[(i + 1) % len(turn)] - a) % 360 or 360.0, a) for i, a in enumerate(turn)]
    gap, start = max(gaps, key=lambda g: (round(g[0], 1), -abs(((g[1] + g[0] / 2) % 360) - 90)))
    return (start + gap / 2) % 360


def _segments_cross(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2, d3, d4 = side(p3, p4, p1), side(p3, p4, p2), side(p1, p2, p3), side(p1, p2, p4)
    return d1 * d2 < -1e-9 and d3 * d4 < -1e-9


def _point_segment(p: Point, a: Point, b: Point) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    length = (bx - ax) ** 2 + (by - ay) ** 2
    if length < 1e-12:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / length))
    return math.hypot(p[0] - ax - t * (bx - ax), p[1] - ay - t * (by - ay))


def _stress(free: Sequence[str], pos: Dict[str, Point], dist, sweeps: int = 120) -> None:
    """Move the free nodes, in place, towards their target distances."""
    for _ in range(sweeps):
        moved = 0.0
        for i in free:
            sx = sy = sw = 0.0
            xi, yi = pos[i]
            for j, d in dist[i].items():
                if j == i or d == 0:
                    continue
                xj, yj = pos[j]
                gap = math.hypot(xi - xj, yi - yj) or 1e-6
                w = 1.0 / (d * d)
                sx += w * (xj + d * (xi - xj) / gap)
                sy += w * (yj + d * (yi - yj) / gap)
                sw += w
            if sw:
                nx, ny = sx / sw, sy / sw
                moved = max(moved, abs(nx - xi) + abs(ny - yi))
                pos[i] = (nx, ny)
        if moved < 1e-4:
            break


def _score(pos: Dict[str, Point], pairs: Sequence[Tuple[str, str]], dist, free: Sequence[str],
           width: float) -> Tuple[int, float]:
    crossings = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (a, b), (c, d) = pairs[i], pairs[j]
            if len({a, b, c, d}) == 4 and _segments_cross(pos[a], pos[b], pos[c], pos[d]):
                crossings += 1
    cost = 0.0
    nodes = list(pos)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            d = dist[a].get(b)
            gap = math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1])
            if d:
                cost += (gap - d) ** 2 / (d * d)
            if gap < 0.45:
                cost += 40 * (0.45 - gap)
    for n in free:                                    # a vertex sitting on a line it is not part of
        for a, b in pairs:
            if n not in (a, b):
                near = _point_segment(pos[n], pos[a], pos[b])
                if near < 0.22:
                    cost += 30 * (0.22 - near)
        x = pos[n][0]
        if x < 0.25 or x > width - 0.25:              # vertices stay between the legs' ends
            cost += 20 * (0.25 - x if x < 0.25 else x - width + 0.25)
    for n in free:                                    # lines leaving a vertex in nearly the same direction
        angles = sorted(math.atan2(pos[b if a == n else a][1] - pos[n][1], pos[b if a == n else a][0] - pos[n][0])
                        for a, b in pairs if n in (a, b))
        for k in range(len(angles)):
            gap = (angles[(k + 1) % len(angles)] - angles[k]) % (2 * math.pi) if len(angles) > 1 else math.pi
            if gap < 0.45:
                cost += 6 * (0.45 - gap)
    return crossings, cost


def place(diagram, seed: int = 0, fixed: Optional[Dict[str, Point]] = None) -> Layout:
    """Positions and line shapes for a diagram (tools.qgraf.run.Diagram).

    `fixed` (or the diagram's own `fixed`) puts named points where the caller wants them:
    keys as in Layout.points. The others are placed around them."""
    given: Dict[str, Point] = dict(fixed if fixed is not None else getattr(diagram, "fixed", None) or {})
    incoming = [l for l in diagram.legs if l.incoming]
    outgoing = [l for l in diagram.legs if not l.incoming]
    vertices = [f"v{v}" for v in diagram.vertices]
    leg_key = {id(l): ("in" if l.incoming else "out") + str(l.number) for l in diagram.legs}
    simple = [(leg_key[id(l)], f"v{l.vertex}") for l in diagram.legs]
    simple += [(f"v{p.start}", f"v{p.end}") for p in diagram.propagators if p.start != p.end]
    pairs = sorted({tuple(sorted(e)) for e in simple})
    nodes = [leg_key[id(l)] for l in diagram.legs] + vertices
    dist = _distances(nodes, pairs)

    # The legs' ends: as far apart as the shortest way through the diagram.
    reach = [min(dist[leg_key[id(a)]].get(leg_key[id(b)], 2) for b in others)
             for mine, others in ((incoming, outgoing), (outgoing, incoming)) if others for a in mine]
    width = float(max(2, max(reach))) if reach else float(max(2, max(
        (max(d.values()) for d in dist.values()), default=2)))
    if not vertices:
        return Layout({}, [], 0)
    in_keys = [leg_key[id(l)] for l in sorted(incoming, key=lambda l: l.number)]
    out_keys = [leg_key[id(l)] for l in sorted(outgoing, key=lambda l: l.number)]
    degree = {v: 0 for v in vertices}
    for leg in diagram.legs:
        degree[f"v{leg.vertex}"] += 1
    for prop in diagram.propagators:
        degree[f"v{prop.start}"] += 1
        degree[f"v{prop.end}"] += 1

    def crowded(legs) -> bool:
        """Two legs of one side that meet at a vertex with two more lines: they open wider, to
        leave the other two their room."""
        return len(legs) == 2 and legs[0].vertex == legs[1].vertex and degree[f"v{legs[0].vertex}"] >= 4
    wide_in, wide_out = crowded(incoming), crowded(outgoing)
    height = max(_spread(len(in_keys), wide_in) + _spread(len(out_keys), wide_out) + [0.8])
    # One leg in and one out at the same vertex: the line runs straight through it, and the
    # rest of the diagram stands above (a tadpole on a propagator).
    through = len(incoming) == 1 and len(outgoing) == 1 and incoming[0].vertex == outgoing[0].vertex
    pinned = {f"v{incoming[0].vertex}": (1.0, 0.0)} if through else {}
    if through:
        width = 2.0
    pinned.update({k: p for k, p in given.items() if k in degree})
    free = [v for v in vertices if v not in pinned]
    rng = random.Random(1000003 * seed + 7919 * len(vertices) + len(pairs))

    # The legs keep their side, not their order on it: the order that crosses fewest lines is
    # used, and the order of the process where that makes no difference.
    orders = [(a, b) for a in itertools.permutations(range(len(in_keys))) for b in itertools.permutations(range(len(out_keys)))]
    if len(orders) > 36:
        orders = orders[:1] + rng.sample(orders[1:], 35)
    restarts = max(4, RESTARTS // len(orders))
    best = None
    for rank, (pin, pout) in enumerate(orders):
        fixed: Dict[str, Point] = dict(pinned)
        for keys, perm, x, wide in ((in_keys, pin, 0.0, wide_in), (out_keys, pout, width, wide_out)):
            for slot, y in zip(perm, _spread(len(keys), wide)):
                fixed[keys[slot]] = (x, y)
        fixed.update({k: p for k, p in given.items() if k not in degree})
        for attempt in range(restarts):
            pos = dict(fixed)
            for v in free:
                if attempt == 0:                          # between the legs it is nearest to
                    din = min([dist[v].get(k, 9) for k in in_keys] or [1])
                    dout = min([dist[v].get(k, 9) for k in out_keys] or [1])
                    near = [fixed[k][1] for k in fixed if dist[v].get(k) == 1]
                    pos[v] = (width * din / max(din + dout, 1), sum(near) / len(near) if near else rng.uniform(-0.3, 0.3))
                else:
                    pos[v] = (rng.uniform(0.3, width - 0.3), rng.uniform(-height, height))
            _stress(free, pos, dist)
            crossings, cost = _score(pos, pairs, dist, free, width)
            key = (crossings, round(cost + 0.05 * (rank > 0), 6))
            if best is None or key < best[0]:
                best = (key, pos)
    (crossings, _), pos = best
    if through and free and not given and sum(pos[v][1] for v in free) < 0:      # above the line, not below
        pos = {k: (x, -y) for k, (x, y) in pos.items()}

    lines: List[Line] = []
    for k, leg in enumerate(diagram.legs):
        lines.append(Line("leg", k, leg_key[id(leg)], f"v{leg.vertex}", 0.0))
    groups: Dict[Tuple[str, str], List[int]] = {}
    for k, p in enumerate(diagram.propagators):
        groups.setdefault(tuple(sorted((f"v{p.start}", f"v{p.end}"))), []).append(k)
    for (a, b), members in sorted(groups.items()):
        if a == b:                                    # loops on one vertex, fanned away from the rest
            others = [pos[n] for n in pos if n != a and (tuple(sorted((a, n))) in set(pairs))]
            away = open_angle([math.degrees(math.atan2(o[1] - pos[a][1], o[0] - pos[a][0])) for o in others])
            if through and not free and not given:              # the only vertex, on a straight line: the loop stands on it
                away = 90.0
            for i, k in enumerate(members):
                offset = (i - (len(members) - 1) / 2) * 100.0
                lines.append(Line("propagator", k, a, a, 0.0, loop_angle=round(away + offset, 1)))
            continue
        # Two lines between the same vertices open into a circle, unless another line leaves
        # either vertex on the way: a circle would run through it, so the pair opens less.
        room = 90.0
        for here, there in ((a, b), (b, a)):
            along = math.atan2(pos[there][1] - pos[here][1], pos[there][0] - pos[here][0])
            for x, y in pairs:
                if here in (x, y) and {x, y} != {a, b}:
                    other = y if x == here else x
                    angle = abs((math.atan2(pos[other][1] - pos[here][1], pos[other][0] - pos[here][0]) - along
                                 + math.pi) % (2 * math.pi) - math.pi)
                    room = min(room, math.degrees(angle) * 0.55)
        wide = 90.0 if room > 60 else max(22.0, round(room))
        bends = {1: [0.0], 2: [wide, -wide], 3: [0.0, wide, -wide], 4: [wide * 0.4, -wide * 0.4, wide, -wide]}.get(
            len(members), [(-1) ** i * (20.0 + 25.0 * (i // 2)) for i in range(len(members))])
        for k, bend in zip(members, bends):
            p = diagram.propagators[k]
            # `bend` is to the left of a -> b; the line is drawn start -> end.
            lines.append(Line("propagator", k, f"v{p.start}", f"v{p.end}", bend if f"v{p.start}" == a else -bend))
    # Two straight lines that cross near their middles would put their arrows and labels on
    # top of each other: each is marked nearer one end.
    straight = [i for i, l in enumerate(lines) if not l.bend and l.loop_angle is None]
    for i in straight:
        for j in straight:
            if i >= j or len({lines[i].start, lines[i].end, lines[j].start, lines[j].end}) < 4:
                continue
            p1, p2, p3, p4 = pos[lines[i].start], pos[lines[i].end], pos[lines[j].start], pos[lines[j].end]
            if not _segments_cross(p1, p2, p3, p4):
                continue
            den = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
            t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) - (p3[1] - p1[1]) * (p4[0] - p3[0])) / den
            u = ((p3[0] - p1[0]) * (p2[1] - p1[1]) - (p3[1] - p1[1]) * (p2[0] - p1[0])) / den
            for k, at, low in ((i, t, True), (j, u, False)):
                if 0.3 < at < 0.7:
                    lines[k] = dataclasses.replace(lines[k], mark=0.22 if low else 0.78)
    # Everything drawn, with room for a label outside a curve: the points, the top of every
    # bent line, and every loop.
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    for l in lines:
        x1, y1 = pos[l.start]
        if l.loop_angle is not None:
            cx, cy = x1 + LOOP_SIZE / 2 * math.cos(math.radians(l.loop_angle)), y1 + LOOP_SIZE / 2 * math.sin(math.radians(l.loop_angle))
            xs += [cx - LOOP_SIZE / 2 - 0.3, cx + LOOP_SIZE / 2 + 0.3]
            ys += [cy - LOOP_SIZE / 2 - 0.3, cy + LOOP_SIZE / 2 + 0.3]
        elif l.bend:
            x2, y2 = pos[l.end]
            rise = math.tan(math.radians(min(abs(l.bend), 90.0)) / 2) / 2 * (1 if l.bend > 0 else -1)
            mx, my = (x1 + x2) / 2 - rise * (y2 - y1), (y1 + y2) / 2 + rise * (x2 - x1)
            reach = 0.3 / (math.hypot(x2 - x1, y2 - y1) or 1.0) * (1 if l.bend > 0 else -1)
            xs.append(mx - reach * (y2 - y1))
            ys.append(my + reach * (x2 - x1))
    box = (min(xs), min(ys) - 0.15, max(xs), max(ys) + 0.15)
    return Layout({n: (round(x, 3), round(y, 3)) for n, (x, y) in pos.items()}, lines, crossings, box)
