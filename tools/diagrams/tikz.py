"""
# tikz.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A laid-out diagram as TikZ-Feynman source, and that source typeset.

Every vertex is given its coordinates, so nothing is left to TikZ-Feynman's
automatic placement (which needs LuaTeX and decides the look for itself):
the source compiles with pdflatex or lualatex and is meant to be pasted
into a paper and edited by hand.
"""

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .layout import LOOP_SIZE, Layout, _point_segment, open_angle

UNIT_CM = 1.5
LINE_PT = 0.8
_STYLES = ("plain", "boson", "gluon", "scalar", "ghost line", "arrow at")


@dataclass(frozen=True)
class Style:
    labels: str = "all"              # all, external, none
    momenta: bool = False
    dots: bool = False
    charged_arrows: bool = False     # arrows on charged vector bosons
    scale: float = 1.0


class TypesetError(RuntimeError):
    """LaTeX is missing, or did not produce the figure."""


def _plain(tex: str) -> str:
    """A charged boson drawn without an arrow is named without its charge."""
    return re.sub(r"\^[+-]$|\^\{[+-]\}$", "", tex)


def _edge_style(f, style: Style, mark: float = 0.5) -> Tuple[str, bool]:
    """(TikZ-Feynman style, whether the line carries an arrow)."""
    charged = not f.self_conjugate
    base, arrow = {
        "fermion": ("plain", charged), "ghost": ("ghost line", charged), "gluon": ("gluon", False),
        "vector": ("boson", charged and style.charged_arrows), "scalar": ("scalar", charged),
    }.get(f.kind, ("boson, thick", False))
    return (f"{base}, arrow at={mark:.2g}" if arrow else base), arrow


#: A vertex's mark, as the caller names it, in TikZ-Feynman's words.
SHAPES = {"dot": "dot", "blob": "blob", "cross": "crossed dot", "square": "square dot", "circle": "empty dot"}


def _half_width(tex: str) -> float:
    """Half the width of a short formula, roughly, in layout units."""
    bare = re.sub(r"\\[A-Za-z]+", "x", tex)
    glyphs = len(re.sub(r"[\s{}^_]", "", bare)) + len(re.findall(r"[-+=]", bare))
    return 0.065 * max(glyphs, 1)


def _momentum_tex(text: str) -> str:
    return re.sub(r"([a-z])(\d+)", r"\1_{\2}", text)


def picture(diagram, model, layout: Layout, style: Style = Style(),
            box: Optional[Tuple[float, float, float, float]] = None) -> str:
    """One tikzpicture. `box` fixes the bounding box (in layout units), so
    that the diagrams of a process come out the same size."""
    pos = layout.points
    centre = (sum(p[0] for p in pos.values()) / len(pos), sum(p[1] for p in pos.values()) / len(pos))
    out = [rf"\begin{{tikzpicture}}[x={UNIT_CM * style.scale:.3g}cm, y={UNIT_CM * style.scale:.3g}cm]"]
    # The box of what is drawn: TikZ does not count the swing of a bent line.
    low, high = (box[1], box[3]) if box else (layout.box[1], layout.box[3])
    out.append(rf"  \path ({layout.box[0]:.3f},{low:.3f}) rectangle ({layout.box[2]:.3f},{high:.3f});")
    out.append(r"  \begin{feynman}")
    for leg in diagram.legs:
        key = ("in" if leg.incoming else "out") + str(leg.number)
        x, y = pos[key]
        tex = model.fields[leg.field].tex
        label = rf" {{\({tex}\)}}" if style.labels in ("all", "external") and tex else ""
        out.append(rf"    \vertex ({key}) at ({x:.3f},{y:.3f}){label};")
    # A sketch says what each vertex looks like, names some, and gives a momentum to any line
    # (`flow`: whether the line is drawn the way its momentum runs).
    shapes = getattr(diagram, "shapes", {})
    named = getattr(diagram, "vertex_labels", {})
    flow = getattr(diagram, "flow", None)
    for v in diagram.vertices:
        x, y = pos[f"v{v}"]
        shape = shapes.get(v, "dot" if style.dots else "")
        opts = [SHAPES[shape]] if shape in SHAPES else []
        if named.get(v):
            leaving = []
            for l in layout.lines:
                if f"v{v}" not in (l.start, l.end):
                    continue
                if l.loop_angle is not None:
                    leaving += [l.loop_angle - 35, l.loop_angle + 35]
                    continue
                ox, oy = pos[l.end if l.start == f"v{v}" else l.start]
                turn = l.bend / 2 * (1 if l.start == f"v{v}" else -1)       # a bent line leaves to one side
                leaving.append(math.degrees(math.atan2(oy - y, ox - x)) + turn)
            opts.append(rf"label={{[label distance=1pt]{open_angle(leaving):.0f}:\({named[v]}\)}}")
        head = f"[{', '.join(opts)}] " if opts else ""
        out.append(rf"    \vertex {head}(v{v}) at ({x:.3f},{y:.3f}){' {}' if shape in SHAPES else ''};")
    after: List[str] = []
    others_at = {key: 0 for key in pos}            # line ends at each point, loops aside
    for l in layout.lines:
        if l.loop_angle is None:
            others_at[l.start] += 1
            others_at[l.end] += 1
    edges = []
    # A lens of two lines of the same particle is named once, on its outer line: the inner
    # name would sit among the lines the lens made room for.
    quiet = set()
    pairs_ = {}
    for i, line in enumerate(layout.lines):
        if line.kind == "propagator" and line.loop_angle is None and 0 < abs(line.bend) < 89:
            pairs_.setdefault(frozenset((line.start, line.end)), []).append(i)
    for members in pairs_.values():
        names = {model.fields[diagram.propagators[layout.lines[i].ref].field].tex for i in members}
        if len(members) == 2 and len(names) == 1:
            def bulge(i):
                l = layout.lines[i]
                (x1, y1), (x2, y2) = pos[l.start], pos[l.end]
                side = 1 if l.bend > 0 else -1
                return ((x1 + x2) / 2 - side * (y2 - y1) * 0.3 - centre[0]) ** 2 + ((y1 + y2) / 2 + side * (x2 - x1) * 0.3 - centre[1]) ** 2
            quiet.add(min(members, key=bulge))
    for number, line in enumerate(layout.lines):
        if line.kind == "leg":
            leg = diagram.legs[line.ref]
            f = model.fields[leg.field]
            name, arrow = _edge_style(f, style)
            # A particle flows in along an incoming leg and out along an outgoing one;
            # an antiparticle the other way.
            inward = leg.incoming != f.is_anti
            a, b = (line.start, line.end) if inward else (line.end, line.start)
            opts = [name]
            if style.momenta:
                # The leg's momentum runs with the process: towards the vertex for an
                # incoming leg, away from it for an outgoing one.
                along = leg.incoming == inward
                opts.append(("momentum" if along else "reversed momentum") + rf"=\({_momentum_tex(leg.momentum)}\)")
            elif flow is not None and leg.momentum:
                opts.append(("momentum" if flow["leg", line.ref] else "reversed momentum") + rf"=\({leg.momentum}\)")
            edges.append(f"      ({a}) -- [{', '.join(opts)}] ({b}),")
            continue
        p = diagram.propagators[line.ref]
        f = model.fields[p.field]
        name, arrow = _edge_style(f, style, line.mark)
        opts = [name]
        label = f.tex if arrow or getattr(f, "verbatim", False) else _plain(f.tex)
        if line.loop_angle is not None:
            # A line from a vertex to itself. TikZ-Feynman draws no such edge, so it is one TikZ
            # path with TikZ-Feynman's styles: a circle at the end of a stem, and a teardrop where
            # other lines pass through the vertex (a circle would run along them as it leaves).
            a = line.loop_angle
            x0, y0 = pos[line.start]
            keys = ", ".join(("/tikzfeynman/" + k if k.split("=")[0] in _STYLES else k) for k in name.split(", "))
            keys += f", line width={LINE_PT}pt"            # an edge gets its width from TikZ-Feynman; a path does not
            ux, uy = math.cos(math.radians(a)), math.sin(math.radians(a))
            if others_at[line.start] >= 2:
                reach = LOOP_SIZE / (0.75 * math.cos(math.radians(50)))
                c1 = (x0 + reach * math.cos(math.radians(a + 50)), y0 + reach * math.sin(math.radians(a + 50)))
                c2 = (x0 + reach * math.cos(math.radians(a - 50)), y0 + reach * math.sin(math.radians(a - 50)))
                after.append(rf"    \draw [{keys}] ({line.start}) .. controls ({c1[0]:.3f},{c1[1]:.3f}) and ({c2[0]:.3f},{c2[1]:.3f}) .. ({line.start});")
                lx, ly = x0 + (LOOP_SIZE + 0.22) * ux, y0 + (LOOP_SIZE + 0.22) * uy
            else:
                r = LOOP_SIZE / 2
                after.append(rf"    \draw [{keys}] ({line.start}) arc [start angle={a + 180:.1f}, delta angle=-360, radius={r:.3f}];")
                lx, ly = x0 + r * ux - (r + 0.22) * uy, y0 + r * uy + (r + 0.22) * ux
            if style.labels == "all" and label:
                after.append(rf"    \node at ({lx:.3f},{ly:.3f}) {{\({label}\)}};")
            continue
        side = ""
        name_at = line.mark
        if abs(line.bend) >= 89:
            opts.append("half left" if line.bend > 0 else "half right")
            side = "" if line.bend > 0 else "'"          # the label on the outside of the arc
        elif line.bend:
            opts.append(f"bend left={line.bend:.0f}" if line.bend > 0 else f"bend right={-line.bend:.0f}")
            side = "" if line.bend > 0 else "'"
        else:                                             # a straight line: the label on the side with more room
            (x1, y1), (x2, y2) = pos[line.start], pos[line.end]
            length = math.hypot(x2 - x1, y2 - y1) or 1.0
            px, py = x1 + line.mark * (x2 - x1), y1 + line.mark * (y2 - y1)
            nx, ny = -(y2 - y1) / length * 0.28, (x2 - x1) / length * 0.28
            others = [(pos[o.start], pos[o.end]) for o in layout.lines if o is not line and o.loop_angle is None]

            def room(x: float, y: float) -> float:
                near = min([_point_segment((x, y), a, b) for a, b in others] or [9.0])
                return round(near, 2) + 0.01 * math.hypot(x - centre[0], y - centre[1])
            side = "" if room(px + nx, py + ny) >= room(px - nx, py - ny) else "'"
        if flow is not None and p.momentum and line.bend:
            # A momentum inside a bent line: an arc about the line's own centre. TikZ-Feynman's
            # arrow for a bent edge comes out with a lopsided head.
            (x1, y1), (x2, y2) = pos[line.start], pos[line.end]
            chord = math.hypot(x2 - x1, y2 - y1) or 1.0
            turn = math.radians(min(abs(line.bend), 90.0))
            way = 1 if line.bend > 0 else -1               # the side the line bulges to, left of start -> end
            nx, ny = -way * (y2 - y1) / chord, way * (x2 - x1) / chord
            radius = chord / (2 * math.sin(turn))
            cx, cy = (x1 + x2) / 2 - nx * radius * math.cos(turn), (y1 + y2) / 2 - ny * radius * math.cos(turn)
            wide, tall = _half_width(p.momentum), 0.09
            across, along = wide * abs(ny) + tall * abs(nx), tall * abs(ny) + wide * abs(nx)
            inner = max(radius - 0.17, 0.12)
            mid = math.degrees(math.atan2(ny, nx))
            beside = sum(1 for o in layout.lines if {o.start, o.end} == {line.start, line.end})
            if radius * (1 - math.cos(turn)) < 0.4 or beside > 2:
                # A narrow lens, or one with a line through its middle, has no room inside, and
                # its name sits outside: the momentum goes outside too, towards the line's end,
                # and the name towards its start.
                inner = radius + 0.2
                mid -= way * math.degrees(turn) * 0.4
                nx, ny = math.cos(math.radians(mid)), math.sin(math.radians(mid))
                deep = inner + 0.07 + tall * abs(ny) + wide * abs(nx)
                name_at = 0.3
            elif inner - 0.08 - along < 0.1:
                # No room inside for a label this long (it would pass the centre): the momentum
                # goes outside the line, and the line's name inside.
                inner = radius + 0.17
                deep = inner + 0.07 + along
                side = "" if side else "'"
            half = math.degrees(min(0.26 / inner, 0.7 * turn))
            if inner < radius:
                # The label, further in: far enough that a long one clears the ends of the arc,
                # which curve towards it.
                clear = inner * math.cos(math.asin(min(across / inner, math.sin(math.radians(half)))))
                deep = min(inner - 0.08, clear - 0.05) - along
            first, last = mid + way * half, mid - way * half        # start -> end along the bulge
            if not flow["propagator", line.ref]:
                first, last = last, first
            after.append(rf"    \draw [/tikzfeynman/momentum arc] ({cx + inner * math.cos(math.radians(first)):.3f},"
                         rf"{cy + inner * math.sin(math.radians(first)):.3f}) arc [start angle={first:.1f}, "
                         rf"end angle={last:.1f}, radius={inner:.3f}];")
            after.append(rf"    \node at ({cx + deep * nx:.3f},{cy + deep * ny:.3f}) {{\({p.momentum}\)}};")
        elif flow is not None and p.momentum:
            # A straight line's momentum: a short arrow beside it, on the side its name is not,
            # and the label just beyond. Closer in than TikZ-Feynman's, which runs into a line
            # that passes nearby (the two halves of a lens around a line through it).
            (x1, y1), (x2, y2) = pos[line.start], pos[line.end]
            length = math.hypot(x2 - x1, y2 - y1) or 1.0
            tx, ty = (x2 - x1) / length, (y2 - y1) / length
            way = 1 if side else -1                          # the name is on the left unless swapped
            nx, ny = -way * ty, way * tx
            reach = min(0.3, 0.3 * length)
            off = 0.15 if f.kind in ("vector", "gluon") else 0.12
            mx, my = x1 + line.mark * (x2 - x1) + off * nx, y1 + line.mark * (y2 - y1) + off * ny
            run = reach if flow["propagator", line.ref] else -reach
            after.append(rf"    \draw [/tikzfeynman/momentum arc] ({mx - run * tx:.3f},{my - run * ty:.3f}) -- "
                         rf"({mx + run * tx:.3f},{my + run * ty:.3f});")
            away = 0.05 + 0.09 * abs(ny) + _half_width(p.momentum) * abs(nx)
            after.append(rf"    \node at ({mx + away * nx:.3f},{my + away * ny:.3f}) {{\({p.momentum}\)}};")
        if style.labels == "all" and number not in quiet and label:
            where = "" if name_at == 0.5 else f", pos={name_at:.2g}"
            opts.append(rf"edge node={{node[auto{', swap' if side else ''}{where}] {{\({label}\)}}}}")
        edges.append(f"      ({line.start}) -- [{', '.join(opts)}] ({line.end}),")
    out.append(r"    \diagram* {")
    out += edges
    out += [r"    };"] + after + [r"  \end{feynman}", r"\end{tikzpicture}"]
    return "\n".join(out)


#: The look. An arrow is a slim solid triangle (2.6 mm long, 1.7 mm wide, its base curved
#: inward) centred on the line at a chosen place, in place of TikZ-Feynman's wide one;
#: ghosts are dotted.
SETUP = r"""\usepackage[compat=1.1.0]{tikz-feynman}
\usetikzlibrary{arrows.meta, bending, decorations.markings}
\tikzfeynmanset{
  every vertex/.style={inner sep=2pt},
  every edge/.append style={line width=%(line)spt},
  momentum/arrow style={-{Stealth[length=1.7mm, width=1.25mm]}},
  momentum arc/.style={/tikz/line width=0.4pt, /tikz/-{Stealth[length=1.7mm, width=1.25mm, bend]}},
  ghost line/.style={/tikz/dotted, /tikz/line cap=round},
  arrow at/.style={/tikz/decoration={markings, mark=at position #1 with {
    \fill (1.3mm,0) -- (-1.3mm,0.85mm) .. controls (-0.9mm,0) .. (-1.3mm,-0.85mm) -- cycle;}}, /tikz/postaction={/tikz/decorate}},
}
"""

SETUP = SETUP.replace("%(line)s", str(LINE_PT))
PREAMBLE = r"\documentclass[tikz, border=3pt%(multi)s]{standalone}" + "\n" + SETUP + r"\begin{document}" + "\n"


def document(pictures: Sequence[str]) -> str:
    """A standalone document with one page per picture."""
    return PREAMBLE % {"multi": ", multi=tikzpicture" if len(pictures) > 1 else ""} + "\n".join(pictures) + "\n\\end{document}\n"


def sheet(pictures: Sequence[str], captions: Sequence[str], columns: int, title: str = "") -> str:
    """All the pictures on one page, in a grid, each with its caption."""
    rows = []
    for i in range(0, len(pictures), columns):
        cells = [rf"\begin{{tabular}}{{c}}{pic}\\[2pt]\small {cap}\end{{tabular}}"
                 for pic, cap in zip(pictures[i:i + columns], captions[i:i + columns])]
        rows.append("\n&\n".join(cells) + r"\\[10pt]")
    head = rf"\multicolumn{{{columns}}}{{c}}{{{title}}}\\[8pt]" + "\n" if title else ""
    return (r"\documentclass[border=6pt]{standalone}" + "\n" + SETUP + r"\begin{document}" + "\n"
            + r"\begin{tabular}{" + "c" * columns + "}\n" + head + "\n".join(rows) + "\n\\end{tabular}\n\\end{document}\n")


def engine() -> Optional[str]:
    return shutil.which("pdflatex") or shutil.which("lualatex")


def typeset(tex_path: str, timeout: int = 300) -> str:
    """Compile a .tex beside itself; the PDF's path."""
    latex = engine()
    if not latex:
        raise TypesetError("no pdflatex or lualatex here; the .tex source is written and compiles anywhere "
                           "TikZ-Feynman is installed")
    folder, name = os.path.split(os.path.abspath(tex_path))
    try:
        proc = subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error", name], cwd=folder,
                              capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise TypesetError(f"LaTeX did not finish in {timeout} s") from None
    pdf = os.path.splitext(os.path.join(folder, name))[0] + ".pdf"
    if proc.returncode != 0 or not os.path.isfile(pdf):
        said = [l for l in (proc.stdout or "").splitlines() if l.startswith("!")]
        raise TypesetError("LaTeX failed: " + (said[0] if said else (proc.stdout or proc.stderr or "")[-300:]))
    for ext in (".aux", ".log"):
        try:
            os.remove(os.path.splitext(pdf)[0] + ext)
        except OSError:
            pass
    return pdf


def pages(pdf: str) -> int:
    if not shutil.which("pdfinfo"):
        return 1
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    found = re.search(r"^Pages:\s*(\d+)", out, re.M)
    return int(found.group(1)) if found else 1


def convert(pdf: str, page: int, target: str) -> bool:
    """One page of a PDF as .svg, .png or .pdf (by the target's extension)."""
    ext = os.path.splitext(target)[1].lower()
    if ext == ".pdf":
        if not shutil.which("pdfseparate"):
            return False
        return subprocess.run(["pdfseparate", "-f", str(page), "-l", str(page), pdf, target],
                              capture_output=True).returncode == 0
    if not shutil.which("pdftocairo"):
        return False
    if ext == ".svg":
        cmd = ["pdftocairo", "-svg", "-f", str(page), "-l", str(page), pdf, target]
    else:
        cmd = ["pdftocairo", "-png", "-r", "300", "-singlefile", "-f", str(page), "-l", str(page), pdf,
               os.path.splitext(target)[0]]
    return subprocess.run(cmd, capture_output=True).returncode == 0 and os.path.isfile(target)
