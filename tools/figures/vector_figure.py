"""
# vector_figure.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Read the drawing of a vector figure: polylines, axis ticks, tick labels.

The figure is first rendered to SVG (poppler's ``pdftocairo -svg``; an EPS or
PS goes through ghostscript's pdfwrite first), then parsed here with the
standard library and numpy. Everything is in page coordinates: points, origin
at the top-left, y downward, which is what both ``pdftocairo -svg`` and
``pdftotext -bbox`` use.

Pieces, in the order the tool uses them:

  convert_to_svg      figure file -> SVG (+ the PDF its words come from)
  parse_svg           SVG -> subpaths (points, style), images, <text> words
  read_words          ``pdftotext -bbox`` words of one page
  make_labels         words -> numeric tick labels (10^n from a raised exponent)
  calibrate_axis      labels + tick marks -> pixel-to-data map, scale, residual
  find_frame          the axis lines the ticks sit on
  candidates          subpaths that can be curves or filled regions
  extract             a chosen candidate -> data points with an uncertainty
"""

from __future__ import annotations

import html
import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------- binaries

_FALLBACK_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


def find_binary(name: str) -> Optional[str]:
    """``name`` on PATH, else in the usual Homebrew / system locations."""
    hit = shutil.which(name)
    if hit:
        return hit
    for d in _FALLBACK_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


class FigureError(Exception):
    """A figure that cannot be read; ``kind`` names the failure for the tool."""

    def __init__(self, kind: str, reason: str, suggestion: str = ""):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason
        self.suggestion = suggestion


# ------------------------------------------------------------ file format

_RASTER_MAGIC = (
    (b"\x89PNG", "PNG"), (b"\xff\xd8\xff", "JPEG"), (b"GIF8", "GIF"),
    (b"II*\x00", "TIFF"), (b"MM\x00*", "TIFF"), (b"BM", "BMP"),
)


def sniff_format(path: str) -> str:
    """'pdf', 'ps' (PostScript/EPS), 'svg', or the raster type ('PNG', ...)."""
    with open(path, "rb") as fh:
        head = fh.read(1024)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"%!") or head.startswith(b"\xc5\xd0\xd3\xc6"):
        return "ps"
    for magic, name in _RASTER_MAGIC:
        if head.startswith(magic):
            return name
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    text = head.decode("utf-8", "ignore").lstrip("﻿ \t\r\n")
    if text.startswith("<?xml") or text.startswith("<svg") or "<svg" in text:
        return "svg"
    ext = os.path.splitext(path)[1].lower()
    return {".pdf": "pdf", ".eps": "ps", ".ps": "ps", ".svg": "svg"}.get(ext, "unknown")


def _run(cmd: List[str], timeout: int = 120) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise FigureError("Conversion Timeout", f"{os.path.basename(cmd[0])} took more than {timeout} s")


def pdf_page_count(pdf: str) -> Optional[int]:
    exe = find_binary("pdfinfo")
    if not exe:
        return None
    out = _run([exe, pdf]).stdout
    m = re.search(r"^Pages:\s+(\d+)", out, re.MULTILINE)
    return int(m.group(1)) if m else None


def convert_to_svg(src: str, fmt: str, page: int, workdir: str) -> Tuple[str, Optional[str], Dict[str, str]]:
    """Render page ``page`` of ``src`` to SVG in ``workdir``.

    Returns (svg path, the one-page PDF the words come from or None, {tool: path}).
    """
    tools: Dict[str, str] = {}
    os.makedirs(workdir, exist_ok=True)
    name = os.path.basename(src)
    stem = name.replace(".", "-")
    if fmt == "svg":
        return src, None, tools
    pdf = src
    if fmt == "ps":
        gs = find_binary("gs")
        if not gs:
            raise FigureError(
                "Missing Binary", "ghostscript (gs) is needed to read an EPS/PS figure and was not found",
                "Install ghostscript (brew install ghostscript; apt install ghostscript), or give the PDF version of the figure")
        tools["gs"] = gs
        pdf = os.path.join(workdir, name + ".pdf")
        r = _run([gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dQUIET", "-dEPSCrop",
                  "-sDEVICE=pdfwrite", f"-sOutputFile={pdf}", src])
        if r.returncode != 0 or not os.path.exists(pdf):
            raise FigureError("Conversion Error", f"ghostscript could not convert the PostScript: {r.stderr.strip()[:400]}")
    cairo = find_binary("pdftocairo")
    if not cairo:
        raise FigureError(
            "Missing Binary", "pdftocairo (poppler) is needed to read a PDF/EPS figure and was not found",
            "Install poppler (brew install poppler; apt install poppler-utils)")
    tools["pdftocairo"] = cairo
    n = pdf_page_count(pdf)
    if n is not None and not 1 <= page <= n:
        raise FigureError("Invalid Page", f"page {page} requested, the document has {n} page(s)")
    # One page, with the crop box and any /Rotate applied, as a plain PDF: the
    # SVG and the word boxes are then read in the same page coordinates.
    norm = os.path.join(workdir, f"{stem}-p{page}.pdf")
    r = _run([cairo, "-pdf", "-f", str(page), "-l", str(page), pdf, norm])
    if r.returncode != 0 or not os.path.exists(norm):
        raise FigureError("Conversion Error", f"pdftocairo failed: {r.stderr.strip()[:400]}")
    svg = os.path.join(workdir, f"{stem}-p{page}.svg")
    r = _run([cairo, "-svg", norm, svg])
    if r.returncode != 0 or not os.path.exists(svg):
        raise FigureError("Conversion Error", f"pdftocairo failed: {r.stderr.strip()[:400]}")
    return svg, norm, tools


# --------------------------------------------------------------- SVG parse

_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|" + _NUM)
_NUMS = re.compile(_NUM)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_transform(text: Optional[str]) -> np.ndarray:
    m = np.eye(3)
    if not text:
        return m
    for name, args in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", text):
        v = [float(x) for x in _NUMS.findall(args)]
        t = np.eye(3)
        if name == "matrix" and len(v) == 6:
            t = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            t[0, 2] = v[0]
            t[1, 2] = v[1] if len(v) > 1 else 0.0
        elif name == "scale":
            t[0, 0] = v[0]
            t[1, 1] = v[1] if len(v) > 1 else v[0]
        elif name == "rotate":
            a = math.radians(v[0])
            r = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:
                c1 = np.array([[1, 0, v[1]], [0, 1, v[2]], [0, 0, 1]])
                c2 = np.array([[1, 0, -v[1]], [0, 1, -v[2]], [0, 0, 1]])
                r = c1 @ r @ c2
            t = r
        elif name == "skewX":
            t[0, 1] = math.tan(math.radians(v[0]))
        elif name == "skewY":
            t[1, 0] = math.tan(math.radians(v[0]))
        m = m @ t
    return m


def _bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0, 1, n + 1)[1:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def parse_path_d(d: str) -> List[Tuple[np.ndarray, bool, bool]]:
    """Path data -> [(points (N,2), closed, has_curves)], one per subpath.

    Cubic and quadratic Beziers are sampled (8 segments each); an elliptical
    arc is replaced by its chord (plots rarely draw data as arcs)."""
    toks = _TOKEN.findall(d or "")
    out = []
    pts: List[Tuple[float, float]] = []
    curved = False
    closed = False
    cur = np.zeros(2)
    start = np.zeros(2)
    last_ctrl = None
    cmd = None
    i = 0

    def flush():
        nonlocal pts, curved, closed
        if len(pts) >= 1:
            out.append((np.array(pts, dtype=float), closed, curved))
        pts, curved, closed = [], False, False

    def num():
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                closed = True
                if pts and (pts[-1][0] != start[0] or pts[-1][1] != start[1]):
                    pts.append((start[0], start[1]))
                cur = start.copy()
                flush()
                last_ctrl = None
                continue
        elif cmd is None:
            i += 1
            continue
        rel = cmd.islower()
        c = cmd.upper()
        base = cur if rel else np.zeros(2)
        try:
            if c == "M":
                flush()
                cur = base + [num(), num()]
                start = cur.copy()
                pts.append((cur[0], cur[1]))
                cmd = "l" if rel else "L"
                last_ctrl = None
            elif c == "L":
                cur = base + [num(), num()]
                pts.append((cur[0], cur[1]))
                last_ctrl = None
            elif c == "H":
                x = num()
                cur = np.array([cur[0] + x if rel else x, cur[1]])
                pts.append((cur[0], cur[1]))
                last_ctrl = None
            elif c == "V":
                y = num()
                cur = np.array([cur[0], cur[1] + y if rel else y])
                pts.append((cur[0], cur[1]))
                last_ctrl = None
            elif c in "CS":
                if c == "C":
                    p1 = base + [num(), num()]
                else:
                    p1 = 2 * cur - last_ctrl if last_ctrl is not None else cur.copy()
                p2 = base + [num(), num()]
                p3 = base + [num(), num()]
                pts.extend(map(tuple, _bezier(cur, p1, p2, p3)))
                last_ctrl, cur, curved = p2, p3, True
            elif c in "QT":
                if c == "Q":
                    q = base + [num(), num()]
                else:
                    q = 2 * cur - last_ctrl if last_ctrl is not None else cur.copy()
                p3 = base + [num(), num()]
                p1 = cur + 2.0 / 3.0 * (q - cur)
                p2 = p3 + 2.0 / 3.0 * (q - p3)
                pts.extend(map(tuple, _bezier(cur, p1, p2, p3)))
                last_ctrl, cur, curved = q, p3, True
            elif c == "A":
                for _ in range(5):
                    num()
                cur = base + [num(), num()]
                pts.append((cur[0], cur[1]))
                last_ctrl, curved = None, True
            else:
                i += 1
        except (IndexError, ValueError):
            break
    flush()
    return out


@dataclass
class Style:
    stroke: Optional[Tuple[float, float, float]] = None
    stroke_opacity: float = 1.0
    stroke_width: float = 1.0
    dash: Optional[Tuple[float, ...]] = None
    fill: Optional[Tuple[float, float, float]] = None
    fill_opacity: float = 1.0


@dataclass
class Subpath:
    points: np.ndarray            # (N,2) page coordinates
    closed: bool
    curved: bool
    style: Style
    width_page: float             # stroke width in page units
    order: int                    # document order


_NAMED = {
    "black": (0, 0, 0), "white": (1, 1, 1), "red": (1, 0, 0), "green": (0, 0.5, 0),
    "lime": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0), "cyan": (0, 1, 1),
    "magenta": (1, 0, 1), "gray": (0.5, 0.5, 0.5), "grey": (0.5, 0.5, 0.5),
    "orange": (1, 0.647, 0), "purple": (0.5, 0, 0.5),
}


def parse_color(v: Optional[str]):
    """SVG colour string -> (r,g,b) in [0,1]; None for 'none'; 'inherit' -> ...."""
    if v is None:
        return "inherit"
    v = v.strip().lower()
    if v in ("", "inherit"):
        return "inherit"
    if v in ("none", "transparent") or v.startswith("url("):
        return None
    if v.startswith("#"):
        h = v[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        try:
            return tuple(int(h[k:k + 2], 16) / 255.0 for k in (0, 2, 4))
        except ValueError:
            return None
    m = re.match(r"rgba?\(([^)]*)\)", v)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")][:3]
        vals = []
        for p in parts:
            vals.append(float(p[:-1]) / 100.0 if p.endswith("%") else float(p) / 255.0)
        return tuple(vals)
    return _NAMED.get(v, (0.0, 0.0, 0.0))


def color_hex(c) -> Optional[str]:
    if c is None:
        return None
    return "#" + "".join(f"{int(round(max(0, min(1, x)) * 255)):02x}" for x in c)


def color_name(c) -> Optional[str]:
    """A coarse colour family, for selecting by name."""
    if c is None:
        return None
    r, g, b = c
    mx, mn = max(c), min(c)
    if mx < 0.2:
        return "black"
    if mx - mn < 0.15:
        return "white" if mn > 0.9 else "gray"
    d = mx - mn
    if mx == r:
        h = (60 * ((g - b) / d)) % 360
    elif mx == g:
        h = 60 * ((b - r) / d) + 120
    else:
        h = 60 * ((r - g) / d) + 240
    for lim, name in ((15, "red"), (45, "orange"), (70, "yellow"), (165, "green"),
                      (200, "cyan"), (255, "blue"), (290, "purple"), (335, "magenta"), (361, "red")):
        if h < lim:
            return name
    return "red"


def _style_attrs(el) -> Dict[str, str]:
    a = {k: v for k, v in el.attrib.items()}
    st = a.pop("style", None)
    if st:
        for item in st.split(";"):
            if ":" in item:
                k, v = item.split(":", 1)
                a[k.strip()] = v.strip()
    return a


def _inherit(parent: Dict[str, str], el) -> Dict[str, str]:
    keys = ("fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-opacity", "opacity")
    out = dict(parent)
    a = _style_attrs(el)
    for k in keys:
        if k in a:
            out[k] = a[k]
    return out


def _make_style(a: Dict[str, str]) -> Style:
    s = Style()
    fill = parse_color(a.get("fill"))
    s.fill = (0.0, 0.0, 0.0) if fill == "inherit" else fill   # SVG default fill is black
    stroke = parse_color(a.get("stroke"))
    s.stroke = None if stroke == "inherit" else stroke         # default stroke is none
    op = float(a.get("opacity", 1) or 1)
    try:
        s.stroke_opacity = float(a.get("stroke-opacity", 1)) * op
        s.fill_opacity = float(a.get("fill-opacity", 1)) * op
    except ValueError:
        pass
    try:
        s.stroke_width = float(_NUMS.findall(a.get("stroke-width", "1"))[0])
    except (IndexError, ValueError):
        s.stroke_width = 1.0
    da = a.get("stroke-dasharray")
    if da and da.strip() not in ("none", ""):
        vals = tuple(float(x) for x in _NUMS.findall(da))
        s.dash = vals if any(vals) else None
    return s


def _rect_points(el) -> Optional[np.ndarray]:
    try:
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        w, h = float(el.get("width", 0)), float(el.get("height", 0))
    except ValueError:
        return None
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])


@dataclass
class ParsedSVG:
    width: float
    height: float
    subpaths: List[Subpath] = field(default_factory=list)
    images: List[Tuple[float, float, float, float]] = field(default_factory=list)
    words: List[Dict] = field(default_factory=list)   # from <text>, for SVG input
    n_glyph_uses: int = 0


def _length(v: Optional[str], default: float) -> float:
    if not v:
        return default
    m = _NUMS.search(v)
    if not m:
        return default
    x = float(m.group(0))
    if v.strip().endswith("in"):
        x *= 72
    elif v.strip().endswith("px"):
        x *= 0.75
    return x


def parse_svg(path: str) -> ParsedSVG:
    try:
        tree = ET.parse(path)
    except ET.ParseError as e:
        raise FigureError("SVG Parse Error", f"the SVG could not be parsed: {e}")
    root = tree.getroot()
    vb = [float(x) for x in _NUMS.findall(root.get("viewBox", ""))]
    width = _length(root.get("width"), vb[2] if len(vb) == 4 else 0.0)
    height = _length(root.get("height"), vb[3] if len(vb) == 4 else 0.0)
    base = np.eye(3)
    if len(vb) == 4:
        # map the viewBox onto the page size (points); y stays downward
        sx = width / vb[2] if vb[2] else 1.0
        sy = height / vb[3] if vb[3] else 1.0
        base = np.array([[sx, 0, -vb[0] * sx], [0, sy, -vb[1] * sy], [0, 0, 1]])
        if not width:
            width, height = vb[2], vb[3]
    ids = {el.get("id"): el for el in root.iter() if el.get("id")}
    out = ParsedSVG(width=width, height=height)
    counter = [0]

    def emit(pts_list, ctm, attrs):
        style = _make_style(attrs)
        lin = ctm[:2, :2]
        scale = math.sqrt(abs(np.linalg.det(lin))) or 1.0
        if style.dash:
            style.dash = tuple(round(v * scale, 4) for v in style.dash)
        for pts, closed, curved in pts_list:
            if len(pts) == 0:
                continue
            hom = np.c_[pts, np.ones(len(pts))]
            page = (ctm @ hom.T).T[:, :2]
            out.subpaths.append(Subpath(page, closed, curved, style, style.stroke_width * scale, counter[0]))
            counter[0] += 1

    def walk(el, ctm, attrs, depth=0):
        if depth > 60:
            return
        tag = _strip_ns(el.tag)
        if tag in ("defs", "clipPath", "mask", "pattern", "symbol", "marker", "style", "title", "desc", "metadata"):
            return
        ctm = ctm @ parse_transform(el.get("transform"))
        attrs = _inherit(attrs, el)
        if tag == "path":
            emit(parse_path_d(el.get("d", "")), ctm, attrs)
        elif tag == "rect":
            p = _rect_points(el)
            if p is not None:
                emit([(p, True, False)], ctm, attrs)
        elif tag == "line":
            try:
                p = np.array([[float(el.get("x1", 0)), float(el.get("y1", 0))],
                              [float(el.get("x2", 0)), float(el.get("y2", 0))]])
                emit([(p, False, False)], ctm, attrs)
            except ValueError:
                pass
        elif tag in ("polyline", "polygon"):
            v = [float(x) for x in _NUMS.findall(el.get("points", ""))]
            if len(v) >= 4:
                p = np.array(v[: len(v) // 2 * 2]).reshape(-1, 2)
                if tag == "polygon":
                    p = np.vstack([p, p[:1]])
                emit([(p, tag == "polygon", False)], ctm, attrs)
        elif tag == "image":
            try:
                x, y = float(el.get("x", 0)), float(el.get("y", 0))
                w, h = float(el.get("width", 0)), float(el.get("height", 0))
            except ValueError:
                x = y = w = h = 0.0
            corners = (ctm @ np.array([[x, x + w], [y, y + h], [1, 1]]))[:2]
            out.images.append((float(corners[0].min()), float(corners[1].min()),
                               float(corners[0].max()), float(corners[1].max())))
        elif tag == "use":
            href = el.get("{http://www.w3.org/1999/xlink}href") or el.get("href") or ""
            ref = ids.get(href.lstrip("#"))
            if href.startswith("#glyph") or ref is None:
                out.n_glyph_uses += 1
                return
            try:
                t = np.array([[1, 0, float(el.get("x", 0))], [0, 1, float(el.get("y", 0))], [0, 0, 1]])
            except ValueError:
                t = np.eye(3)
            rtag = _strip_ns(ref.tag)
            if rtag in ("symbol", "g"):
                for ch in ref:
                    walk(ch, ctm @ t, attrs, depth + 1)
            elif rtag != "defs":
                walk(ref, ctm @ t, attrs, depth + 1)
            return
        elif tag == "text":
            txt = "".join(el.itertext()).strip()
            if txt:
                try:
                    fs = _length(attrs.get("font-size") or el.get("font-size"), 10.0)
                    x, y = float(_NUMS.findall(el.get("x", "0"))[0]), float(_NUMS.findall(el.get("y", "0"))[0])
                except (IndexError, ValueError):
                    fs, x, y = 10.0, 0.0, 0.0
                anchor = (el.get("text-anchor") or _style_attrs(el).get("text-anchor") or "start")
                w = 0.55 * fs * len(txt)
                x0 = x - w / 2 if anchor == "middle" else (x - w if anchor == "end" else x)
                c = ctm @ np.array([[x0, x0 + w], [y - 0.75 * fs, y + 0.2 * fs], [1, 1]])
                out.words.append({"text": txt, "x0": float(c[0].min()), "y0": float(c[1].min()),
                                  "x1": float(c[0].max()), "y1": float(c[1].max())})
            return
        for ch in el:
            walk(ch, ctm, attrs, depth + 1)

    walk(root, base, {})
    return out


# ------------------------------------------------------------------ words

_WORD_RE = re.compile(
    r'<word xMin="([-\d.eE+]+)" yMin="([-\d.eE+]+)" xMax="([-\d.eE+]+)" yMax="([-\d.eE+]+)">(.*?)</word>', re.S)


def read_words(pdf: str, page: int) -> List[Dict]:
    """Words of one page with their boxes (page points, y downward)."""
    exe = find_binary("pdftotext")
    if not exe:
        return []
    r = _run([exe, "-bbox", "-f", str(page), "-l", str(page), pdf, "-"])
    words = []
    for m in _WORD_RE.finditer(r.stdout):
        x0, y0, x1, y1 = (float(m.group(k)) for k in range(1, 5))
        words.append({"text": html.unescape(m.group(5)).strip(), "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return words


# ---------------------------------------------------------------- labels

_NUMERIC_CHARS = set("0123456789.,-+−–×x·⋅eE^*")


@dataclass
class Label:
    text: str
    values: List[float]          # alternatives, primary first
    x0: float
    y0: float
    x1: float
    y1: float
    ax: float                    # anchor x (centre of the base text)
    ay: float                    # anchor y (centre of the base text)
    h: float                     # base text height


def _parse_number(text: str) -> List[float]:
    t = (text.replace("−", "-").replace("–", "-").replace("×", "*")
         .replace("·", "*").replace("⋅", "*").replace(" ", ""))
    t = re.sub(r"(?<=\d)x(?=10)", "*", t)
    m = re.fullmatch(r"([-+]?\d*\.?\d+)\*10\^([-+]?\d+)", t)
    if m:
        return [float(m.group(1)) * 10.0 ** int(m.group(2))]
    m = re.fullmatch(r"10\^([-+]?\d+)", t)
    if m:
        return [10.0 ** int(m.group(1))]
    m = re.fullmatch(r"([-+]?\d*\.?\d+)\*10([-+]\d+)", t)
    if m:
        return [float(m.group(1)) * 10.0 ** int(m.group(2))]
    m = re.fullmatch(r"10-(\d+)", t)          # '10-3' read in one word: 10^{-3}
    if m:
        return [10.0 ** -int(m.group(1))]
    if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", t):
        v = float(t)
        alts = [v]
        m = re.fullmatch(r"10(\d{1,2})", t)   # '103' may be 10^3 run together
        if m:
            alts.append(10.0 ** int(m.group(1)))
        return alts
    return []


def make_labels(words: Sequence[Dict]) -> List[Label]:
    """Join a base and its raised exponent ('10' + '-9') and parse numbers."""
    return [lab for lab, multiplier in _grouped_labels(words) if not multiplier]


#: An axis multiplier as plotting packages print it beside an axis: x10^-3, ×10^{-3}, ·10^3.
_MULTIPLIER = re.compile(r"[*x]10\^?([-+]?\d+)")


def make_multipliers(words: Sequence[Dict]) -> List[Label]:
    """Axis multipliers printed beside an axis ('×10' + raised '−3'), each with its factor as values[0]."""
    return [lab for lab, multiplier in _grouped_labels(words) if multiplier]


def _grouped_labels(words: Sequence[Dict]) -> List[Tuple[Label, bool]]:
    ws = [w for w in words if w["text"] and set(w["text"]) <= _NUMERIC_CHARS and w["y1"] > w["y0"]]
    n = len(ws)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = ws[i], ws[j]
            ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
            ov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
            gap = max(a["x0"], b["x0"]) - min(a["x1"], b["x1"])
            if ov < 0.3 * min(ha, hb):
                # an exponent set almost wholly above its base (PostScript '10' then '-2'):
                # it starts right of a base ending in '10' and its bottom sits near the base's top
                for base, ex, hbase in ((a, b, ha), (b, a, hb)):
                    if (base["text"].endswith("10") and ex["x0"] >= base["x1"] - 0.1 * hbase
                            and ex["x0"] - base["x1"] < 0.5 * hbase
                            and base["y0"] - 0.35 * hbase <= ex["y1"] <= base["y0"] + 0.5 * hbase
                            and ex["y1"] - ex["y0"] <= 1.05 * hbase):
                        parent[find(i)] = find(j)
                        break
                continue
            hmax = max(ha, hb)
            same_line = abs(a["y1"] - b["y1"]) < 0.15 * hmax
            # an exponent: raised, and to the right of the word it belongs to
            raised = ((b["y1"] < a["y1"] - 0.15 * hmax and b["x0"] >= a["x0"])
                      or (a["y1"] < b["y1"] - 0.15 * hmax and a["x0"] >= b["x0"]))
            if (same_line and gap < 0.15 * hmax) or (raised and gap < 0.3 * hmax):
                parent[find(i)] = find(j)
    groups: Dict[int, List[Dict]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(ws[i])
    labels = []
    for g in groups.values():
        g.sort(key=lambda w: w["x0"])
        hmax = max(w["y1"] - w["y0"] for w in g)
        by1 = max(w["y1"] for w in g)
        sup = [w for w in g if w["y1"] < by1 - 0.15 * hmax]
        base = [w for w in g if w not in sup]
        bcy = sum((w["y0"] + w["y1"]) / 2 for w in base) / len(base)
        btext = "".join(w["text"] for w in base)
        text = btext + ("^" + "".join(w["text"] for w in sup) if sup else "")
        norm = (text.replace("−", "-").replace("–", "-").replace("×", "*").replace("·", "*")
                .replace("⋅", "*").replace(" ", ""))
        mult = _MULTIPLIER.fullmatch(norm)
        vals = [10.0 ** int(mult.group(1))] if mult else _parse_number(text)
        if not vals:
            continue
        labels.append((Label(
            text=text, values=vals,
            x0=min(w["x0"] for w in g), y0=min(w["y0"] for w in g),
            x1=max(w["x1"] for w in g), y1=max(w["y1"] for w in g),
            ax=(min(w["x0"] for w in g) + max(w["x1"] for w in g)) / 2,
            ay=bcy, h=hmax), bool(mult)))
    return labels


# -------------------------------------------------------------- segments

@dataclass
class Segment:
    vertical: bool
    pos: float        # x for a vertical segment, y for a horizontal one
    lo: float         # extent along the segment
    hi: float
    width: float


def axis_segments(subpaths: Sequence[Subpath], tol: float = 1e-3) -> List[Segment]:
    segs = []
    for sp in subpaths:
        p = sp.points
        if len(p) < 2 or sp.curved:
            continue
        d = np.diff(p, axis=0)
        for k in range(len(d)):
            dx, dy = abs(d[k, 0]), abs(d[k, 1])
            if dx < tol and dy > tol:
                segs.append(Segment(True, float(p[k, 0]), float(min(p[k, 1], p[k + 1, 1])),
                                    float(max(p[k, 1], p[k + 1, 1])), sp.width_page))
            elif dy < tol and dx > tol:
                segs.append(Segment(False, float(p[k, 1]), float(min(p[k, 0], p[k + 1, 0])),
                                    float(max(p[k, 0], p[k + 1, 0])), sp.width_page))
    return segs


# ------------------------------------------------------------ calibration

@dataclass
class Tick:
    coord: float
    value: float
    label: str
    snapped: bool           # coord from a tick mark (True) or the label centre
    tick_ends: Optional[Tuple[float, float]] = None


@dataclass
class Calibration:
    axis: str
    scale: str                      # 'linear' | 'log'
    a: float                        # t = a + b * coord, t = value or log10(value)
    b: float
    ticks: List[Tick]
    rejected: List[Tick]
    residual_rms: float             # in t units
    residual_max: float
    source: str                     # 'automatic' | 'manual'
    ambiguous_scale: bool = False
    notes: List[str] = field(default_factory=list)
    label_box: Optional[Tuple[float, float, float, float, float]] = None   # x0, y0, x1, y1, text height
    multiplier: Optional[Dict] = None

    def to_data(self, c):
        t = self.a + self.b * np.asarray(c, dtype=float)
        return 10.0 ** t if self.scale == "log" else t

    def to_coord(self, v):
        v = np.asarray(v, dtype=float)
        t = np.log10(v) if self.scale == "log" else v
        return (t - self.a) / self.b

    def as_dict(self) -> Dict:
        unit = "log10(value)" if self.scale == "log" else "data units"
        return {
            "scale": self.scale,
            "source": self.source,
            "map": (f"log10({self.axis}) = {self.a:.8g} + {self.b:.8g} * {self.axis}_svg"
                    if self.scale == "log" else f"{self.axis} = {self.a:.8g} + {self.b:.8g} * {self.axis}_svg"),
            "ticks_used": [{"svg": round(t.coord, 4), "value": t.value, "label": t.label,
                            "from": ("tick mark" if t.snapped else "label centre") if self.source == "automatic"
                            else "manual"} for t in sorted(self.ticks, key=lambda t: t.coord)],
            "ticks_rejected": [{"svg": round(t.coord, 4), "value": t.value, "label": t.label} for t in self.rejected],
            "residual_rms": _sig(self.residual_rms),
            "residual_max": _sig(self.residual_max),
            "residual_unit": unit,
            "ambiguous_scale": self.ambiguous_scale,
            "multiplier": self.multiplier,
            "notes": self.notes,
        }


def _sig(x: float, n: int = 4):
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{n}g}")


def _fit(coords, ts):
    c = np.asarray(coords, float)
    t = np.asarray(ts, float)
    A = np.c_[np.ones_like(c), c]
    sol, *_ = np.linalg.lstsq(A, t, rcond=None)
    r = t - A @ sol
    return float(sol[0]), float(sol[1]), r


def fit_axis(ticks: List[Tick], scale: Optional[str], axis: str, source: str,
             minor_hint: Optional[str] = None) -> Optional[Calibration]:
    """Fit coord -> value for a scale, or choose the scale by the better fit.

    Outlying ticks (a stray number in the row) are dropped while more than two
    remain and dropping one improves the residual by a lot."""
    ticks = [t for t in ticks if np.isfinite(t.value)]
    if len({round(t.coord, 6) for t in ticks}) < 2:
        return None
    scales = [scale] if scale else ["linear", "log"]
    best = None
    for sc in scales:
        use = [t for t in ticks if sc == "linear" or t.value > 0]
        if len({round(t.coord, 6) for t in use}) < 2:
            continue
        rejected = [t for t in ticks if t not in use]
        while True:
            ts = [math.log10(t.value) if sc == "log" else t.value for t in use]
            a, b, r = _fit([t.coord for t in use], ts)
            span = (max(ts) - min(ts)) or 1.0
            worst = int(np.argmax(np.abs(r)))
            if len(use) > 2 and abs(r[worst]) > 0.01 * span and len(rejected) < max(1, len(ticks) // 3):
                rejected.append(use.pop(worst))
                continue
            break
        rel = float(np.sqrt(np.mean(r ** 2)) / span) if len(use) > 2 else 0.0
        cal = Calibration(axis, sc, a, b, use, rejected, float(np.sqrt(np.mean(r ** 2))),
                          float(np.max(np.abs(r))), source)
        key = (len(use), -rel)
        if best is None or key > best[0]:
            best = (key, cal, rel)
    if best is None:
        return None
    cal = best[1]
    if not scale and len(cal.ticks) == 2 and all(t.value > 0 for t in cal.ticks):
        # two ticks fit any scale; decide from the minor-tick pattern or the labels
        vals = [t.value for t in cal.ticks]
        pow10 = all(abs(math.log10(v) - round(math.log10(v))) < 1e-9 for v in vals)
        want = minor_hint or ("log" if pow10 and max(vals) / min(vals) >= 10 else "linear")
        if want != cal.scale:
            cal = fit_axis(cal.ticks + cal.rejected, want, axis, source)
        cal.ambiguous_scale = minor_hint is None
        cal.notes.append(f"two ticks fit either scale; chose {cal.scale} from "
                         + ("the minor tick spacing" if minor_hint else "the label values")
                         + "; set the scale explicitly if this is wrong")
    return cal


def _minor_pattern(segs: List[Segment], positions: List[float]) -> Optional[str]:
    """'log' if the tick marks between two labelled ticks crowd towards the
    upper end (2,3,...,9 of a decade), 'linear' if evenly spaced, else None."""
    if len(positions) < 2 or not segs:
        return None
    lo, hi = sorted(positions)[:2]
    inner = sorted({round(s, 3) for s in segs if lo + 1e-6 < s < hi - 1e-6} | {round(lo, 3), round(hi, 3)})
    if len(inner) < 5:
        return None
    d = np.abs(np.diff(inner))
    if d.max() - d.min() < 0.15 * d.mean():
        return "linear"
    if d.max() / max(d.min(), 1e-9) > 2.5:
        return "log"
    return None


def _tick_candidates(label: Label, axis: str, segs: List[Segment], page_w: float, page_h: float) -> List[Segment]:
    """Short tick-like segments next to a tick label, across the axis from it."""
    h = label.h
    cands = []
    if axis == "x":
        for s in segs:
            if not s.vertical or not (0 < s.hi - s.lo <= 0.06 * page_h):
                continue
            if abs(s.pos - label.ax) > max(0.6 * (label.x1 - label.x0), 0.6 * h):
                continue
            if label.y0 - 3.5 * h <= s.hi <= label.y0 + 0.6 * h or label.y1 - 0.6 * h <= s.lo <= label.y1 + 3.5 * h:
                cands.append(s)
    else:
        for s in segs:
            if s.vertical or not (0 < s.hi - s.lo <= 0.06 * page_w):
                continue
            if abs(s.pos - label.ay) > 0.75 * h:
                continue
            if label.x1 - 0.5 * h <= s.lo <= label.x1 + 3.5 * h or label.x0 - 3.5 * h <= s.hi <= label.x0 + 0.5 * h:
                cands.append(s)
    return cands


def _axis_end(per_label: List[List[Segment]]) -> Optional[float]:
    """The coordinate most labels' tick candidates share an end at: the axis line."""
    count: Dict[float, int] = {}
    for cands in per_label:
        ends = {round(e * 2) / 2 for s in cands for e in (s.lo, s.hi)}
        for e in ends:
            count[e] = count.get(e, 0) + 1
    if not count:
        return None
    end, n = max(count.items(), key=lambda kv: (kv[1], -kv[0]))
    return end if n >= 2 else None


def _on_axis(s: Segment, end: Optional[float]) -> bool:
    return end is None or min(abs(s.lo - end), abs(s.hi - end)) <= 0.5


def _pick(label: Label, axis: str, cands: List[Segment]) -> Optional[Segment]:
    """The major tick (the longest marks) nearest the label's centre."""
    if not cands:
        return None
    longest = max(s.hi - s.lo for s in cands)
    major = [s for s in cands if s.hi - s.lo >= 0.85 * longest]
    anchor = label.ax if axis == "x" else label.ay
    return min(major, key=lambda s: abs(s.pos - anchor))


def _clusters(labels: List[Label], key, tol_fac: float = 0.5) -> List[List[Label]]:
    out: List[List[Label]] = []
    for lab in sorted(labels, key=key):
        if out and abs(key(lab) - key(out[-1][-1])) <= tol_fac * max(lab.h, out[-1][-1].h):
            out[-1].append(lab)
        else:
            out.append([lab])
    return [c for c in out if len(c) >= 2]


def calibrate_axis(axis: str, labels: List[Label], segs: List[Segment], page_w: float, page_h: float,
                   scale: Optional[str] = None) -> Optional[Calibration]:
    """Find the row (x) or column (y) of tick labels and fit its map."""
    if axis == "x":
        groups = _clusters(labels, lambda l: l.ay)
    else:
        groups = _clusters(labels, lambda l: l.x1) + _clusters(labels, lambda l: l.x0) \
            + _clusters(labels, lambda l: l.ax)
    seen = set()
    fitting = set()
    best = None
    for grp in groups:
        sig = tuple(sorted(id(l) for l in grp))
        if sig in seen:
            continue
        seen.add(sig)
        # one label per position along the axis
        if axis == "x" and len({round(l.ax, 1) for l in grp}) < 2:
            continue
        if axis == "y" and len({round(l.ay, 1) for l in grp}) < 2:
            continue
        per = [_tick_candidates(lab, axis, segs, page_w, page_h) for lab in grp]
        end = _axis_end(per)
        ticks = []
        for lab, cands in zip(grp, per):
            s = _pick(lab, axis, [c for c in cands if _on_axis(c, end)])
            coord = s.pos if s else (lab.ax if axis == "x" else lab.ay)
            ticks.append(Tick(coord, lab.values[0], lab.text, s is not None, (s.lo, s.hi) if s else None))
        alts = [ticks]
        if all(len(l.values) > 1 for l in grp):
            alts.append([Tick(t.coord, l.values[1], l.text, t.snapped, t.tick_ends) for t, l in zip(ticks, grp)])
        for tk in alts:
            if len({t.value for t in tk}) < 2:
                continue
            axis_segs = [s.pos for s in segs if s.vertical == (axis == "x") and _on_axis(s, end) and
                         0 < s.hi - s.lo <= 0.06 * (page_h if axis == "x" else page_w)]
            hint = _minor_pattern(axis_segs, [t.coord for t in tk if t.snapped]) if sum(t.snapped for t in tk) >= 2 else None
            cal = fit_axis(tk, scale, axis, "automatic", hint)
            if cal is None:
                continue
            span = abs(cal.b) * (max(t.coord for t in cal.ticks) - min(t.coord for t in cal.ticks)) or 1.0
            rel = cal.residual_rms / span
            if rel > 0.02:
                continue
            n_snap = sum(t.snapped for t in cal.ticks)
            # prefer labels with tick marks, then more labels, then lowest (x) / leftmost (y)
            pos = -min(l.ay for l in grp) if axis == "x" else min(l.x0 for l in grp)
            key = (n_snap, len(cal.ticks), -rel, pos if axis == "x" else -pos)
            if n_snap >= 2:
                fitting.add(sig)
            if best is None or key > best[0]:
                cal.label_box = (min(l.x0 for l in grp), min(l.y0 for l in grp), max(l.x1 for l in grp),
                                 max(l.y1 for l in grp), max(l.h for l in grp))
                best = (key, cal)
    if best is None:
        return None
    cal = best[1]
    # a subset of one column (labels aligned on their left edges, say) is the same column
    fitting = {s for s in fitting if not any(set(s) < set(o) for o in fitting)}
    seen_vals: Dict[float, float] = {}
    for t in cal.ticks + cal.rejected:
        prev = seen_vals.setdefault(t.value, t.coord)
        if abs(prev - t.coord) > 1e-6:
            cal.notes.append(f"tick labels at different positions read the same value {t.label!r}; an exponent "
                             f"or sign may have been lost, so check the axis and pass {axis}_ticks if it is wrong")
            break
    if len(fitting) > 1:
        cal.notes.append(f"{len(fitting)} {'rows' if axis == 'x' else 'columns'} of tick labels fit an axis; "
                         "a figure with several panels needs region to pick one")
    if best[0][0] < 2:
        # Tick labels without tick marks: trust label centres only on a figure
        # that draws no tick marks at all; otherwise the row is not an axis.
        marks = [s for s in segs if s.vertical == (axis == "x")
                 and 0 < s.hi - s.lo <= 0.03 * (page_h if axis == "x" else page_w)]
        if len(marks) >= 4:
            return None
        cal.notes.append("no tick marks found; tick positions are the label centres")
    return cal


def axis_multiplier(cal: Calibration, multipliers: Sequence[Label]) -> List[Label]:
    """The multipliers printed at the far end of an axis's tick labels: above the top of a y column
    (ROOT, matplotlib's offset text) or beyond the right end of an x row."""
    if cal.label_box is None:
        return []
    x0, y0, x1, y1, h = cal.label_box
    if cal.axis == "y":
        return [m for m in multipliers if y0 - 4 * h <= m.ay <= y0 + 0.5 * h and x0 - 2 * h <= m.x0 <= x1 + 10 * h]
    return [m for m in multipliers if y0 - 1.5 * h <= m.ay <= y1 + 4 * h and m.x0 >= x0 + 0.6 * (x1 - x0)
            and m.x0 <= x1 + 10 * h]


def apply_multiplier(cal: Calibration, found: Sequence[Label]) -> None:
    """Scale a linear calibration by the one multiplier printed beside its axis; note what was done, or
    why nothing was."""
    if not found:
        return
    texts = ", ".join(f"'{m.text}'" for m in found)
    if len(found) > 1 or cal.scale != "linear" or cal.source != "automatic":
        why = ("several multipliers sit by this axis" if len(found) > 1 else
               "the axis is logarithmic" if cal.scale != "linear" else
               "the calibration is manual, so its tick values must include it")
        cal.notes.append(f"axis multiplier {texts} printed by the {cal.axis} axis was not applied ({why}); "
                         "scale the values by it if it belongs to this axis")
        return
    f = found[0].values[0]
    cal.a *= f
    cal.b *= f
    cal.residual_rms *= f
    cal.residual_max *= f
    for t in cal.ticks + cal.rejected:
        t.value *= f
    cal.multiplier = {"factor": f, "label": found[0].text, "applied": True}
    cal.notes.append(f"the {cal.axis} axis prints the multiplier {texts}; every {cal.axis} value, tick and "
                     f"range here includes the factor {f:g}")


def manual_axis(axis: str, pairs: Sequence[Sequence[float]], scale: Optional[str]) -> Calibration:
    ticks = []
    for p in pairs:
        if len(p) != 2:
            raise FigureError("Invalid Calibration", f"{axis}_ticks entries must be [svg_coord, value]; got {list(p)}")
        ticks.append(Tick(float(p[0]), float(p[1]), "manual", False))
    if len({t.coord for t in ticks}) < 2:
        raise FigureError("Invalid Calibration", f"{axis}_ticks needs at least two distinct svg coordinates")
    if scale == "log" and any(t.value <= 0 for t in ticks):
        raise FigureError("Invalid Calibration", f"{axis}_scale is log but a {axis}_ticks value is not positive")
    cal = fit_axis(ticks, scale, axis, "manual")
    if cal is None:
        raise FigureError("Invalid Calibration", f"{axis}_ticks could not be fitted")
    return cal


# ------------------------------------------------------------------ frame

def find_frame(xcal: Optional[Calibration], ycal: Optional[Calibration], segs: List[Segment],
               page_w: float, page_h: float) -> Tuple[Optional[Tuple[float, float, float, float]], str]:
    """The plot frame (x0, y0, x1, y1) in page coordinates and how it was found."""
    if xcal is None or ycal is None:
        return None, "none"
    xs = [t.coord for t in xcal.ticks]
    ys = [t.coord for t in ycal.ticks]
    xspan, yspan = (min(xs), max(xs)), (min(ys), max(ys))

    def line(vertical, ends, span):
        best = None
        for e in ends:
            for s in segs:
                if s.vertical != vertical or abs(s.pos - e) > max(1.5 * s.width, 0.5):
                    continue
                if s.lo <= span[0] + 1 and s.hi >= span[1] - 1:
                    if best is None or s.hi - s.lo > best.hi - best.lo:
                        best = s
        return best

    xends = sorted({round(v, 3) for t in xcal.ticks if t.tick_ends for v in t.tick_ends})
    yends = sorted({round(v, 3) for t in ycal.ticks if t.tick_ends for v in t.tick_ends})
    xl = line(False, xends, xspan)    # the x axis is a horizontal line
    yl = line(True, yends, yspan)
    if xl is not None and yl is not None:
        x0, x1 = xl.lo, xl.hi
        y0, y1 = yl.lo, yl.hi
        return (x0, y0, x1, y1), "axis lines"
    return None, "none"


# ------------------------------------------------------------- candidates

def _style_key(sp: Subpath):
    s = sp.style
    return (color_hex(s.stroke), round(sp.width_page, 4), s.dash, color_hex(s.fill), round(s.fill_opacity, 3))


def merge_subpaths(subpaths: List[Subpath], tol: float) -> List[Subpath]:
    """Join consecutive pieces of one polyline drawn as several paths."""
    out: List[Subpath] = []
    for sp in subpaths:
        if out:
            prev = out[-1]
            if (not prev.closed and not sp.closed and _style_key(prev) == _style_key(sp)
                    and len(prev.points) >= 2 and len(sp.points) >= 2
                    and np.hypot(*(prev.points[-1] - sp.points[0])) <= tol):
                out[-1] = Subpath(np.vstack([prev.points, sp.points[1:]]), False, prev.curved or sp.curved,
                                  prev.style, prev.width_page, prev.order)
                continue
        out.append(sp)
    return out


def _axis_aligned(p: np.ndarray) -> bool:
    if len(p) < 2:
        return True
    d = np.abs(np.diff(p, axis=0))
    return bool(np.all((d[:, 0] < 1e-3) | (d[:, 1] < 1e-3)))


def _dedupe(p: np.ndarray, tol: float) -> np.ndarray:
    if len(p) < 2:
        return p
    keep = [0]
    for k in range(1, len(p)):
        if np.hypot(*(p[k] - p[keep[-1]])) > tol:
            keep.append(k)
    return p[keep]


@dataclass
class Candidate:
    index: int
    kind: str                 # 'line' | 'fill'
    sp: Subpath
    points: np.ndarray        # deduplicated page points
    inside: float             # fraction of points inside the frame
    rectangle: bool
    duplicate_of: Optional[int] = None


def dash_name(dash) -> str:
    return "solid" if not dash else "dashed"


def candidates(subpaths: List[Subpath], frame, page_w: float, page_h: float,
               region=None, min_points: int = 4) -> List[Candidate]:
    diag = math.hypot(*(np.array(frame[2:]) - np.array(frame[:2]))) if frame else math.hypot(page_w, page_h)
    tol = 1e-4 * math.hypot(page_w, page_h)
    out: List[Candidate] = []
    seen: Dict[Tuple, int] = {}
    for sp in subpaths:
        s = sp.style
        stroked = s.stroke is not None and s.stroke_opacity > 0 and sp.width_page > 0
        filled = s.fill is not None and s.fill_opacity > 0 and (sp.closed or not stroked)
        if not (stroked or filled):
            continue
        p = _dedupe(sp.points, tol)
        if len(p) < min_points:
            continue
        lo, hi = p.min(axis=0), p.max(axis=0)
        if math.hypot(*(hi - lo)) < 0.03 * diag:
            continue
        if region is not None:
            c = (lo + hi) / 2
            if not (region[0] <= c[0] <= region[2] and region[1] <= c[1] <= region[3]):
                continue
        rect = len(p) <= 5 and _axis_aligned(p)
        inside = 1.0
        if frame:
            m = max(sp.width_page, 1e-3 * diag)
            ins = ((p[:, 0] >= frame[0] - m) & (p[:, 0] <= frame[2] + m) &
                   (p[:, 1] >= frame[1] - m) & (p[:, 1] <= frame[3] + m))
            inside = float(ins.mean())
            if inside < 0.5:
                continue
            if rect:
                area = (hi[0] - lo[0]) * (hi[1] - lo[1])
                farea = (frame[2] - frame[0]) * (frame[3] - frame[1])
                if area >= 0.9 * farea:
                    continue          # the frame or the axes background
        if rect and filled and not stroked and color_name(s.fill) == "white":
            continue                  # legend background
        kind = "fill" if filled else "line"
        cand = Candidate(len(out), kind, sp, p, inside, rect)
        key = (_style_key(sp), p.round(2).tobytes())
        if key in seen:
            cand.duplicate_of = seen[key]
        else:
            seen[key] = cand.index
        out.append(cand)
    return out


def candidate_summary(c: Candidate, xcal: Optional[Calibration], ycal: Optional[Calibration]) -> Dict:
    s = c.sp.style
    d = {
        "index": c.index, "kind": c.kind, "n_points": int(len(c.points)),
        "stroke": color_hex(s.stroke) if c.kind == "line" or s.stroke else None,
        "stroke_family": color_name(s.stroke),
        "stroke_width_svg": _sig(c.sp.width_page, 3),
        "dash": dash_name(s.dash) if s.stroke is not None else None,
        "dasharray": list(s.dash) if s.dash else None,
    }
    if c.kind == "fill":
        d["fill"] = color_hex(s.fill)
        d["fill_family"] = color_name(s.fill)
        d["fill_opacity"] = _sig(s.fill_opacity, 3)
    lo, hi = c.points.min(axis=0), c.points.max(axis=0)
    d["bbox_svg"] = [_sig(lo[0], 6), _sig(lo[1], 6), _sig(hi[0], 6), _sig(hi[1], 6)]
    if xcal and ycal:
        xd = sorted(float(v) for v in xcal.to_data([lo[0], hi[0]]))
        yd = sorted(float(v) for v in ycal.to_data([lo[1], hi[1]]))
        d["x_range"] = [_sig(xd[0], 5), _sig(xd[1], 5)]
        d["y_range"] = [_sig(yd[0], 5), _sig(yd[1], 5)]
    if c.rectangle:
        d["rectangle"] = True
    if c.inside < 1:
        d["fraction_inside_frame"] = _sig(c.inside, 3)
    if c.duplicate_of is not None:
        d["duplicate_of"] = c.duplicate_of
    return d


def select(cands: List[Candidate], indices: Optional[Sequence[int]], color: Optional[str],
           dash: Optional[str]) -> List[Candidate]:
    out = [c for c in cands if c.duplicate_of is None] if indices is None else []
    if indices is not None:
        by = {c.index: c for c in cands}
        bad = [i for i in indices if i not in by]
        if bad:
            raise FigureError("Invalid Selection", f"no candidate with index {bad}; indices run 0..{len(cands) - 1}")
        out = [by[i] for i in indices]
    if color:
        want = color.strip().lower()
        rgb = parse_color(want) if want.startswith("#") or want.startswith("rgb") else None

        def match(c):
            col = c.sp.style.stroke if c.kind == "line" else (c.sp.style.fill or c.sp.style.stroke)
            if col is None:
                return False
            if rgb not in (None, "inherit"):
                return max(abs(a - b) for a, b in zip(col, rgb)) <= 0.12
            return color_name(col) == want or (want == "grey" and color_name(col) == "gray")
        out = [c for c in out if match(c)]
    if dash:
        want = dash.strip().lower()
        if want in ("solid", "dashed", "dotted", "dash"):
            if want == "solid":
                out = [c for c in out if not c.sp.style.dash]
            else:
                out = [c for c in out if c.sp.style.dash]
        else:
            vals = tuple(float(x) for x in _NUMS.findall(want))
            out = [c for c in out if c.sp.style.dash and len(c.sp.style.dash) == len(vals)
                   and np.allclose(c.sp.style.dash, vals, rtol=0.05, atol=0.05)]
    return out


# ------------------------------------------------------------- extraction

def axis_uncertainty(cal: Calibration, width_page: float) -> Dict:
    """Reading uncertainty from the tick fit and half the stroke width."""
    t_res = cal.residual_rms
    t_stroke = abs(cal.b) * width_page / 2.0
    t_tot = math.hypot(t_res, t_stroke)
    if cal.scale == "log":
        return {"relative_factor": _sig(10 ** t_tot, 5), "log10": _sig(t_tot, 4),
                "from_calibration_log10": _sig(t_res, 3), "from_stroke_log10": _sig(t_stroke, 3)}
    return {"absolute": _sig(t_tot, 4), "from_calibration": _sig(t_res, 3), "from_stroke": _sig(t_stroke, 3)}


def _monotone(x: np.ndarray, tol: float) -> int:
    d = np.diff(x)
    if np.all(d >= -tol):
        return 1
    if np.all(d <= tol):
        return -1
    return 0


def _band(points: np.ndarray, tol: float):
    """Split a closed boundary into lower and upper x-monotone chains, if it is a band."""
    p = points[:-1] if np.hypot(*(points[0] - points[-1])) <= tol else points
    if len(p) < 4:
        return None
    i0, i1 = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    roll = np.roll(p, -i0, axis=0)
    k = (i1 - i0) % len(p)
    a = roll[: k + 1]
    b = np.vstack([roll[k:], roll[:1]])[::-1]
    if _monotone(a[:, 0], tol) != 1 or _monotone(b[:, 0], tol) != 1:
        return None
    return a, b


def extract(c: Candidate, xcal: Calibration, ycal: Calibration, frame) -> Dict:
    tol = 1e-6 * max(1.0, float(np.ptp(c.points[:, 0])) + float(np.ptp(c.points[:, 1])))
    pts = c.points
    dropped = 0
    if frame is not None:
        m = max(c.sp.width_page, 0.0)
        ins = ((pts[:, 0] >= frame[0] - m) & (pts[:, 0] <= frame[2] + m) &
               (pts[:, 1] >= frame[1] - m) & (pts[:, 1] <= frame[3] + m))
        dropped = int((~ins).sum())
        pts = pts[ins]

    def to_data(p):
        x = xcal.to_data(p[:, 0])
        y = ycal.to_data(p[:, 1])
        return np.c_[x, y]

    d = candidate_summary(c, xcal, ycal)
    data = to_data(pts) if len(pts) else np.zeros((0, 2))
    # remove exact repeats (after the transform), keep order
    if len(data):
        _, first = np.unique(np.round(pts, 6), axis=0, return_index=True)
        dup_removed = len(pts) - len(first)
        order_keep = np.sort(first)
        pts, data = pts[order_keep], data[order_keep]
    else:
        dup_removed = 0
    xr = float(np.ptp(data[:, 0])) if len(data) else 0.0
    mono = _monotone(data[:, 0], 1e-9 * (xr or 1.0)) if len(data) > 1 else 1
    if c.kind == "line" and mono != 0:
        if mono == -1:
            data = data[::-1]
        data = data[np.argsort(data[:, 0], kind="stable")]
        order = "sorted by x (the curve is single-valued in x)"
    else:
        order = "path order (closed contour or not single-valued in x)"
    d.update({
        "order": order,
        "single_valued_in_x": bool(mono != 0),
        "points": [[_sig(float(x), 7), _sig(float(y), 7)] for x, y in data],
        "n_extracted": int(len(data)),
        "dropped_outside_frame": dropped,
        "duplicates_removed": int(dup_removed),
        "uncertainty": {"x": axis_uncertainty(xcal, c.sp.width_page),
                        "y": axis_uncertainty(ycal, c.sp.width_page)},
    })
    if c.kind == "fill":
        band = _band(c.points, tol * 10)
        if band is not None:
            lo, up = band
            dl, du = to_data(lo), to_data(up)
            if np.mean(dl[:, 1]) > np.mean(du[:, 1]):
                dl, du = du, dl
            d["band"] = {"lower": [[_sig(float(x), 7), _sig(float(y), 7)] for x, y in dl],
                         "upper": [[_sig(float(x), 7), _sig(float(y), 7)] for x, y in du]}
    return d
