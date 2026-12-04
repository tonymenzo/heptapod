"""
# digitize_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

DigitizeFigure: read limit curves out of a vector figure (PDF, EPS/PS, SVG).

A figure from an arXiv source is usually vector graphics, so a curve is a
list of coordinates in the file, not pixels. Reading those coordinates and
mapping them through the axis ticks gives the plotted numbers to the
precision they were drawn with, which reading a PNG by eye does not.
"""

import json
import os
import tarfile
from typing import List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from ..provenance import attach, file_entry, record_call, sha256_file

SCHEMA_VERSION = "digitize-1.0"
MAX_LISTED = 40          # candidates listed in the reply; all are in the file
MAX_INLINE_POINTS = 120  # points returned in the reply; all are in the file


def _arxiv_source_for(fig_abs: str, fig_sha: str):
    """(source_id, member) when the figure is a file of an e-print ArxivSource fetched.

    Trusted only when the same bytes are a member of the recorded e-print
    tarball, so a figure edited after extraction is not attributed."""
    d = os.path.dirname(fig_abs)
    for _ in range(5):
        meta_path = os.path.join(d, "retrieval.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                return None, None
            sid = meta.get("source_id")
            ep = meta.get("eprint") or {}
            tar_name = os.path.basename(ep.get("path") or "")
            tar_path = os.path.join(d, tar_name) if tar_name else None
            if not sid or not tar_path or not os.path.isfile(tar_path):
                return None, None
            import hashlib
            try:
                with tarfile.open(tar_path) as tf:
                    for m in tf.getmembers():
                        if not m.isfile() or os.path.basename(m.name) != os.path.basename(fig_abs):
                            continue
                        data = tf.extractfile(m).read()
                        if hashlib.sha256(data).hexdigest() == fig_sha:
                            return sid, m.name
            except (tarfile.TarError, OSError):
                return None, None
            return None, None
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None, None


class DigitizeFigureTool(BaseTool):
    """
    Read curves and filled regions out of a vector figure.

    Call it once without a selection to calibrate the axes and list the
    candidate curves; call it again with ``curves`` (indices), ``color`` or
    ``dash`` to extract the chosen ones as data points. The full result goes
    to a JSON file in the sandbox, with an overlay PNG to check the reading.
    """

    # --------------------------- Runtime fields --------------------------- #
    figure_path: str = RuntimeField(
        description=(
            "Relative path, inside base_directory, to the figure: a PDF or EPS/PS "
            "from an arXiv source (e.g. 'papers/1202.1313v2/source/fig04a.eps'), "
            "or an SVG. A raster image (PNG, JPEG, or a PDF that only embeds one) "
            "is refused."
        )
    )
    page: int = RuntimeField(default=1, description="1-based page of a multi-page PDF/PS. Default 1.")
    curves: Optional[List[int]] = RuntimeField(
        default=None,
        description=(
            "Candidate indices to extract, from the 'candidates' list of a previous "
            "call. Omit, with no color or dash either, to list candidates only."
        ),
    )
    color: Optional[str] = RuntimeField(
        default=None,
        description=(
            "Extract candidates of this colour: '#rrggbb' (matched within 12% per "
            "channel) or a family name (red, orange, yellow, green, cyan, blue, "
            "purple, magenta, black, gray). Combined with curves and dash by AND."
        ),
    )
    dash: Optional[str] = RuntimeField(
        default=None,
        description=(
            "Extract candidates with this line style: 'solid', 'dashed' (any dash "
            "pattern) or an exact dash array such as '3.7 1.6'."
        ),
    )
    x_ticks: Optional[List[List[float]]] = RuntimeField(
        default=None,
        description=(
            "Manual x calibration, overriding the automatic one: [[svg_x, value], "
            "...] with at least two ticks. svg_x is in the page coordinates the "
            "result reports (points, origin top-left), e.g. a tick's 'svg' value."
        ),
    )
    y_ticks: Optional[List[List[float]]] = RuntimeField(
        default=None,
        description="Manual y calibration: [[svg_y, value], ...], at least two ticks; svg_y grows downward.",
    )
    x_scale: Optional[str] = RuntimeField(
        default=None,
        description="Force the x scale, 'linear' or 'log'; otherwise chosen by the better tick fit.",
    )
    y_scale: Optional[str] = RuntimeField(
        default=None,
        description="Force the y scale, 'linear' or 'log'; otherwise chosen by the better tick fit.",
    )
    region: Optional[List[float]] = RuntimeField(
        default=None,
        description=(
            "Restrict the reading to one panel of a multi-panel figure: [x0, y0, "
            "x1, y1] in page coordinates (points, origin top-left, y down). Tick "
            "labels and curves outside it are ignored."
        ),
    )
    output_path: Optional[str] = RuntimeField(
        default=None,
        description=(
            "Relative path for the JSON result. Default "
            "'figures/digitized/<figure name, dots as dashes>-p<page>.json'; the SVG rendering and "
            "the overlay PNG land beside it."
        ),
    )
    # ---------------------------------------------------------------------- #

    # ---------------------------- State fields ---------------------------- #
    base_directory: str = StateField(default=".", description="Base directory for safe paths")
    # ---------------------------------------------------------------------- #

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = "DigitizeFigure"
        self.description = (
            "Read limit curves out of a vector figure (PDF or EPS/PS from an arXiv "
            "source, or SVG). Calibrates the axes from the tick marks and labels "
            "(linear or log, with the fit residual), lists the candidate curves and "
            "filled regions with colour, width, dash and data range, and extracts "
            "the chosen ones as data points with a reading uncertainty per axis. "
            "Writes a JSON file (figure sha256, calibration, points) and an overlay "
            "PNG. Call first without a selection to see the candidates; give "
            "x_ticks/y_ticks to override a calibration that fails. Refuses raster "
            "figures. Prefer HEPData when the paper has a record."
        )

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.exists(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _safe_path(self, rel: str) -> Optional[str]:
        full = os.path.abspath(os.path.join(self.base_directory, rel))
        base = self.base_directory.rstrip(os.sep) + os.sep
        return full if (full + os.sep).startswith(base) else None

    # ------------------------------------------------------------------ run
    def _run(self) -> str:
        try:
            import numpy as np  # noqa: F401
            from . import vector_figure as vf
        except ImportError as e:
            return self.format_error(
                error="Missing Dependency", reason=str(e),
                suggestion="Install the figures bundle: tb install heptapod --bundle figures")

        src = self._safe_path(self.figure_path or "")
        if not src:
            return self.format_error(error="Access Denied", reason="figure_path escapes base_directory",
                                     suggestion="Use a relative path inside base_directory")
        if not os.path.isfile(src):
            return self.format_error(error="File Not Found", reason="figure file not found",
                                     context=f"path={self.figure_path}",
                                     suggestion="Give the figure's path relative to base_directory")
        page = int(self.page or 1)
        for name, val in (("x_scale", self.x_scale), ("y_scale", self.y_scale)):
            if val not in (None, "linear", "log"):
                return self.format_error(error="Invalid Argument", reason=f"{name} must be 'linear' or 'log'",
                                         context=f"{name}={val!r}")
        if self.region is not None and len(self.region) != 4:
            return self.format_error(error="Invalid Argument", reason="region must be [x0, y0, x1, y1]")

        stem = os.path.basename(src).replace(".", "-")
        rel_out = self.output_path or os.path.join("figures", "digitized", f"{stem}-p{page}.json")
        dst = self._safe_path(rel_out)
        if not dst:
            return self.format_error(error="Access Denied", reason="output_path escapes base_directory",
                                     suggestion="Use a relative path inside base_directory")
        workdir = os.path.dirname(dst)

        fmt = vf.sniff_format(src)
        if fmt not in ("pdf", "ps", "svg"):
            kind = fmt if fmt != "unknown" else "not a PDF, PostScript or SVG file"
            return self.format_error(
                error="Raster Figure" if fmt != "unknown" else "Unsupported Figure",
                reason=(f"the figure is a raster image ({kind}); its curves are pixels, and a reading "
                        "would need manual calibration against the axes, which this tool does not do"
                        if fmt != "unknown" else f"the file is {kind}"),
                context=f"path={self.figure_path}",
                suggestion=("Look for the vector original (PDF/EPS in the arXiv source via ArxivSource) "
                            "or a HEPData record; quote any reading from the raster as approximate"))
        try:
            svg_path, pdf_path, binaries = vf.convert_to_svg(src, fmt, page, workdir)
            parsed = vf.parse_svg(svg_path)
            words = vf.read_words(pdf_path, 1) if pdf_path else list(parsed.words)
            result = self._digitize(vf, parsed, words, fmt)
        except vf.FigureError as e:
            return self.format_error(error=e.kind, reason=e.reason, context=f"path={self.figure_path}",
                                     suggestion=e.suggestion)
        if isinstance(result, str):
            return result

        base = os.path.realpath(self.base_directory)
        fig_sha = sha256_file(src)
        source_id, member = _arxiv_source_for(os.path.realpath(src), fig_sha)
        overlay = self._overlay(vf, result.pop("_draw"), pdf_path, 1, dst)
        rel = lambda p: os.path.relpath(os.path.realpath(p), base) if p else None  # noqa: E731
        doc = {
            "schema": SCHEMA_VERSION,
            "source": {"path": rel(src), "sha256": fig_sha, "format": fmt, "page": page,
                       "source_id": source_id, "eprint_member": member},
            "svg_path": rel(svg_path) if fmt != "svg" else None,
            "converters": {k: v for k, v in binaries.items()},
            **result,
            "overlay_path": rel(overlay),
        }
        try:
            os.makedirs(workdir, exist_ok=True)
            with open(dst, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=1)
        except OSError as e:
            return self.format_error(error="Write Error", reason=str(e), context=f"path={rel_out}")

        reply = {"status": "ok", "output_path": rel(dst), **{k: doc[k] for k in ("source", "overlay_path")}}
        reply.update({k: doc[k] for k in ("page_size", "region", "frame", "calibration", "raster_images")})
        cands = doc["candidates"]
        reply["n_candidates"] = len(cands)
        reply["candidates"] = cands[:MAX_LISTED]
        if len(cands) > MAX_LISTED:
            reply["candidates_omitted"] = len(cands) - MAX_LISTED
        if doc["curves"] is not None:
            total = sum(c["n_extracted"] for c in doc["curves"])
            reply["curves"] = []
            for c in doc["curves"]:
                c2 = {k: v for k, v in c.items() if k not in ("points", "band")}
                if total <= MAX_INLINE_POINTS:
                    c2["points"] = c["points"]
                    if "band" in c:
                        c2["band"] = c["band"]
                else:
                    c2["points_head"] = c["points"][:3]
                    c2["points_tail"] = c["points"][-3:]
                reply["curves"].append(c2)
            if total > MAX_INLINE_POINTS:
                reply["points_note"] = f"{total} points in all; every point is in output_path under curves[].points"
        reply["check"] = doc["check"]
        reply["next"] = doc["next"]

        request = {"figure_path": self.figure_path, "page": page, "curves": self.curves, "color": self.color,
                   "dash": self.dash, "x_ticks": self.x_ticks, "y_ticks": self.y_ticks,
                   "x_scale": self.x_scale, "y_scale": self.y_scale, "region": self.region,
                   "output_path": self.output_path}
        files = [file_entry(base, src, fig_sha), file_entry(base, dst)]
        prov = record_call(base, "DigitizeFigure", request, doc,
                           api={"name": "heptapod vector_figure", "version": SCHEMA_VERSION},
                           source_ids=[source_id], files=files)
        return attach(reply, prov)

    # ------------------------------------------------------------- digitize
    def _digitize(self, vf, parsed, words, fmt):
        import math
        W, H = parsed.width, parsed.height
        region = [float(v) for v in self.region] if self.region else None
        subpaths = parsed.subpaths
        n_vector = sum(1 for s in subpaths if len(s.points) >= 2)
        img_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in parsed.images)
        if parsed.images and (n_vector < 15 or img_area >= 0.5 * W * H and n_vector < 40):
            return self.format_error(
                error="Raster Figure",
                reason=("the figure is a raster image inside a "
                        f"{ {'pdf': 'PDF', 'ps': 'EPS/PS'}.get(fmt, 'SVG') } ({len(parsed.images)} embedded image(s), "
                        f"{n_vector} vector path(s)); its curves are pixels, and a reading would need manual "
                        "calibration against the axes, which this tool does not do"),
                context=f"path={self.figure_path}",
                suggestion="Look for a vector version of the figure or a HEPData record; quote any reading "
                           "from the image as approximate")
        if region:
            def inside(w):
                cx, cy = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
                return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]
            words = [w for w in words if inside(w)]

            def sp_in(s):
                lo, hi = s.points.min(axis=0), s.points.max(axis=0)
                return (hi[0] >= region[0] and lo[0] <= region[2] and hi[1] >= region[1] and lo[1] <= region[3])
            sub_cal = [s for s in subpaths if sp_in(s)]
        else:
            sub_cal = subpaths
        segs = vf.axis_segments(sub_cal)
        labels = vf.make_labels(words)

        cal = {}
        auto = {}
        problems = []
        diagnostics = {}
        for axis, manual, scale in (("x", self.x_ticks, self.x_scale), ("y", self.y_ticks, self.y_scale)):
            auto[axis] = vf.calibrate_axis(axis, labels, segs, W, H, scale)
            if manual:
                cal[axis] = vf.manual_axis(axis, manual, scale)
            else:
                cal[axis] = auto[axis]
                if cal[axis] is None:
                    why = ("no tick label text was found (the figure's text may be drawn as outlines)"
                           if not words else
                           f"no {'row' if axis == 'x' else 'column'} of two or more numeric tick labels "
                           "fitted a linear or log map")
                    problems.append(f"{axis} axis: {why}")
                    diagnostics[axis] = self._diagnose(vf, axis, labels, segs, W, H)
        multipliers = vf.make_multipliers(words)
        for axis in ("x", "y"):
            if cal[axis] is not None:
                found = vf.axis_multiplier(auto[axis] or cal[axis], multipliers)
                vf.apply_multiplier(cal[axis], found)
        xcal, ycal = cal["x"], cal["y"]
        # the frame is found from the tick marks the automatic reading snapped to
        frame, frame_src = vf.find_frame(auto["x"], auto["y"], segs, W, H)
        if frame is None and region:
            frame, frame_src = tuple(region), "region"

        tol = 1e-4 * math.hypot(W, H)
        merged = vf.merge_subpaths(subpaths, tol)
        cands = vf.candidates(merged, frame, W, H, region)
        summaries = [vf.candidate_summary(c, xcal, ycal) for c in cands]

        want = self.curves is not None or bool(self.color) or bool(self.dash)
        curves = None
        chosen = []
        if want:
            if xcal is None or ycal is None:
                return self.format_error(
                    error="Calibration Failed", reason="; ".join(problems),
                    context=f"path={self.figure_path}; {len(cands)} candidate curve(s) found",
                    suggestion=("Pass x_ticks/y_ticks as [[svg_coord, value], ...] (two or more per axis), "
                                "reading tick positions from the SVG or the overlay of a call without a "
                                "selection, and x_scale/y_scale if an axis is logarithmic"))
            chosen = vf.select(cands, self.curves, self.color, self.dash)
            if not chosen:
                return self.format_error(
                    error="No Curve Selected",
                    reason="no candidate matches the selection",
                    context=f"curves={self.curves}, color={self.color!r}, dash={self.dash!r}; "
                            f"{len(cands)} candidates",
                    suggestion="Call without a selection to list candidates with their colour and dash")
            curves = [vf.extract(c, xcal, ycal, frame) for c in chosen]

        calib = {
            "x": xcal.as_dict() if xcal else None,
            "y": ycal.as_dict() if ycal else None,
        }
        if problems:
            calib["problems"] = problems
            calib["diagnostics"] = diagnostics
        check = (
            "Compare one extracted point with a number the paper states in its text or a table "
            "(QuoteSource), e.g. the limit at a quoted mass, and look at the overlay PNG: the "
            "red curve must lie on the drawn one and the green tick lines on labelled tick marks. A "
            "difference larger than the reading uncertainty means a wrong calibration or curve. The "
            "points are the plotted curve, as drawn (smoothing, binning and clipping included), not "
            "the collaboration's numbers.")
        notes = []
        for ax in (xcal, ycal):
            if ax and any(not t.snapped for t in ax.ticks) and ax.source == "automatic":
                notes.append(f"{ax.axis} axis: some ticks are placed at the label centre (no tick mark found); "
                             "check them on the overlay")
            if ax and any("several panels" in n for n in ax.notes) and not region:
                notes.append(f"{ax.axis} axis: several label rows/columns qualify; for a multi-panel figure "
                             "pass region=[x0, y0, x1, y1] around one panel (see the overlay)")
            if ax and ax.ambiguous_scale:
                notes.append(f"{ax.axis} axis: scale chosen from two ticks only; confirm it")
            notes += [f"{ax.axis} axis: {n}" for n in (ax.notes if ax else []) if "multiplier" in n]
        if want:
            nxt = "Points are in output_path under curves[].points as [x, y]."
        elif xcal and ycal:
            nxt = ("Choose candidates by index (curves=[...]), colour (color='red') or dash "
                   "(dash='dashed') and call again to extract them.")
        else:
            nxt = ("Calibration failed; pass x_ticks/y_ticks ([[svg_coord, value], ...]) and call again. "
                   "Candidate bbox_svg values and the overlay show the page coordinates.")
        return {
            "page_size": [round(W, 3), round(H, 3)],
            "region": region,
            "frame": ({"svg": [round(v, 4) for v in frame], "from": frame_src,
                       "x_range": sorted(float(v) for v in xcal.to_data([frame[0], frame[2]])) if xcal else None,
                       "y_range": sorted(float(v) for v in ycal.to_data([frame[1], frame[3]])) if ycal else None}
                      if frame else None),
            "calibration": calib,
            "raster_images": len(parsed.images),
            "candidates": summaries,
            "curves": curves,
            "notes": notes,
            "check": check + (" " + " ".join(notes) if notes else ""),
            "next": nxt,
            "_draw": {"cands": cands, "chosen": [c.index for c in chosen], "xcal": xcal, "ycal": ycal,
                      "frame": frame, "W": W, "H": H},
        }

    @staticmethod
    def _diagnose(vf, axis, labels, segs, W, H):
        """What a manual calibration needs: the numeric labels and the tick
        marks on the most populated axis line, in page coordinates."""
        vertical = axis == "x"
        marks = [s for s in segs if s.vertical == vertical and 0 < s.hi - s.lo <= 0.06 * (H if vertical else W)]
        count = {}
        for s in marks:
            for e in {round(s.lo * 2) / 2, round(s.hi * 2) / 2}:
                count[e] = count.get(e, 0) + 1
        line = []
        if count:
            end = max(count.items(), key=lambda kv: kv[1])[0]
            on = sorted({(round(s.pos, 3), round(s.hi - s.lo, 2)) for s in marks
                         if min(abs(s.lo - end), abs(s.hi - end)) <= 0.5})
            line = [{"svg": p, "length": ln} for p, ln in on][:60]
        labs = [{"text": l.text, "value": l.values[0],
                 "svg": round(l.ax if vertical else l.ay, 3)} for l in labels][:60]
        return {"tick_marks_on_busiest_axis_line": line, "numeric_labels": labs,
                "hint": ("pair tick marks with the values they stand for as "
                         f"{axis}_ticks=[[svg, value], ...]; the longest marks are the labelled ones")}

    # -------------------------------------------------------------- overlay
    def _overlay(self, vf, draw, pdf_path, page, dst) -> Optional[str]:
        """A PNG of the page with the candidates, the chosen curves and the ticks
        drawn over it. Skipped (None) when matplotlib is not installed."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return None
        import subprocess
        import tempfile
        W, H = draw["W"], draw["H"]
        png = os.path.splitext(dst)[0] + ".overlay.png"
        try:
            fig, ax = plt.subplots(figsize=(8, 8 * H / W if W else 6), dpi=110)
            bg = None
            cairo = vf.find_binary("pdftocairo")
            if pdf_path and cairo:
                with tempfile.TemporaryDirectory() as td:
                    base = os.path.join(td, "page")
                    subprocess.run([cairo, "-png", "-r", "110", "-singlefile", "-f", str(page), "-l", str(page),
                                    pdf_path, base], capture_output=True, timeout=60, check=False)
                    if os.path.exists(base + ".png"):
                        bg = plt.imread(base + ".png")
            if bg is not None:
                ax.imshow(bg, extent=[0, W, H, 0], alpha=0.35)
            chosen = set(draw["chosen"])
            for c in draw["cands"]:
                p = c.points
                if c.index in chosen:
                    ax.plot(p[:, 0], p[:, 1], "-", color="#d62728", lw=1.6, marker=".", ms=2.5)
                else:
                    ax.plot(p[:, 0], p[:, 1], "-", color="#1f77b4", lw=0.6, alpha=0.7)
                k = int(len(p) // 2)
                ax.annotate(str(c.index), p[k], fontsize=6, color="#d62728" if c.index in chosen else "#1f77b4")
            for cal, axis in ((draw["xcal"], "x"), (draw["ycal"], "y")):
                if cal is None:
                    continue
                for t in cal.ticks:
                    if axis == "x":
                        ax.axvline(t.coord, color="#2ca02c", lw=0.4, ls=":")
                    else:
                        ax.axhline(t.coord, color="#2ca02c", lw=0.4, ls=":")
            if draw["frame"]:
                x0, y0, x1, y1 = draw["frame"]
                ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#ff7f0e", lw=0.8)
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)
            ax.set_aspect("equal")
            ax.set_title("DigitizeFigure: candidates (blue, by index), chosen (red), ticks (green), frame (orange)",
                         fontsize=7)
            ax.tick_params(labelsize=6)
            fig.tight_layout()
            fig.savefig(png)
            plt.close(fig)
            return png
        except Exception:
            try:
                plt.close("all")
            except Exception:
                pass
            return None
