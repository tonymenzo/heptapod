"""
# test_digitize_figure.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

DigitizeFigure on synthetic matplotlib figures whose data are known: linear
and log axes, two styles of curve, a dashed curve, a filled band and a closed
contour, saved as PDF and EPS; a raster refusal; a manual calibration.
"""

import json
import os

import numpy as np
import pytest

from tools.figures import DigitizeFigureTool
from tools.figures.vector_figure import calibrate_axis, find_binary, make_labels

try:
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # the figure-making tests skip; the parsing tests still run
    mpl = plt = None

needs_mpl = pytest.mark.skipif(mpl is None, reason="matplotlib makes the synthetic figures")
needs_poppler = pytest.mark.skipif(mpl is None or find_binary("pdftocairo") is None
                                   or find_binary("pdftotext") is None,
                                   reason="needs matplotlib and poppler (pdftocairo, pdftotext)")
needs_gs = pytest.mark.skipif(find_binary("gs") is None, reason="ghostscript not installed")

X = np.linspace(0.5, 9.5, 37)
LIN_RED = 0.8 + 0.5 * X - 0.03 * X ** 2
LIN_BLACK = 4.0 - 0.3 * X
BAND_LO, BAND_HI = 1.0 + 0.1 * X, 2.0 + 0.15 * X
T = np.linspace(0, 2 * np.pi, 49)
ELL_X, ELL_Y = 6.0 + 1.5 * np.cos(T), 4.0 + 0.8 * np.sin(T)

LOG_RED = 1e-3 * X ** 2
LOG_BLUE = 2e-2 * np.sqrt(X)


def _linear_figure(path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.fill_between(X, BAND_LO, BAND_HI, color="yellow", alpha=0.5, lw=0)
    ax.plot(X, LIN_RED, color="red", lw=1.5)
    ax.plot(X, LIN_BLACK, color="black", ls="--", lw=1.0)
    ax.plot(ELL_X, ELL_Y, color="green", lw=1.0)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_xlabel("m [GeV]")
    ax.set_ylabel("limit")
    fig.savefig(path)
    plt.close(fig)


def _log_figure(path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(X, LOG_RED, color="red", lw=1.5)
    ax.plot(X, LOG_BLUE, color="blue", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_xlim(0, 10)
    ax.set_ylim(1e-4, 1)
    fig.savefig(path)
    plt.close(fig)


def _run(base, **kw):
    out = DigitizeFigureTool(base_directory=str(base)).execute(**kw)
    try:
        return json.loads(out)
    except ValueError:
        return out


def _by_style(cands, stroke=None, dash=None, kind="line"):
    hits = [c for c in cands if c["kind"] == kind and (stroke is None or c.get("stroke") == stroke
                                                      or c.get("fill") == stroke)
            and (dash is None or c.get("dash") == dash)]
    assert hits, (stroke, dash, kind, cands)
    return hits[0]


def _within(points, xs, ys, unc, log_y=False):
    """The extracted points span the data and lie on it within the uncertainty.

    matplotlib drops collinear vertices, so points are compared with the data
    interpolated at their x rather than vertex by vertex."""
    p = np.asarray(points)
    assert len(p) >= 2
    ux = unc["x"]["absolute"]
    assert abs(p[0, 0] - xs[0]) <= ux and abs(p[-1, 0] - xs[-1]) <= ux
    assert np.all(np.diff(p[:, 0]) >= 0)
    if log_y:
        lf = np.log10(unc["y"]["relative_factor"])
        ref = np.interp(p[:, 0], xs, np.log10(ys))
        slope = np.abs(np.gradient(np.log10(ys), xs)).max()
        dev = np.abs(np.log10(p[:, 1]) - ref)
        assert np.all(dev <= lf + slope * ux), dev.max()
    else:
        ref = np.interp(p[:, 0], xs, ys)
        slope = np.abs(np.gradient(ys, xs)).max()
        dev = np.abs(p[:, 1] - ref)
        # interpolating the known vertices linearly bounds a curve's sagitta too
        sag = np.abs(np.diff(ys, 2)).max() / 4 if len(ys) > 2 else 0.0
        assert np.all(dev <= unc["y"]["absolute"] + slope * ux + sag), dev.max()
    if not log_y and len(p) < len(xs):
        assert np.ptp(np.diff(ys, 2)) < 1e-9 or len(p) >= 0.8 * len(xs)


@needs_poppler
@pytest.mark.parametrize("ext", ["pdf", pytest.param("eps", marks=needs_gs)])
def test_linear_axes_curves_band_contour(tmp_path, ext):
    _linear_figure(tmp_path / f"lin.{ext}")
    listing = _run(tmp_path, figure_path=f"lin.{ext}")
    assert isinstance(listing, dict), listing
    cx, cy = listing["calibration"]["x"], listing["calibration"]["y"]
    assert (cx["scale"], cy["scale"]) == ("linear", "linear")
    assert cx["source"] == "automatic" and len(cx["ticks_used"]) >= 5
    assert all(t["from"] == "tick mark" for t in cx["ticks_used"] + cy["ticks_used"])
    assert cx["residual_rms"] < 1e-3 and cy["residual_rms"] < 1e-3
    assert listing["curves"] is None if "curves" in listing else True
    cands = listing["candidates"]

    red = _by_style(cands, "#ff0000", "solid")
    black = _by_style(cands, "#000000", "dashed")
    green = _by_style(cands, "#008000")
    res = _run(tmp_path, figure_path=f"lin.{ext}", curves=[red["index"], black["index"], green["index"]])
    assert isinstance(res, dict), res
    doc = json.loads((tmp_path / res["output_path"]).read_text())
    curves = {c["index"]: c for c in doc["curves"]}
    r, b, g = curves[red["index"]], curves[black["index"]], curves[green["index"]]
    assert r["single_valued_in_x"] and b["single_valued_in_x"]
    _within(r["points"], X, LIN_RED, r["uncertainty"])
    _within(b["points"], X, LIN_BLACK, b["uncertainty"])
    # the closed contour keeps path order and lies on the ellipse
    assert not g["single_valued_in_x"]
    gp = np.asarray(g["points"])
    rad = ((gp[:, 0] - 6.0) / 1.5) ** 2 + ((gp[:, 1] - 4.0) / 0.8) ** 2
    assert np.all(np.abs(rad - 1) < 0.01)
    ang = np.unwrap(np.arctan2((gp[:, 1] - 4.0) / 0.8, (gp[:, 0] - 6.0) / 1.5))
    assert np.all(np.diff(ang) > 0)   # traversed in drawing order

    # dashed selection alone picks the black curve
    dashed = _run(tmp_path, figure_path=f"lin.{ext}", dash="dashed")
    assert [c["index"] for c in dashed["curves"]] == [black["index"]]

    # the filled band is listed as a fill and split into its two edges
    band = _by_style(cands, "#ffff00", kind="fill")
    fb = _run(tmp_path, figure_path=f"lin.{ext}", curves=[band["index"]])
    bdoc = json.loads((tmp_path / fb["output_path"]).read_text())["curves"][0]
    lo, hi = np.asarray(bdoc["band"]["lower"]), np.asarray(bdoc["band"]["upper"])
    uy = bdoc["uncertainty"]["y"]["absolute"]
    assert np.allclose(np.interp(X, lo[:, 0], lo[:, 1]), BAND_LO, atol=uy)
    assert np.allclose(np.interp(X, hi[:, 0], hi[:, 1]), BAND_HI, atol=uy)

    assert doc["source"]["sha256"] and doc["source"]["format"] == ("pdf" if ext == "pdf" else "ps")
    assert "check" in doc and "QuoteSource" in doc["check"]
    assert res["provenance"]["tool"] == "DigitizeFigure"


@needs_poppler
@pytest.mark.parametrize("ext", ["pdf", pytest.param("eps", marks=needs_gs)])
def test_log_axis(tmp_path, ext):
    _log_figure(tmp_path / f"log.{ext}")
    res = _run(tmp_path, figure_path=f"log.{ext}", color="red")
    assert isinstance(res, dict), res
    cal = res["calibration"]
    assert cal["x"]["scale"] == "linear" and cal["y"]["scale"] == "log"
    assert [t["value"] for t in cal["y"]["ticks_used"]] == [1.0, 0.1, 0.01, 0.001, 0.0001]
    doc = json.loads((tmp_path / res["output_path"]).read_text())
    (c,) = doc["curves"]
    assert c["stroke"] == "#ff0000"
    assert "relative_factor" in c["uncertainty"]["y"]
    assert 1 < c["uncertainty"]["y"]["relative_factor"] < 1.05
    _within(c["points"], X, LOG_RED, c["uncertainty"], log_y=True)

    blue = _run(tmp_path, figure_path=f"log.{ext}", color="blue", dash="dashed")
    (bc,) = json.loads((tmp_path / blue["output_path"]).read_text())["curves"]
    _within(bc["points"], X, LOG_BLUE, bc["uncertainty"], log_y=True)


@needs_poppler
def test_raster_refused(tmp_path):
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(X, LIN_RED)
    fig.savefig(tmp_path / "fig.png")
    plt.close(fig)
    out = _run(tmp_path, figure_path="fig.png")
    assert isinstance(out, str) and "Raster Figure" in out and "manual calibration" in out

    # a PDF that only wraps an image
    fig = plt.figure(figsize=(3, 2))
    fig.figimage(np.random.default_rng(1).random((120, 180)))
    fig.savefig(tmp_path / "wrapped.pdf")
    plt.close(fig)
    out = _run(tmp_path, figure_path="wrapped.pdf")
    assert isinstance(out, str) and "Raster Figure" in out and "raster image inside a PDF" in out


@needs_mpl
def test_manual_calibration_svg(tmp_path):
    """An SVG with its text as outlines has no tick labels to read: automatic
    calibration fails, and explicit ticks put the curve back on its data."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(X, LOG_RED, color="red", lw=1.5)
    ax.set_yscale("log")
    ax.set_xlim(0, 10)
    ax.set_ylim(1e-4, 1)
    with mpl.rc_context({"svg.fonttype": "path"}):
        fig.savefig(tmp_path / "fig.svg", dpi=72)
    H = fig.get_size_inches()[1] * 72

    def svg(xd, yd):
        px, py = ax.transData.transform((xd, yd))
        return px * 72 / fig.dpi, H - py * 72 / fig.dpi
    plt.close(fig)

    listing = _run(tmp_path, figure_path="fig.svg")
    assert listing["calibration"]["x"] is None and listing["calibration"]["problems"]
    failed = _run(tmp_path, figure_path="fig.svg", color="red")
    assert isinstance(failed, str) and "Calibration Failed" in failed and "x_ticks" in failed

    x_ticks = [[svg(0, 1e-2)[0], 0.0], [svg(10, 1e-2)[0], 10.0]]
    y_ticks = [[svg(1, 1e-4)[1], 1e-4], [svg(1, 1.0)[1], 1.0]]
    res = _run(tmp_path, figure_path="fig.svg", color="red", x_ticks=x_ticks, y_ticks=y_ticks, y_scale="log")
    assert isinstance(res, dict), res
    assert res["calibration"]["x"]["source"] == "manual" and res["calibration"]["y"]["scale"] == "log"
    (c,) = json.loads((tmp_path / res["output_path"]).read_text())["curves"]
    _within(c["points"], X, LOG_RED, c["uncertainty"], log_y=True)


@needs_poppler
def test_manual_override_beats_automatic(tmp_path):
    _linear_figure(tmp_path / "lin.pdf")
    auto = _run(tmp_path, figure_path="lin.pdf")
    ticks = auto["calibration"]["x"]["ticks_used"]
    # relabel the x axis in MeV by hand: the same marks, values x1000
    x_ticks = [[t["svg"], t["value"] * 1000] for t in ticks[:2]]
    red = _by_style(auto["candidates"], "#ff0000", "solid")
    res = _run(tmp_path, figure_path="lin.pdf", curves=[red["index"]], x_ticks=x_ticks)
    assert res["calibration"]["x"]["source"] == "manual"
    assert res["calibration"]["y"]["source"] == "automatic"
    p = np.asarray(json.loads((tmp_path / res["output_path"]).read_text())["curves"][0]["points"])
    assert np.allclose(p[:, 0], X * 1000, atol=1.0)


def test_tick_labels_join_raised_exponent():
    words = [
        {"text": "10", "x0": 37.5, "y0": 257.6, "x1": 61.1, "y1": 277.5},   # ROOT: '10' and '-9'
        {"text": "-9", "x0": 60.3, "y0": 252.6, "x1": 73.3, "y1": 266.4},
        {"text": "10", "x0": 14.0, "y0": 79.2, "x1": 26.7, "y1": 98.1},     # matplotlib: '10' '−' '1'
        {"text": "−", "x0": 26.8, "y0": 79.2, "x1": 32.7, "y1": 92.9},
        {"text": "1", "x0": 32.7, "y0": 79.6, "x1": 37.1, "y1": 92.8},
        {"text": "2.5", "x0": 436.5, "y0": 334.1, "x1": 465.9, "y1": 354.0},
    ]
    vals = sorted(v for lab in make_labels(words) for v in lab.values[:1])
    assert vals == pytest.approx([1e-9, 0.1, 2.5])


# Tick labels of a LEP figure (hep-ex/0306033 Fig. 10a, PostScript): each exponent sits almost wholly above its '10'.
LEP_WORDS = [
    {"text": "1", "x0": 63.875, "y0": 77.0325, "x1": 77.0, "y1": 100.6575},
    {"text": "10", "x0": 42.0, "y0": 274.7825, "x1": 68.25, "y1": 298.4075},
    {"text": "10", "x0": 42.0, "y0": 472.5325, "x1": 68.25, "y1": 496.1575},
    {"text": "-1", "x0": 77.507, "y0": 256.676, "x1": 95.0, "y1": 275.576},
    {"text": "-2", "x0": 77.507, "y0": 454.426, "x1": 95.0, "y1": 473.326},
    {"text": "20", "x0": 115.625, "y0": 487.5325, "x1": 141.875, "y1": 511.1575},
]


def test_an_exponent_set_above_its_base_is_joined():
    labs = {lab.text: lab.values[0] for lab in make_labels(LEP_WORDS)}
    assert labs == {"1": 1.0, "10^-1": pytest.approx(0.1), "10^-2": pytest.approx(0.01), "20": 20.0}


def test_two_ticks_reading_the_same_value_are_reported():
    words = [w for w in LEP_WORDS if w["text"] not in ("-1", "-2", "20")]     # the exponents lost
    cal = calibrate_axis("y", make_labels(words), [], 567.0, 567.0)
    assert cal is not None
    assert any("read the same value" in n and "y_ticks" in n for n in cal.notes)
    full = calibrate_axis("y", make_labels(LEP_WORDS), [], 567.0, 567.0)
    assert full.scale == "log" and not any("same value" in n for n in full.notes)


def test_missing_figure_and_bad_scale(tmp_path):
    out = _run(tmp_path, figure_path="nope.pdf")
    assert isinstance(out, str) and "File Not Found" in out
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4\n")
    out = _run(tmp_path, figure_path="a.pdf", y_scale="logarithmic")
    assert isinstance(out, str) and "Invalid Argument" in out


# ------------------------------------------------------------ axis multipliers

def test_a_multiplier_is_read_from_its_base_and_raised_exponent():
    from tools.figures.vector_figure import make_multipliers

    words = [  # ROOT's '×10' with a raised '−3' to the right of the top y tick label
        {"text": "0.7", "x0": 40.0, "y0": 30.0, "x1": 52.0, "y1": 38.0},
        {"text": "×", "x0": 60.0, "y0": 20.0, "x1": 65.0, "y1": 28.0},
        {"text": "10", "x0": 66.0, "y0": 20.0, "x1": 75.0, "y1": 28.0},
        {"text": "−3", "x0": 76.0, "y0": 17.0, "x1": 82.0, "y1": 23.0},
    ]
    found = make_multipliers(words)
    assert [m.values[0] for m in found] == [1e-3]
    assert [lab.text for lab in make_labels(words)] == ["0.7"]   # the multiplier is not a tick label


def test_a_multiplier_scales_a_linear_axis_and_says_so():
    from tools.figures.vector_figure import Calibration, Label, Tick, apply_multiplier, axis_multiplier

    cal = Calibration("y", "linear", 1.0, -0.01, [Tick(100.0, 0.0, "0", True), Tick(0.0, 1.0, "1", True)], [],
                      0.0, 0.0, "automatic", label_box=(40.0, 0.0, 52.0, 104.0, 8.0))
    above = Label("×10^−3", [1e-3], 60.0, -15.0, 82.0, -7.0, 71.0, -11.0, 8.0)
    far = Label("×10^−3", [1e-3], 300.0, 400.0, 322.0, 408.0, 311.0, 404.0, 8.0)
    found = axis_multiplier(cal, [above, far])
    assert found == [above]
    apply_multiplier(cal, found)
    assert np.isclose(float(cal.to_data(0.0)), 1e-3) and np.isclose(float(cal.to_data(100.0)), 0.0)
    assert cal.multiplier["factor"] == 1e-3 and [t.value for t in cal.ticks] == [0.0, 1e-3]
    assert any("multiplier" in n for n in cal.notes)


def test_a_multiplier_beside_a_manual_axis_is_reported_not_applied():
    from tools.figures.vector_figure import Calibration, Label, Tick, apply_multiplier

    cal = Calibration("y", "linear", 1.0, -0.01, [Tick(100.0, 0.0, "m", False), Tick(0.0, 1.0, "m", False)], [],
                      0.0, 0.0, "manual")
    apply_multiplier(cal, [Label("×10^−3", [1e-3], 0, 0, 1, 1, 0, 0, 1)])
    assert cal.multiplier is None and float(cal.to_data(0.0)) == 1.0
    assert any("not applied" in n and "manual" in n for n in cal.notes)


@needs_poppler
def test_digitize_applies_the_offset_multiplier_of_a_matplotlib_axis(tmp_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(X, 1e-3 * LIN_RED, color="red", lw=1.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6e-3)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    fig.savefig(tmp_path / "mult.pdf")
    plt.close(fig)
    out = _run(tmp_path, figure_path="mult.pdf", color="red", output_path="mult.json")
    assert out["status"] == "ok", out
    assert out["calibration"]["y"]["multiplier"]["factor"] == 1e-3
    assert np.isclose(max(out["frame"]["y_range"]), 6e-3, rtol=0.02)
    pts = np.array(json.loads((tmp_path / "mult.json").read_text())["curves"][0]["points"])
    assert np.allclose(pts[:, 1], np.interp(pts[:, 0], X, 1e-3 * LIN_RED), atol=1e-4)
