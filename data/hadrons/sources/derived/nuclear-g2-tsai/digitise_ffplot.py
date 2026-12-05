"""Digitise Fig. 10 of Bjorken, Essig, Schuster, Toro, arXiv:0906.0580
(figures/FFPlot.pdf in the arXiv source, the curves of chi/Z^2 against m_A').

The figure is a Mathematica vector PDF. This script decompresses its content
stream, takes the stroked paths (black dashed: 6 GeV on Al; blue: 6 GeV on W;
green: 1 GeV on W; red: 200 MeV on W) and converts their device coordinates to
data with a log-log calibration fitted to the tick marks and their labels
(8 x ticks, 7 y ticks). The largest residual of each axis fit is reported.

Usage: python -I digitise_ffplot.py FFPlot.pdf out.json
"""
import json, math, re, sys, zlib

raw = open(sys.argv[1], "rb").read()
stream = b""
for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
    try:
        stream += zlib.decompress(m.group(1)) + b"\n"
    except zlib.error:
        pass
lines = stream.decode("latin-1").split("\n")

ticks = []
for i, ln in enumerate(lines):
    m = re.fullmatch(r"\((\d+\.\d+)\) Tj", ln)
    if not m:
        continue
    for j in range(i, max(i - 40, 0), -1):
        a = re.fullmatch(r"(\d+) (\d+) m", lines[j])
        b = re.fullmatch(r"(\d+) (\d+) l", lines[j + 1]) if a else None
        if a and b and lines[j + 2] == "S":
            x1, y1, x2, y2 = map(int, a.groups() + b.groups())
            ticks.append((float(m.group(1)), x1, y1, x2, y2))
            break
xt = [(v, x1) for v, x1, y1, x2, y2 in ticks if x1 == x2]
yt = [(v, y1) for v, x1, y1, x2, y2 in ticks if y1 == y2]


def fit(pts):
    """log10(value) = p0 + p1 * device coordinate, least squares."""
    n = len(pts)
    X = [c for _, c in pts]
    Y = [math.log10(v) for v, _ in pts]
    mx, my = sum(X) / n, sum(Y) / n
    p1 = sum((x - mx) * (y - my) for x, y in zip(X, Y)) / sum((x - mx) ** 2 for x in X)
    p0 = my - p1 * mx
    return p0, p1, max(abs(p0 + p1 * x - y) for x, y in zip(X, Y))


fx, fy = fit(xt), fit(yt)
colours = {"dash": "Al_6GeV", "0 0 0.666667": "W_6GeV", "0 0.666667 0": "W_1GeV",
           "0.666667 0 0": "W_200MeV"}
curves, colour, started = {}, None, False
for ln in lines:
    if ln.startswith("[ 64 64 ]"):
        colour, started = "dash", True
        continue
    if not started:
        continue
    m = re.match(r"([\d.]+ [\d.]+ [\d.]+) SC", ln)
    if m:
        colour = m.group(1) if m.group(1) in colours else None
        continue
    if ln == "S" and colour == "0.666667 0 0":
        break                                   # the last curve; the frame follows
    p = re.fullmatch(r"(\d+) (\d+) [ml]", ln)
    if p and colour in colours:
        x, y = map(int, p.groups())
        curves.setdefault(colours[colour], []).append(
            [10 ** (fx[0] + fx[1] * x), 10 ** (fy[0] + fy[1] * y)])

out = {
    "source": "arXiv:0906.0580 source, figures/FFPlot.pdf (Fig. 10, label fig:chiLOG)",
    "method": __doc__.strip(),
    "x": "m_A' in GeV", "y": "chi/Z^2",
    "x_ticks": xt, "y_ticks": yt,
    "x_axis_fit_max_residual_log10": fx[2], "y_axis_fit_max_residual_log10": fy[2],
    "curves": {k: curves[k] for k in ("W_200MeV", "W_1GeV", "W_6GeV", "Al_6GeV")},
}
with open(sys.argv[2], "w") as fh:
    json.dump(out, fh, indent=1)
for k, v in out["curves"].items():
    print(k, len(v), v[0], v[-1])
print("axis residuals (log10):", fx[2], fy[2])
