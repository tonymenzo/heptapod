"""
# test_sketch.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

SketchDiagram: a diagram described by its lines. Only the last test needs
LaTeX.
"""

import json
import os

import pytest

from tools.diagrams import SketchDiagram, layout, sketch, tikz

MUEG = dict(
    lines=[{"from": "a", "to": "v", "type": "fermion", "label": r"\mu^-"},
           {"from": "v", "to": "b", "type": "fermion", "label": "e^-"},
           {"from": "v", "to": "c", "type": "photon", "label": r"\gamma", "momentum": "q"}],
    incoming=["a"], outgoing=["b", "c"], vertices={"v": "blob"}, vertex_labels={"v": r"\mathcal{O}_{e\gamma}"})


def _source(**spec) -> str:
    drawing, strokes = sketch.read(**spec)
    return tikz.picture(drawing, strokes, layout.place(drawing), tikz.Style(charged_arrows=True))


def test_points_listed_as_incoming_or_outgoing_are_legs_and_the_rest_vertices():
    drawing, strokes = sketch.read(**MUEG)
    assert [(l.incoming, l.number, l.vertex) for l in drawing.legs] == [(True, 1, 1), (False, 1, 1), (False, 2, 1)]
    assert drawing.vertices == [1] and not drawing.propagators and drawing.loops == 0
    assert drawing.keys == {"v": "v1", "a": "in1", "b": "out1", "c": "out2"}
    lay = layout.place(drawing)
    assert lay.points["in1"][0] == 0.0 and lay.points["out1"][0] == lay.points["out2"][0] > 0.0
    text = tikz.picture(drawing, strokes, lay)
    assert r"\vertex [blob, label={[label distance=1pt]" in text and r"\(\mathcal{O}_{e\gamma}\)}] (v1)" in text
    assert r"(in1) -- [plain, arrow at=0.5] (v1)" in text and r"(v1) -- [plain, arrow at=0.5] (out1)" in text
    assert r"(v1) -- [boson, momentum=\(q\)] (out2)" in text


def test_an_arrow_runs_from_to_unless_the_line_says_otherwise():
    spec = dict(incoming=["i"], outgoing=["o"])
    forward = _source(lines=[{"from": "i", "to": "v", "type": "fermion"}, {"from": "v", "to": "o", "type": "fermion"}], **spec)
    assert "(in1) -- [plain, arrow at=0.5] (v1)" in forward and "(v1) -- [plain, arrow at=0.5] (out1)" in forward
    back = _source(lines=[{"from": "i", "to": "v", "type": "antifermion", "momentum": "p"},
                          {"from": "v", "to": "o", "type": "fermion", "arrow": "backward"}], **spec)
    assert r"(v1) -- [plain, arrow at=0.5, reversed momentum=\(p\)] (in1)" in back     # the momentum still runs from -> to
    assert "(out1) -- [plain, arrow at=0.5] (v1)" in back
    none = _source(lines=[{"from": "i", "to": "v", "type": "plain"}, {"from": "v", "to": "o", "type": "charged scalar", "arrow": "none"}], **spec)
    assert "arrow at" not in none and "[scalar]" in none
    inner = _source(lines=[{"from": "i", "to": "a", "type": "scalar"}, {"from": "b", "to": "o", "type": "scalar"},
                           {"from": "a", "to": "b", "type": "fermion", "arrow": "backward", "label": "t", "momentum": "k"},
                           {"from": "a", "to": "b", "type": "boson", "label": "W^+"}], **spec)
    assert "(v2) -- [plain, arrow at=0.5, half" in inner and r"{\(W^+\)}" in inner
    # The momentum of a bent line is an arc of its own inside it, with the line's centre, running from -> to.
    assert "momentum=" not in inner and "momentum'=" not in inner and r"\draw [/tikzfeynman/momentum arc]" in inner and r"\node at" in inner and r"{\(k\)}" in inner


def test_a_straight_internal_line_has_its_momentum_beside_it():
    text = _source(lines=[{"from": "i", "to": "a", "type": "fermion"}, {"from": "a", "to": "b", "type": "photon", "label": "A'", "momentum": "k"},
                          {"from": "b", "to": "o", "type": "fermion"}], incoming=["i"], outgoing=["o"])
    assert "momentum=" not in text and text.count(r"\draw [/tikzfeynman/momentum arc]") == 1 and r"{\(k\)}" in text


def test_a_tadpole_a_bubble_and_a_vertex_that_ends_a_line():
    spec = dict(incoming=["i"], outgoing=["o"])
    drawing, strokes = sketch.read(lines=[{"from": "i", "to": "v", "type": "scalar"}, {"from": "v", "to": "o", "type": "scalar"},
                                          {"from": "v", "to": "v", "type": "boson", "label": "W"}], **spec)
    lay = layout.place(drawing)
    (loop,) = [l for l in lay.lines if l.loop_angle is not None]
    assert drawing.loops == 1 and loop.loop_angle == 90.0
    assert r"\draw [/tikzfeynman/boson, line width=0.8pt] (v1)" in tikz.picture(drawing, strokes, lay)
    vev = _source(lines=[{"from": "i", "to": "v", "type": "fermion"}, {"from": "v", "to": "o", "type": "fermion"},
                         {"from": "v", "to": "x", "type": "scalar", "label": r"\langle H\rangle"}], vertices={"x": "cross"}, **spec)
    assert r"\vertex [crossed dot] (v2)" in vev
    vacuum, _ = sketch.read(lines=[{"from": "a", "to": "b", "type": "fermion"}, {"from": "b", "to": "a", "type": "fermion"}])
    assert not vacuum.legs and vacuum.loops == 1 and layout.place(vacuum).points.keys() == {"v1", "v2"}


def test_positions_put_points_where_they_are_asked():
    lines = [{"from": "g1", "to": "a", "type": "gluon"}, {"from": "g2", "to": "b", "type": "gluon"}, {"from": "a", "to": "c", "type": "fermion"},
             {"from": "c", "to": "b", "type": "fermion"}, {"from": "b", "to": "a", "type": "fermion"}, {"from": "c", "to": "h", "type": "scalar"}]
    at = {"g1": [0, 1], "g2": [0, -1], "a": [1.2, 1], "b": [1.2, -1], "c": [2.6, 0], "h": [3.8, 0]}
    drawing, _ = sketch.read(lines, ["g1", "g2"], ["h"], positions=at)
    lay = layout.place(drawing)
    assert {name: list(lay.points[key]) for name, key in drawing.keys.items()} == {k: [float(x), float(y)] for k, (x, y) in at.items()}
    part, _ = sketch.read(lines, ["g1", "g2"], ["h"], positions={"c": [1.5, 0.4]})
    placed = layout.place(part)
    assert placed.points[part.keys["c"]] == (1.5, 0.4) and placed.points == layout.place(part).points     # and the same each time


@pytest.mark.parametrize("spec, said", [
    (dict(lines=[]), "at least one line"),
    (dict(lines=[{"from": "a", "to": "b", "type": "fermion"}], incoming=["a"], outgoing=["b"]), "no vertex"),
    (dict(lines=[{"from": "a", "to": "v", "type": "wiggle"}], incoming=["a"]), "type is one of"),
    (dict(lines=[{"from": "a", "to": "v", "type": "gluon", "arrow": "forward"}], incoming=["a"]), "gluon line carries no arrow"),
    (dict(lines=[{"from": "a", "to": "v", "type": "fermion", "colour": "red"}], incoming=["a"]), "a line takes"),
    (dict(lines=[{"from": "a", "to": "v"}, {"from": "a", "to": "w"}, {"from": "v", "to": "w"}], incoming=["a"]), "two lines reach it"),
    (dict(lines=[{"from": "a", "to": "v"}, {"from": "x", "to": "y"}], incoming=["a"]), "do not hang together"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a", "z"]), "no line ends at z"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], outgoing=["a"]), "more than once"),
    (dict(lines=[{"from": "a", "to": "v 1"}], incoming=["a"]), "a point's name"),
    (dict(lines=[{"from": "a", "to": "v", "label": r"\input{/etc/passwd}"}], incoming=["a"]), r"\input is not allowed"),
    (dict(lines=[{"from": "a", "to": "v", "label": "e^{-"}], incoming=["a"]), "not one formula"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], vertices={"v": "star"}), "a vertex is"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], vertices={"a": "dot"}), "not a vertex"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], positions={"q": [0, 0]}), "no line reaches"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], positions={"v": [0]}), "is [x, y]"),
    (dict(lines=[{"from": "a", "to": "v"}], incoming=["a"], positions={"v": [1, 1], "a": [1, 1]}), "same position"),
])
def test_a_description_that_is_not_a_diagram_is_refused(spec, said):
    with pytest.raises(sketch.SketchError, match=None) as err:
        sketch.read(**spec)
    assert said in str(err.value)


def test_a_label_may_come_with_its_dollars():
    drawing, strokes = sketch.read([{"from": "a", "to": "v", "label": r"$\mu^-$"}], ["a"])
    assert strokes.fields[drawing.legs[0].field].tex == r"\mu^-"


def test_without_latex_the_source_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(tikz, "engine", lambda: None)
    out = json.loads(SketchDiagram(name="mueg", base_directory=str(tmp_path), **MUEG)._run())
    assert out["status"] == "source only" and "pdflatex" in out["notes"][0]
    assert [os.path.basename(f) for f in out["files"]] == ["mueg.tex"] and set(out["positions"]) == {"a", "b", "c", "v"}
    assert r"\begin{tikzpicture}" in (tmp_path / "diagrams" / "mueg.tex").read_text()
    assert "exists" in SketchDiagram(name="mueg", base_directory=str(tmp_path), **MUEG)._run()
    assert "Bad Sketch" in SketchDiagram(name="b", base_directory=str(tmp_path), lines=[{"from": "a", "to": "b"}], incoming=["a", "b"])._run()
    assert "Bad Name" in SketchDiagram(name="a/b", base_directory=str(tmp_path), **MUEG)._run()


def test_a_sketch_is_typeset(tmp_path, latex):
    out = json.loads(SketchDiagram(name="mueg", base_directory=str(tmp_path), formats=["pdf", "svg", "png"], **MUEG)._run())
    assert out["status"] == "ok" and out["loops"] == 0 and out["crossings"] == 0
    assert [os.path.splitext(f)[1] for f in out["files"]] == [".tex", ".pdf", ".svg", ".png"]
    assert all(os.path.getsize(f) > 500 for f in out["files"])
    again = json.loads(SketchDiagram(name="mueg", base_directory=str(tmp_path), formats=["svg"], overwrite=True, **MUEG)._run())
    assert [os.path.basename(f) for f in again["files"]] == ["mueg.tex", "mueg.svg"] and not (tmp_path / "diagrams" / "mueg.png").exists()
    assert "LaTeX Error" in SketchDiagram(name="bad", base_directory=str(tmp_path),
                                          lines=[{"from": "a", "to": "v", "label": r"\nosuchmacro"}], incoming=["a"])._run()
