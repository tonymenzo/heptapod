"""
# test_diagrams.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Layout, TikZ source, the MadGraph and FeynGraph readers, and the drawing
tools. The layout and reader tests need no external program.
"""

import json
import os

import pytest

from tools.diagrams import layout, sources, tikz
from tools.qgraf.run import Diagram, Leg, Propagator

#: MadGraph 3.8 `display diagrams_text`, as printed.
MG_TREE = """Process: g g > t t~ h WEIGHTED<=4 @1
8 diagrams:
1  ((1(21),2(21)>1(21),id:3),(3(6),5(25)>3(6),id:62),(1(21),3(6),4(-6),id:60)) (QCD=2,QED=1,WEIGHTED=4)
2  ((1(21),2(21)>1(21),id:3),(4(-6),5(25)>4(-6),id:62),(1(21),3(6),4(-6),id:60)) (QCD=2,QED=1,WEIGHTED=4)
3  ((1(21),3(6)>1(6),id:60),(2(21),4(-6)>2(-6),id:60),(1(6),2(-6),5(25),id:62)) (QCD=2,QED=1,WEIGHTED=4)
"""
MG_LOOP = """Process: g g > h h WEIGHTED<=6 [ noborn = QCD ]
16 diagrams:
1  canonical tag: [[-5, [4], 7], [-5, [5], 7], [-5, [3], 31], [-5, [2], 31]]
CT vertex ids: 131
Loop vertices: ((1(21),6(-5*)>1(-5*),id:7),(2(21),1(-5*)>1(-5*),id:7),(4(25),1(-5*)>1(-5*),id:31),(3(25),1(-5*)>1(-5*),id:31),(1(-5*),5(5*),id:-1)) (QCD=2,QED=2,WEIGHTED=6)
2  canonical tag: [[-5, [4], 7], [-5, [5], 7], [-5, [1], 31]]
Loop vertices: ((1(21),6(-5*)>1(-5*),id:7),(2(21),1(-5*)>1(-5*),id:7),(3(25),1(-5*)>1(-5*),id:31),(1(-5*),5(5*),id:-1)) (QCD=2,QED=2,WEIGHTED=6)
"""


def _box() -> Diagram:
    """g g -> H H through a quark box: four vertices in a ring."""
    legs = [Leg(1, True, "fg", 1, "p1"), Leg(2, True, "fg", 2, "p2"), Leg(1, False, "fH", 3, "q1"), Leg(2, False, "fH", 4, "q2")]
    ring = [(1, 3), (3, 4), (4, 2), (2, 1)]
    return Diagram(1, 1, "1", [1, 2, 3, 4], legs, [Propagator(i, "ft", a, b, "") for i, (a, b) in enumerate(ring, 1)])


def _bubble(extra: bool = False) -> Diagram:
    legs = [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fH", 2, "q1")]
    props = [Propagator(1, "ft", 1, 2, ""), Propagator(2, "ft", 2, 1, "")] + ([Propagator(3, "fH", 1, 2, "")] if extra else [])
    return Diagram(1, 1, "1", [1, 2], legs, props)


def test_legs_keep_their_sides_and_a_box_is_drawn_without_crossings():
    lay = layout.place(_box())
    assert lay.crossings == 0
    xs = {k: p[0] for k, p in lay.points.items()}
    assert xs["in1"] == xs["in2"] == 0 and xs["out1"] == xs["out2"] > 0
    assert all(0 < xs[v] < xs["out1"] for v in ("v1", "v2", "v3", "v4"))
    assert layout.place(_box()).points == lay.points              # the same diagram, the same drawing


def test_lines_between_the_same_vertices_are_bent_apart():
    two = [l for l in layout.place(_bubble()).lines if l.kind == "propagator"]
    # drawn in opposite directions, so the same bend puts them on opposite sides: a circle
    assert [l.bend for l in two] == [90.0, 90.0] and two[0].start == two[1].end
    three = sorted(abs(l.bend) for l in layout.place(_bubble(extra=True)).lines if l.kind == "propagator")
    assert three == [0.0, 90.0, 90.0]


def test_a_circle_gives_way_to_a_line_it_would_run_through():
    """Two lines from one vertex up to a bubble: the bubble opens into a lens, not a circle."""
    legs = [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fH", 1, "q1")]
    props = [Propagator(1, "fZ", 1, 2, ""), Propagator(2, "fZ", 1, 3, ""), Propagator(3, "ft", 2, 3, ""), Propagator(4, "ft", 3, 2, "")]
    lay = layout.place(Diagram(1, 1, "1", [1, 2, 3], legs, props))
    pair = [abs(l.bend) for l in lay.lines if l.kind == "propagator" and {l.start, l.end} == {"v2", "v3"}]
    assert len(pair) == 2 and all(20 <= b < 90 for b in pair)


def test_crossing_lines_carry_their_arrows_away_from_the_crossing():
    legs = [Leg(1, True, "fem", 1, "p1"), Leg(2, True, "fa", 3, "p2"), Leg(1, False, "fem", 2, "q1"), Leg(2, False, "fa", 4, "q2")]
    props = [Propagator(1, "fa", 1, 2, ""), Propagator(2, "fem", 1, 4, ""), Propagator(3, "fem", 4, 3, ""), Propagator(4, "fem", 3, 2, "")]
    lay = layout.place(Diagram(1, 1, "1", [1, 2, 3, 4], legs, props))
    assert lay.crossings == 1                                      # the crossed box cannot be drawn flat
    marks = sorted(l.mark for l in lay.lines if l.mark != 0.5)
    assert marks == [0.22, 0.78]


def test_the_tikz_source_names_styles_labels_and_flow(lq_model):
    d = Diagram(1, 1, "1", [1, 2], [Leg(1, True, "fem", 1, "p1"), Leg(2, True, "fep", 1, "p2"),
                                    Leg(1, False, "ft", 2, "q1"), Leg(2, False, "ftbar", 2, "q2")],
                [Propagator(1, "fa", 1, 2, "p1+p2")])
    text = tikz.picture(d, lq_model, layout.place(d))
    assert r"{\(e^-\)}" in text and r"{\(\bar{t}\)}" in text and r"\(\gamma\)" in text
    assert "(in1) -- [plain, arrow at=0.5] (v1)" in text           # the electron runs in
    assert "(v1) -- [plain, arrow at=0.5] (in2)" in text           # the positron's arrow runs out
    assert "(v2) -- [plain, arrow at=0.5] (out1)" in text and "(out2) -- [plain, arrow at=0.5] (v2)" in text
    assert "[boson, edge node=" in text
    bare = tikz.picture(d, lq_model, layout.place(d), tikz.Style(labels="none", dots=True))
    assert r"\(" not in bare and "[dot]" in bare
    doc = tikz.document([text, text])
    assert "multi=tikzpicture" in doc and doc.count(r"\begin{tikzpicture}") == 2 and "arrow at/.style" in doc


def _by_pdg(model):
    return {f.pdg: f.name for f in model.fields.values()}


def test_madgraph_tree_diagrams_keep_their_numbers_and_their_flow(lq_model):
    listed = sources.parse_madgraph(MG_TREE, _by_pdg(lq_model), lq_model.fields)
    assert listed.count == 3 and [d.index for d in listed.diagrams] == [1, 2, 3] and not listed.unread
    assert listed.groups == [("g g > t t~ h", 1, 3)]
    d = listed.diagrams[2]                                         # g g -> t t~ H with the Higgs off the top line
    assert [(l.incoming, l.number, lq_model.fields[l.field].ufo) for l in d.legs] == [
        (True, 1, "g"), (True, 2, "g"), (False, 1, "t"), (False, 2, "t~"), (False, 3, "H")]
    assert len(d.vertices) == 3 and d.loops == 0
    assert all(lq_model.fields[p.field].ufo == "t" for p in d.propagators)
    t_out = next(l for l in d.legs if lq_model.fields[l.field].ufo == "t" and not l.incoming)
    tbar = next(l for l in d.legs if lq_model.fields[l.field].ufo == "t~")
    ends, starts = {p.end for p in d.propagators}, {p.start for p in d.propagators}
    assert t_out.vertex in ends and t_out.vertex not in starts     # the top line ends at the outgoing top
    assert tbar.vertex in starts and tbar.vertex not in ends       # and starts where the antitop leaves
    assert [x.index for x in sources.parse_madgraph(MG_TREE, _by_pdg(lq_model), lq_model.fields, pick=[2]).diagrams] == [2]


def test_a_madgraph_loop_is_closed_again_and_a_missing_tree_is_said(lq_model):
    listed = sources.parse_madgraph(MG_LOOP, _by_pdg(lq_model), lq_model.fields)
    assert listed.count == 2
    (box,) = listed.diagrams
    assert box.loops == 1 and len(box.vertices) == 4 and len(box.propagators) == 4
    assert all(lq_model.fields[p.field].ufo == "b" for p in box.propagators)
    # a closed fermion loop: every vertex has the bottom flowing in once and out once
    assert sorted(p.start for p in box.propagators) == sorted(p.end for p in box.propagators) == sorted(box.vertices)
    assert [i for i, _ in listed.unread] == [2] and "tree attached" in listed.unread[0][1]


def test_an_unknown_particle_in_a_listing_is_an_error_for_that_diagram(lq_model):
    text = "Process: a a > x x\n1 diagrams:\n1  ((1(22),2(22)>1(22),id:1),(3(9999),4(-9999),1(22),id:2)) (QED=2)\n"
    listed = sources.parse_madgraph(text, _by_pdg(lq_model), lq_model.fields)
    assert not listed.diagrams and "9999" in listed.unread[0][1]


def test_feyngraph_diagrams_without_any_external_program(tmp_path):
    pytest.importorskip("feyngraph")
    listed, model, native = sources.feyngraph("SM", str(tmp_path), ["H"], ["b", "bbar"], 0)
    assert listed.count == 1 and len(native) == 1
    (d,) = listed.diagrams
    assert [model.fields[l.field].tex for l in d.legs] == ["H", "b", r"\bar{b}"] and not d.propagators
    loops, _, _ = sources.feyngraph("SM", str(tmp_path), ["H"], ["gamma", "gamma"], 1, limit=4)
    assert loops.count == 32 and len(loops.diagrams) == 4 and all(x.loops == 1 for x in loops.diagrams)


def test_draw_without_latex_still_writes_the_source_and_a_plain_picture(tmp_path, monkeypatch):
    pytest.importorskip("feyngraph")
    from tools.diagrams import DrawDiagrams
    monkeypatch.setattr(tikz, "engine", lambda: None)
    out = json.loads(DrawDiagrams(model="SM", incoming=["H"], outgoing=["b", "bbar"], name="hbb", formats=["svg"],
                                  base_directory=str(tmp_path), qgraf_path=None)._run())
    assert out["status"] == "source only" and out["source"] == "feyngraph" and "pdflatex" in out["notes"][0]
    assert os.path.isfile(out["files"]["tex"]) and [os.path.basename(f) for f in out["files"]["plain_svg"]] == ["d0001.plain.svg"]


def test_draw_from_each_source(qgraf_bin, mg5_dir, latex, tmp_path):
    from tools.diagrams import DrawDiagrams
    kw = dict(base_directory=str(tmp_path), qgraf_path=qgraf_bin, mg5_path=mg5_dir, formats=["pdf", "svg"])
    q = json.loads(DrawDiagrams(model="sm", incoming=["e-", "e+"], outgoing=["W+", "W-"], name="q", **kw)._run())
    assert q["status"] == "ok" and q["source"] == "qgraf" and q["diagrams"] == 3 and q["drawn"] == [1, 2, 3]
    assert all(os.path.getsize(f) > 500 for d in q["files"]["diagrams"] for f in d["files"]) and len(q["files"]["sheet"]) == 2
    m = json.loads(DrawDiagrams(model="sm", process="g g > t t~ h", diagrams=[3, 5], name="m", **kw)._run())
    assert m["source"] == "madgraph" and m["diagrams"] == 8 and m["drawn"] == [3, 5]
    f = json.loads(DrawDiagrams(model="SM", incoming=["H"], outgoing=["gamma", "gamma"], loops=1, source="feyngraph",
                                max_diagrams=2, name="f", **kw)._run())
    assert f["source"] == "feyngraph" and f["diagrams"] == 32 and f["drawn"] == [1, 2] and f["loops"] == 1
    assert "exists" in DrawDiagrams(model="sm", incoming=["e-", "e+"], outgoing=["W+", "W-"], name="q", **kw)._run()
    assert "No Diagrams" in DrawDiagrams(model="sm", incoming=["e-"], outgoing=["mu-"], loops=1, name="none", **kw)._run()
    assert "outside 1..3" in DrawDiagrams(model="sm", incoming=["e-", "e+"], outgoing=["W+", "W-"], diagrams=[9], name="far", **kw)._run()
    assert not (tmp_path / ".qgraf").exists()


def test_a_random_diagram_is_the_same_for_the_same_seed(qgraf_bin, mg5_dir, latex, tmp_path):
    from tools.diagrams import RandomDiagram
    kw = dict(base_directory=str(tmp_path), qgraf_path=qgraf_bin, mg5_path=mg5_dir, model="sm", formats=["svg"])
    a = json.loads(RandomDiagram(name="a", seed=5, **kw)._run())
    b = json.loads(RandomDiagram(name="b", seed=5, **kw)._run())
    c = json.loads(RandomDiagram(name="c", seed=6, **kw)._run())
    assert a["status"] == "ok" and a["diagram"] == b["diagram"] and a["process"] == b["process"]
    assert (a["process"], a["index"], a["loops"]) != (c["process"], c["index"], c["loops"])
    assert 1 <= a["index"] <= a["diagrams"] and os.path.isfile(a["files"]["diagrams"][0]["files"][0])
    fixed = json.loads(RandomDiagram(name="d", seed=1, incoming=["H"], outgoing=["a", "a"], min_loops=1, max_loops=1, **kw)._run())
    assert fixed["process"] == "H -> a a" and fixed["loops"] == 1


def test_a_line_through_one_vertex_is_straight_and_the_rest_stands_above():
    legs = [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fH", 1, "q1")]
    props = [Propagator(1, "fZ", 1, 2, ""), Propagator(2, "fZ", 1, 3, ""), Propagator(3, "ft", 2, 3, ""), Propagator(4, "ft", 3, 2, "")]
    lay = layout.place(Diagram(1, 1, "1", [1, 2, 3], legs, props))
    assert lay.points["in1"] == (0.0, 0.0) and lay.points["v1"] == (1.0, 0.0) and lay.points["out1"] == (2.0, 0.0)
    assert lay.points["v2"][1] > 0.3 and lay.points["v3"][1] > 0.3
    assert lay.box[3] > max(lay.points["v2"][1], lay.points["v3"][1])     # the box holds the bent lines


def test_a_line_from_a_vertex_to_itself_is_one_path_of_its_own(lq_model):
    """TikZ-Feynman draws no edge from a vertex to itself. A loop on a line that runs through
    its vertex is a teardrop; one at the end of a stem is a circle."""
    on_line = Diagram(1, 1, "1", [1], [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fH", 1, "q1")], [Propagator(1, "ft", 1, 1, "")])
    lay = layout.place(on_line)
    (loop,) = [l for l in lay.lines if l.loop_angle is not None]
    assert loop.loop_angle == 90.0 and lay.box[3] >= layout.LOOP_SIZE      # standing on the line, inside the box
    text = tikz.picture(on_line, lq_model, lay)
    assert r"\draw [/tikzfeynman/plain, /tikzfeynman/arrow at=0.5, line width=0.8pt] (v1) .. controls" in text
    assert ", loop," not in text and text.index(r"\draw [") > text.index("};")
    stem = Diagram(1, 1, "1", [1, 2], [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fH", 1, "q1")],
                   [Propagator(1, "fH", 1, 2, ""), Propagator(2, "fg", 2, 2, "")])
    drawn = tikz.picture(stem, lq_model, layout.place(stem))
    assert r"\draw [/tikzfeynman/gluon, line width=0.8pt] (v2) arc [start angle=" in drawn and "delta angle=-360" in drawn
    assert drawn.count(r"\node at") == 1                                   # its label


def test_two_legs_at_a_four_point_vertex_open_wider():
    def gap(extra):
        legs = [Leg(1, True, "fH", 1, "p1"), Leg(1, False, "fa", 2, "q1"), Leg(2, False, "fa", 2, "q2")]
        props = [Propagator(1, "fWp", 1, 2, "")] + ([Propagator(2, "fWp", 2, 1, "")] if extra else [])
        pts = layout.place(Diagram(1, 1, "1", [1, 2], legs, props)).points
        return abs(pts["out1"][1] - pts["out2"][1])
    assert gap(False) == layout.LEG_SPACING and gap(True) == 2.0
