"""
# test_qgraf.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The QGRAF model written from a UFO, QGRAF run on it, and its listing read
back. Counts are checked against numbers known independently.
"""

import json
import os

import pytest

from tools.qgraf import model as qmodel
from tools.qgraf import run as qrun


def test_fields_are_the_ufo_names_and_goldstones_stay_out_of_unitary_gauge(lq_model):
    assert lq_model.resolve("t~") == "ftbar" and lq_model.resolve("W+") == "fWp" and lq_model.resolve("e-") == "fem"
    assert not any(f.ufo.startswith(("G", "gh")) and f.kind in ("scalar", "ghost") and f.ufo in ("G0", "G+", "ghG")
                   for f in lq_model.fields.values())
    kinds = {f.ufo: f.kind for f in lq_model.fields.values()}
    assert kinds["g"] == "gluon" and kinds["a"] == "vector" and kinds["t"] == "fermion" and kinds["H"] == "scalar"
    assert lq_model.fields["fa"].tex == r"\gamma" and lq_model.fields["ftbar"].tex == r"\bar{t}"
    with pytest.raises(qmodel.QgrafModelError, match="no particle 'X'"):
        lq_model.resolve("X")


def test_the_model_file_fits_qgraf_and_has_each_vertex_once(lq_model):
    text = lq_model.text()
    assert all(len(line) <= qmodel.QGRAF_LINE for line in text.splitlines())
    assert "[fa,fa,+]" in text and "[ft,ftbar,-]" in text
    keys = [tuple(sorted(v)) for v in lq_model.vertices]
    assert len(keys) == len(set(keys))
    # the photon couples to the top as the fields that enter the vertex
    assert tuple(sorted(("fa", "ft", "ftbar"))) in keys


def test_excluding_a_particle_takes_its_vertices_with_it():
    from tools.qgraf.tests.conftest import LQ_UFO
    full, without = qmodel.load(str(LQ_UFO)), qmodel.load(str(LQ_UFO), exclude=["Z"])
    assert "fZ" in full.fields and "fZ" not in without.fields
    assert len(without.vertices) < len(full.vertices) and not any("fZ" in v for v in without.vertices)
    with pytest.raises(qmodel.QgrafModelError, match="not a particle"):
        qmodel.load(str(LQ_UFO), exclude=["nonsense"])


def test_filters_are_filters_and_nothing_else(lq_model, tmp_path):
    assert qrun._extra(["true = iprop[ft, 1, 3]", "false = vsum[x, 0, 0];"]) == ["true = iprop[ft, 1, 3] ;", "false = vsum[x, 0, 0] ;"]
    for bad in ("output = 'x'", "style = 'y.sty'", "true = iprop[ft, 1, 3]; model = 'z'"):
        with pytest.raises(qmodel.QgrafModelError, match="not a QGRAF filter"):
            qrun._extra([bad])
    with pytest.raises(qrun.QgrafError, match="QGRAF not found"):
        qrun.run(str(tmp_path / "no-qgraf"), lq_model, ["H"], ["b", "b~"], 0, str(tmp_path / "r"))


def test_counts_known_independently(qgraf_bin, lq_model, tmp_path):
    def count(i, o, loops, **kw):
        return qrun.run(qgraf_bin, lq_model, i, o, loops, str(tmp_path / f"c{len(os.listdir(tmp_path))}"), count_only=True, **kw).count
    assert count(["e-", "e+"], ["mu-", "mu+"], 0) == 3            # photon, Z and (this UFO keeps the Yukawas) Higgs
    assert count(["g", "g"], ["g", "g"], 0) == 4                  # s, t, u and the contact term
    assert count(["g", "g"], ["t", "t~"], 0) == 3
    assert count(["e-"], ["mu-"], 1) == 0                         # lepton flavour
    assert count(["H"], ["a", "a"], 0) == 0                       # loop induced


def test_the_listing_reads_back_as_graphs(qgraf_bin, lq_model, tmp_path):
    result = qrun.run(qgraf_bin, lq_model, ["e-", "e+"], ["mu-", "mu+"], 0, str(tmp_path / "r"))
    diagrams = list(qrun.read(result, lq_model))
    assert [d.index for d in diagrams] == [1, 2, 3] and all(d.loops == 0 for d in diagrams)
    d = diagrams[0]
    assert [(l.incoming, l.number, lq_model.fields[l.field].ufo) for l in d.legs] == [
        (True, 1, "e-"), (True, 2, "e+"), (False, 1, "mu-"), (False, 2, "mu+")]
    (p,) = d.propagators
    assert {lq_model.fields[x.propagators[0].field].ufo for x in diagrams} == {"a", "Z", "H"}
    # the two incoming legs meet at one vertex, the two outgoing at the other, and the
    # momentum p1 + p2 runs from the first to the second
    assert d.legs[0].vertex == d.legs[1].vertex != d.legs[2].vertex == d.legs[3].vertex
    assert {p.start, p.end} == {d.legs[0].vertex, d.legs[2].vertex}
    assert p.momentum.replace("+", "").replace("-", "") in ("p1p2", "p2p1")
    assert (p.momentum.startswith("-")) == (p.end == d.legs[0].vertex)
    picked = list(qrun.read(result, lq_model, pick=[2]))
    assert [x.index for x in picked] == [2]
    # a run does not overwrite another
    with pytest.raises(qrun.QgrafError, match="already holds"):
        qrun.run(qgraf_bin, lq_model, ["e-", "e+"], ["mu-", "mu+"], 0, str(tmp_path / "r"))


def test_a_fermion_line_runs_with_its_particle(qgraf_bin, lq_model, tmp_path):
    result = qrun.run(qgraf_bin, lq_model, ["g", "g"], ["t", "t~"], 0, str(tmp_path / "r"))
    for d in qrun.read(result, lq_model):
        top = [p for p in d.propagators if lq_model.fields[p.field].ufo in ("t", "t~")]
        if not top:
            continue
        (p,) = top
        assert lq_model.fields[p.field].ufo == "t"                # named by the particle, not the antiparticle
        t_out = next(l for l in d.legs if not l.incoming and lq_model.fields[l.field].ufo == "t")
        assert p.end == t_out.vertex                              # the top flows towards the outgoing top


def test_generate_and_count_tools(qgraf_bin, tmp_path):
    from tools.qgraf import CountDiagrams, GenerateDiagrams
    from tools.qgraf.tests.conftest import LQ_UFO
    kw = dict(base_directory=str(tmp_path), qgraf_path=qgraf_bin, model=str(LQ_UFO))
    counts = json.loads(CountDiagrams(incoming=["g"], outgoing=["g"], loops=[0, 1], options=["onepi"], **kw)._run())
    assert counts["status"] == "ok" and counts["counts"]["0"].startswith("not counted") and counts["counts"]["1"] > 0
    assert not (tmp_path / ".qgraf").exists()
    out = json.loads(GenerateDiagrams(incoming=["g", "g"], outgoing=["t", "t~"], name="ggtt", **kw)._run())
    assert out["diagrams"] == 3 and out["topologies"] == 1 and len(out["listed"]) == 3     # s, t and u: one graph
    written = json.loads(open(out["files"]["diagrams"]).read())
    assert len(written["diagrams"]) == 3 and written["fields"]["t~"] == "ftbar"
    assert "Run Exists" in GenerateDiagrams(incoming=["g", "g"], outgoing=["t", "t~"], name="ggtt", **kw)._run()
    none = json.loads(GenerateDiagrams(incoming=["e-"], outgoing=["mu-"], loops=1, name="lfv", **kw)._run())
    assert none["diagrams"] == 0 and "forbidden" in none["hint"]
    assert "no particle 'X'" in GenerateDiagrams(incoming=["X"], outgoing=["t"], name="bad", **kw)._run()
    assert not (tmp_path / "qgraf_runs" / "bad").exists()
