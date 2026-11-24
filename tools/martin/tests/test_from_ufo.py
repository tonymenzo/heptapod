"""
# test_from_ufo.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

MaRTIn model files written from MadGraph's sm: what is written, that the
linter finds nothing in it, and what is refused. Whether MaRTIn computes
the right thing with it is test_regeneration.py's question.
"""

import dataclasses
import json
import re

import pytest

from tools.martin.from_ufo import MartinExportError, _qgraf_text, martin_model
from tools.martin.model_files import QGRAF_LINE, read_qgraf
from tools.martin.lint import lint_files
from tools.ufoform.model import Model


@pytest.fixture(scope="module")
def written(sm_loops):
    return martin_model(sm_loops, "UFOSM")


def _vertices(text):
    return dict((m.group(2), m.group(1).split(","))
                for m in re.finditer(r"\[([^;\]]+);vfunct='(\w+)'\]", text))


def test_the_written_sm_lints_clean(written, tmp_path):
    paths = written.write(str(tmp_path))
    assert lint_files([paths["prop"], paths["vrtx"]], [paths["form"]]) == []


def test_fermion_vertices_list_the_row_legs_field_first(written):
    """[t~, b, W+] has Gamma(3,2,-1): row leg b, column leg t~. Its QGRAF
    fields are anti(b), anti(t~), anti(W+) -- b-bar t W-, as MaRTIn's own
    SM writes it ([fB,ft,wm])."""
    by_fields = {tuple(f): v for v, f in _vertices(written.vrtx).items()}
    assert ("fbbar", "ft", "fWm") in by_fields
    assert ("ftbar", "ft", "fZ") in by_fields
    assert ("fghGbar", "fghG", "fg") in by_fields


def test_propagators_are_particle_first_and_massless_light_fermions(written):
    prop = written.prop
    assert "[ft,ftbar,-;pfunct='Pft',m='MT']" in prop
    assert "[fu,fubar,-;pfunct='Pfu',m='M0']" in prop
    assert "[fghWp,fghWpbar,-;pfunct='PfghWp',m='MW']" in prop     # ghosts are '-'
    assert "[fWp,fWm,+;pfunct='PfWp',m='MW']" in prop


def test_names_martin_already_uses_are_renamed(written):
    # MaRTIn's ee is the polarisation vector; the UFO's charge becomes eex.
    assert written.symbols["ee"] == "eex"
    assert re.search(r"^s .*\beex\b", written.form, re.M | re.S)
    assert not re.search(r"\bee\b(?!\()", written.form.split("*--#[ INSERTCOUPLINGS :")[1])


def test_a_quark_vertex_colour_delta_is_in_qgraf_order(written):
    """docolour names an external fundamental index by its slot (J first,
    j second); a delta written in UFO order left the spinors' colour
    indices uncontracted."""
    group = written.form.split("*--#[ GROUPTHEORY :")[1].split("*--#]")[0]
    assert "Dcol(xx2,xx1)" not in group
    assert "Dcol(xx1,xx2)" in group
    assert "Tcol(xx1,xx2,xx3)" in group


def test_momenta_are_outgoing_in_the_ufo_and_incoming_in_martin(written):
    # UUV1 = P(3,2) + P(3,3) on [ghG, ghG~, g]
    rule = re.search(r"\* V\d+: UFO \['ghG', 'ghG~', 'g'\]\nid .*?;", written.form, re.S).group(0)
    assert "(-v2(nu3))" in rule and "(-v3(nu3))" in rule


def test_the_four_gluon_vertex_sums_its_colour_index(written):
    rule = re.search(r"\* V\d+: UFO \['g', 'g', 'g', 'g'\]\nrepeat;.*?endrepeat;",
                     written.form, re.S).group(0)
    assert "id once" in rule and "sum tempa1;" in rule


def test_the_mass_order_is_by_value(written):
    m = re.search(r"set massorder: ([^;]+);", written.form)
    assert m.group(1).split(",") == ["MTA", "MB", "MW", "MZ", "MH", "MT"]


def test_loading_must_be_feynman_gauge_with_ghosts(sm_ufo):
    with pytest.raises(MartinExportError, match="ghosts=True"):
        martin_model(Model(sm_ufo, gauge="feynman"), "X")


@pytest.mark.parametrize("name", ["SM", "my-model", "2hdm"])
def test_bad_names_are_refused(sm_loops, name):
    with pytest.raises(MartinExportError):
        martin_model(sm_loops, name)


def _with_particle(model, name, **changes):
    clone = Model.__new__(Model)
    clone.__dict__.update(model.__dict__)
    clone.particles = dict(model.particles)
    clone.particles[name] = dataclasses.replace(model.particles[name], **changes)
    return clone


def test_a_majorana_fermion_is_refused(sm_loops):
    model = _with_particle(sm_loops, "ve", antiname="ve")
    with pytest.raises(MartinExportError, match="Majorana"):
        martin_model(model, "X")


def test_fermion_number_violation_is_refused(sm_loops):
    # Mark e+ as a particle: [e+, e-, a] then joins two particles.
    model = _with_particle(sm_loops, "e+", is_anti=False)
    with pytest.raises(MartinExportError, match="fermion number"):
        martin_model(model, "X")


def test_the_tool_writes_and_lints(sm_ufo, tmp_path):
    from tools.martin import WriteMartinModel
    out = json.loads(WriteMartinModel(base_directory=str(tmp_path), model=sm_ufo,
                                      name="UFOSM")._run())
    assert out["lint"] == {"errors": 0, "warnings": 0, "findings": []}
    assert out["fields"]["t~"] == "ftbar"
    assert (tmp_path / "martin_models" / "form" / "model_UFOSM").is_file()
    assert (tmp_path / "martin_models" / "qgraf" / "ufosm.vrtx.lag").is_file()
    refused = WriteMartinModel(base_directory=str(tmp_path), model=sm_ufo, name="SM")._run()
    assert refused.startswith("Error: Model Error")


def test_fermion_number_violating_vertices_are_dropped_only_on_request(lq_loops, tmp_path):
    """The S1 leptoquark's Yukawa [u, e-, S1~] joins two particles; MaRTIn's
    fermion lines cannot carry it. Dropped, it is named, and everything
    else -- the S1's QCD couplings -- is written and lints clean."""
    with pytest.raises(MartinExportError, match="violates fermion number"):
        martin_model(lq_loops, "LQ")
    written = martin_model(lq_loops, "LQ", drop_unsupported=True)
    dropped = [n for n in written.notes if n.startswith("DROPPED")]
    assert len(dropped) == 2 and "['u', 'e-', 'S1~']" in dropped[0]
    assert any("fS1" in f for f in _vertices(written.vrtx).values())
    assert not any({"fS1", "fe"} <= set(f) or {"fS1bar", "fubar"} <= set(f)
                   for f in _vertices(written.vrtx).values())
    paths = written.write(str(tmp_path))
    errors = [f for f in lint_files([paths["prop"], paths["vrtx"]], [paths["form"]])
              if f.severity == "error"]
    assert errors == []


def test_every_qgraf_line_fits_what_qgraf_reads(lq_loops, tmp_path):
    """QGRAF stops on a line over 80 characters. The file header once
    named the UFO by its absolute path, 107 characters for this model."""
    written = martin_model(lq_loops, "LQ", drop_unsupported=True)
    for text in (written.prop, written.vrtx):
        assert max(len(line) for line in text.splitlines()) <= QGRAF_LINE
    long = ["* " + "comment " * 15, "  [" + ",".join(f"fieldnumber{i}" for i in range(9)) + ";vfunct='V1']"]
    wrapped = _qgraf_text(long)
    assert max(len(line) for line in wrapped.splitlines()) <= QGRAF_LINE
    path = tmp_path / "x.vrtx.lag"
    path.write_text(wrapped)
    assert read_qgraf([str(path)]).vertices[0].fields == tuple(f"fieldnumber{i}" for i in range(9))
