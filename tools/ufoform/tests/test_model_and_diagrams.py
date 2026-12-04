"""
# test_model_and_diagrams.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Loading MadGraph's SM UFO, and generating its tree diagrams.

The diagram counts are MadGraph 3.6.6's own (`generate <process>` on
`import model sm`, default coupling-order selection), so the generator is
held to an independent implementation rather than to itself.
"""

import pytest

from tools.ufoform.diagrams import DiagramGenerator, parse_process
from tools.ufoform.model import Model, ModelError


def test_unitary_gauge_drops_goldstones_and_ghosts(sm):
    for v in sm.vertices:
        for leg in v.legs:
            p = sm.particles[leg]
            assert not p.goldstone and not p.ghost, v


def test_feynman_gauge_keeps_goldstones(sm_ufo):
    feynman = Model(sm_ufo, gauge="feynman")
    assert any(feynman.particles[leg].goldstone
               for v in feynman.vertices for leg in v.legs)
    assert not any(feynman.particles[leg].ghost
                   for v in feynman.vertices for leg in v.legs)


def test_ghosts_are_kept_on_request_in_feynman_gauge_only(sm_ufo):
    loops = Model(sm_ufo, gauge="feynman", ghosts=True)
    ghost_vertices = [v.legs for v in loops.vertices
                      if any(loops.particles[leg].ghost for leg in v.legs)]
    assert ("ghG", "ghG~", "g") in ghost_vertices
    assert len(ghost_vertices) == 24
    with pytest.raises(ModelError, match="feynman"):
        Model(sm_ufo, ghosts=True)


def test_the_restriction_zeroes_masses_and_drops_vanishing_couplings(sm):
    assert sm.particles["e-"].mass is None          # Me = 0 in restrict_default
    assert sm.particles["t"].mass == "MT"
    assert sm.particles["e-"].width is None
    # The electron Yukawa vanishes, so no H e+ e- vertex survives.
    assert not any(set(v.legs) == {"e+", "e-", "H"} for v in sm.vertices)
    assert any("Restriction removed" in note for note in sm.notes)


def test_couplings_translate_into_model_parameters(sm):
    gc = sm.couplings_form["GC_3"]          # -(ee*complex(0,1))
    assert not gc.opaque
    assert "ee" in gc.form and "i_" in gc.form
    assert gc.conj.replace("-(1)*i_", "+(1)*i_") == gc.form


def test_complex_parameters_get_conjugate_symbols(sm):
    w = sm.couplings_form["GC_108"]         # contains complexconjugate(CKM3x3)
    assert "CKM3x3c" in w.form and "CKM3x3" in w.conj.replace("CKM3x3c", "")


def test_vertices_carry_definite_coupling_orders(sm):
    eea = next(v for v in sm.vertices if set(v.legs) == {"e+", "e-", "a"})
    assert dict(eea.orders) == {"QED": 1}
    ggg = next(v for v in sm.vertices if v.legs == ("g", "g", "g"))
    assert dict(ggg.orders) == {"QCD": 1}


def test_particle_names_fold_case_like_madgraph(sm):
    assert sm.particle("w+").name == "W+"
    with pytest.raises(ModelError, match="No particle"):
        sm.particle("graviton")


def test_antiparticles_cross_correctly(sm):
    externals = parse_process("e+ e- > mu+ mu-", sm)
    assert [e.outgoing_name for e in externals] == ["e-", "e+", "mu+", "mu-"]


MADGRAPH_COUNTS = {
    "e+ e- > mu+ mu-": 2,
    "e+ e- > e+ e-": 4,
    "e- e- > e- e-": 4,
    "e+ e- > a a": 2,
    "u u~ > g g": 3,
    "g g > g g": 4,
    "e+ e- > w+ w-": 3,
    "g g > t t~": 3,
    "u u~ > d d~": 1,
    "e+ e- > mu+ mu- a": 8,
    "g g > g g g": 25,
    "u d~ > w+ g": 2,
    "w+ w- > w+ w-": 7,
    "u u~ > z z": 2,
    "e+ e- > z h": 1,
    "g g > t t~ g": 16,
}


@pytest.mark.parametrize("process, count", MADGRAPH_COUNTS.items())
def test_diagram_counts_match_madgraph(sm, process, count):
    gen = DiagramGenerator(sm, parse_process(process, sm), minimal_weighted=True)
    assert len(gen.diagrams()) == count


def test_without_order_selection_every_tree_diagram_is_kept(sm):
    gen = DiagramGenerator(sm, parse_process("u u~ > d d~", sm))
    assert len(gen.diagrams()) == 4                 # g, a, Z, and t-channel W


def test_max_orders_and_exclusion(sm):
    ex = parse_process("u u~ > d d~", sm)
    assert len(DiagramGenerator(sm, ex, max_orders={"QED": 0}).diagrams()) == 1
    assert len(DiagramGenerator(sm, ex, exclude=["g", "W+"]).diagrams()) == 2


def test_both_gauges_agree_on_diagrams_without_goldstone_couplings(sm_ufo, sm):
    feynman = Model(sm_ufo, gauge="feynman")
    for process in ("e+ e- > mu+ mu-", "g g > g g"):
        a = DiagramGenerator(sm, parse_process(process, sm)).diagrams()
        b = DiagramGenerator(feynman, parse_process(process, feynman)).diagrams()
        assert len(a) == len(b)


LQ_UFO = __import__("pathlib").Path(__file__).resolve().parents[2] / "mg5" / "test_files" / "models" / "S1_LQ_RR_UFO"


def test_no_restriction_card_means_no_structural_zeros():
    """A FeynRules UFO with no restrict_default.dat lost 24 vertex terms whose
    couplings merely defaulted to zero; only a restriction may remove physics."""
    model = Model(str(LQ_UFO))
    assert model.restriction is None
    assert not any("Restriction removed" in note for note in model.notes)


def test_an_unknown_restriction_names_the_accepted_ones():
    with pytest.raises(ModelError, match="'none' \\(the full model\\)"):
        Model(str(LQ_UFO), restriction="full_model")


def test_feynrules_goldstone_flags_are_read():
    """FeynRules flags Goldstones `goldstone = True`, MadGraph's sm
    `GoldstoneBoson = True`. Reading only the latter kept this model's G+ as
    a physical scalar in unitary gauge, and gave the top a t > G+ b width."""
    model = Model(str(LQ_UFO))
    assert model.particles["G+"].goldstone and model.particles["G0"].goldstone
    assert not any("G+" in v.legs for v in model.vertices)
    assert any("G+" in v.legs for v in Model(str(LQ_UFO), gauge="feynman").vertices)


def test_a_ufo_without_goldstones_refuses_feynman_gauge(monkeypatch):
    """With massive vectors and no Goldstones, a UFO is written in unitary
    gauge; Feynman gauge would silently drop the Goldstone exchanges."""
    import tools.ufoform.model as model_module
    monkeypatch.setattr(model_module, "is_goldstone", lambda rec: False)
    with pytest.raises(ModelError, match="unitary gauge"):
        Model(str(LQ_UFO), gauge="feynman")


def test_vertex_flow_is_read_from_spinor_indices(sm):
    """A vertex's own fermion flow is (exit leg, entry leg) = (row, column)
    of its spinor chain. For a Dirac vertex that is (particle leg,
    antiparticle leg); for the leptoquark's [u, e-, S1~], ProjM(2,1), it is
    (e-, u), which no particle/antiparticle rule could give."""
    from tools.ufoform import SquaredAmplitude
    lq = Model(str(LQ_UFO))
    amp = SquaredAmplitude(lq, "s1 > u e-")
    vertex = next(v for v in lq.vertices if v.legs == ("u", "e-", "S1~"))
    assert amp._native_orientation(vertex) == (1, 0)
    eea = next(v for v in sm.vertices if v.legs == ("e+", "e-", "a"))
    assert SquaredAmplitude(sm, "e+ e- > mu+ mu-")._native_orientation(eea) == (1, 0)


def test_a_mass_through_any_module_alias_is_read(tmp_path):
    """A UFO whose particles.py imports parameters under another alias
    (`import parameters as C`, mass = C.ZERO): a massless photon stays massless."""
    import shutil
    src = LQ_UFO
    dst = tmp_path / "ufo"
    shutil.copytree(src, dst)
    text = (dst / "particles.py").read_text().replace("import parameters as Param", "import parameters as C")
    (dst / "particles.py").write_text(text.replace("Param.", "C."))
    m = Model(str(dst), gauge="feynman")
    assert m.particles["a"].mass is None and m.particles["Z"].mass
