"""
# test_decays.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Two-body decay tables, against the widths FeynRules wrote into each UFO.

Every channel either model's decays.py lists and this translator can
compute agrees to 1e-12: the SM's top, Z, W and Higgs from MadGraph's sm,
and the Z and top of the FeynRules leptoquark UFO. That UFO's Goldstones
must not be read as physical, or the top gets a t > G+ b channel; the
test below and test_model_and_diagrams pin it.
"""

from pathlib import Path

import pytest

from tools.form import FormRunner
from tools.ufo import read_slha
from tools.ufoform import Model
from tools.ufoform.decays import compare_with_ufo_decays, decay_table, slha_block
from tools.ufoform.numeric import evaluate

LQ_UFO = Path(__file__).resolve().parents[2] / "mg5" / "test_files" / "models" / "S1_LQ_RR_UFO"


def _table(model, particle, tmp_path):
    return decay_table(model, particle, FormRunner(timeout_sec=600), str(tmp_path))


@pytest.mark.parametrize("particle, channels", [("t", 1), ("Z", 11), ("W+", 5), ("H", 2)])
def test_sm_tables_agree_with_feynrules(form_available, sm, tmp_path, particle, channels):
    table = _table(sm, particle, tmp_path)
    assert table.complete
    assert len(table.channels) == channels
    assert sum(c.branching_ratio for c in table.channels) == pytest.approx(1, abs=1e-12)
    statuses = {c.status for c in compare_with_ufo_decays(sm, table, rel_tol=1e-12)}
    assert statuses <= {"agree", "zero"} and "agree" in statuses


def test_the_closed_form_is_the_number(form_available, sm, tmp_path):
    ns = sm.numeric_namespace()
    for c in _table(sm, "Z", tmp_path).channels:
        assert evaluate(c.width_formula, [], ns, incoming=1).real == pytest.approx(c.width, rel=1e-12)


def test_the_slha_block_reads_back(form_available, sm, tmp_path):
    table = _table(sm, "Z", tmp_path)
    card = tmp_path / "card.dat"
    card.write_text(slha_block(table, sm) + "\n")
    assert read_slha(str(card))[("DECAY", (23,))] == pytest.approx(table.total_width, rel=1e-8)
    assert "INCOMPLETE" not in card.read_text()


def test_a_feynrules_ufo(form_available, tmp_path):
    model = Model(str(LQ_UFO))
    for particle in ("Z", "t"):
        table = _table(model, particle, tmp_path)
        comparison = compare_with_ufo_decays(model, table, rel_tol=1e-12)
        assert not [c for c in comparison if c.status == "disagree"], particle
        assert any(c.status == "agree" for c in comparison)
    top = _table(model, "t", tmp_path)
    assert not any("G+" in c.daughters for c in top.channels)


def test_a_fermion_number_violating_decay(form_available, tmp_path):
    """S1 > e- u goes through [u, e-, S1~], which joins two fermions and
    needs charge-conjugate fermion flow; with it, the width matches
    FeynRules' own. S1~ is checked against S1's entry
    with the daughters conjugated, since decays.py lists particles only."""
    model = Model(str(LQ_UFO))
    for particle in ("S1", "S1~"):
        table = _table(model, particle, tmp_path)
        assert table.complete
        (c,) = compare_with_ufo_decays(model, table, rel_tol=1e-12)
        assert c.status == "agree", (particle, c)
        assert c.ours == pytest.approx(7.4604, abs=1e-4)


def test_an_identity_yukawa_gives_the_same_widths(form_available, sm_ufo, tmp_path):
    """A scalar Yukawa written Identity(2,1) is ProjM + ProjP. With it, two spin sums
    meet at a vertex with no gamma matrix, and their m^2 term must still be traced
    with the identity (factor 4): the Higgs widths equal the SM's and FeynRules'."""
    import shutil
    ident = tmp_path / "sm_identity"
    shutil.copytree(sm_ufo, ident)
    lorentz = ident / "lorentz.py"
    text = lorentz.read_text()
    swapped = text.replace("structure = 'ProjM(2,1) + ProjP(2,1)'", "structure = 'Identity(2,1)'")
    assert swapped != text
    lorentz.write_text(swapped)
    model = Model(str(ident))
    table = _table(model, "H", tmp_path / "identity")
    statuses = {c.status for c in compare_with_ufo_decays(model, table, rel_tol=1e-12)}
    assert statuses <= {"agree", "zero"}, statuses


def test_massless_particles_do_not_decay(sm, tmp_path):
    from tools.ufoform import ModelError
    with pytest.raises(ModelError, match="massless"):
        _table(sm, "a", tmp_path)


MSSM_PARTICLES = ["n2", "n3", "n4", "go", "x1+", "x2+", "sl1-", "sl3-", "sl4-", "su1",
                  "su3", "su6", "sd3", "sd6", "h01", "h02", "A0", "H+", "t", "Z", "W+"]


@pytest.fixture(scope="module")
def mssm(mg5_dir):
    return Model(str(Path(mg5_dir) / "models" / "MSSM_SLHA2"))


@pytest.mark.parametrize("particle", MSSM_PARTICLES)
def test_mssm_decay_tables_agree_with_feynrules(form_available, mssm, tmp_path, particle):
    """188 two-body channels over 21 particles: Majorana neutralinos (n3 with
    a negative SLHA mass) and gluino, charginos, sfermions, five Higgs
    bosons. Two rounding-level zeros (a forbidden photon channel) count as
    agreeing; nothing is unchecked."""
    table = _table(mssm, particle, tmp_path)
    assert table.complete
    comparison = compare_with_ufo_decays(mssm, table, rel_tol=1e-10)
    statuses = {c.status for c in comparison}
    assert statuses <= {"agree", "zero"}, [c for c in comparison if c.status not in ("agree", "zero")]
