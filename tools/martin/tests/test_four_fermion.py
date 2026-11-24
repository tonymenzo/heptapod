"""
# test_four_fermion.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Four-fermion vertices written as two bilinears joined by an auxiliary
contact line: how FeynRules' UFOs are decomposed, what is refused, how a
problem selects operator insertions -- and, with MaRTIn, that the sign
convention is right: the W exchange at low momentum is C2 O2 with the
textbook C2 = -g^2 V_ud V_cs^* / (2 M_W^2), computed from the SM's own
vertices in the same model.
"""

import dataclasses
from fractions import Fraction

import pytest

from tools.martin.four_fermion import FourFermionError, decompose
from tools.martin.from_ufo import martin_model
from tools.martin.lint import lint_files
from tools.martin.model_files import QGRAF_LINE
from tools.martin.run import Problem, qgraf_selection, superficial_degree
from tools.ufoform.tensor import Coefficient, parse_tensor


def _colour(model, leg):
    p = model.particles[leg]
    return -p.color if (p.is_anti and abs(p.color) == 3) else p.color


def _decompose(model, legs, terms=None):
    v = next(v for v in model.vertices if v.legs == legs)
    return decompose(legs, terms if terms is not None else v.terms,
                     lambda name: model.lorentz[name].terms,
                     lambda k: _colour(model, legs[k - 1]),
                     lambda k: model.particles[legs[k - 1]].is_anti)


def _w(weight):
    return {k: (c.re, c.im) for k, c in weight.items()}


def test_a_colour_crossed_operator_is_an_octet_and_a_singlet(cc4f_loops):
    """O1's crossed colour delta_14 delta_32 = 2 T x T + (1/N) delta x delta
    over the chains (c -> s~)(d -> u~); O2 is the singlet."""
    atoms = _decompose(cc4f_loops, ("s~", "c", "u~", "d"))
    assert [(a.a.row, a.a.col, a.b.row, a.b.col, a.shared) for a in atoms] == [(2, 1, 4, 3, 1)] * 2
    # weights in units of the UFO couplings, GC_1 = i C1, GC_2 = i C2
    by_colour = {a.colour: _w(a.weight) for a in atoms}
    assert by_colour["O"] == {("GC_1", 0): (2, 0)}                        # 2 GC_1
    assert by_colour["S"] == {("GC_1", 1): (1, 0), ("GC_2", 0): (1, 0)}   # GC_1 / N + GC_2


def test_identical_fermions_keep_one_pairing_divided_by_its_symmetry(ds2_loops):
    """FeynRules writes C (dbar G s)(dbar G s) with both pairings, each
    2 i C; the Lagrangian term, which QGRAF contracts itself, is i C."""
    atoms = _decompose(ds2_loops, ("s~", "d", "s~", "d"))
    assert len(atoms) == 1 and atoms[0].colour == "S"
    # in units of GC_1 = 2 i C3: GC_1 / 2 = i C3
    assert atoms[0].weight == {("GC_1", 0): Coefficient(Fraction(1, 2))}


def test_pairings_that_are_not_images_of_each_other_are_refused(ds2_loops):
    legs = ("s~", "d", "s~", "d")
    v = next(v for v in ds2_loops.vertices if v.legs == legs)
    changed = [dataclasses.replace(t, coupling="GC_99") if t.lorentz.endswith("1") else t
               for t in v.terms]
    with pytest.raises(FourFermionError, match="refusing to guess"):
        _decompose(ds2_loops, legs, changed)


@pytest.mark.parametrize("structure, legs, match", [
    ("Sigma(-1,-2,2,1)*Sigma(-1,-2,4,3)", ("s~", "c", "u~", "d"), "Sigma"),
    ("Gamma(-1,2,-3)*Gamma(-2,-3,1)*Gamma(-1,4,-4)*Gamma(-2,-4,3)", ("s~", "c", "u~", "d"),
     "share 2 Lorentz indices"),
    ("Gamma(-1,2,1)*Gamma(-1,4,3)", ("s", "c", "u~", "d"), "joins two particles"),
])
def test_what_one_contact_line_cannot_carry_is_refused(cc4f_loops, structure, legs, match):
    v = next(v for v in cc4f_loops.vertices if v.legs == ("s~", "c", "u~", "d"))
    term = dataclasses.replace(v.terms[0], lorentz="X")
    with pytest.raises(FourFermionError, match=match):
        decompose(legs, [term], lambda name: parse_tensor(structure),
                  lambda k: 3 if k in (2, 4) else -3,
                  lambda k: cc4f_loops.particles[legs[k - 1]].is_anti)


def test_the_written_model_has_contact_lines_and_lints_clean(cc4f_loops, tmp_path):
    written = martin_model(cc4f_loops, "CCF")
    assert "[aux1,auxbar1,+;pfunct='Paux1',m='M0']" in written.prop
    assert "[fcbar,fs,aux1;vfunct='FX1a']" in written.vrtx
    assert "d_(nu1,nu2)*Dadcol(xx1,xx2);" in written.form          # the octet's contact line
    assert any("four-fermion vertices written as 4 auxiliary" in n for n in written.notes)
    paths = written.write(str(tmp_path))
    assert lint_files([paths["prop"], paths["vrtx"]], [paths["form"]]) == []
    for text in (written.prop, written.vrtx):
        assert max(len(line) for line in text.splitlines()) <= QGRAF_LINE


def test_a_problem_counts_insertions_and_keeps_contact_bridges():
    p = Problem("X", ["fc"], ["fs", "fu", "fdbar"], insertions=1)
    options, filters = qgraf_selection(p, ["aux1", "aux2"], ["fu", "fg"])
    assert options == ""
    assert filters == ["true = iprop[aux1, aux2, 1, 1] ;", "true = bridge[fu, fg, 0, 0] ;"]
    tree = Problem("X", ["fc"], ["fs", "fu", "fdbar"], loops=0, quantity="expansion", insertions=1)
    assert qgraf_selection(tree, ["aux1"], ["fu"]) == ("", ["true = iprop[aux1, 1, 1] ;"])
    assert qgraf_selection(Problem("X", ["fu"], ["fu"])) == ("onepi", [])
    own = Problem("X", ["fu"], ["fu"], qgraf_options="onepi", insertions=1)
    assert qgraf_selection(own, ["aux1"], ["fu"]) == ("onepi", ["true = iprop[aux1, 1, 1] ;"])


def test_an_insertion_raises_the_degree_of_divergence_by_two():
    assert superficial_degree("FFFF", 1) == 0
    assert superficial_degree("FF", 1) == 3
    assert superficial_degree("FFFF") == 0


# -- with MaRTIn ----------------------------------------------------------------

def test_the_w_exchange_at_low_momentum_is_c2_times_o2(runner, cc4f_models, tmp_path):
    """c -> s u dbar at tree level, momenta expanded to order zero. The
    Goldstone exchange carries the light-quark masses this SM.fr keeps;
    it is set to zero with their Yukawas."""
    from tools.martin.compare import compare
    common = dict(loops=0, quantity="expansion", order=0)
    w = runner.run(Problem("CCF", ["fc"], ["fs", "fu", "fdbar"], **common),
                   str(tmp_path / "w"), str(cc4f_models))
    o = runner.run(Problem("CCF", ["fc"], ["fs", "fu", "fdbar"], insertions=1, **common),
                   str(tmp_path / "o"), str(cc4f_models))
    assert w.status == o.status == "ok", (w.message, o.message)
    yukawas = {"ys": "0", "yup": "0", "ydo": "0", "yc": "0"}
    c2 = "eex^2*CKM1x1*CKM2x2c*MW^-2*sw^-2/2"
    right = compare(runner.form, w.form_result, o.form_result, left_rules=yukawas,
                    right_rules={"C2": f"-{c2}", "C1": "0"})
    assert right.verdict == "equal" and right.left_terms > 0, right.difference
    flipped = compare(runner.form, w.form_result, o.form_result, left_rules=yukawas,
                      right_rules={"C2": c2, "C1": "0"})
    assert flipped.verdict == "opposite_sign"


def test_identical_fermions_get_the_feynman_rule_once(runner, ds2_models, tmp_path):
    """s dbar -> d sbar at tree level: QGRAF contracts the Lagrangian term
    i C3 both ways, which must give back FeynRules' rule, 2 i C3 for each
    pairing with the Fermi sign between them -- a symmetry factor kept or
    lost shows here, while it cancels from an anomalous dimension.
    Each term is (1/4) gamma (1 -/+ gamma5) x gamma (1 -/+ gamma5) x 2 i C3."""
    from tools.martin.project import read_saved
    out = runner.run(Problem("DSB", ["fs", "fdbar"], ["fd", "fsbar"], loops=0,
                             quantity="expansion", order=0, insertions=1),
                     str(tmp_path / "tree"), str(ds2_models))
    assert out.status == "ok"
    terms = read_saved(runner.form, out.form_result)
    assert len(terms) == 8 and len({t.sector() for t in terms}) == 2
    for t in terms:
        coeff = [f for f in t.scalar if f not in ("-1", "i_", "C3")]
        assert coeff == ["1/2"], t.scalar
