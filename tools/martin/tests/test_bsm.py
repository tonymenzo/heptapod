"""
# test_bsm.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A BSM model has no hand-written MaRTIn model to be compared with, so the
S1 leptoquark (3, 1, -1/3), written from its FeynRules UFO, is held to
what gauge invariance fixes instead: its loops in the gluon two- and
three-point functions against the top quark's, in the same model.

A complex colour-triplet scalar contributes to the gluon's UV poles
exactly one quarter of what a Dirac colour triplet does (its share of
the QCD beta function, 1/6 against 2/3), and does so in the gluon
self-energy and the three-gluon vertex alike: matter loops renormalise
the field and the vertex equally (Z1 = Z3), and the three-gluon pole is
the tree vertex times the self-energy's coefficient. So 4 x (S1 loops) =
(top loops), term by term, in both.

The two-point function also requires the S1's seagull: a scalar bubble
alone leaves an MS1^2 g^{mu nu} pole, which the seagull cancels. It is
blind to the sign of the vertex momenta (the S1-gluon vertex appears
twice); the three-point function is not -- with the sign of every UFO
momentum flipped, the S1 loops come out with the opposite sign there,
and the comparison says "opposite_sign".

The S1's Yukawa coupling [u, e-, S1~] violates fermion number, which
MaRTIn's fermion lines cannot carry, so the model is written without it
(drop_unsupported). It enters neither function at one loop.

docolour cannot reduce the three-gluon vertex's colour trace
tr(T^a T^b T^c) with all three indices open; its colour is projected
onto f^{abc} in the PRECOLOUR fold, which the S1 and top loops share.
IRA's auxiliary-mass terms (the top's mIRA^2 pole, cancelled in a full
calculation by IRA's own counterterms) are set to zero.

Needs MaRTIn, QGRAF and FORM; the UFO is in the repository. About ten
seconds.
"""

import pytest

from tools.martin.compare import compare
from tools.martin.from_ufo import martin_model
from tools.martin.run import Problem

#: Relabel the external gluons' colour (legs -1, -2, -3) as internal
#: indices and contract them with f^{abc}, which docolour then sums.
PROJECT_F = """repeat;
  id Tcol(?a,-1,?b) = Tcol(?a,18,?b);
  id Tcol(?a,-2,?b) = Tcol(?a,19,?b);
  id Tcol(?a,-3,?b) = Tcol(?a,20,?b);
  id Fcol(?a,-1,?b) = Fcol(?a,18,?b);
  id Fcol(?a,-2,?b) = Fcol(?a,19,?b);
  id Fcol(?a,-3,?b) = Fcol(?a,20,?b);
endrepeat;
multiply Fcol(18,19,20);"""

FUNCTIONS = {
    "self-energy": (["fg"], ["fg"], {}),
    "three-gluon": (["fg", "fg"], ["fg"], {"PRECOLOUR": PROJECT_F}),
}


@pytest.fixture(scope="module")
def lq_models(tmp_path_factory, lq_loops):
    root = tmp_path_factory.mktemp("lq") / "models"
    martin_model(lq_loops, "LQ", drop_unsupported=True).write(str(root))
    return root


def _loops_of(runner, models, root, function, field, n):
    incoming, outgoing, folds = FUNCTIONS[function]
    problem = Problem("LQ", incoming, outgoing, folds=folds,
                      qgraf_extra=f"true = iprop[{field}, 1, {n}] ;")
    out = runner.run(problem, str(root / f"{function.replace('-', '_')}_{field}"), str(models))
    assert out.status == "ok", f"{function} {field}: {out.message} {out.failures}"
    return out.form_result


@pytest.mark.parametrize("function, legs", [("self-energy", 2), ("three-gluon", 3)])
def test_a_scalar_triplet_is_a_quarter_of_a_dirac_triplet(runner, lq_models, tmp_path,
                                                          function, legs):
    scalar = _loops_of(runner, lq_models, tmp_path, function, "fS1", legs)
    quark = _loops_of(runner, lq_models, tmp_path, function, "ft", legs)
    result = compare(runner.form, scalar, quark, left_statements="multiply 4;",
                     common_rules={"mIRA": "0"})
    assert result.left_terms > 0, "the S1 loops vanished"
    assert result.verdict == "equal", (result.verdict, result.difference[:3000])


def test_the_scalar_self_energy_pole_is_transverse_and_mass_free(runner, lq_models, tmp_path):
    """-(q^2 g - q q) g^2 T_F/(48 pi^2 ep): no MS1^2 term (the seagull
    cancels it), no mIRA^2 term, and T_F/48 = 1/96."""
    from tools.martin.run import print_result
    text = print_result(runner.form, _loops_of(runner, lq_models, tmp_path, "self-energy", "fS1", 2))
    assert "MS1" not in text and "mIRA" not in text
    terms = [t for t in text.split("\n") if "ee(" in t]
    assert len(terms) == 2
    assert "+ 1/96*" in text and "- 1/96*" in text and "q1.q1" in text
