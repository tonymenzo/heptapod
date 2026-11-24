"""
# test_renormalise.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Counterterms and one-loop running read off MaRTIn's poles, against the
textbook, every input computed by MaRTIn from a written model:

  - the quark's field and mass counterterms in Feynman gauge,
    dZ = -C_F g^2/(16 pi^2 ep), dm = -3 C_F m g^2/(16 pi^2 ep);
  - QCD's beta function, from the quark and gluon self-energies and the
    quark-gluon vertex of MadGraph's sm: beta_0 = 11 N/3 - 2 n_f/3 with
    six flavours, 7 for N = 3; the gluon pole transverse;
  - the one-loop QCD mixing of the current-current operators (FeynRules
    UFO): gamma = (g^2/16 pi^2) [[-6/N, 6], [6, -6/N]], with the
    insertion poles M = [[2 C_F + 3/N, -3], [-3, 2 C_F + 3/N]] (Buras,
    hep-ph/9806471);
  - the Delta S = 2 operator, identical fermions: gamma = (g^2/16 pi^2)
    (6 - 6/N) -- which needs the projection to see a colour octet in one
    pairing of the legs as a singlet in the other.

And the projection's completeness check: the W exchange with its
Goldstone part (scalar x scalar) is not in the V-A basis, and says so.

QCD only throughout: one gluon propagator, or no electroweak boson.
"""

import pytest
import sympy as sp

from tools.martin.project import decompose, read_saved
from tools.martin.renormalise import beta, operator_mixing, two_point, vertex
from tools.martin.run import Problem

G, pi, nc = sp.symbols("G pi nc")
UNIT = G**2 / (16 * pi**2)
CF = (nc**2 - 1) / (2 * nc)
ONE_GLUON = "true = iprop[fg, 1, 1] ;"
NO_EW = "true = iprop[fa, fZ, fWp, fH, fG0, fGp, 0, 0] ;"


def _e(text):
    return sp.sympify(text.replace("^", "**"), locals={"G": G, "pi": pi, "nc": nc})


def _same(text, expected):
    return sp.simplify(_e(text) - expected) == 0


def _run(runner, root, name, models, problem):
    out = runner.run(problem, str(root / name), str(models))
    assert out.status == "ok", (name, out.message, out.failures)
    return out.form_result


@pytest.fixture(scope="module")
def cc4f(runner, cc4f_models, tmp_path_factory):
    root = tmp_path_factory.mktemp("cc4f_runs")
    legs = (["fc"], ["fs", "fu", "fdbar"])
    return {
        "quark": _run(runner, root, "quark", cc4f_models,
                      Problem("CCF", ["fc"], ["fc"], qgraf_extra=ONE_GLUON)),
        "loop": _run(runner, root, "loop", cc4f_models,
                     Problem("CCF", *legs, insertions=1, qgraf_extra=ONE_GLUON)),
        "tree": _run(runner, root, "tree", cc4f_models,
                     Problem("CCF", *legs, loops=0, quantity="expansion", order=0, insertions=1)),
        "w": _run(runner, root, "w", cc4f_models,
                  Problem("CCF", *legs, loops=0, quantity="expansion", order=0)),
    }


def test_the_quarks_counterterms_are_qcds(runner, cc4f):
    ct = two_point(runner.form, cc4f["quark"], "fermion")
    assert ct.decomposition.complete and not ct.notes
    assert _same(ct.values["dZ"], -CF * UNIT)
    mc = sp.Symbol("MC")
    dm = _e(ct.values["dM"]).subs(sp.Symbol("MC"), mc) - mc * _e(ct.values["dZ"])
    assert sp.simplify(dm - (-3 * CF * mc * UNIT)) == 0


def test_the_current_current_operators_mix_as_in_the_textbook(runner, cc4f):
    form = runner.form
    trees = {"O1": read_saved(form, cc4f["tree"], statements="id C1 = 1; id C2 = 0;"),
             "O2": read_saved(form, cc4f["tree"], statements="id C1 = 0; id C2 = 1;")}
    dzq = two_point(form, cc4f["quark"], "fermion").values["dZ"]
    m = operator_mixing(form, cc4f["loop"], trees, {"O1": "C1", "O2": "C2"}, f"2*({dzq})")
    assert m.decomposition.complete and not m.notes
    diag, off = (2 * CF + 3 / nc) * UNIT, -3 * UNIT
    assert _same(m.M["O1"]["O1"], diag) and _same(m.M["O2"]["O2"], diag)
    assert _same(m.M["O1"]["O2"], off) and _same(m.M["O2"]["O1"], off)
    assert _same(m.gamma["O1"]["O1"], -6 / nc * UNIT) and _same(m.gamma["O1"]["O2"], 6 * UNIT)
    assert _same(m.gamma["O2"]["O2"], -6 / nc * UNIT) and _same(m.gamma["O2"]["O1"], 6 * UNIT)


def test_the_delta_s_two_operator_runs_as_in_the_textbook(runner, ds2_models, tmp_path):
    legs = (["fs", "fdbar"], ["fd", "fsbar"])
    tree = _run(runner, tmp_path, "tree", ds2_models,
                Problem("DSB", *legs, loops=0, quantity="expansion", order=0, insertions=1))
    loop = _run(runner, tmp_path, "loop", ds2_models,
                Problem("DSB", *legs, insertions=1, qgraf_extra=ONE_GLUON))
    quark = _run(runner, tmp_path, "quark", ds2_models,
                 Problem("DSB", ["fd"], ["fd"], qgraf_extra=ONE_GLUON))
    dzq = two_point(runner.form, quark, "fermion").values["dZ"]
    m = operator_mixing(runner.form, loop, {"Q": read_saved(runner.form, tree, statements="id C3 = 1;")},
                        {"Q": "C3"}, f"2*({dzq})")
    assert m.decomposition.complete, m.decomposition.residual
    assert _same(m.gamma["Q"]["Q"], (6 - 6 / nc) * UNIT)


def test_qcds_beta_function_from_the_written_sm(runner, ufosm_models, tmp_path):
    form = runner.form
    quark = _run(runner, tmp_path, "quark", ufosm_models,
                 Problem("UFOSM", ["fu"], ["fu"], qgraf_extra=NO_EW))
    gluon = _run(runner, tmp_path, "gluon", ufosm_models,
                 Problem("UFOSM", ["fg"], ["fg"], qgraf_extra=NO_EW))
    loop = _run(runner, tmp_path, "vertex", ufosm_models,
                Problem("UFOSM", ["fu", "fg"], ["fu"], qgraf_extra=NO_EW))
    tree = _run(runner, tmp_path, "tree", ufosm_models,
                Problem("UFOSM", ["fu", "fg"], ["fu"], loops=0, quantity="expansion", order=0))
    dzq = two_point(form, quark, "fermion").values["dZ"]
    gl = two_point(form, gluon, "vector")
    assert not gl.notes and _same(gl.values["dM2"], 0)
    assert _same(gl.values["dZ"], (sp.Rational(5, 3) * nc - sp.Rational(4, 3) * 3) * UNIT)
    dv = vertex(form, loop, tree).values["dV"]
    assert _same(dv, -(CF + nc) * UNIT)
    b = beta("G", f"({dv}) - ({dzq}) - ({gl.values['dZ']})/2")
    assert _same(b, -(sp.Rational(11, 3) * nc - 4) * G**3 / (16 * pi**2))
    assert sp.simplify(_e(b).subs(nc, 3) * 16 * pi**2 / G**3) == -7
    # the same through the tool, the legs given per field: two quarks, one gluon
    import json
    from tools.martin import RenormaliseMartin
    out = json.loads(RenormaliseMartin(
        base_directory=str(tmp_path), form_path=form, mode="vertex", result=loop, tree=tree,
        coupling="G", legs=[{"dZ": dzq, "n": 2}, {"dZ": gl.values["dZ"], "n": 1}])._run())
    assert _same(out["values"]["beta"], -(sp.Rational(11, 3) * nc - 4) * G**3 / (16 * pi**2))


def test_the_projection_says_when_the_basis_is_short(runner, cc4f):
    """The W exchange's Goldstone part, a scalar x scalar structure from
    the light-quark Yukawas, is outside the V-A basis."""
    form = runner.form
    basis = {"O1": read_saved(form, cc4f["tree"], statements="id C1 = 1; id C2 = 0;"),
             "O2": read_saved(form, cc4f["tree"], statements="id C1 = 0; id C2 = 1;")}
    without = decompose(form, read_saved(form, cc4f["w"], statements="id ys = 0; id yup = 0; "
                                         "id ydo = 0; id yc = 0;"), basis)
    assert without.complete and _same(without.coefficients["O1"], 0)
    assert not decompose(form, read_saved(form, cc4f["w"]), basis).complete


def test_the_tools(runner, cc4f, tmp_path):
    import json
    from tools.martin import DecomposeMartinResult, RenormaliseMartin
    out = json.loads(RenormaliseMartin(
        base_directory=str(tmp_path), form_path=runner.form, mode="mixing", result=cc4f["loop"],
        tree=cc4f["tree"], operators={"O1": "C1", "O2": "C2"},
        legs_dZ="-G^2*(nc^2-1)/(16*nc*pi^2)")._run())
    assert out["complete"] and _same(out["gamma"]["O1"]["O2"], 6 * UNIT)
    field = json.loads(RenormaliseMartin(base_directory=str(tmp_path), form_path=runner.form,
                                         mode="field", kind="fermion", result=cc4f["quark"])._run())
    assert _same(field["values"]["dZ"], -CF * UNIT)
    dec = json.loads(DecomposeMartinResult(
        base_directory=str(tmp_path), form_path=runner.form, result=cc4f["w"],
        statements="id ys = 0; id yup = 0; id ydo = 0; id yc = 0;",
        basis={"O2": {"result": cc4f["tree"], "statements": "id C1 = 0; id C2 = 1;"}})._run())
    assert dec["complete"] and "MW^2" in dec["coefficients"]["O2"]


def test_legs_are_halved_by_the_tool():
    """legs -> 1/2 x sum n dZ (a phi psibar psi vertex: one scalar leg, two
    fermion legs), the input a hand-written legs_dZ easily gets wrong."""
    import json
    from tools.martin import RenormaliseMartin
    y = sp.Symbol("y")
    tool = RenormaliseMartin(base_directory=".", mode="vertex", result="x", tree="t", coupling="y",
                             legs=[{"dZ": "-nc*y^2/(8*pi^2)", "n": 1}, {"dZ": "-y^2/(32*pi^2)", "n": 2}])
    got = _e(tool._legs_dZ())
    assert sp.simplify(got - (-nc * y**2 / (16 * pi**2) - y**2 / (32 * pi**2))) == 0
    both = RenormaliseMartin(base_directory=".", mode="vertex", result="x", tree="t",
                             legs=[{"dZ": "a"}], legs_dZ="a")
    assert "not both" in both._run()
    bad = RenormaliseMartin(base_directory=".", mode="vertex", result="x", tree="t",
                            legs=[{"dZ": "a", "n": 0}])
    assert "positive integer" in bad._run()
