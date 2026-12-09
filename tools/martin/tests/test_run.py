"""
# test_run.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Running MaRTIn: the problem file written from a description, what is
refused before MaRTIn runs, and -- with MaRTIn -- that a failing run is
reported as one, with MaRTIn's reason.
"""

import json
from pathlib import Path

import pytest

from tools.martin.run import (MartinRunError, MartinRunner, Problem, hint,
                              problem_text, superficial_degree)


def _folds(text):
    import re
    return dict(re.findall(r"\*--#\[ (\w+) :\n(.*?)\*--#\] \1 :", text, re.S))


def test_a_two_point_function_shares_its_momentum():
    text = problem_text(Problem("UFOSM", ["ft"], ["ft"]), order=1, eplim=-1)
    assert "in = ft[q1] ;" in text and "out = ft[q1] ;" in text
    assert "model = 'ufosm.prop.lag' ;" in text


def test_legs_are_numbered_through_unless_given():
    text = problem_text(Problem("X", ["fb", "fWp"], ["ft"]), order=0, eplim=-1)
    assert "in = fb[q1], fWp[q2] ;" in text and "out = ft[q3] ;" in text
    text = problem_text(Problem("X", ["fb[k1]", "fWp[k2]"], ["ft[k3]"]), order=0, eplim=-1)
    assert "in = fb[k1], fWp[k2] ;" in text
    with pytest.raises(MartinRunError, match="every leg or to none"):
        problem_text(Problem("X", ["fb[k1]", "fWp"], ["ft"]), order=0, eplim=-1)


def test_uv_uses_ira_and_expansion_expdeno():
    uv = problem_text(Problem("X", ["ft"], ["ft"]), order=1, eplim=-1)
    assert '#define IRA "1"' in uv and "EXPDENO" not in uv
    assert '#define FINALEPLIM "-1"' in uv
    assert "id eM(mIRA) = 1;" in _folds(uv)["FOLD5"]
    fin = problem_text(Problem("X", ["ft"], ["ft"], quantity="expansion"), order=2, eplim=0)
    assert '#define EXPDENO "2"' in fin and "IRA" not in fin


def test_user_folds_follow_docolour_and_defines_are_added():
    text = problem_text(Problem("X", ["ft"], ["ft"], folds={"FOLD1": "id nc = 3;"},
                                defines={"GAUGEG": "xi"}), order=1, eplim=-1)
    fold1 = _folds(text)["FOLD1"]
    assert fold1.index("#include docolour") < fold1.index("id nc = 3;")
    assert '#define GAUGEG "xi"' in text
    for fold in ("USERDEF", "TEST", "FOLD1", "FOLD2", "FOLD3", "FOLD4", "FOLD5"):
        assert fold in _folds(text)


def test_precolour_runs_once_before_the_first_docolour():
    """A model written by from_ufo calls docolour at the end of
    INSERTVERTICES and runs PRECOLOUR there; for other models FOLD1 does.
    PRECOLOURDONE keeps it from running twice."""
    from tools.martin.from_ufo import PRECOLOUR_HOOK
    text = problem_text(Problem("X", ["fg", "fg"], ["fg"], folds={"PRECOLOUR": "multiply 2;"}),
                        order=1, eplim=-1)
    folds = _folds(text)
    assert folds["PRECOLOUR"].strip() == "multiply 2;"
    assert '#define PRECOLOUR "1"' in text
    fold1 = folds["FOLD1"]
    assert fold1.index("#ifndef `PRECOLOURDONE'") < fold1.index("# PRECOLOUR") \
        < fold1.index(".sort") < fold1.index("#include docolour")
    assert "#ifndef `PRECOLOURDONE'" in PRECOLOUR_HOOK and ".sort" in PRECOLOUR_HOOK
    assert "PRECOLOUR" not in problem_text(Problem("X", ["fg"], ["fg"]), order=2, eplim=-1)


@pytest.mark.parametrize("kwargs, match", [
    (dict(scheme="DRED"), "scheme"),
    (dict(quantity="finite"), "quantity"),
    (dict(loops=3), "two-loop"),
    (dict(folds={"FOLD9": ""}), "unknown folds"),
    (dict(order=-1), "order"),
])
def test_bad_problems_are_refused(kwargs, match):
    with pytest.raises(MartinRunError, match=match):
        Problem("X", ["ft"], ["ft"], **kwargs)


@pytest.mark.parametrize("kinds, degree", [
    ("FF", 1), ("VV", 2), ("SS", 2), ("GG", 2), ("FFV", 0), ("VVV", 1), ("VVVV", 0), ("FFFF", 0)])
def test_superficial_degree(kinds, degree):
    assert superficial_degree(list(kinds)) == degree


def test_hints_name_the_fix():
    assert "sNDR" in hint("In NDR no g5s should ever appear in a trace.")
    assert hint("something else") is None


@pytest.fixture
def fake_runner(tmp_path, form_bin):
    (tmp_path / "martin").mkdir()
    (tmp_path / "martin" / "martin.py").write_text("")
    (tmp_path / "qgraf").write_text("")
    return MartinRunner(str(tmp_path / "martin"), str(tmp_path / "qgraf"), form_bin)


def test_a_model_missing_from_models_dir_is_refused(fake_runner, tmp_path):
    """martin.py would look in ~/.martin.conf's directories next, where a
    model of the same name -- MaRTIn's own SM -- may be found instead."""
    with pytest.raises(MartinRunError, match="martin.conf"):
        fake_runner.run(Problem("SM", ["ft"], ["ft"]), str(tmp_path / "run"), str(tmp_path / "models"))


def test_unknown_fields_and_existing_runs_are_refused(fake_runner, ufosm_models, tmp_path):
    with pytest.raises(MartinRunError, match="fields not in ufosm: top"):
        fake_runner.run(Problem("UFOSM", ["top"], ["top"]), str(tmp_path / "run"), str(ufosm_models))
    (tmp_path / "taken").mkdir()
    with pytest.raises(MartinRunError, match="exists"):
        fake_runner.run(Problem("UFOSM", ["ft"], ["ft"]), str(tmp_path / "taken"), str(ufosm_models))


# -- with MaRTIn --------------------------------------------------------------

def test_a_failing_diagram_fails_the_run_with_martins_reason(runner, ufosm_models, tmp_path):
    """The W self-energy has a gamma5 in its fermion loops, which NDR
    refuses. martin.py exits 0 regardless; the run must not."""
    out = runner.run(Problem("UFOSM", ["fWp"], ["fWp"]), str(tmp_path / "w_ndr"), str(ufosm_models))
    assert out.status == "failed" and out.form_result is None
    assert out.diagrams > 0 and out.failures
    assert "g5s" in out.failures[0].message
    assert Path(out.log).is_file()


def test_the_tool_runs_and_returns_the_pole(runner, ufosm_models, tmp_path):
    from tools.martin import RunMartin
    report = json.loads(RunMartin(
        base_directory=str(tmp_path), martin_path=str(Path(runner.martin).parent),
        qgraf_path=runner.qgraf, form_path=runner.form, name="top", model="UFOSM",
        incoming=["ft"], outgoing=["ft"], models_dir=str(ufosm_models))._run())
    assert report["status"] == "ok" and report["diagrams"] == 7 and report["order"] == 1
    assert "ep^-1" in report["result"]["expression"]
    assert Path(report["result"]["form"]).is_file()

    failed = json.loads(RunMartin(
        base_directory=str(tmp_path), martin_path=str(Path(runner.martin).parent),
        qgraf_path=runner.qgraf, form_path=runner.form, name="w", model="UFOSM",
        incoming=["fWp"], outgoing=["fWp"], models_dir=str(ufosm_models))._run())
    assert failed["status"] == "failed"
    assert "sNDR" in failed["failures"][0]["hint"]


def test_toy_template_and_a_zero_expansion(runner, tmp_path):
    """The skill's toy_model.fr through FeynRulesToUFO and WriteMartinModel (the
    martin arm's route from a stated Lagrangian), and X -> gamma gamma by
    expansion. Through order 0 it is exactly 0 -- the gauge-invariant structure
    k1.k2 g - k2 k1 is O(p^2) -- and the tool says so (a bare 0 reads like a
    broken setup); at order 2 it is not."""
    from config_resolve import resolve_path
    from tools.feynrules.feynrules import FeynRulesToUFOTool
    from tools.martin import RunMartin, WriteMartinModel
    fr, ws = resolve_path("feynrules_path"), resolve_path("wolframscript_path")
    if not fr or not ws:
        pytest.skip("feynrules_path / wolframscript_path not configured")
    template = Path(__file__).resolve().parents[3] / "skills" / "martin" / "references" / "toy_model.fr"
    ufo = json.loads(FeynRulesToUFOTool(base_directory=str(tmp_path), feynrules_path=fr, wolframscript_path=ws,
                                        model_path=str(template), lagrangian="LToy", load_sm=False,
                                        output_dir=str(tmp_path / "toy_ufo"))._run())
    assert ufo["ok"], ufo
    model = json.loads(WriteMartinModel(base_directory=str(tmp_path), model=str(tmp_path / "toy_ufo"),
                                        name="toy", models_dir=str(tmp_path / "models"))._run())
    assert model["status"] == "ok", model
    common = dict(base_directory=str(tmp_path), martin_path=str(Path(runner.martin).parent),
                  qgraf_path=runner.qgraf, form_path=runner.form, model="toy", incoming=["fX0"],
                  outgoing=["fa", "fa"], quantity="expansion", models_dir=str(tmp_path / "models"),
                  runs_dir=str(tmp_path / "runs"), scheme="sNDR")   # yP: a gamma5 in the trace
    zero = json.loads(RunMartin(name="o0", order=0, **common)._run())
    assert zero["status"] == "ok" and "Raise order" in zero.get("hint", ""), json.dumps(zero)[:3000]
    two = json.loads(RunMartin(name="o2", order=2, **common)._run())
    assert two["status"] == "ok" and "hint" not in two, two


def test_make_is_handed_bash_because_the_makefile_times_form_with_the_shell(tmp_path):
    """MaRTIn's makefile runs `time form` under /bin/sh; dash has no `time`."""
    from tools.martin.run import _make_environment, hint
    (tmp_path / "bash").write_text("#!/bin/sh\n")
    (tmp_path / "bash").chmod(0o755)
    env = _make_environment({"MAKEFLAGS": "-k", "HOME": "/h"}, str(tmp_path))
    assert env["MAKEFLAGS"] == f"-k SHELL={tmp_path / 'bash'}" and env["PATH"] == str(tmp_path) and env["HOME"] == "/h"
    empty = tmp_path / "none"
    empty.mkdir()
    assert "MAKEFLAGS" not in _make_environment({}, str(empty))
    assert "bash" in hint("make: *** [Makefile:399: dia1.sav] Error 127")
