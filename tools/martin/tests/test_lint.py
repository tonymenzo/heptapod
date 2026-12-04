"""
# test_lint.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The MaRTIn model linter on MaRTIn's own Standard Model, and on copies of
it with one realistic mistake made.

The SM must pass without errors: it is the model MaRTIn ships and its
example runs with. Its 16 warnings are true statements about it -- FF lists
nine neutrino-photon/-Higgs/-G0 vertices its QGRAF file never defines, four
generic-class functions belong to vertices commented out there, and the
Goldstones have no external-leg rules.

Each mutation is a mistake MaRTIn itself does not report. The FF swap is
the one that matters most: MaRTIn pairs FF and VERTICES by position, so it
would substitute the photon coupling into the Higgs vertex and the other
way round, and compute.
"""

import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

from tools.martin.lint import lint_files, summarise

FIXTURE = Path(__file__).parent / "fixtures" / "martin_sm"


def _copy(tmp_path):
    out = tmp_path / "sm"
    shutil.copytree(FIXTURE, out)
    return out


def _lint(model_dir):
    return lint_files([str(model_dir / "sm.prop.lag"), str(model_dir / "sm.vrtx.lag")],
                      [str(model_dir / "model_SM")])


def _edit_fold(path, fold, transform):
    """Apply ``transform`` to the body of one fold only."""
    text = path.read_text()
    pattern = re.compile(rf"(\*--#\[ {fold} :\n)(.*?)(\*--#\] {fold} :)", re.S)
    m = pattern.search(text)
    assert m, fold
    path.write_text(text[:m.start(2)] + transform(m.group(2)) + text[m.end(2):])


def _checks(findings, severity="error"):
    return Counter(f.check for f in findings if f.severity == severity)


def test_martins_standard_model_has_no_errors():
    findings = _lint(FIXTURE)
    errors, warnings = summarise(findings)
    assert errors == 0, [f.message for f in findings if f.severity == "error"]
    assert _checks(findings, "warning") == {
        "ff-unknown": 9, "generic-unknown-function": 4, "no-external-rule": 3,
    }


def test_a_misaligned_ff_list_is_caught(tmp_path):
    """Swap the photon and Higgs electron vertices in FF only. Both lists
    keep their length; only the pairing with VERTICES is wrong."""
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "FF",
               lambda body: body.replace("Feea", "TMP").replace("Feeh", "Feea").replace("TMP", "Feeh"))
    findings = _lint(sm)
    messages = [f.message for f in findings if f.check == "alignment"]
    assert len(messages) == 2
    assert any("vaee" in m and "Feeh" in m for m in messages)
    assert any("vhee" in m and "Feea" in m for m in messages)


def test_a_short_vertices_list_is_caught(tmp_path):
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "VERTICES", lambda body: body.replace("vaee,", "", 1))
    checks = _checks(_lint(sm))
    assert checks["ff-vertices-length"] == 1
    # Every pairing after the gap shifts: the alignment check sees that too.
    assert checks["alignment"] > 0


def test_uneven_chiral_lists_are_caught(tmp_path):
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "VVACOUPL", lambda body: body.replace("vzeel,", "", 1))
    assert _checks(_lint(sm))["generic-length"] == 1


def test_fermion_order_is_checked(tmp_path):
    sm = _copy(tmp_path)
    text = (sm / "sm.vrtx.lag").read_text().replace("[fU,fu,g;", "[fu,fU,g;", 1)
    (sm / "sm.vrtx.lag").write_text(text)
    messages = [f.message for f in _lint(sm) if f.check == "fermion-order"]
    assert len(messages) == 2 and all("[fu,fU,g]" in m.replace("'", "").replace(" ", "")
                                      for m in messages)


def test_a_generic_class_with_legs_in_the_wrong_order(tmp_path):
    """SVV wants the scalar first; MaRTIn would put g^{mu nu} on the wrong legs."""
    sm = _copy(tmp_path)
    text = (sm / "sm.vrtx.lag").read_text()
    m = re.search(r"\[h,(\w+),(\w+);vfunct='VHZZ'\]", text)
    assert m
    text = text.replace(m.group(0), f"[{m.group(1)},{m.group(2)},h;vfunct='VHZZ']")
    (sm / "sm.vrtx.lag").write_text(text)
    assert _checks(_lint(sm))["generic-shape"] == 1


@pytest.mark.parametrize("fold", ["INSERTCOUPLINGS", "VVACOUPR", "DEF"])
def test_a_missing_fold_is_caught(tmp_path, fold):
    sm = _copy(tmp_path)
    text = (sm / "model_SM").read_text()
    text = re.sub(rf"\*--#\[ {fold} :.*?\*--#\] {fold} :\n", "", text, flags=re.S)
    (sm / "model_SM").write_text(text)
    assert _checks(_lint(sm))["fold-missing"] == 1


def test_an_unordered_mass_is_caught(tmp_path):
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "AMASSES", lambda body: body.replace("Mbottom,", "", 1))
    checks = _checks(_lint(sm))
    assert checks["mass-order"] == 1 and checks["mass-count"] == 1


def test_an_unsubstituted_propagator_and_vertex(tmp_path):
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "INSERTPROPAGATORS",
               lambda body: re.sub(r"id Dgh\(.*?;", "", body, flags=re.S))
    _edit_fold(sm / "model_SM", "INSERTVERTICES",
               lambda body: re.sub(r"id Vggg\(.*?;", "", body, count=1, flags=re.S))
    checks = _checks(_lint(sm))
    assert checks["pfunct-unsubstituted"] == 1
    assert checks["vertex-unsubstituted"] == 1


def test_an_undeclared_coupling_symbol(tmp_path):
    sm = _copy(tmp_path)
    _edit_fold(sm / "model_SM", "vVVVgenCOUP", lambda body: body.replace("vaww", "vawwTypo"))
    assert _checks(_lint(sm))["coupling-undeclared"] == 1


def test_a_line_qgraf_cannot_read_is_caught_and_split_statements_are_read(tmp_path):
    """QGRAF stops on a line over 80 characters ("line too long"); it reads
    a statement across lines, and so must the linter."""
    sm = _copy(tmp_path)
    vrtx = sm / "sm.vrtx.lag"
    before = _lint(sm)
    text = vrtx.read_text()
    text = text.replace("[fE,fe,a;", "[fE,\n   fe,a;", 1)
    vrtx.write_text("* " + "x" * 90 + "\n" + text)
    findings = _lint(sm)
    long = [f for f in findings if f.check == "qgraf-syntax"]
    assert len(long) == 1 and "92 characters" in long[0].message and long[0].line == 1
    assert len(findings) == len(before) + 1


def test_the_tool_on_a_models_directory(tmp_path):
    import json
    from tools.martin import LintMartinModel
    models = tmp_path / "models"
    (models / "qgraf").mkdir(parents=True)
    (models / "form").mkdir()
    for name in ("sm.prop.lag", "sm.vrtx.lag"):
        shutil.copy(FIXTURE / name, models / "qgraf" / name)
    shutil.copy(FIXTURE / "model_SM", models / "form" / "model_SM")
    out = json.loads(LintMartinModel(base_directory=str(tmp_path), models_dir="models",
                                     qgraf_model="sm", form_model="SM")._run())
    assert out["clean"] is True and out["errors"] == 0 and out["warnings"] == 16
    missing = LintMartinModel(base_directory=str(tmp_path), models_dir="models",
                              qgraf_model="nope", form_model="SM")._run()
    assert missing.startswith("Error: File Not Found")
