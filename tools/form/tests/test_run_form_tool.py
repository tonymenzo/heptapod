"""
# test_run_form_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

RunFormScript and RunFormScriptBatch: what the agent sees.
"""

import json

from tools.form import RunFormScript, RunFormScriptBatch

SQUARE = (
    "Off statistics;\nSymbols x;\nLocal F = (x+`K')^2;\n.sort\n"
    "Format Mathematica;\n"
    '#write "SYMBOLIC_RESULT[F]: %E", F\n'
    '#write "STATUS: complete"\n'
)


def _run(tool) -> dict:
    return json.loads(tool._run())


def test_code_and_script_path_are_exclusive(tmp_path):
    neither = RunFormScript(base_directory=str(tmp_path))._run()
    both = RunFormScript(
        code="Symbols x;", script_path="a.frm", base_directory=str(tmp_path)
    )._run()
    assert "Missing Parameter" in neither
    assert "Conflicting Parameters" in both


def test_inline_code_is_saved_under_its_name(form_available, tmp_path):
    out = _run(RunFormScript(
        code=SQUARE, script_name="sq", defines={"K": "1"},
        base_directory=str(tmp_path),
    ))
    assert out["success"], out
    assert out["script_path"] == str(tmp_path / "scripts" / "sq.frm")
    assert out["symbolic"]["F"] == "1 + 2*x + x^2"
    assert out["status"] == "complete"
    # Parsed results present, so raw stdout is left out.
    assert "stdout" not in out


def test_a_relative_script_path_is_under_base_directory(form_available, tmp_path):
    (tmp_path / "sq.frm").write_text(SQUARE + ".end\n")
    out = _run(RunFormScript(
        script_path="sq.frm", defines={"K": "2"}, base_directory=str(tmp_path),
    ))
    assert out["success"], out
    assert out["symbolic"]["F"] == "4 + 4*x + x^2"


def test_a_failure_carries_the_error_and_its_line(form_available, tmp_path):
    out = _run(RunFormScript(
        code="Symbols x;\nLocal F = x;\nid y = 2;\n.sort\n",
        base_directory=str(tmp_path),
    ))
    assert not out["success"]
    assert out["error_hint"].endswith("line 3: Undeclared variable y")
    assert out["errors"][0]["line"] == 3
    assert "stdout" in out


def test_an_imaginary_unit_is_flagged(form_available, tmp_path):
    out = _run(RunFormScript(
        code=(
            "Off statistics;\nSymbols x;\nLocal F = i_*x;\n.sort\n"
            "Format Mathematica;\n"
            '#write "SYMBOLIC_RESULT[F]: %E", F\n'
        ),
        base_directory=str(tmp_path),
    ))
    assert out["success"], out
    assert any("i_" in w for w in out["warnings"])


def test_a_batch_keeps_input_order(form_available, tmp_path):
    (tmp_path / "sq.frm").write_text(SQUARE + ".end\n")
    (tmp_path / "bad.frm").write_text("Symbols x;\nLocal F = y;\n.end\n")
    out = _run(RunFormScriptBatch(
        script_paths=["bad.frm", "sq.frm"], defines={"K": "3"},
        base_directory=str(tmp_path),
    ))
    assert (out["total_scripts"], out["succeeded"], out["failed"]) == (2, 1, 1)
    assert not out["results"][0]["success"]
    assert out["results"][1]["symbolic"]["F"] == "9 + 6*x + x^2"
