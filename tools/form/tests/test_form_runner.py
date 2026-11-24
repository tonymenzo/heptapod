"""
# test_form_runner.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The FORM runner: output parsing, error parsing, and execution.

The parsing tests pin behaviour observed from FORM 5.0.2 itself, and need no
FORM install. Two properties are easy to lose:

  WRAPPING. FORM wraps a #write at its line size (255 at most) with indented
  continuation lines, and splits a number too long for one line with a
  trailing backslash. A parser that reads one line per marker returns a
  truncated expression that still parses as a valid, wrong one.

  ERRORS. FORM reports errors on stdout, not stderr, and an error raised
  while a #write is half done lands mid-line after the text already written.
"""

import json
import os
import stat

import pytest

from tools.form.form_runner import (
    FormRunner,
    _parse_diagnostics,
    _parse_errors,
    _parse_structured_output,
    resolve_form,
    tform_for,
)


# ---------------------------------------------------------------------------
# Parsing (no FORM needed)
# ---------------------------------------------------------------------------

def test_empty_output_parses_to_nothing():
    assert _parse_structured_output("") == {
        "symbolic": {}, "numerical": {}, "status": None,
    }


def test_a_wrapped_expression_is_rejoined():
    # Verbatim FORM 5.0.2 output at the default line size.
    stdout = (
        "SYMBOLIC_RESULT[T]: 64*m^4 + 32*(p1.p2)*m^2 + 32*(p1.p3)*(p2.p4) + 32*(p1.p4)*\n"
        "      (p2.p3) + 32*(p3.p4)*m^2\n"
    )
    parsed = _parse_structured_output(stdout)
    assert parsed["symbolic"]["T"] == (
        "64*m^4 + 32*(p1.p2)*m^2 + 32*(p1.p3)*(p2.p4) + 32*(p1.p4)*"
        "(p2.p3) + 32*(p3.p4)*m^2"
    )


def test_a_split_number_is_rejoined_without_the_backslash():
    stdout = (
        "SYMBOLIC_RESULT[F]: 1234567890\\\n"
        "      0987654321*x^2 + 1/3*x\n"
        "STATUS: complete\n"
    )
    parsed = _parse_structured_output(stdout)
    assert parsed["symbolic"]["F"] == "12345678900987654321*x^2 + 1/3*x"
    assert parsed["status"] == "complete"


def test_the_statistics_block_is_not_swallowed():
    """FORM's statistics open with an unindented `Time =` line, which ends
    the record even though the lines after it are indented."""
    stdout = (
        "SYMBOLIC_RESULT[T]: 2*x\n"
        "\n"
        "Time =       0.00 sec    Generated terms =          8\n"
        "               T         Terms in output =          5\n"
    )
    assert _parse_structured_output(stdout)["symbolic"]["T"] == "2*x"


def test_a_trailing_semicolon_is_dropped():
    parsed = _parse_structured_output("SYMBOLIC_RESULT[a]: x+1;\n")
    assert parsed["symbolic"]["a"] == "x+1"


def test_numerical_results_become_floats():
    parsed = _parse_structured_output(
        "NUMERICAL_RESULT[cf]: 4/3\n"
        "NUMERICAL_RESULT[w]: 1.25e-05\n"
        "NUMERICAL_RESULT[s]: x+1\n"
    )
    assert parsed["numerical"]["cf"] == pytest.approx(4 / 3)
    assert parsed["numerical"]["w"] == pytest.approx(1.25e-5)
    # Not a number: kept as the string, not dropped.
    assert parsed["numerical"]["s"] == "x+1"


def test_errors_are_parsed_and_the_terminating_lines_dropped():
    stdout = (
        "bad.frm Line 1 --> Illegal name: '=x'\n"
        "bad.frm Line 1 --> Illegally formed name in symbol statement\n"
        "Program terminating at bad.frm Line 1 --> \n"
        "Terminate called from pre.c:1086 (PreProcessor)\n"
    )
    assert _parse_errors(stdout) == [
        {"file": "bad.frm", "line": 1, "message": "Illegal name: '=x'"},
        {"file": "bad.frm", "line": 1,
         "message": "Illegally formed name in symbol statement"},
    ]


def test_a_runtime_error_takes_its_place_from_the_terminating_line():
    # Verbatim FORM 5.0.2: a runtime error prints no location of its own.
    stdout = (
        "Gamma5 not allowed in n-trace\n"
        "Program terminating at dn.frm Line 9 --> \n"
        "Terminate called from opera.c:1397 (TraceN)\n"
    )
    assert _parse_errors(stdout) == [
        {"file": "dn.frm", "line": 9, "message": "Gamma5 not allowed in n-trace"},
    ]


def test_a_warning_is_not_an_error():
    # Verbatim FORM 5.0.2, Dimension D declared before Symbols D.
    stdout = (
        "dn.frm Line 2 --> Warning: Implicit declaration of D as a symbol\n"
        "Gamma5 not allowed in n-trace\n"
        "Program terminating at dn.frm Line 6 --> \n"
    )
    errors, warnings = _parse_diagnostics(stdout)
    assert [e["message"] for e in errors] == ["Gamma5 not allowed in n-trace"]
    assert warnings[0]["message"].startswith("Warning: Implicit declaration")


def test_an_error_after_a_half_written_line_is_still_found():
    stdout = "R: e0.frm Line 6 ==> G is not an expression\n"
    assert _parse_errors(stdout) == [
        {"file": "e0.frm", "line": 6, "message": "G is not an expression"},
    ]


# ---------------------------------------------------------------------------
# Resolution (no FORM needed)
# ---------------------------------------------------------------------------

def test_an_explicit_path_is_used_verbatim():
    assert resolve_form("/opt/form/bin/form") == "/opt/form/bin/form"


def test_a_directory_resolves_to_the_form_inside_it(tmp_path):
    assert resolve_form(str(tmp_path)) == str(tmp_path / "form")


def test_the_placeholder_is_not_a_path(monkeypatch):
    monkeypatch.setenv("FORM_PATH", "/env/form")
    assert resolve_form("/path/to/form") == "/env/form"


def test_tform_is_found_beside_form(tmp_path):
    tform = tmp_path / "tform"
    tform.write_text("#!/bin/sh\n")
    tform.chmod(tform.stat().st_mode | stat.S_IEXEC)
    assert tform_for(str(tmp_path / "form")) == str(tform)


def test_an_illegal_define_name_fails_before_form_runs(tmp_path):
    prog = tmp_path / "p.frm"
    prog.write_text(".end\n")
    result = FormRunner(form_path="/nonexistent/form").run_script(
        str(prog), defines={"bad-name": "1"}
    )
    assert not result.success
    assert "bad-name" in result.stderr


# ---------------------------------------------------------------------------
# Execution (FORM needed)
# ---------------------------------------------------------------------------

TRACE_PROGRAM = """\
Off statistics;
Vectors p1,p2,p3,p4;
Indices mu,nu;
Symbols m;
CFunction SP(symmetric);
Local T = (g_(1,p1)+m)*g_(1,mu)*(g_(1,p2)-m)*g_(1,nu)
         *g_(2,p3)*g_(2,mu)*g_(2,p4)*g_(2,nu);
trace4,1;
trace4,2;
contract;
id p1?.p2? = SP(p1,p2);
.sort
Format Mathematica;
Format 255;
#write "SYMBOLIC_RESULT[T]: %E", T
#write "STATUS: complete"
"""


def test_a_trace_runs_and_writes_a_sidecar(form_available, tmp_path):
    result = FormRunner().run_code(TRACE_PROGRAM, working_dir=str(tmp_path))
    assert result.success, result.stdout
    # (p1slash+m) gamma^mu (p2slash-m) gamma^nu traced against a massless
    # line: the m^2 term of the first trace survives only against p3.p4.
    assert result.parsed_results["symbolic"]["T"] == (
        "32*SP[p1,p3]*SP[p2,p4] + 32*SP[p1,p4]*SP[p2,p3] + 32*SP[p3,p4]*m^2"
    )
    sidecar = json.loads(open(result.results_path).read())
    assert sidecar["symbolic"]["T"] == result.parsed_results["symbolic"]["T"]
    assert sidecar["status"] == "complete"


def test_a_missing_end_is_appended(form_available, tmp_path):
    result = FormRunner().run_code(
        'Off statistics;\nSymbols x;\nLocal F = (1+x)^2;\n.sort\n'
        '#write "SYMBOLIC_RESULT[F]: %E", F\n',
        working_dir=str(tmp_path),
    )
    assert result.success, result.stdout
    assert result.parsed_results["symbolic"]["F"] == "1 + 2*x + x^2"


def test_defines_reach_the_preprocessor(form_available, tmp_path):
    result = FormRunner().run_code(
        "Off statistics;\nSymbols x;\nLocal F = x^`N';\n.sort\n"
        '#write "SYMBOLIC_RESULT[F]: %E", F\n',
        working_dir=str(tmp_path),
        defines={"N": 7},
    )
    assert result.success, result.stdout
    assert result.parsed_results["symbolic"]["F"] == "x^7"


def test_an_error_is_a_failure_with_its_line(form_available, tmp_path):
    result = FormRunner().run_code(
        "Symbols x;\nLocal F = x;\nid y = 2;\n.sort\n",
        working_dir=str(tmp_path),
    )
    assert not result.success
    assert result.results_path is None
    assert result.errors[0]["line"] == 3
    assert "Undeclared variable y" in result.errors[0]["message"]
    # The bare filename, not the absolute path FORM would otherwise wrap.
    assert os.sep not in result.errors[0]["file"]


def test_a_runtime_error_is_reported_with_its_message(form_available, tmp_path):
    result = FormRunner().run_code(
        "Off statistics;\nDimension D;\nSymbols D;\nIndices mu;\n"
        "Local T = g5_(1)*g_(1,mu)*g_(1,mu);\ntracen,1;\n.sort\n",
        working_dir=str(tmp_path),
    )
    assert not result.success
    assert [e["message"] for e in result.errors] == ["Gamma5 not allowed in n-trace"]
    # `Dimension D;` before `Symbols D;` declares D implicitly, with a warning.
    assert result.warnings


def test_tform_runs_with_workers(form_available, tmp_path):
    result = FormRunner(workers=2).run_code(TRACE_PROGRAM, working_dir=str(tmp_path))
    assert result.success, result.stdout
    assert "SP[p3,p4]*m^2" in result.parsed_results["symbolic"]["T"]


def test_a_timeout_is_a_failure(form_available, tmp_path):
    # Enough terms that FORM cannot finish within a fraction of a second.
    result = FormRunner(timeout_sec=0.2).run_code(
        "Off statistics;\nSymbols a,b,c,d,e;\nLocal F = (a+b+c+d+e)^400;\n.sort\n",
        working_dir=str(tmp_path),
    )
    assert not result.success
    assert "Timeout" in result.stderr
