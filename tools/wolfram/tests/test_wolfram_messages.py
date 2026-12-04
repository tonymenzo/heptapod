#!/usr/bin/env python3
"""
# test_wolfram_messages.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Wolfram messages and unevaluated results. A script that solves
{D[V,x], D[V,y]} /. {...} == {0, 0}, a list == list that is False, gets
every later result back unevaluated ("... /. False", D[...]);
RunWolframScript reports such a run as failed, and messages alone as a
warning.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.wolfram.run_wolfram_tool import _build_result_output
from tools.wolfram.wolfram_runner import WolframResult, parse_messages


def _result(stdout="", symbolic=None, numerical=None, messages=None):
    return WolframResult(
        success=True, return_code=0, stdout=stdout, stderr="", execution_time_s=0.1,
        script_path="/x/scripts/s.wl",
        parsed_results={"symbolic": symbolic or {}, "numerical": numerical or {}, "latex": {}, "status": None},
        messages=parse_messages(stdout) if messages is None else messages,
    )


_STDOUT = """
Solve::naqs: False is not a quantified system of equations and inequalities.
Part::partw: Part 1 of {} does not exist.
                                 1
Power::infy: Infinite expression - encountered.
                                 0
SYMBOLIC_RESULT[sol]: {muH -> mH^2/2, muS -> mS^2/2} /. False
SYMBOLIC_RESULT[mass]: D[V, x] /. {x -> v}
"""


def test_messages_are_read_from_stdout():
    assert parse_messages(_STDOUT) == [
        "Solve::naqs: False is not a quantified system of equations and inequalities.",
        "Part::partw: Part 1 of {} does not exist.",
        "Power::infy: Infinite expression - encountered.",
    ]
    assert parse_messages("SYMBOLIC_RESULT[a]: x::y\nPrint text") == []


def test_a_rule_applied_to_false_fails_the_run_and_lists_the_messages():
    out = _build_result_output(_result(_STDOUT, symbolic={
        "sol": "{muH -> mH^2/2, muS -> mS^2/2} /. False",
        "mass": "D[V, x] /. {x -> v}"}))
    assert out["success"] is False and out["status"] == "failed"
    assert out["messages"][0].startswith("Solve::naqs")
    assert any("SYMBOLIC_RESULT[sol]" in f and "Thread[" in f for f in out["failures"])
    assert any("SYMBOLIC_RESULT[mass]" in f and "D[...]" in f for f in out["failures"])
    assert "do not use these results" in out["error_hint"] and "stdout" in out


def test_messages_alone_are_a_warning():
    out = _build_result_output(_result(
        "NIntegrate::slwcon: Numerical integration converging too slowly.\nNUMERICAL_RESULT[x]: 1.5",
        numerical={"x": 1.5}))
    assert out["success"] is True and out["status"] == "warning"
    assert out["messages"] == ["NIntegrate::slwcon: Numerical integration converging too slowly."]
    assert "message" in out["warnings"][0]


def test_an_unevaluated_head_without_messages_is_a_warning_and_a_held_one_nothing():
    out = _build_result_output(_result(symbolic={"I": "Integrate[Exp[-x^4] Log[x]^3/(1+x), x]"}))
    assert out["success"] is True and out["status"] == "warning"
    assert "Integrate[...]" in out["warnings"][0]
    held = _build_result_output(_result(symbolic={"I": "HoldForm[D[f[x], x]]"}))
    assert held["status"] == "ok" and "warnings" not in held


def test_a_clean_result_is_ok():
    out = _build_result_output(_result("SYMBOLIC_RESULT[d]: 2*x\n", symbolic={"d": "2*x"},
                                       numerical={"w": 2.3e-7}))
    assert out["success"] is True and out["status"] == "ok"
    assert "messages" not in out and "warnings" not in out and "failures" not in out


def test_failed_is_still_failed():
    out = _build_result_output(_result(symbolic={"f": "$Failed"}))
    assert out["success"] is False and "$Failed" in out["failures"][0]


def test_wolframscript_run_reports_the_failed_solve():
    """With wolframscript installed: the reported script fails; a clean one stays ok."""
    from tools.wolfram import RunWolframScript, WolframRunner, resolve_wolframscript
    try:
        available, _ = WolframRunner().check_available()
    except Exception:
        available = False
    if not available:
        print("SKIP: wolframscript not available")
        return
    tmp = tempfile.mkdtemp()
    try:
        tool = RunWolframScript(base_directory=tmp, wolframscript_path=resolve_wolframscript())
        bad = json.loads(tool.execute(code=(
            "V = -muH^2 x^2/2 - muS^2 y^2/2 + x^4 + y^4;\n"
            "sol = Solve[{D[V, x], D[V, y]} /. {x -> 1, y -> 2} == {0, 0}, {muH, muS}];\n"
            "Print[\"SYMBOLIC_RESULT[sol]: \", sol[[1]]];\n"
            "Print[\"SYMBOLIC_RESULT[m]: \", D[V /. sol[[1]], 1]];\n")))
        assert bad["success"] is False and bad["status"] == "failed", bad
        assert bad["messages"], bad
        good = json.loads(tool.execute(code="Print[\"SYMBOLIC_RESULT[d]: \", D[x^3, x]];"))
        assert good["success"] is True and good["status"] == "ok", good
        assert good["symbolic"]["d"] == "3*x^2"
    finally:
        shutil.rmtree(tmp)
