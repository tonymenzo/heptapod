"""
# test_sandbox_paths.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The <sandbox> placeholder in path arguments. Regression (higgs-exotic): an
agent passed ufo_path "<sandbox>/assays/higgs-exotic/mg5/UFO_alp_mg", the
form tools and records print paths in, and got "Path Not Found".
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tools  # noqa: F401  (installs the placeholder mapping)
from tools.sandbox_paths import strip_placeholder


def test_a_leading_placeholder_maps_to_a_path_in_the_sandbox():
    assert strip_placeholder("<sandbox>/assays/mg5/UFO_alp_mg") == "assays/mg5/UFO_alp_mg"
    assert strip_placeholder("<sandbox>") == "."
    assert strip_placeholder("<sandbox>/") == "."
    assert strip_placeholder(" <SANDBOX>//cards/run.cmnd") == "cards/run.cmnd"
    assert strip_placeholder(["<sandbox>/a", "b"]) == ["a", "b"]
    assert strip_placeholder({"lhe": "<sandbox>/x.lhe", "n": 3}) == {"lhe": "x.lhe", "n": 3}


def test_other_values_are_untouched():
    for value in ("cards/<sandbox>/x", "<sandboxed>/x", "/abs/path", "", 3, None, "x <sandbox>"):
        assert strip_placeholder(value) == value


def test_every_heptapod_tool_call_sees_the_mapped_path(tmp_path):
    from tools.wolfram import RunWolframScript

    (tmp_path / "scripts").mkdir()
    tool = RunWolframScript(base_directory=str(tmp_path), wolframscript_path="/nonexistent/wolframscript")
    seen = {}

    def _run(self):
        seen["script_path"] = self.script_path
        return json.dumps({"ok": True})

    original = RunWolframScript._run
    RunWolframScript._run = _run
    try:
        tool.execute(script_path="<sandbox>/scripts/a.wl")
        assert seen["script_path"] == "scripts/a.wl"
        tool.execute(script_path=str(tmp_path / "scripts" / "b.wl"))
        assert seen["script_path"] == "scripts/b.wl"
    finally:
        RunWolframScript._run = original


def test_tools_of_other_packages_are_left_alone():
    from orchestral.tools.base.field_utils import RuntimeField
    from orchestral.tools.base.tool import BaseTool

    class Echo(BaseTool):
        path: str = RuntimeField(description="a path")

        def _run(self):
            return self.path

    Echo.__module__ = "someone_else.tools"
    assert Echo().execute(path="<sandbox>/x") == "<sandbox>/x"


def test_an_absolute_path_inside_the_sandbox_is_made_relative(tmp_path):
    # Regression (higgs-exotic): ufo_path "/.../workspace/assays/higgs-exotic/mg5/UFO_alp_mg", an absolute
    # path inside the sandbox, failed with "UFO directory not found" because MadGraph's join strips the slash.
    from tools.sandbox_paths import relative_inside
    base = tmp_path / "workspace"
    (base / "mg5" / "UFO_x").mkdir(parents=True)
    assert relative_inside(str(base / "mg5" / "UFO_x"), str(base)) == "mg5/UFO_x"
    assert relative_inside(str(base), str(base)) == "."
    assert relative_inside([str(base / "a.lhe"), "b"], str(base)) == ["a.lhe", "b"]
    outside = str(tmp_path / "elsewhere" / "x")
    assert relative_inside(outside, str(base)) == outside
    assert relative_inside("mg5/UFO_x", str(base)) == "mg5/UFO_x"
    assert relative_inside(str(base / "x"), None) == str(base / "x")
