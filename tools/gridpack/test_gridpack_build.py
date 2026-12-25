#!/usr/bin/env python3
"""
# test_gridpack_build.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for GridpackBuildTool and its helpers.

No genproductions checkout, no CMSSW and no network: the tree is faked on
disk, and nothing is executed (run_build defaults to False).

Run with:
    python test_gridpack_build.py
"""

import json
import shutil
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import tools.gridpack.gridpack_build as gridpack_build
from tools.gridpack.gridpack_build import (
    GridpackBuildTool,
    _os_defaults,
    _poll_after,
    _ufo_mass_parameters,
    _mass_lines_to_add,
    _build_gridpack_script,
    _build_launch_command,
    _common_launch_dir,
    _container_for_arch,
    _parse_gridpack_log,
    _check_customizecards,
    _verify_build,
    _card_suffixes_read,
    _check_card_names,
    _check_built_params,
    _customize_requests,
    _parse_slha,
    _proc_card_model_path,
    _relative_carddir,
)

PROC_CARD_LOCAL_MODEL = """
# comment line
import model /models/MyBSM_UFO

define p = g u c d s b u~ c~ d~ s~ b~
generate p p > X X~, (X > c mu-), (X~ > c~ mu+)
output MyProc -nojpeg
"""

PROC_CARD_BARE_MODEL = """
import model sm
generate p p > t t~
output MyProc -nojpeg
"""

# Abridged from a real gridpack_generation log: a pilot run with the physics,
# then the grid-packing pass that legitimately reports zero.
LOG_TEXT = """
  === Results Summary for run: pilotrun tag: tag_1 ===

     Cross-section :   8.991e-06 +- 3.811e-08 pb
     Nb of events  :  1000

store_events
  === Results Summary for run: GridRun_234567 tag: tag_1 ===

     Cross-section :   0 +- 0 pb
Creating tarball
"""


# The per-OS default blocks of gridpack_generation.sh, cut unedited from two
# checkouts at LPC (2026-12-23): genproductions a7fbf78a (2026-01-30) knows
# EL7, EL8 and EL9; 21a9fc70d (2023-08-02) only SLC6 and SLC7.
FIXTURES = SCRIPT_PATH.parent / "tests" / "fixtures"
OS_DEFAULTS_NEW = (FIXTURES / "gridpack_generation_a7fbf78a_os_defaults.sh").read_text()
OS_DEFAULTS_OLD = (FIXTURES / "gridpack_generation_21a9fc70d_os_defaults.sh").read_text()

# Tests must not depend on the host's /cvmfs; one test patches it back.
gridpack_build.CVMFS_CMS = str(SCRIPT_PATH.parent / "no-cvmfs-in-tests")


def _fake_genproductions(root: Path, os_block: str = OS_DEFAULTS_NEW) -> Path:
    """Minimal tree with the one file the tool probes for, carrying the
    per-OS defaults of a current checkout."""
    mg5 = root / "genproductions" / "bin" / "MadGraph5_aMCatNLO"
    mg5.mkdir(parents=True)
    (mg5 / "gridpack_generation.sh").write_text("#!/bin/bash\n" + os_block
                                                + "echo fake\n")
    return mg5


def _cards(root: Path, name: str = "MyProc",
           proc_text: str = PROC_CARD_BARE_MODEL) -> Path:
    d = root / "cards" / name
    d.mkdir(parents=True)
    (d / f"{name}_proc_card.dat").write_text(proc_text)
    (d / f"{name}_run_card.dat").write_text("6800.0 = ebeam1\n")
    return d


# ====================================================================== #
# ======================= Helper-level tests =========================== #
# ====================================================================== #

# Unedited excerpts of LO_LQ_S1's parameters.py and particles.py (the UFO the
# LPC leptoquark gridpacks import): MS1 (external, block LQPARAM), MT (block
# MASS), WS1 (internal), and the particles t and S1m13.
LQ_UFO = FIXTURES / "LO_LQ_S1_excerpt"
LQ_CUSTOMIZE = """set param_card LQPARAM 1 1000.0
set param_card YUKS1RR 1 1 0.5
set param_card YUKS1LL 1 1 0.0
set param_card decay 9000005 Auto
"""


def test_mass_parameters_are_read_from_the_ufo():
    """
    S1's mass is MS1, in block LQPARAM: setting it needs a MASS 9000005 line
    too, which MG5 would leave at the default. The top's mass is in MASS
    already; widths and couplings are not masses.
    """
    m, err = _ufo_mass_parameters(str(LQ_UFO))
    assert err is None and set(m) == {("lqparam", (1,)), ("name", "ms1")}, (err, m)
    assert m[("lqparam", (1,))]["pdgs"] == [9000005]
    assert _mass_lines_to_add(LQ_CUSTOMIZE, m) == (["set param_card mass 9000005 1000.0"], [])
    # by name, and the last set counts
    assert _mass_lines_to_add("set param_card MS1 900\nset param_card MS1 1200\n", m) == (
        ["set param_card mass 9000005 1200.0"], [])
    # already there with the same value: nothing to add; another value: a conflict
    assert _mass_lines_to_add(LQ_CUSTOMIZE + "set param_card mass 9000005 1000\n", m) == ([], [])
    lines, conflicts = _mass_lines_to_add(LQ_CUSTOMIZE + "set param_card mass 9000005 900\n", m)
    assert lines == [] and "MASS 9000005 is set to 900.0" in conflicts[0], conflicts
    assert "LQPARAM 1 (MS1)" in conflicts[0]
    # a mass in the MASS block, a coupling, a commented line: nothing
    assert _mass_lines_to_add("set param_card MASS 6 173.0\nset param_card YUKS1RR 1 1 1.0\n"
                              "# set param_card LQPARAM 1 2000\n", m) == ([], [])
    # an unreadable model says why
    assert _ufo_mass_parameters(str(FIXTURES))[1].startswith("cannot read")
    print("[OK] test_mass_parameters_are_read_from_the_ufo")


def test_container_for_arch():
    """Arch selects the cmssw-elN wrapper; unknown is refused, not guessed."""
    assert _container_for_arch("el8_amd64_gcc10") == "cmssw-el8"
    assert _container_for_arch("el9_amd64_gcc11") == "cmssw-el9"
    assert _container_for_arch("slc7_amd64_gcc700") == "cmssw-el7"
    assert _container_for_arch("winnt_amd64_gcc99") is None
    assert _container_for_arch("") is None
    print("[OK] test_container_for_arch")


def test_old_toolchain_arch_warns_about_python():
    """Pre-gcc9 arches get a (hedged) Python warning; modern ones do not."""
    from tools.gridpack.gridpack_build import _old_python_arch_warning
    w = _old_python_arch_warning("slc7_amd64_gcc700")
    assert w and "Python" in w and "may" in w and "slc7_amd64_gcc10" in w
    assert _old_python_arch_warning("el8_amd64_gcc10") is None
    assert _old_python_arch_warning("el9_amd64_gcc12") is None
    assert _old_python_arch_warning("slc7_amd64_gcc10") is None
    assert _old_python_arch_warning("weird") is None
    assert _old_python_arch_warning("") is None
    print("[OK] test_old_toolchain_arch_warns_about_python")


def test_proc_card_model_path():
    """Only an ABSOLUTE import imposes a bind-mount constraint."""
    assert _proc_card_model_path(PROC_CARD_LOCAL_MODEL) == "/models/MyBSM_UFO"
    # A bare name resolves inside the sandboxed MG5 and needs no handling.
    assert _proc_card_model_path(PROC_CARD_BARE_MODEL) is None
    assert _proc_card_model_path("") is None
    print("[OK] test_proc_card_model_path")


def test_common_launch_dir():
    """The container binds only the cwd, so both inputs must sit beneath it."""
    got = _common_launch_dir(["/a/b/genproductions/bin/MadGraph5_aMCatNLO",
                              "/a/b/work/models/MyUFO"])
    assert got == "/a/b", got
    # A single path still yields a directory.
    single = _common_launch_dir(["/a/b/genproductions"])
    assert single.startswith("/a/b")
    print("[OK] test_common_launch_dir")


def test_relative_carddir(tmp_path: Path):
    """Cards inside the tree get a relative path; outside is reported."""
    mg5 = _fake_genproductions(tmp_path)
    inside = mg5 / "cards" / "MyProc"
    inside.mkdir(parents=True)
    rel, err = _relative_carddir(str(inside), str(mg5))
    assert err is None and rel == "cards/MyProc", (rel, err)

    outside = _cards(tmp_path)
    rel, err = _relative_carddir(str(outside), str(mg5))
    assert err == "outside", (rel, err)

    rel, err = _relative_carddir(str(tmp_path / "nope"), str(mg5))
    assert rel is None and "does not exist" in err
    print("[OK] test_relative_carddir")


def test_parse_gridpack_log():
    """The trailing '0 +- 0 pb' grid pass must not be mistaken for the result."""
    parsed = _parse_gridpack_log(LOG_TEXT)
    assert parsed["n_cross_section_reports"] == 2
    assert parsed["cross_section_pb"] == 8.991e-06
    assert abs(parsed["cross_section_fb"] - 8.991e-03) < 1e-12
    assert parsed["cross_section_err_pb"] == 3.811e-08
    # The zero report is counted and set aside, not listed with the result.
    assert parsed["cross_sections_pb"] == [8.991e-06]
    assert parsed["zero_reports_ignored"] == 1
    assert "GridRun" in parsed["cross_section_note"]

    # A log with only the zero pass reports no usable cross-section.
    only_zero = _parse_gridpack_log("Cross-section :   0 +- 0 pb")
    assert "cross_section_pb" not in only_zero
    assert _parse_gridpack_log("")["n_cross_section_reports"] == 0
    assert "zero_reports_ignored" not in _parse_gridpack_log(
        "Cross-section :   1.5 +- 0.1 pb")
    print("[OK] test_parse_gridpack_log")


def test_verify_build_rejects_a_successful_looking_failure():
    """A tarball is not evidence: the script claims success on a failed build."""
    # Real shape of the failure: compute_widths could not compile, integration
    # never ran, yet a small tarball was written and "created successfully"
    # printed.
    bad = {"tarball": "/x/gp.tar.xz", "tarball_bytes": 5_067_588,
           "n_cross_section_reports": 0, "cross_sections_pb": []}
    problems = _verify_build(bad)
    assert problems and "BUILD LOOKS FAILED" in problems[0]

    # A genuine build reports a cross-section and is not flagged.
    good = {"tarball": "/x/gp.tar.xz", "tarball_bytes": 33_144_832,
            "cross_section_pb": 8.991e-06, "n_cross_section_reports": 2}
    assert _verify_build(good) == []

    # An implausibly small tarball is flagged even with a cross-section.
    tiny = {"tarball": "/x/gp.tar.xz", "tarball_bytes": 4096,
            "cross_section_pb": 1.0, "n_cross_section_reports": 1}
    assert any("far below" in p for p in _verify_build(tiny))

    # No tarball at all.
    assert _verify_build({"tarball": None,
                          "tarball_error": "nope"}) == ["nope"]
    print("[OK] test_verify_build_rejects_a_successful_looking_failure")


def test_customizecards_forbidden_literal(tmp_path: Path):
    """A COMMENT naming the width command aborts the build; catch it first."""
    literal = "compute" + "_widths"
    d = tmp_path / "cards"
    d.mkdir()
    ok = d / "MyProc_customizecards.dat"
    ok.write_text("set param_card mass 9000005 2000\nset param_card decay 9000005 Auto\n")
    assert _check_customizecards(str(d), "MyProc") is None

    # Only mentioned in a comment -- still fatal to the real script.
    ok.write_text(f"# avoid {literal} here, it is flaky\nset param_card decay 9000005 Auto\n")
    msg = _check_customizecards(str(d), "MyProc")
    assert msg and "line(s) 1" in msg
    assert "comments are NOT stripped" in msg

    # No card at all is not an error.
    assert _check_customizecards(str(tmp_path / "absent"), "MyProc") is None
    print("[OK] test_customizecards_forbidden_literal")


def test_tool_rejects_forbidden_literal(tmp_path: Path):
    """The tool refuses rather than launching a build that will exit 1."""
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    (cards / "MyProc_customizecards.dat").write_text(
        "# uses " + "compute" + "_widths\nset param_card mass 9000005 2000\n")
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    out = tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10")
    assert out.startswith("Error:") and "abort the build" in out
    print("[OK] test_tool_rejects_forbidden_literal")


def test_build_script_uses_relative_carddir():
    """The script must pass carddir relative; absolute is the classic failure."""
    text = _build_gridpack_script(
        process_name="MyProc", rel_carddir="cards/MyProc",
        genprod_mg5_dir="/a/b/genproductions/bin/MadGraph5_aMCatNLO",
        scram_arch="el8_amd64_gcc10", queue="local",
        launch_dir="/a/b", container="cmssw-el8")
    assert "./gridpack_generation.sh MyProc cards/MyProc local ALL el8_amd64_gcc10" in text
    assert "unset PYTHONPATH" in text
    assert "export SCRAM_ARCH=el8_amd64_gcc10" in text
    # An LCG view on PATH puts an EL9 gfortran inside the EL8 container, where
    # it cannot run; MG5 reports only "A compilation Error occurs".
    assert "/cvmfs/sft.cern.ch/lcg/" in text
    assert "VIRTUAL_ENV" in text
    # make honours $FC directly and never consults PATH, so the compiler
    # variables -- not PATH -- are what actually leak an EL9 toolchain into
    # the EL8 container.
    for var in ("FC", "CC", "CXX", "LD_LIBRARY_PATH"):
        assert var in text, f"{var} must be unset in the build environment"
    # No absolute carddir anywhere in the invocation.
    assert " /a/b/genproductions/bin/MadGraph5_aMCatNLO/cards" not in text
    print("[OK] test_build_script_uses_relative_carddir")


def test_launch_command_cds_to_common_ancestor():
    """The cd is load-bearing: only the cwd is bind-mounted."""
    cmd = _build_launch_command("/a/b/build.sh", "/a/b", "cmssw-el8")
    assert cmd == "cd /a/b && cmssw-el8 --command-to-run bash /a/b/build.sh"
    plain = _build_launch_command("/a/b/build.sh", "/a/b", None)
    assert plain == "cd /a/b && bash /a/b/build.sh"
    print("[OK] test_launch_command_cds_to_common_ancestor")


# ====================================================================== #
# ========================== Tool-level tests ========================== #
# ====================================================================== #

def test_tool_copies_outside_cards_and_goes_relative(tmp_path: Path):
    """Cards outside the tree are copied in and addressed relatively."""
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))

    assert r["status"] == "ok"
    assert r["executed"] is False              # nothing runs unsolicited
    assert r["relative_carddir"] == "cards/MyProc"
    assert (mg5 / "cards" / "MyProc" / "MyProc_proc_card.dat").is_file()
    assert any("copied into the genproductions tree" in w
               for w in r["warnings"])
    assert r["container"] == "cmssw-el8"
    print("[OK] test_tool_copies_outside_cards_and_goes_relative")


def _lq_cards(tmp_path: Path, root: Path, customize: str = LQ_CUSTOMIZE) -> Path:
    model = tmp_path / "models" / "LO_LQ_S1"
    if not model.exists():
        shutil.copytree(LQ_UFO, model)
    cards = _cards(root, proc_text=PROC_CARD_LOCAL_MODEL.replace("/models/MyBSM_UFO", str(model)))
    (cards / "MyProc_customizecards.dat").write_text(customize)
    return cards


def test_stale_mass_line_is_fixed_in_the_copy(tmp_path: Path):
    """
    Cards from outside genproductions: the tool adds the MASS line to its
    copy, says so, and leaves the original alone. A second call does not add
    it twice.
    """
    mg5 = _fake_genproductions(tmp_path)
    cards = _lq_cards(tmp_path, tmp_path / "work")
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                scram_arch="el8_amd64_gcc10")
    for _ in range(2):
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["status"] == "ok", r
        assert r["customizecards_added"] == ["set param_card mass 9000005 1000.0"], r
        copy = (mg5 / "cards" / "MyProc" / "MyProc_customizecards.dat").read_text()
        assert copy.startswith(LQ_CUSTOMIZE)
        assert copy.count("set param_card mass 9000005 1000.0") == 1, copy
        assert "compute" + "_widths" not in copy     # the literal that aborts the build
        assert any(w.startswith("Added to the copy of MyProc_customizecards.dat")
                   for w in r["warnings"]), r["warnings"]
    assert (cards / "MyProc_customizecards.dat").read_text() == LQ_CUSTOMIZE
    print("[OK] test_stale_mass_line_is_fixed_in_the_copy")


def test_stale_mass_line_refusals_write_nothing(tmp_path: Path):
    """
    Cards inside genproductions cannot be changed by the tool: refused, with
    the line to add, unless allow_stale_mass_line. A card that sets the MASS
    entry to another value than the parameter is refused either way.
    """
    mg5 = _fake_genproductions(tmp_path)
    cards = _lq_cards(tmp_path, mg5)               # inside the tree
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                scram_arch="el8_amd64_gcc10", build_dir=str(tmp_path / "build"))
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(**args)
    assert "MASS block would keep the model default" in out, out
    assert "`set param_card mass 9000005 1000.0`" in out and "Nothing was written" in out
    assert (cards / "MyProc_customizecards.dat").read_text() == LQ_CUSTOMIZE
    assert not (tmp_path / "build").exists()
    r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
        **dict(args, allow_stale_mass_line=True)))
    assert r["status"] == "ok" and "customizecards_added" not in r, r
    assert any(w.startswith("allow_stale_mass_line=True") for w in r["warnings"])

    other = _lq_cards(tmp_path, tmp_path / "work",
                      LQ_CUSTOMIZE + "set param_card mass 9000005 900.0\n")
    args2 = dict(args, cards_dir=str(other), build_dir=str(tmp_path / "build2"))
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(**args2)
    assert "two different masses for one particle" in out, out
    assert "MASS 9000005 is set to 900.0" in out and "Nothing was written" in out
    assert not (tmp_path / "build2").exists()
    # its copy would go to genproductions/.../cards/MyProc: still the first card set
    assert (cards / "MyProc_customizecards.dat").read_text() == LQ_CUSTOMIZE
    print("[OK] test_stale_mass_line_refusals_write_nothing")


def test_tool_launch_dir_covers_local_model(tmp_path: Path):
    """With an absolute model import, launch from the common ancestor."""
    _fake_genproductions(tmp_path)
    model = tmp_path / "work" / "models" / "MyBSM_UFO"
    model.mkdir(parents=True)
    proc = PROC_CARD_LOCAL_MODEL.replace("/models/MyBSM_UFO", str(model))
    cards = _cards(tmp_path, proc_text=proc)

    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))

    assert r["model_path"] == str(model)
    # Must be at or above both genproductions and the model, not inside either.
    launch = Path(r["launch_dir"])
    assert str(model).startswith(str(launch))
    assert str(tmp_path / "genproductions").startswith(str(launch))
    assert any("only the cwd is bind-mounted" in w.lower() or
               "common ancestor" in w for w in r["warnings"])
    print("[OK] test_tool_launch_dir_covers_local_model")


def test_restriction_suffix_is_not_part_of_the_path(tmp_path: Path):
    """
    `import model /abs/MyBSM_UFO-full` names the directory MyBSM_UFO with
    MG5's `full` restriction. The suffix must be split off before the path is
    checked or bound, but only when the stripped directory exists: a dash can
    be part of a real directory name too.
    """
    model = tmp_path / "models" / "MyBSM_UFO"
    model.mkdir(parents=True)
    dashed = tmp_path / "models" / "My-BSM_UFO"
    dashed.mkdir()
    card = "import model {}\ngenerate p p > x x\n"
    assert _proc_card_model_path(card.format(f"{model}-full")) == str(model)
    assert _proc_card_model_path(card.format(f"{model}-no_b_mass")) == str(model)
    assert _proc_card_model_path(card.format(dashed)) == str(dashed)
    assert _proc_card_model_path(card.format(f"{dashed}-full")) == str(dashed)
    # Neither form exists: reported as given, so the missing-model warning fires.
    assert _proc_card_model_path(card.format("/nowhere/X_UFO-full")) == "/nowhere/X_UFO-full"

    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path, proc_text=card.format(f"{model}-full"))
    r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))
    assert r["model_path"] == str(model)
    assert not any("does not exist" in w for w in r.get("warnings", []))
    print("[OK] test_restriction_suffix_is_not_part_of_the_path")


def test_tool_warns_on_missing_model(tmp_path: Path):
    """A model path that does not exist is caught before the build, not during."""
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path, proc_text=PROC_CARD_LOCAL_MODEL)  # /models/... absent
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))
    assert any("does not exist" in w for w in r["warnings"])
    print("[OK] test_tool_warns_on_missing_model")


def test_launch_dir_includes_genproductions_root(tmp_path: Path):
    """The build reads Utilities/ and MetaData/ ABOVE bin/MadGraph5_aMCatNLO."""
    mg5 = _fake_genproductions(tmp_path)
    root = tmp_path / "genproductions"
    (root / "Utilities" / "scripts").mkdir(parents=True)
    (root / "MetaData").mkdir()
    cards = _cards(tmp_path)

    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(root), scram_arch="el8_amd64_gcc10"))

    launch = Path(r["launch_dir"]).resolve()
    # Both helper trees must be visible from the launch dir, or the
    # $DEFAULT_PDF_SETS substitution silently degrades.
    assert str((root / "Utilities").resolve()).startswith(str(launch))
    assert str((root / "MetaData").resolve()).startswith(str(launch))
    assert str(mg5.resolve()).startswith(str(launch))
    print("[OK] test_launch_dir_includes_genproductions_root")


def test_launch_dir_covers_the_script_itself(tmp_path: Path):
    """The container must be able to read the script it is told to run."""
    root = tmp_path / "genproductions"
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    build = tmp_path / "elsewhere" / "work"      # deliberately NOT under root

    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(root), scram_arch="el8_amd64_gcc10",
        build_dir=str(build)))

    launch = Path(r["launch_dir"]).resolve()
    assert str(Path(r["script"]).resolve()).startswith(str(launch)), \
        "script written outside the bind mount would be invisible in the container"
    assert str(root.resolve()).startswith(str(launch))
    print("[OK] test_launch_dir_covers_the_script_itself")


def test_background_build_is_followed_not_repeated(tmp_path: Path):
    """background=True starts once; later calls report running, then finished."""
    import os, stat, time
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "cmssw-el8"          # stands in for the container and the build
    fake.write_text(
        "#!/bin/bash\n"
        "echo started >> \"$FAKE_RUNS\"\n"
        "while [ ! -e \"$FAKE_GO\" ]; do sleep 0.1; done\n"
        "echo 'INFO: Cross-section :   3.640e-03 +- 1.2e-05 pb'\n"
        "touch \"$FAKE_TARBALL\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_RUNS": str(tmp_path / "runs"),
           "FAKE_GO": str(tmp_path / "go"),
           "FAKE_TARBALL": str(mg5 / "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz")}
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                scram_arch="el8_amd64_gcc10", run_build=True, background=True)
    try:
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["build"] == "started" and r["pid"] > 0, r
        # How to follow it, said in the answer: wait, call again, not JobStatus,
        # and do not look for the tarball or read the process card meanwhile.
        assert r["poll_after_seconds"] == 60, r
        assert "sleep 60" in r["note"] and "call GridpackBuild again" in r["note"]
        assert "JobStatus does not track this run" in r["note"]
        assert "do not search genproductions" in r["note"]
        assert "model's default" in r["note"]
        script_mtime = os.stat(r["script"]).st_mtime_ns
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["build"] == "running", r
        assert r["elapsed_seconds"] >= 0 and r["poll_after_seconds"] == 60, r
        assert "JobStatus" in r["note"] and "params_check" in r["note"]
        # a follow-up call must not rewrite the script the build is executing
        assert os.stat(r["script"]).st_mtime_ns == script_mtime
        # started on another node of a login alias: its pid means nothing here
        pid_file = Path(r["log"][:-len(".log")] + ".pid")
        mine = pid_file.read_text()
        assert mine.split()[1] == __import__("socket").gethostname()
        pid_file.write_text(f"{r['pid']} othernode.example\n")
        r2 = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r2["build"] == "elsewhere" and r2["host"] == "othernode.example", r2
        assert "othernode.example" in r2["note"]
        pid_file.write_text(mine)
        # different cards while it runs: refused, not a second build
        cards2 = _cards(tmp_path / "other")
        out = GridpackBuildTool(base_directory=str(tmp_path)).execute(**dict(args, cards_dir=str(cards2)))
        if not out.startswith("Error"):          # same script text: allowed only if identical
            assert json.loads(out)["build"] == "running"
        (tmp_path / "go").touch()
        for _ in range(100):
            r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
            if r["build"] != "running":
                break
            time.sleep(0.1)
        assert r["build"] == "finished" and r["returncode"] == 0, r
        assert r["cross_section_pb"] == 3.64e-3 and r["tarball"].endswith("_tarball.tar.xz")
        assert (tmp_path / "runs").read_text().count("started") == 1     # never started twice
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[OK] test_background_build_is_followed_not_repeated")


def test_symlinked_area_is_resolved_in_the_command(tmp_path: Path):
    """
    LPC: /uscms_data/d1/<user> is a symlink to /uscms_data/d2/<user>. Given the
    d1 spelling, the command must not `cd` to the resolved d2 directory (the one
    bound into the container) and then run a script by its d1 path, and a
    model imported by its d1 path must be flagged.
    """
    real = tmp_path / "d2" / "user"
    real.mkdir(parents=True)
    (tmp_path / "d1").mkdir()
    (tmp_path / "d1" / "user").symlink_to(real)
    link = tmp_path / "d1" / "user"
    _fake_genproductions(real)
    gp_link = link / "genproductions"
    model_link = gp_link / "bin" / "MadGraph5_aMCatNLO" / "heptapod_models" / "MyModel"
    model_link.mkdir(parents=True)
    cards = _cards(tmp_path, proc_text=f"import model {model_link}\ngenerate p p > t t~\noutput MyProc\n")

    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards), genproductions_dir=str(gp_link),
        scram_arch="el8_amd64_gcc10",
        build_dir=str(gp_link / "bin" / "MadGraph5_aMCatNLO" / "heptapod_build" / "MyProc")))

    assert r["status"] == "ok", r
    launch = r["launch_dir"]
    assert launch == os.path.realpath(launch)
    # Literally under the bound directory, not merely after resolving symlinks.
    assert r["script"].startswith(launch + os.sep), (r["script"], launch)
    assert f"bash {r['script']}" in r["command"]
    assert any("symlink" in w and str(model_link) in w for w in r.get("warnings", [])), r.get("warnings")

    # A proc card with the resolved path draws no symlink warning.
    (cards / "MyProc_proc_card.dat").write_text(
        f"import model {os.path.realpath(model_link)}\ngenerate p p > t t~\noutput MyProc\n")
    r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
        process_name="MyProc", cards_dir=str(cards), genproductions_dir=str(gp_link),
        scram_arch="el8_amd64_gcc10"))
    assert not any("goes through a symlink" in w for w in r.get("warnings", [])), r.get("warnings")
    print("[OK] test_symlinked_area_is_resolved_in_the_command")


def test_cards_are_synced_not_merely_copied(tmp_path: Path):
    """A card deleted from the source must not survive in the build tree."""
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    dest = mg5 / "cards" / "MyProc"
    dest.mkdir(parents=True)
    # Left over from an earlier attempt; gridpack_generation.sh still honours it.
    (dest / "MyProc_extramodels.dat").write_text("SomeModel.tar.gz\n")

    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))

    assert not (dest / "MyProc_extramodels.dat").exists(), \
        "stale card survived; the build would still have used it"
    assert (dest / "MyProc_proc_card.dat").is_file()
    assert any("stale card" in w for w in r["warnings"])
    print("[OK] test_cards_are_synced_not_merely_copied")


def test_tool_rejects_bad_inputs(tmp_path: Path):
    """Unknown arch, absent genproductions, and missing fields are hard errors."""
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    tool = GridpackBuildTool(base_directory=str(tmp_path))

    out = tool.execute(process_name="MyProc", cards_dir=str(cards),
                       genproductions_dir=str(tmp_path / "genproductions"),
                       scram_arch="winnt_amd64_gcc99")
    assert out.startswith("Error:") and "SCRAM_ARCH" in out

    out = tool.execute(process_name="MyProc", cards_dir=str(cards),
                       genproductions_dir=str(tmp_path / "nothing_here"))
    assert out.startswith("Error:") and "genproductions not found" in out

    out = tool.execute(process_name="MyProc")
    assert out.startswith("Error:") and "Missing required input" in out
    print("[OK] test_tool_rejects_bad_inputs")


def test_generated_script_is_valid_bash(tmp_path: Path):
    """The emitted build script must at least parse."""
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10"))
    completed = subprocess.run(["bash", "-n", r["script"]],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert os.access(r["script"], os.X_OK)
    print("[OK] test_generated_script_is_valid_bash")


def test_verify_only_mode(tmp_path: Path):
    """A finished build can be checked from its log without rebuilding."""
    log = tmp_path / "gp.log"
    log.write_text(LOG_TEXT)
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(verify_log=str(log)))
    assert r["cross_section_pb"] == 8.991e-06
    assert "cross_section_fb" in r

    empty = tmp_path / "empty.log"
    empty.write_text("nothing here")
    r2 = json.loads(tool.execute(verify_log=str(empty)))
    assert "warning" in r2
    print("[OK] test_verify_only_mode")


def test_container_command_falls_back_to_cvmfs(tmp_path: Path):
    """Off PATH, the wrapper is called by its cvmfs path; the bare name otherwise."""
    import os, stat
    import tools.cms_container as cc
    saved = (os.environ["PATH"], cc.CMS_COMMON)
    common = tmp_path / "common"
    common.mkdir()
    wrapper = common / "cmssw-el8"
    wrapper.write_text("#!/bin/sh\n")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    try:
        os.environ["PATH"] = str(tmp_path / "empty")
        cc.CMS_COMMON = str(common)
        assert cc.container_command("cmssw-el8") == str(wrapper)
        assert cc.container_command("cmssw-el9") is None
        os.environ["PATH"] = str(common)      # on PATH: the bare name stays,
        assert cc.container_command("cmssw-el8") == "cmssw-el8"  # so does the build's signature
    finally:
        os.environ["PATH"], cc.CMS_COMMON = saved
    print("[OK] test_container_command_falls_back_to_cvmfs")


def test_tool_refuses_to_build_without_the_wrapper(tmp_path: Path):
    """run_build with no cmssw-elN anywhere: refused before anything is written."""
    import os
    import tools.cms_container as cc
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    saved = (os.environ["PATH"], cc.CMS_COMMON)
    try:
        os.environ["PATH"] = "/usr/bin:/bin"
        cc.CMS_COMMON = str(tmp_path / "no_cvmfs")
        before = sorted(p for p in tmp_path.rglob("*"))
        out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
            process_name="MyProc", cards_dir=str(cards),
            genproductions_dir=str(tmp_path / "genproductions"),
            scram_arch="el8_amd64_gcc10", run_build=True)
        assert "Container wrapper not found" in out, out
        assert sorted(p for p in tmp_path.rglob("*")) == before
        # Without run_build the command is still written, with a warning.
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
            process_name="MyProc", cards_dir=str(cards),
            genproductions_dir=str(tmp_path / "genproductions"),
            scram_arch="el8_amd64_gcc10"))
        assert any("neither on PATH" in w for w in r["warnings"])
    finally:
        os.environ["PATH"], cc.CMS_COMMON = saved
    print("[OK] test_tool_refuses_to_build_without_the_wrapper")

# Abridged from the param_card of a gridpack built at LPC for the scalar
# leptoquark S1 (2026-12): the model defaults MS1 = 650, yRR1x1 = yLL1x1 = 0.1.
BUILT_PARAM_CARD = """######################################################################
## PARAM_CARD AUTOMATICALY GENERATED BY MG5 FOLLOWING UFO MODEL   ####
######################################################################
BLOCK LQPARAM #
      1 6.500000e+02 # MS1
BLOCK MASS #
      6 1.720000e+02 # MT
## Dependent parameters, given by model restrictions.
      9000005 6.500000e+02 # s1m13 : ms1
BLOCK YUKS1LL #
    1 1 1.000000e-01 # yLL1x1
BLOCK YUKS1RR #
    1 1 1.000000e-01 # yRR1x1
DECAY 6 1.508336e+00 # WT
DECAY 9000005 3.879402e-01 # s1m13
#  BR             NDA  ID1    ID2   ...
   5.000000e-01   2    -11  -2 # 0.19
"""

CUSTOMIZE_1TEV = """# S1 at 1 TeV, right-handed coupling to electrons only
set param_card LQPARAM 1 1000.0
set param_card YUKS1RR 1 1 0.5
set param_card YUKS1LL 1 1 0.0
set param_card decay 9000005 Auto
"""


def _gridpack_tarball(path: Path, param_card: str,
                      member: str = "process/madevent/Cards/param_card.dat") -> Path:
    import io
    import tarfile
    with tarfile.open(path, "w:xz") as tf:
        for name, text in (("mgbasedir/Template/LO/Cards/param_card.dat", "BLOCK MASS\n"),
                           (member, param_card), ("runcmsgrid.sh", "#!/bin/bash\n")):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_card_names_come_from_the_script(tmp_path: Path):
    """The suffixes are what the checked-out script reads, else a built-in list."""
    script = tmp_path / "gridpack_generation.sh"
    script.write_text(
        'if [ -e $CARDSDIR/${name}_customizecards.dat ]; then\n'
        '  cat $CARDSDIR/${name}_customizecards.dat >> makegrid.dat\n'
        'cp ${CARDSDIR}/${name}_proc_card.dat proc_card.dat\n'
        'cat $CARDSDIR/${name}*.patch | patch -p 1\n')
    suffixes, patches, src = _card_suffixes_read(str(script))
    assert suffixes == {"customizecards.dat", "proc_card.dat"} and patches
    assert src == str(script)
    suffixes, patches, src = _card_suffixes_read(str(tmp_path / "absent.sh"))
    assert "run_card.dat" in suffixes and "madspin_card.dat" in suffixes
    assert src == "built-in list"
    print("[OK] test_card_names_come_from_the_script")


def test_misnamed_card_is_named_with_the_fix(tmp_path: Path):
    """
    Seen at LPC: <name>_customize_card.dat was skipped by the script without a
    word and the gridpack was built at the model's default mass.
    """
    d = tmp_path / "cards"
    d.mkdir()
    for f in ("MyProc_proc_card.dat", "MyProc_run_card.dat",
              "MyProc_customize_card.dat", "Other_param_card.dat", "README",
              "MyProc_fix.patch"):
        (d / f).write_text("x\n")
    suffixes, patches, _ = _card_suffixes_read(str(tmp_path / "absent.sh"))
    err, warns = _check_card_names(str(d), "MyProc", suffixes, patches)
    assert "MyProc_customize_card.dat (did you mean MyProc_customizecards.dat?)" in err, err
    assert "Other_param_card.dat" in err and "another process" in err
    assert "MyProc_fix.patch" not in err
    assert warns and "README" in warns[0]
    (d / "MyProc_customize_card.dat").rename(d / "MyProc_customizecards.dat")
    (d / "Other_param_card.dat").unlink()
    err, warns = _check_card_names(str(d), "MyProc", suffixes, patches)
    assert err is None
    print("[OK] test_misnamed_card_is_named_with_the_fix")


def test_tool_refuses_a_misnamed_card_before_writing(tmp_path: Path):
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    (cards / "MyProc_customize_card.dat").write_text(CUSTOMIZE_1TEV)
    before = sorted(tmp_path.rglob("*"))
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
        process_name="MyProc", cards_dir=str(cards),
        genproductions_dir=str(tmp_path / "genproductions"),
        scram_arch="el8_amd64_gcc10", build_dir=str(tmp_path / "build"))
    assert out.startswith("Error") and "did you mean MyProc_customizecards.dat" in out, out
    assert sorted(tmp_path.rglob("*")) == before, "a refused call wrote files"
    print("[OK] test_tool_refuses_a_misnamed_card_before_writing")


def test_param_card_parsing():
    built = _parse_slha(BUILT_PARAM_CARD)
    assert built[("lqparam", (1,))] == (650.0, "MS1")
    assert built[("yuks1rr", (1, 1))] == (0.1, "yRR1x1")
    assert built[("decay", (9000005,))] == (0.3879402, "s1m13")
    assert ("decay", (-11, -2)) not in built and len(built) == 7  # BR line skipped
    assert _customize_requests(CUSTOMIZE_1TEV + "set param_card MS1 900 # by name\n"
                               "set run_card nevents 10\n") == [
        ("LQPARAM 1", 1000.0), ("YUKS1RR 1 1", 0.5), ("YUKS1LL 1 1", 0.0),
        ("decay 9000005", "auto"), ("MS1", 900.0)]
    print("[OK] test_param_card_parsing")


def test_built_params_are_compared_with_the_cards(tmp_path: Path):
    """The LPC case: cards asking for 1 TeV, a gridpack built at 650 GeV."""
    tb = _gridpack_tarball(tmp_path / "MyProc_tarball.tar.xz", BUILT_PARAM_CARD)
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "MyProc_customizecards.dat").write_text(CUSTOMIZE_1TEV)
    report, problems = _check_built_params(str(tb), str(cards), "MyProc")
    assert report["param_card"] == "process/madevent/Cards/param_card.dat"
    assert report["match"] is False and len(problems) == 1
    assert problems[0].startswith("BUILD DOES NOT MATCH THE CARDS")
    assert "LQPARAM 1 (MS1): requested 1000.0" in problems[0] and "built with 650.0" in problems[0]
    assert report["checked"]["decay 9000005"]["ok"] is True       # Auto: computed
    assert report["bsm_particles"] == {
        "9000005": {"name": "s1m13", "mass_gev": 650.0, "width_gev": 0.3879402}}
    assert "inconsistent" not in report

    # Cards that match, a parameter by name, and expect_params.
    (cards / "MyProc_customizecards.dat").write_text(
        "set param_card MS1 650\nset param_card YUKS1RR 1 1 1.0e-01\n")
    report, problems = _check_built_params(
        str(tb), str(cards), "MyProc", {"MASS 9000005": 650.0, "DECAY 6": 1.508336})
    assert report["match"] is True and problems == [], problems
    assert report["checked"]["MS1"]["built"] == 650.0

    # A block the model does not have: MG5 never applied it.
    report, problems = _check_built_params(str(tb), str(cards), "MyProc",
                                           {"LQPARAM 2": 1.0})
    assert "LQPARAM 2" in problems[0] and "not in the gridpack's param_card" in problems[0]

    # A broken tarball is reported, not raised.
    bad = tmp_path / "bad_tarball.tar.xz"
    bad.write_bytes(b"not xz")
    report, problems = _check_built_params(str(bad), str(cards), "MyProc")
    assert "error" in report and problems == []
    print("[OK] test_built_params_are_compared_with_the_cards")


def test_stale_derived_mass_is_reported(tmp_path: Path):
    """
    LPC, the rebuilt gridpack (MG5 2.9.18): LQPARAM 1 = 1000 as asked, but the
    MASS line derived from it still said 650. The check passed and reported
    the mass as 650.
    """
    card = BUILT_PARAM_CARD.replace(
        "      1 6.500000e+02 # MS1", "      1 1.000000e+03 # ms1").replace(
        "    1 1 1.000000e-01 # yLL1x1", "    1 1 0.000000e+00 # yLL1x1").replace(
        "    1 1 1.000000e-01 # yRR1x1", "    1 1 5.000000e-01 # yRR1x1")
    assert "1.000000e+03 # ms1" in card
    tb = _gridpack_tarball(tmp_path / "MyProc_tarball.tar.xz", card)
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "MyProc_customizecards.dat").write_text(CUSTOMIZE_1TEV)
    report, problems = _check_built_params(str(tb), str(cards), "MyProc")
    assert problems == [] and report["match"] is True        # the cards were applied
    assert report["inconsistent"] == [
        {"entry": "MASS 9000005", "value": 650.0, "defined_as": "ms1", "ms1": 1000.0}]
    lq = report["bsm_particles"]["9000005"]
    assert lq["mass_gev"] == 1000.0 and lq["mass_line_gev"] == 650.0

    # Through the tool: a warning that names both values.
    tool = GridpackBuildTool(base_directory=str(tmp_path))
    tool.process_name, tool.expect_params = "MyProc", None
    result, warnings = {"tarball": str(tb)}, []
    tool._add_params_check(result, str(cards), warnings)
    assert len(warnings) == 1 and "inconsistent" in warnings[0]
    assert "MASS 9000005 is 650.0" in warnings[0] and "ms1, which is 1000.0" in warnings[0]
    assert "Fix: add `set param_card mass 9000005 1000.0`" in warnings[0], warnings[0]
    print("[OK] test_stale_derived_mass_is_reported")


def _fake_build_container(tmp_path: Path, mg5: Path, tarball_src: Path) -> dict:
    """A cmssw-el8 that 'builds' by copying a prepared tarball into place."""
    import stat
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "cmssw-el8"
    fake.write_text(
        "#!/bin/bash\n"
        "echo started >> \"$FAKE_RUNS\"\n"
        "echo 'INFO: Cross-section :   1.2e-02 +- 1.0e-04 pb'\n"
        "mkdir -p \"$FAKE_PROCDIR\"\n"
        "cp \"$FAKE_SRC\" \"$FAKE_TARBALL\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}",
            "FAKE_RUNS": str(tmp_path / "runs"), "FAKE_SRC": str(tarball_src),
            # what the real script leaves behind: <name>/<name>_gridpack
            "FAKE_PROCDIR": str(mg5 / "MyProc" / "MyProc_gridpack"),
            "FAKE_TARBALL": str(mg5 / "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz")}


def test_a_build_without_the_mass_line_is_not_reused(tmp_path: Path):
    """
    The LPC case: a finished build whose card copy lacked the MASS line (here
    because the model could not be read then). Once the tool adds the line,
    the cards MG5 reads differ, so that build is not reported as this one:
    the call is refused as an earlier build in the way, and rebuild=True
    starts a new one.
    """
    import time
    mg5 = _fake_genproductions(tmp_path)
    cards = _lq_cards(tmp_path, tmp_path / "work")
    particles = tmp_path / "models" / "LO_LQ_S1" / "particles.py"
    kept = particles.read_text()
    particles.unlink()
    src = _gridpack_tarball(tmp_path / "prepared.tar.xz", BUILT_PARAM_CARD)
    env = _fake_build_container(tmp_path, mg5, src)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                scram_arch="el8_amd64_gcc10", run_build=True, background=True,
                build_dir=str(tmp_path / "build"))

    def call(**extra):
        return GridpackBuildTool(base_directory=str(tmp_path)).execute(**dict(args, **extra))

    try:
        r = json.loads(call())
        assert r["build"] == "started" and "customizecards_added" not in r, r
        assert any("Could not read the model's mass parameters" in w for w in r["warnings"])
        for _ in range(100):
            r = json.loads(call())
            if r["build"] != "running":
                break
            time.sleep(0.1)
        assert r["build"] == "finished", r
        particles.write_text(kept)
        out = call()
        assert out.startswith("Error") and "earlier build is in the way" in out, out
        r = json.loads(call(rebuild=True))
        assert r["build"] == "started" and "cards changed" in r["note"], r
        assert r["customizecards_added"] == ["set param_card mass 9000005 1000.0"]
        for _ in range(100):
            r = json.loads(call(rebuild=True))
            if r["build"] != "running":
                break
            time.sleep(0.1)
        assert r["build"] == "finished", r
        assert (tmp_path / "runs").read_text().count("started") == 2
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    print("[OK] test_a_build_without_the_mass_line_is_not_reused")


def test_finished_build_reports_a_param_mismatch(tmp_path: Path):
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    (cards / "MyProc_customizecards.dat").write_text(CUSTOMIZE_1TEV)
    src = _gridpack_tarball(tmp_path / "prepared.tar.xz", BUILT_PARAM_CARD)
    env = _fake_build_container(tmp_path, mg5, src)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
            process_name="MyProc", cards_dir=str(cards),
            genproductions_dir=str(tmp_path / "genproductions"),
            scram_arch="el8_amd64_gcc10", run_build=True,
            expect_params={"MS1": 1000.0}))
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert r["executed"] and r["cross_section_pb"] == 1.2e-2, r
    assert r["warnings"][0].startswith("BUILD DOES NOT MATCH THE CARDS"), r["warnings"]
    assert r["params_check"]["checked"]["MS1"]["source"] == "expect_params"
    assert r["params_check"]["bsm_particles"]["9000005"]["mass_gev"] == 650.0
    print("[OK] test_finished_build_reports_a_param_mismatch")


def test_poll_after_grows_with_the_run():
    """A quarter of the time so far, within the floor and the ceiling."""
    assert _poll_after(None, 60, 600) == 60
    assert _poll_after(0, 60, 600) == 60
    assert _poll_after(400, 60, 600) == 100
    assert _poll_after(36000, 60, 600) == 600
    print("[OK] test_poll_after_grows_with_the_run")


def test_changed_cards_are_a_new_background_build(tmp_path: Path):
    """
    The build script names only the cards directory, so before the cards were
    hashed, fixing a card and calling again reported the old build finished.
    """
    import time
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    (cards / "MyProc_customizecards.dat").write_text("set param_card MS1 650\n")
    src = _gridpack_tarball(tmp_path / "prepared.tar.xz", BUILT_PARAM_CARD)
    env = _fake_build_container(tmp_path, mg5, src)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                scram_arch="el8_amd64_gcc10", run_build=True, background=True,
                build_dir=str(tmp_path / "build"))

    def follow():
        for _ in range(100):
            r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
            if r["build"] != "running":
                return r
            time.sleep(0.1)
        return r

    try:
        assert json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))["build"] == "started"
        r = follow()
        assert r["build"] == "finished" and r["params_check"]["match"] is True, r
        (cards / "MyProc_customizecards.dat").write_text(CUSTOMIZE_1TEV)
        # The first build's process directory and tarball are in the way:
        # gridpack_generation.sh would stop on the one and overwrite the other.
        before = sorted(os.listdir(mg5))
        out = GridpackBuildTool(base_directory=str(tmp_path)).execute(**args)
        assert out.startswith("Error") and "earlier build is in the way" in out, out
        assert "rebuild=True" in out and "Nothing was written" in out
        assert sorted(os.listdir(mg5)) == before
        assert (tmp_path / "runs").read_text().count("started") == 1
        args["rebuild"] = True
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["build"] == "started" and "cards changed" in r["note"], r
        aside = Path(r["moved_aside"]["directory"])
        assert aside.parent == mg5 and aside.name.startswith("MyProc.previous-")
        assert sorted(r["moved_aside"]["moved"]) == [
            "MyProc", "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"], r
        assert (aside / "MyProc" / "MyProc_gridpack").is_dir()
        r = follow()            # still rebuild=True: following moves nothing
        assert r["build"] == "finished", r
        assert [d for d in os.listdir(mg5) if ".previous-" in d] == [aside.name]
        assert any(w.startswith("rebuild=True had nothing to do") for w in r["warnings"])
        assert r["warnings"][0].startswith("BUILD DOES NOT MATCH THE CARDS")   # the fake ignores cards
        assert (tmp_path / "runs").read_text().count("started") == 2
        # A build recorded before the cards were hashed is still followed,
        # and a mismatch then says how to rebuild.
        (tmp_path / "build" / "MyProc_gridpack.cards").unlink()
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["build"] == "finished", r
        assert any("before the tool hashed the cards" in w and "MyProc_gridpack.pid" in w
                   for w in r["warnings"]), r["warnings"]
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    print("[OK] test_changed_cards_are_a_new_background_build")


def test_os_defaults_are_read_from_the_script():
    """The per-OS release table comes from the checkout's own script."""
    new = _os_defaults(OS_DEFAULTS_NEW)
    assert new["cmssw_version"] == {7: "CMSSW_12_4_8", 8: "CMSSW_12_4_8", 9: "CMSSW_13_2_9"}
    assert new["scram_arch"] == {7: "slc7_amd64_gcc10", 8: "el8_amd64_gcc10",
                                 9: "el9_amd64_gcc11"}
    old = _os_defaults(OS_DEFAULTS_OLD)
    assert sorted(old["cmssw_version"]) == [6, 7]
    assert _os_defaults("#!/bin/bash\necho fake\n") == {"scram_arch": {}, "cmssw_version": {}}
    print("[OK] test_os_defaults_are_read_from_the_script")


def test_checkout_without_the_os_is_refused(tmp_path: Path):
    """An old checkout under cmssw-el8 stops with 'No default CMSSW for current
    OS!': refused before anything is written, and not by switching arch."""
    _fake_genproductions(tmp_path, OS_DEFAULTS_OLD)
    cards = _cards(tmp_path)
    build = tmp_path / "build"
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                build_dir=str(build))
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(**args)
    assert out.startswith("Error") and "does not support this OS" in out, out
    assert "only for OS releases 6, 7" in out and "No default CMSSW for current OS!" in out
    assert "Do not change scram_arch" in out and "Nothing was written" in out
    assert not build.exists()
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
        **dict(args, run_period="2022EE"))
    assert "does not support this OS" in out, out
    # EL7 is in that checkout's table
    r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
        **dict(args, scram_arch="slc7_amd64_gcc700")))
    assert r["cmssw_release"] == "CMSSW_10_6_19", r
    print("[OK] test_checkout_without_the_os_is_refused")


def test_run_period_sets_the_arch(tmp_path: Path):
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"))

    def run(**kw):
        return GridpackBuildTool(base_directory=str(tmp_path)).execute(**dict(args, **kw))

    for period in ("2022EE", "Run3Summer23", "2024"):
        r = json.loads(run(run_period=period))
        assert r["scram_arch"] == "el8_amd64_gcc10", r
        assert r["run_period"] in ("2022EE", "2023", "2024")
        assert "run_period" in r["scram_arch_from"]
    assert r["cmssw_release"] == "CMSSW_12_4_8" and r["expected_tarball"] == str(
        mg5 / "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz")
    assert " local ALL el8_amd64_gcc10\n" in Path(r["script"]).read_text()

    # the run at LPC: el9 asked for, for a 2022EE chain
    script = tmp_path / "build_MyProc_gridpack.sh"
    script.unlink()
    out = run(run_period="2022EE", scram_arch="el9_amd64_gcc11")
    assert out.startswith("Error") and "would not run in this run period" in out, out
    assert "libcrypt.so.2" in out and "allow_gridpack_arch_mismatch=True" in out
    assert "el8_amd64_gcc10" in out and not script.exists()
    r = json.loads(run(run_period="2022EE", scram_arch="el9_amd64_gcc11",
                       allow_gridpack_arch_mismatch=True))
    assert r["scram_arch"] == "el9_amd64_gcc11" and r["cmssw_release"] == "CMSSW_13_2_9"
    assert r["warnings"][0].startswith("allow_gridpack_arch_mismatch=True: "), r["warnings"]
    # older OS than the chain: built, with a warning
    r = json.loads(run(run_period="2022", scram_arch="slc7_amd64_gcc10"))
    assert any("older OS" in w for w in r["warnings"]), r
    # no run period: el9 is not refused, but no Run 3 chain can use it
    r = json.loads(run(scram_arch="el9_amd64_gcc11"))
    assert any(w.startswith("No Run 3 production chain starts on EL9") for w in r["warnings"]), r
    r = json.loads(run())
    assert r["scram_arch"] == "el8_amd64_gcc10" and r["scram_arch_from"] == "default"
    out = run(run_period="2019")
    assert out.startswith("Error") and "Unknown run_period" in out and "Run3Summer22EE" in out
    print("[OK] test_run_period_sets_the_arch")


def test_genproductions_path_from_config(tmp_path: Path):
    """genproductions_path (toolbase config) is the default checkout."""
    _fake_genproductions(tmp_path)
    other = _fake_genproductions(tmp_path / "other")
    cards = _cards(tmp_path)
    configured = str(tmp_path / "genproductions")
    tool = GridpackBuildTool(base_directory=str(tmp_path), genproductions_path=configured)
    r = json.loads(tool.execute(process_name="MyProc", cards_dir=str(cards)))
    assert r["genproductions_from"] == "the genproductions_path config", r
    assert r["genproductions"] == str(Path(configured) / "bin" / "MadGraph5_aMCatNLO")
    r = json.loads(tool.execute(process_name="MyProc", cards_dir=str(cards),
                                genproductions_dir=str(other.parent.parent)))
    assert r["genproductions"] == str(other)
    assert any("not the configured genproductions_path" in w for w in r["warnings"]), r
    r = json.loads(tool.execute(process_name="MyProc", cards_dir=str(cards),
                                genproductions_dir=configured + "/bin/MadGraph5_aMCatNLO"))
    assert not any("not the configured" in w for w in r.get("warnings", [])), r
    out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
        process_name="MyProc", cards_dir=str(cards))
    assert "Missing required input" in out and "tb config set heptapod genproductions_path" in out
    print("[OK] test_genproductions_path_from_config")


def test_release_missing_from_cvmfs_is_refused(tmp_path: Path):
    """el8_amd64_gcc11 with this checkout means `scram project CMSSW_12_4_8`
    under an arch /cvmfs has no CMSSW_12_4_8 for."""
    _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    cvmfs = tmp_path / "cvmfs"
    (cvmfs / "el8_amd64_gcc10" / "cms" / "cmssw" / "CMSSW_12_4_8").mkdir(parents=True)
    (cvmfs / "el8_amd64_gcc11" / "cms" / "cmssw" / "CMSSW_13_0_13").mkdir(parents=True)
    saved = gridpack_build.CVMFS_CMS
    gridpack_build.CVMFS_CMS = str(cvmfs)
    try:
        args = dict(process_name="MyProc", cards_dir=str(cards),
                    genproductions_dir=str(tmp_path / "genproductions"))
        out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
            **dict(args, scram_arch="el8_amd64_gcc11"))
        assert out.startswith("Error") and "not available for this arch" in out, out
        assert "Use el8_amd64_gcc10" in out
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["scram_arch"] == "el8_amd64_gcc10", r
    finally:
        gridpack_build.CVMFS_CMS = saved
    print("[OK] test_release_missing_from_cvmfs_is_refused")


def test_earlier_build_is_moved_aside_not_deleted(tmp_path: Path):
    """A foreground build next to an earlier one: refused, then rebuild=True
    moves the earlier build aside (nothing deleted) and builds."""
    mg5 = _fake_genproductions(tmp_path)
    cards = _cards(tmp_path)
    (cards / "MyProc_customizecards.dat").write_text(CUSTOMIZE_1TEV)
    old_tar = mg5 / "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"
    old_tar.write_bytes(b"old gridpack")
    (mg5 / "MyProc" / "MyProc_gridpack" / "work").mkdir(parents=True)
    (mg5 / "MyProc.log").write_text("old log\n")
    (mg5 / "Other_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz").write_bytes(b"x")
    src = _gridpack_tarball(tmp_path / "prepared.tar.xz", BUILT_PARAM_CARD)
    env = _fake_build_container(tmp_path, mg5, src)
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    args = dict(process_name="MyProc", cards_dir=str(cards),
                genproductions_dir=str(tmp_path / "genproductions"),
                run_period="2022EE", build_dir=str(tmp_path / "build"))
    try:
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert any(w.startswith("A build started now would be refused") for w in r["warnings"]), r
        before = sorted(os.listdir(mg5))
        out = GridpackBuildTool(base_directory=str(tmp_path)).execute(
            **dict(args, run_build=True))
        assert "earlier build is in the way" in out and "Reusing an existing process directory" in out, out
        assert "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz" in out
        assert sorted(os.listdir(mg5)) == before and not (tmp_path / "runs").exists()
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(
            **dict(args, run_build=True, rebuild=True)))
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert r["executed"] and (tmp_path / "runs").read_text().count("started") == 1, r
    aside = Path(r["moved_aside"]["directory"])
    assert sorted(r["moved_aside"]["moved"]) == [
        "MyProc", "MyProc.log", "MyProc_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"]
    assert (aside / old_tar.name).read_bytes() == b"old gridpack"
    assert (aside / "MyProc.log").read_text() == "old log\n"
    assert (aside / "MyProc" / "MyProc_gridpack" / "work").is_dir()
    assert (mg5 / "Other_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz").exists()
    assert r["tarball"] == str(old_tar) and old_tar.read_bytes() != b"old gridpack"
    assert any(w.startswith("rebuild=True: moved the earlier build") for w in r["warnings"])
    print("[OK] test_earlier_build_is_moved_aside_not_deleted")


def main():
    simple = [
        test_poll_after_grows_with_the_run,
        test_mass_parameters_are_read_from_the_ufo,
        test_container_for_arch,
        test_old_toolchain_arch_warns_about_python,
        test_proc_card_model_path,
        test_common_launch_dir,
        test_parse_gridpack_log,
        test_verify_build_rejects_a_successful_looking_failure,
        test_build_script_uses_relative_carddir,
        test_launch_command_cds_to_common_ancestor,
        test_param_card_parsing,
        test_os_defaults_are_read_from_the_script,
    ]
    tmp_tests = [
        test_relative_carddir,
        test_customizecards_forbidden_literal,
        test_tool_rejects_forbidden_literal,
        test_cards_are_synced_not_merely_copied,
        test_tool_copies_outside_cards_and_goes_relative,
        test_tool_launch_dir_covers_local_model,
        test_stale_mass_line_is_fixed_in_the_copy,
        test_stale_mass_line_refusals_write_nothing,
        test_a_build_without_the_mass_line_is_not_reused,
        test_tool_warns_on_missing_model,
        test_restriction_suffix_is_not_part_of_the_path,
        test_launch_dir_includes_genproductions_root,
        test_launch_dir_covers_the_script_itself,
        test_tool_rejects_bad_inputs,
        test_generated_script_is_valid_bash,
        test_verify_only_mode,
        test_symlinked_area_is_resolved_in_the_command,
        test_background_build_is_followed_not_repeated,
        test_container_command_falls_back_to_cvmfs,
        test_tool_refuses_to_build_without_the_wrapper,
        test_card_names_come_from_the_script,
        test_misnamed_card_is_named_with_the_fix,
        test_tool_refuses_a_misnamed_card_before_writing,
        test_built_params_are_compared_with_the_cards,
        test_stale_derived_mass_is_reported,
        test_finished_build_reports_a_param_mismatch,
        test_changed_cards_are_a_new_background_build,
        test_checkout_without_the_os_is_refused,
        test_run_period_sets_the_arch,
        test_genproductions_path_from_config,
        test_release_missing_from_cvmfs_is_refused,
        test_earlier_build_is_moved_aside_not_deleted,
    ]

    print("=" * 70)
    print("  GridpackBuildTool test suite")
    print("=" * 70)

    ok = True
    for test in simple:
        try:
            test()
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")
            ok = False
    for test in tmp_tests:
        with tempfile.TemporaryDirectory() as d:
            try:
                # resolved, as pytest's tmp_path is: macOS /var is a symlink
                test(Path(d).resolve())
            except Exception as e:
                print(f"[FAIL] {test.__name__}: {e}")
                ok = False

    print("=" * 70)
    print("Test suite completed successfully! [OK]" if ok
          else "Test suite completed with failures! [FAIL]")
    print("=" * 70)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
