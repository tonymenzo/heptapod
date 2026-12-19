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
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.gridpack.gridpack_build import (
    GridpackBuildTool,
    _build_gridpack_script,
    _build_launch_command,
    _common_launch_dir,
    _container_for_arch,
    _parse_gridpack_log,
    _check_customizecards,
    _verify_build,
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


def _fake_genproductions(root: Path) -> Path:
    """Minimal tree with the one file the tool probes for."""
    mg5 = root / "genproductions" / "bin" / "MadGraph5_aMCatNLO"
    mg5.mkdir(parents=True)
    (mg5 / "gridpack_generation.sh").write_text("#!/bin/bash\necho fake\n")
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
        script_mtime = os.stat(r["script"]).st_mtime_ns
        r = json.loads(GridpackBuildTool(base_directory=str(tmp_path)).execute(**args))
        assert r["build"] == "running", r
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


def main():
    simple = [
        test_container_for_arch,
        test_old_toolchain_arch_warns_about_python,
        test_proc_card_model_path,
        test_common_launch_dir,
        test_parse_gridpack_log,
        test_verify_build_rejects_a_successful_looking_failure,
        test_build_script_uses_relative_carddir,
        test_launch_command_cds_to_common_ancestor,
    ]
    tmp_tests = [
        test_relative_carddir,
        test_customizecards_forbidden_literal,
        test_tool_rejects_forbidden_literal,
        test_cards_are_synced_not_merely_copied,
        test_tool_copies_outside_cards_and_goes_relative,
        test_tool_launch_dir_covers_local_model,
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
