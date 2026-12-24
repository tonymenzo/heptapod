#!/usr/bin/env python3
"""
# test_gridpack_test.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for GridpackTestEventsTool.

No CMSSW, no container and no MadGraph: the gridpack is a small tarball whose
runcmsgrid.sh writes an LHE file, and cmssw-el8 is a stand-in that runs the
command it is given.

Run with:
    python test_gridpack_test.py
"""

import io
import json
import os
import stat
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import tools.cms_container as cc  # noqa: E402
from tools.gridpack.gridpack_test import (  # noqa: E402
    GridpackTestEventsTool,
    _build_scripts,
    _mass_check,
    _tarball_stem,
    arch_from_tarball_name,
)

NAME = "S1LQpair_noTch_M1000_v2_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"

# A gridpack's runcmsgrid.sh, reduced to what the tool relies on: it takes
# <nevents> <seed> <ncpu>, sets up a CMSSW area in the cwd and writes
# cmsgrid_final.lhe there. Each event is g g > S1 S1~ with both leptoquarks
# written as decayed intermediates (status 2) at mass @MASS@.
RUNCMSGRID = r"""#!/bin/bash
echo "%MSG-MG5 number of events requested = $1"
echo "%MSG-MG5 random seed used for the run = $2"
[ -n "${FAKE_FAIL:-}" ] && { echo "fake failure"; exit 1; }
mkdir -p CMSSW_12_4_8/src
{
cat <<'EOF'
<LesHouchesEvents version="3.0">
<header>
</header>
<init>
2212 2212 6800 6800 0 0 325300 325300 3 1
1.2e-02 1.0e-04 1.2e-02 1
</init>
EOF
for i in $(seq 1 $1); do
cat <<EOF
<event>
 4 1 +1.2e-02 1.0e+03 7.8e-03 1.1e-01
 21 -1 0 0 501 502 0 0 +1.1e3 1.1e3 0 0 -1
 21 -1 0 0 502 503 0 0 -1.1e3 1.1e3 0 0 1
 9000005 2 1 2 501 0 +3.0e2 0 0 1.1e3 @MASS@ 0 0
 -9000005 2 1 2 0 503 -3.0e2 0 0 1.1e3 @MASS@ 0 0
</event>
EOF
done
echo "</LesHouchesEvents>"
} > cmsgrid_final.lhe
"""


def _gridpack(path: Path, mass: float = 1000.0) -> Path:
    """A tarball laid out like a gridpack, with a runcmsgrid.sh that works."""
    files = {
        "runcmsgrid.sh": (RUNCMSGRID.replace("@MASS@", f"{mass:.6e}"), 0o755),
        "process/madevent/Cards/param_card.dat": ("BLOCK MASS\n", 0o644),
        "mgbasedir/VERSION": ("version = 2.9.18\n", 0o644),
    }
    with tarfile.open(path, "w:xz") as tf:
        for name, (text, mode) in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tf.addfile(info, io.BytesIO(data))
    return path


def _fake_container(root: Path) -> Path:
    """cmssw-el8 that runs its --command-to-run, after FAKE_GO if set."""
    b = root / "bin"
    b.mkdir(exist_ok=True)
    f = b / "cmssw-el8"
    f.write_text(
        "#!/bin/bash\n"
        'echo run >> "$FAKE_RUNS"\n'
        '[ -n "${FAKE_GO:-}" ] && while [ ! -e "$FAKE_GO" ]; do sleep 0.1; done\n'
        'while [ "$1" != "--command-to-run" ]; do shift; done; shift\n'
        'exec "$@"\n')
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return b


class _Env:
    """Set environment variables for a block, and put them back."""

    def __init__(self, **kv):
        self.kv, self.saved = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _follow(tool_args, base, tries=150):
    r = None
    for _ in range(tries):
        r = json.loads(GridpackTestEventsTool(base_directory=str(base)).execute(**tool_args))
        if r.get("run_state") not in ("running", "started"):
            return r
        time.sleep(0.1)
    return r


# ====================================================================== #

def test_names():
    assert arch_from_tarball_name("/x/" + NAME) == "el8_amd64_gcc10"
    assert arch_from_tarball_name("a_slc7_amd64_gcc700_CMSSW_10_6_19_tarball.tar.xz") == "slc7_amd64_gcc700"
    assert arch_from_tarball_name("mygridpack.tar.xz") is None
    assert _tarball_stem(NAME) == "S1LQpair_noTch_M1000_v2_el8_amd64_gcc10_CMSSW_12_4_8"
    print("[OK] test_names")


def test_scripts():
    s = _build_scripts("/w/d", "/g/gp.tar.xz", 100, 7, 2,
                       "/cvmfs/cms.cern.ch/common/cmssw-el8", True)
    # The tarball is unpacked on the host; the container runs from work_dir.
    assert "tar -xf /g/gp.tar.xz" in s["outer"]
    assert "/cvmfs/cms.cern.ch/common/cmssw-el8 --command-to-run bash /w/d/gridpack_test_inner.sh" in s["outer"]
    assert "./runcmsgrid.sh 100 7 2" in s["inner"]
    assert "unset PYTHONPATH PYTHONHOME" in s["inner"] and "unset FC CC CXX" in s["inner"]
    assert "! -name cmsgrid_final.lhe" in s["outer"]
    assert "-exec rm -rf" not in _build_scripts("/w/d", "/g/gp.tar.xz", 1, 1, 1, "c", False)["outer"]
    print("[OK] test_scripts")


def test_mass_check():
    summary = {"intermediate_mass_gev": {"9000005": {"median": 1000.07}}}
    ok = _mass_check(summary, {"9000005": [1000.0, 0.02], "-9000005": 1000.0})
    assert ok["9000005"]["ok"] is True
    bad = _mass_check(summary, {"9000005": 650.0, "23": [91.19, 0.05]})
    assert bad["9000005"]["ok"] is False
    assert bad["23"]["ok"] is False and "not among" in bad["23"]["reason"]
    print("[OK] test_mass_check")


def test_refusals_write_nothing(tmp_path: Path):
    tool = GridpackTestEventsTool(base_directory=str(tmp_path))
    assert "Missing required input" in tool.execute()
    assert "Tarball not found" in tool.execute(tarball="nope.tar.xz")
    _gridpack(tmp_path / "mygridpack.tar.xz")
    out = tool.execute(tarball="mygridpack.tar.xz")
    assert "SCRAM_ARCH unknown" in out, out
    _gridpack(tmp_path / NAME)
    assert "Bad expect_mass" in tool.execute(tarball=NAME, expect_mass={"S1": 1000})
    saved = cc.CMS_COMMON
    try:
        cc.CMS_COMMON = str(tmp_path / "no_cvmfs")
        with _Env(PATH="/usr/bin:/bin"):
            out = tool.execute(tarball=NAME)
        assert "Container wrapper not found" in out, out
    finally:
        cc.CMS_COMMON = saved
    other = tmp_path / "someone_elses"
    other.mkdir()
    (other / "notes.txt").write_text("x")
    b = _fake_container(tmp_path)
    with _Env(PATH=f"{b}:{os.environ['PATH']}"):
        out = tool.execute(tarball=NAME, work_dir="someone_elses")
    assert "work_dir is not empty" in out, out
    assert not (tmp_path / "gridpack_tests").exists()
    assert sorted(p.name for p in other.iterdir()) == ["notes.txt"]
    print("[OK] test_refusals_write_nothing")


def test_events_are_made_followed_and_checked(tmp_path: Path):
    _gridpack(tmp_path / NAME, mass=1000.0)
    b = _fake_container(tmp_path)
    args = dict(tarball=NAME, nevents=20, seed=3,
                expect_mass={"9000005": [1000.0, 0.02]})
    with _Env(PATH=f"{b}:{os.environ['PATH']}", FAKE_RUNS=str(tmp_path / "runs"),
              FAKE_GO=str(tmp_path / "go"), FAKE_FAIL=None):
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "started" and r["scram_arch"] == "el8_amd64_gcc10", r
        assert r["scram_arch_from"] == "tarball name"
        assert r["poll_after_seconds"] == 30 and "sleep 30" in r["note"], r
        assert "call GridpackTestEvents again" in r["note"] and "JobStatus" in r["note"]
        assert "No verdict is recorded" in r["note"]
        assert "warnings" not in r, r                 # expect_mass was given
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "running", r
        assert r["elapsed_seconds"] >= 0 and r["poll_after_seconds"] == 30, r
        assert "warnings" not in r, r
        (tmp_path / "go").touch()
        r = _follow(args, tmp_path)
        assert r["run_state"] == "finished" and r["returncode"] == 0, r
        work = Path(r["work_dir"])
        assert work == (tmp_path / "gridpack_tests" /
                        "S1LQpair_noTch_M1000_v2_el8_amd64_gcc10_CMSSW_12_4_8_n20_s3").resolve()
        s = r["summary"]
        assert s["n_events"] == 20 and s["intermediates_per_event"] == {"-9000005": 1.0, "9000005": 1.0}
        assert s["intermediate_mass_gev"]["9000005"]["median"] == 1000.0
        assert r["mass_check"]["9000005"]["ok"] is True and "warnings" not in r, r
        # cleanup: the unpacked gridpack and CMSSW area are gone, the events stay
        left = sorted(p.name for p in work.iterdir())
        assert "cmsgrid_final.lhe" in left and "process" not in left
        assert "mgbasedir" not in left and "CMSSW_12_4_8" not in left
        assert r["lhe_path_relative"].startswith("gridpack_tests/")

        # Followed, not repeated; a different expectation reuses the events.
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(
            **dict(args, expect_mass={"9000005": 650.0})))
        assert r["run_state"] == "finished"
        assert r["warnings"][0].startswith("MASS CHECK FAILED: 9000005: median 1000.0 GeV, expected 650.0")
        assert (tmp_path / "runs").read_text().count("run") == 1

        # The gridpack rebuilt (here at the default mass): a new run.
        _gridpack(tmp_path / NAME, mass=650.0)
        os.utime(tmp_path / NAME, ns=(time.time_ns(), time.time_ns() + 10**9))
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "started" and any("Cleared" in w for w in r["warnings"]), r
        r = _follow(args, tmp_path)
        assert r["run_state"] == "finished", r
        assert r["warnings"][0].startswith("MASS CHECK FAILED"), r["warnings"]
        assert (tmp_path / "runs").read_text().count("run") == 2
    print("[OK] test_events_are_made_followed_and_checked")


def test_no_expect_mass_warns_and_can_be_added_later(tmp_path: Path):
    """
    Started without expect_mass: said at once, while it runs, and when it
    finishes. Adding expect_mass to the follow-up does not restart the run:
    the same events are checked and a mass-checked verdict is recorded.
    """
    _gridpack(tmp_path / NAME, mass=1000.0)
    b = _fake_container(tmp_path)
    args = dict(tarball=NAME, nevents=5, seed=4)
    with _Env(PATH=f"{b}:{os.environ['PATH']}", FAKE_RUNS=str(tmp_path / "runs"),
              FAKE_GO=str(tmp_path / "go"), FAKE_FAIL=None):
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "started", r
        assert any(w.startswith("No expect_mass: this test will show") for w in r["warnings"]), r
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "running", r
        assert any(w.startswith("No expect_mass") for w in r["warnings"]), r
        # Given on a follow-up while it runs: no warning, nothing restarted.
        checked = dict(args, expect_mass={"9000005": [1000.0, 0.02]})
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**checked))
        assert r["run_state"] == "running" and "warnings" not in r, r
        (tmp_path / "go").touch()
        r = _follow(args, tmp_path)
        assert r["run_state"] == "finished", r
        assert r["test_record"]["mass_checked"] is False
        assert any("call again with the same arguments plus expect_mass" in w
                   for w in r["warnings"]), r
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**checked))
        assert r["run_state"] == "finished" and r["mass_check"]["9000005"]["ok"], r
        assert r["test_record"]["passed"] and r["test_record"]["mass_checked"], r
        assert (tmp_path / "runs").read_text().count("run") == 1
    print("[OK] test_no_expect_mass_warns_and_can_be_added_later")


def test_failed_run_keeps_the_gridpack(tmp_path: Path):
    _gridpack(tmp_path / NAME)
    b = _fake_container(tmp_path)
    args = dict(tarball=NAME, nevents=5)
    with _Env(PATH=f"{b}:{os.environ['PATH']}", FAKE_RUNS=str(tmp_path / "runs"),
              FAKE_GO=None, FAKE_FAIL="1"):
        GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args)
        r = _follow(args, tmp_path)
    assert r["run_state"] == "finished" and r["returncode"] == 1, r
    assert "did not produce events" in r["warnings"][0] and "fake failure" in r["log_tail"]
    assert (Path(r["work_dir"]) / "runcmsgrid.sh").exists()     # kept for inspection
    print("[OK] test_failed_run_keeps_the_gridpack")


def test_verdicts_are_recorded(tmp_path: Path):
    """Each finished run's verdict goes to gridpack_tests.jsonl, once per expectation."""
    from tools.gridpack_records import latest_test_record, same_file, TEST_LOG
    _gridpack(tmp_path / NAME, mass=1000.0)
    b = _fake_container(tmp_path)
    log = tmp_path / TEST_LOG
    args = dict(tarball=NAME, nevents=5, seed=9, expect_mass={"9000005": [1000.0, 0.02]})
    with _Env(PATH=f"{b}:{os.environ['PATH']}", FAKE_RUNS=str(tmp_path / "runs"),
              FAKE_GO=None, FAKE_FAIL=None):
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args))
        assert r["run_state"] == "started" and "test_record" not in r
        assert not log.exists()                      # nothing until it finishes
        r = _follow(args, tmp_path)
        assert r["test_record"]["passed"] is True and r["test_record"]["mass_checked"] is True, r
        rec = latest_test_record(str(tmp_path), str(tmp_path / NAME))
        assert rec["passed"] and rec["scram_arch"] == "el8_amd64_gcc10"
        assert rec["cmssw_release"] == "CMSSW_12_4_8" and rec["n_events"] == 5
        assert rec["tarball"] == str((tmp_path / NAME).resolve())
        assert same_file(rec, str(tmp_path / NAME))
        # Followed again: reported, not logged twice.
        GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args)
        assert len(log.read_text().splitlines()) == 1
        # Another expectation on the same events: its own record, and the latest counts.
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(
            **dict(args, expect_mass={"9000005": 650.0})))
        assert r["test_record"]["passed"] is False and "Recorded as FAILED" in r["test_record"]["note"]
        assert len(log.read_text().splitlines()) == 2
        rec = latest_test_record(str(tmp_path), str(tmp_path / NAME))
        assert rec["passed"] is False and rec["reason"].startswith("mass check failed: 9000005")
        # No expectation: passed, but not mass-checked.
        r = json.loads(GridpackTestEventsTool(base_directory=str(tmp_path)).execute(
            **dict(args, expect_mass=None)))
        assert r["test_record"]["passed"] is True and r["test_record"]["mass_checked"] is False
        # Rebuilt after the test: the record no longer describes the file.
        os.utime(tmp_path / NAME, ns=(time.time_ns(), time.time_ns() + 10**9))
        assert not same_file(latest_test_record(str(tmp_path), str(tmp_path / NAME)),
                             str(tmp_path / NAME))
        # A failed run is recorded as failed.
        args2 = dict(tarball=NAME, nevents=5, seed=10)
        with _Env(FAKE_FAIL="1"):
            GridpackTestEventsTool(base_directory=str(tmp_path)).execute(**args2)
            r = _follow(args2, tmp_path)
        assert r["test_record"]["passed"] is False and "no events" in r["test_record"]["reason"]
    # A corrupt line, or a record of another kind, is skipped.
    with open(log, "a") as fh:
        fh.write("not json\n" + json.dumps({"tarball": rec["tarball"]}) + "\n")
    assert latest_test_record(str(tmp_path), str(tmp_path / NAME))["seed"] == 10
    print("[OK] test_verdicts_are_recorded")


def main():
    simple = [test_names, test_scripts, test_mass_check]
    tmp_tests = [test_refusals_write_nothing,
                 test_events_are_made_followed_and_checked,
                 test_no_expect_mass_warns_and_can_be_added_later,
                 test_failed_run_keeps_the_gridpack,
                 test_verdicts_are_recorded]
    print("=" * 70)
    print("  GridpackTestEventsTool test suite")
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
                test(Path(d).resolve())
            except Exception as e:
                print(f"[FAIL] {test.__name__}: {e!r}")
                ok = False
    print("=" * 70)
    print("Test suite completed successfully! [OK]" if ok
          else "Test suite completed with failures! [FAIL]")
    print("=" * 70)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
