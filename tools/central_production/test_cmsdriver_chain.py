#!/usr/bin/env python3
"""
# test_cmsdriver_chain.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for CMSDriverChainTool and its helpers.

Fed from the same real McM get_setup fixtures as test_mcm_chain.py, parsed
through MCMChainTool's own parser, so the input is exactly what the two tools
exchange in practice. No network, no CMSSW.

Run with:
    python test_cmsdriver_chain.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
CENTRAL_PROD_DIR = SCRIPT_PATH.parent
REPO_ROOT = CENTRAL_PROD_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.central_production.mcm_chain import _parse_mcm_setup_script
from tools.central_production.cmsdriver_chain import (
    CMSDriverChainTool,
    _build_cmsdriver_command,
    _build_make_cfgs_script,
    _group_by_release,
    _rewrite_chain,
    _short_tier,
)

FIXTURES = CENTRAL_PROD_DIR / "tests" / "fixtures"


def _real_steps():
    """The four-request TTto2L2Nu chain, parsed from the captured fixtures."""
    steps = []
    for fixture, prepid in [
        ("gensim_setup.sh", "TOP-Run3Summer22EEwmLHEGS-00001"),
        ("drpremix_setup.sh", "TOP-Run3Summer22EEDRPremix-00001"),
        ("mini_setup.sh", "TOP-Run3Summer22EEMiniAODv4-00001"),
        ("nano_setup.sh", "TOP-Run3Summer22EENanoAODv12-00001"),
    ]:
        parsed = _parse_mcm_setup_script((FIXTURES / fixture).read_text(), prepid)
        steps.extend(parsed["steps"])
    return steps


# ====================================================================== #
# ======================= Helper-level tests =========================== #
# ====================================================================== #

# The real chain in the fixtures starts with LHE,GEN,SIM, so a fragment for it
# must read a gridpack.
LHE_FRAGMENT = (
    "import FWCore.ParameterSet.Config as cms\n"
    "externalLHEProducer = cms.EDProducer('ExternalLHEProducer',\n"
    "    args = cms.vstring('/cvmfs/some/gridpack.tar.xz'))\n"
)
PYTHIA_FRAGMENT = (
    "import FWCore.ParameterSet.Config as cms\n"
    "# no ExternalLHEProducer here: Pythia 8 makes the events itself\n"
    "generator = cms.EDFilter('Pythia8GeneratorFilter',\n"
    "    PythiaParameters = cms.PSet(processParameters = cms.vstring('Top:gg2ttbar = on')))\n"
)


def test_short_tier():
    """Output names say what the file is, not which McM request made it."""
    assert _short_tier("LHE,GEN,SIM", 0) == "GS"
    assert _short_tier("DIGI,DATAMIX,L1,DIGI2RAW,HLT:2022v14", 1) == "DR"
    assert _short_tier("RAW2DIGI,L1Reco,RECO,RECOSIM", 2) == "AOD"
    assert _short_tier("PAT", 3) == "MiniAOD"
    assert _short_tier("NANO", 4) == "NanoAOD"
    assert _short_tier("", 7) == "step8"
    print("[OK] test_short_tier")


def test_rewrite_chain_repoints_every_input():
    """Each step reads its predecessor's output; the root reads nothing."""
    steps = _real_steps()
    cfgs, warnings = _rewrite_chain(steps, prefix="MySig", events_per_job=100)

    assert len(cfgs) == len(steps)
    assert cfgs[0]["filein"] is None                # root generates from fragment
    assert cfgs[0]["needs_fragment"] is True
    assert cfgs[0]["events"] == 100
    for prev, cur in zip(cfgs, cfgs[1:]):
        assert cur["filein"] == f"file:{prev['fileout']}", (prev, cur)
        assert cur["events"] == -1                  # consume all input

    # No McM prepid filename and no dbs: dataset survives into the plan.
    for cfg in cfgs:
        assert "TOP-Run3Summer22EE" not in (cfg["filein"] or "")
        assert not (cfg["filein"] or "").startswith("dbs:")

    # Replacing a dbs: input is reported, since nothing is downloaded.
    assert any("dbs:" in w or "NOT downloaded" in w for w in warnings)
    print("[OK] test_rewrite_chain_repoints_every_input")


def test_rewrite_chain_preserves_campaign_conditions():
    """Conditions/beamspot/era must survive verbatim -- that is the whole point."""
    cfgs, _ = _rewrite_chain(_real_steps(), prefix="MySig", events_per_job=50)
    first = cfgs[0]["flags"]
    assert first["conditions"] == "124X_mcRun3_2022_realistic_postEE_v1"
    assert first["beamspot"] == "Realistic25ns13p6TeVEarly2022Collision"
    assert first["era"] == "Run3"

    # The premix step keeps its pileup input, which is what makes it premix.
    premix = [c for c in cfgs if "DATAMIX" in (c["flags"].get("step") or "")]
    assert premix, "no DATAMIX step found in the fixture chain"
    assert "Neutrino_E-10_gun" in str(premix[0]["flags"].get("pileup_input"))
    print("[OK] test_rewrite_chain_preserves_campaign_conditions")


def test_nanoedm_eventcontent_becomes_flat_nano_unless_kept():
    """NANOEDMAODSIM yields an EDM file with no physics branches: the flat
    tree is the default, and the campaign's format is kept on request."""
    # McM's TOP-Run3Summer22EENanoAODv12-00001: --eventcontent NANOEDMAODSIM
    # --datatier NANOAODSIM (tests/fixtures/nano_setup.sh).
    cfgs, warnings = _rewrite_chain(_real_steps(), prefix="MySig",
                                    events_per_job=100)
    nano = [c for c in cfgs if c["tier"] == "NanoAOD"][0]
    assert nano["flags"]["eventcontent"] == "NANOAODSIM"
    assert nano["flags"]["datatier"] == "NANOAODSIM"
    joined = " ".join(warnings)
    assert "NANOEDMAODSIM was replaced" in joined and "no Jet_pt/Muon_pt" in joined
    assert "eventcontent_overrides={'NanoAOD': 'NANOEDMAODSIM'}" in joined

    # Asking for the campaign's format keeps it, and says so.
    cfgs2, warnings2 = _rewrite_chain(
        _real_steps(), prefix="MySig", events_per_job=100,
        eventcontent_overrides={"NanoAOD": "NANOEDMAODSIM"})
    nano2 = [c for c in cfgs2 if c["tier"] == "NanoAOD"][0]
    assert nano2["flags"]["eventcontent"] == "NANOEDMAODSIM"
    assert any("overridden" in w for w in warnings2)
    # Conditions are still inherited -- only the format changed.
    assert nano2["flags"]["conditions"] == nano["flags"]["conditions"]
    print("[OK] test_nanoedm_eventcontent_becomes_flat_nano_unless_kept")


def test_group_by_release_splits_at_boundaries():
    """A release change means a separate area and a separate condor cluster."""
    cfgs, _ = _rewrite_chain(_real_steps(), prefix="MySig", events_per_job=100)
    groups = _group_by_release(cfgs)

    assert len(groups) >= 2, "the real chain changes release at MiniAOD"
    releases = [g["cmssw_release"] for g in groups]
    assert len(set(releases)) == len(releases), "adjacent groups must differ"
    # Every cfg lands in exactly one group, order preserved.
    flat = [c for g in groups for c in g["cfgs"]]
    assert [c["index"] for c in flat] == list(range(len(cfgs)))
    print("[OK] test_group_by_release_splits_at_boundaries")


def test_cmsdriver_command_shape():
    """--no_exec always; McM's own -n/--number_out never leak through."""
    cfgs, _ = _rewrite_chain(_real_steps(), prefix="MySig", events_per_job=100)
    root = _build_cmsdriver_command(cfgs[0], "Configuration/GenProduction/python/frag.py")

    assert root.startswith("cmsDriver.py")
    assert "Configuration/GenProduction/python/frag.py" in root
    assert "--no_exec --mc" in root
    assert root.count("--mc") == 1, "McM's own --mc must not be duplicated"
    assert "-n 100" in root
    assert "--python_filename MySig_GS_cfg.py" in root
    assert "--fileout file:MySig_GS.root" in root
    assert "--filein" not in root                    # root has no input
    assert "--number_out" not in root

    second = _build_cmsdriver_command(cfgs[1])
    assert "--filein file:MySig_GS.root" in second
    assert "-n -1" in second
    print("[OK] test_cmsdriver_command_shape")


def test_generated_script_is_valid_bash(tmp_path: Path):
    """One release area per group, and the whole thing must parse."""
    cfgs, _ = _rewrite_chain(_real_steps(), prefix="MySig", events_per_job=100)
    groups = _group_by_release(cfgs)
    text = _build_make_cfgs_script(groups, "/work/frag.py", str(tmp_path))

    path = tmp_path / "make_cfgs.sh"
    path.write_text(text)
    completed = subprocess.run(["bash", "-n", str(path)],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr

    # cmsrel once per release group, not once per step.
    assert text.count("cmsrel ") == len(groups)
    assert "unset PYTHONPATH" in text
    assert "scram b -j 4" in text                    # fragment must be built
    print("[OK] test_generated_script_is_valid_bash")


# ====================================================================== #
# ========================== Tool-level tests ========================== #
# ====================================================================== #

def test_tool_end_to_end(tmp_path: Path):
    """MCMChainTool's steps in, a runnable plan out."""
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        steps=_real_steps(), prefix="MySig",
        fragment_path=str(tmp_path / "frag.py"), events=100))

    assert r["status"] == "ok"
    assert r["n_steps"] == len(_real_steps())
    assert Path(r["script"]).is_file()
    assert len(r["release_groups"]) >= 2
    # Each group names the file the next stage consumes.
    for group in r["release_groups"]:
        assert group["final_output"].endswith(".root")
    print("[OK] test_tool_end_to_end")


def test_tool_accepts_full_mcm_json(tmp_path: Path):
    """Passing MCMChainTool's whole JSON blob works, not just its steps list."""
    blob = json.dumps({"status": "ok", "schema": "mcm-chain-1.0",
                       "steps": _real_steps()})
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(steps=blob, prefix="MySig",
                                fragment_path="/work/frag.py"))
    assert r["status"] == "ok" and r["n_steps"] == len(_real_steps())
    print("[OK] test_tool_accepts_full_mcm_json")


def test_tool_warns_without_fragment(tmp_path: Path):
    """
    A root step needing a fragment must not silently name one that is not
    there. Writing the script only: a warning naming the file the command
    would load. Running it: refused before anything is written (seen at LPC:
    cmsDriver stopped on McM's fragment name and the agent blamed its
    hyphens).
    """
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(steps=_real_steps(), prefix="MySig"))
    joined = " ".join(r["warnings"])
    assert "fragment_path was not given" in joined and "GenFragmentTool" in joined
    assert "ProductionFilterSequence" in joined      # says WHY editing matters
    for mode in ({"run": True}, {"background": True}):
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            steps=_real_steps(), prefix="MySig", work_dir="wf", pileup="premix", **mode)
        assert out.startswith("Error") and "No fragment for the root step" in out, out
        assert "Nothing was written" in out and "fragment_path=" in out
        assert not (tmp_path / "wf").exists()
    print("[OK] test_tool_warns_without_fragment")


def test_tool_returns_container_launch_command(tmp_path: Path):
    """
    The command must cd somewhere the container can see both the script and
    the fragment. Launched from elsewhere, cmssw-elN reports the script as
    "No such file or directory" -- the failure this field exists to prevent.
    """
    work = tmp_path / "work"
    frags = tmp_path / "frags"
    frags.mkdir()
    (frags / "frag.py").write_text(LHE_FRAGMENT)

    # Fragment inside work_dir: launch from work_dir itself.
    work.mkdir()
    (work / "frag.py").write_text(LHE_FRAGMENT)
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(steps=_real_steps(), prefix="MySig",
                                work_dir="work",
                                fragment_path=str(work / "frag.py")))
    arches = {g["scram_arch"].split("_")[0] for g in r["release_groups"]}
    assert r["executed"] is False
    assert r["launch_dir"] == str(work)
    assert r["command"].startswith(f"cd {work} && ")
    assert r["command"].endswith(f"--command-to-run bash {r['script']}")
    if arches == {"el8"}:
        assert r["container"] == "cmssw-el8"

    # Fragment outside work_dir: launch from the common ancestor, and say so.
    r = json.loads(tool.execute(steps=_real_steps(), prefix="MySig",
                                work_dir="work",
                                fragment_path=str(frags / "frag.py")))
    assert r["launch_dir"] == str(tmp_path)
    assert r["command"].startswith(f"cd {tmp_path} && ")
    assert any("bind-mounted" in w for w in r["warnings"])
    print("[OK] test_tool_returns_container_launch_command")


def test_relative_fragment_is_anchored_to_base_directory(tmp_path: Path):
    """
    Since 3.15 the sandbox hands tools relative paths. The script cd's into
    work_dir before its cp, so a relative fragment must be made absolute
    against base_directory, or it resolves against the wrong directory.
    """
    (tmp_path / "frag.py").write_text(LHE_FRAGMENT)
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(steps=_real_steps(), prefix="MySig",
                                work_dir="work", fragment_path="frag.py"))
    text = Path(r["script"]).read_text()
    assert f"cp {tmp_path / 'frag.py'} " in text
    assert not any("does not exist" in w for w in r.get("warnings", []))
    print("[OK] test_relative_fragment_is_anchored_to_base_directory")


def test_tool_rejects_fragment_chain_mismatch(tmp_path: Path):
    """A Pythia-only fragment on an LHE chain (or the reverse) fails up front."""
    (tmp_path / "pythia.py").write_text(PYTHIA_FRAGMENT)
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    out = tool.execute(steps=_real_steps(), prefix="X", work_dir="work",
                       fragment_path="pythia.py")
    assert out.startswith("Error"), out[:200]
    assert "has no ExternalLHEProducer" in out and "LHE,GEN,SIM" in out
    r = json.loads(tool.execute(steps=_real_steps(), prefix="X", work_dir="work",
                                fragment_path="lhe.py"))
    assert r["status"] == "ok"
    # The reverse: a gridpack fragment on a GEN,SIM chain.
    gen_steps = _real_steps()
    gen_steps[0] = dict(gen_steps[0], step="GEN,SIM",
                        flags=dict(gen_steps[0].get("flags") or {}, step="GEN,SIM"))
    out = tool.execute(steps=gen_steps, prefix="X", work_dir="work", fragment_path="lhe.py")
    assert out.startswith("Error") and "reads a gridpack" in out, out[:200]
    print("[OK] test_tool_rejects_fragment_chain_mismatch")


def test_final_tier_and_no_pileup(tmp_path: Path):
    """Stop at a tier, and drop the premix, in the cmsDriver commands written."""
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    tool = CMSDriverChainTool(base_directory=str(tmp_path))

    def run(**kw):
        r = json.loads(tool.execute(steps=_real_steps(), prefix="X", work_dir="w",
                                    fragment_path="lhe.py", **kw))
        assert r["status"] == "ok", r
        return r, Path(r["script"]).read_text()

    r, text = run(pileup="none")
    assert [c["tier"] for c in r["cfgs"]] == ["GS", "DR", "AOD", "MiniAOD", "NanoAOD"]
    i = text.index("--step DIGI")                            # the whole DIGI command
    digi = text[text.rindex("cmsDriver.py", 0, i):text.index("-n ", i)]
    assert "DATAMIX" not in digi and "--pileup_input" not in digi and "--datamix" not in digi
    assert "premix_stage2" not in digi and "siPixelQualityRawToDigi" in digi
    assert "--eventcontent RAWSIM" in digi and "--pileup NoPileUp" in digi

    r, text = run()                                          # default: premix kept
    assert "--pileup_input" in text and "DATAMIX" in text

    r, text = run(final_tier="AOD")
    assert [c["tier"] for c in r["cfgs"]] == ["GS", "DR", "AOD"]
    assert "--step PAT" not in text and "--step NANO" not in text

    r, text = run(final_tier="GEN")
    assert [c["tier"] for c in r["cfgs"]] == ["GEN"]
    assert "--step LHE,GEN " in text and "--datatier GEN,LHE" in text
    assert "--eventcontent RAWSIM,LHE" in text and "LHE,GEN,SIM" not in text

    for bad in (dict(final_tier="RECO"), dict(pileup="nopu")):
        out = tool.execute(steps=_real_steps(), prefix="X", work_dir="w",
                           fragment_path="lhe.py", **bad)
        assert out.startswith("Error"), out[:200]
    print("[OK] test_final_tier_and_no_pileup")


def _fake_cms_bin(root: Path) -> Path:
    """Stand-ins for the container and the CMSSW commands make_cfgs.sh calls."""
    import stat
    b = root / "bin"
    b.mkdir()
    stubs = {
        # skip the /cvmfs setup line the real container provides
        "cmssw-el8": '[ -n "$FAKE_GO" ] && while [ ! -e "$FAKE_GO" ]; do sleep 0.1; done\n'
                     'while [ "$1" != "--command-to-run" ]; do shift; done; shift\n'
                     's=$2; shift 2; exec bash <(sed "s#^source /cvmfs/.*#:#" "$s") "$@"\n',
        "cmsrel": 'mkdir -p "$1/src"\n',
        "scram": '[ "$1" = runtime ] && echo true; exit 0\n',
        "cmsDriver.py": '[ -n "${FAKE_FAIL:-}" ] && [ -e "$FAKE_FAIL" ] && exit 1\n'
                        'while [ $# -gt 0 ]; do [ "$1" = --python_filename ] && f=$2; shift; done\n'
                        'echo "import FWCore.ParameterSet.Config as cms" > "$f"\n'
                        '[ -n "${FAKE_PREMIX:-}" ] && echo "process.mixData = 1" >> "$f"\n'
                        'exit 0\n',
    }
    for name, body in stubs.items():
        f = b / name
        f.write_text("#!/bin/bash\n" + body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return b


def test_run_and_background_write_the_cfgs(tmp_path: Path):
    import os, time
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    b = _fake_cms_bin(tmp_path)
    saved = {k: os.environ.get(k) for k in ("PATH", "FAKE_GO")}
    os.environ["PATH"] = f"{b}:{os.environ['PATH']}"
    os.environ.pop("FAKE_GO", None)
    try:
        args = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py", final_tier="AOD",
                    pileup="premix")
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w1", run=True, **args))
        assert r["executed"] and r["returncode"] == 0 and r["cfgs_written"] == 3, r
        assert "cfgs_missing" not in r

        os.environ["FAKE_GO"] = str(tmp_path / "go")
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", background=True, **args))
        assert r["run_state"] == "started", r
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", background=True, **args))
        assert r["run_state"] == "running", r
        script = tmp_path / "w2" / "make_cfgs.sh"
        script_text, script_mtime = script.read_text(), script.stat().st_mtime_ns
        pid_file = tmp_path / "w2" / "make_cfgs.pid"
        mine = pid_file.read_text()
        pid_file.write_text(f"{r['pid']} othernode.example\n")
        r2 = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", background=True, **args))
        assert r2["run_state"] == "elsewhere" and r2["host"] == "othernode.example", r2
        other = dict(args, final_tier="GEN-SIM")      # a different chain: refused, not started
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", background=True, **other)
        assert out.startswith("Error") and "othernode.example" in out, out
        # Refused before writing: the running script is untouched (seen at
        # LPC: a refused call rewrote it and the run wrote one cfg of five).
        assert script.read_text() == script_text
        assert script.stat().st_mtime_ns == script_mtime
        pid_file.write_text(mine)
        # Without background=True too: a call that only writes the script, or
        # runs it in the foreground, must not touch a running one (seen at
        # LPC: such a call rewrote it and the run died after two cfgs).
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", **other)
        assert out.startswith("Error") and "Another cfg run is in progress" in out, out
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", run=True, **args)
        assert out.startswith("Error") and "second one beside it" in out, out
        assert script.read_text() == script_text
        assert script.stat().st_mtime_ns == script_mtime
        # The same chain, only writing: allowed, and nothing changes.
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            work_dir="w2", **args))
        assert r["status"] == "ok" and script.stat().st_mtime_ns == script_mtime, r
        pid_file.write_text(mine)
        (tmp_path / "go").touch()
        for _ in range(100):
            r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
                work_dir="w2", background=True, **args))
            if r["run_state"] != "running":
                break
            time.sleep(0.1)
        assert r["run_state"] == "finished" and r["cfgs_written"] == 3, r
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[OK] test_run_and_background_write_the_cfgs")


def test_failed_run_is_rerun_once_reported(tmp_path: Path):
    """
    A background run that failed is reported; rerun=True then runs it again.
    Kept in the follow-up calls, rerun=True does not restart a failing run
    before its failure has been reported, and does nothing to one that
    succeeded. (At LPC a failed run could only be retried by deleting its
    pid file by hand.)
    """
    import os, time
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    b = _fake_cms_bin(tmp_path)
    fail = tmp_path / "fail"
    saved = {k: os.environ.get(k) for k in ("PATH", "FAKE_GO", "FAKE_FAIL")}
    os.environ["PATH"] = f"{b}:{os.environ['PATH']}"
    os.environ.pop("FAKE_GO", None)
    os.environ["FAKE_FAIL"] = str(fail)
    args = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py", final_tier="AOD",
                work_dir="w", background=True, pileup="premix")

    def call(**kw):
        return json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            **dict(args, **kw)))

    def follow(**kw):
        for _ in range(100):
            r = call(**kw)
            if r["run_state"] != "running":
                return r
            time.sleep(0.1)
        return r

    try:
        fail.touch()
        assert call()["run_state"] == "started"
        r = follow()
        assert r["run_state"] == "finished" and r["returncode"] != 0, r
        assert any("rerun=True" in w for w in r["warnings"]), r
        r = follow()                          # without rerun: reported again
        assert r["run_state"] == "finished" and r["returncode"] != 0, r
        r = call(rerun=True)                  # still failing: started again
        assert r["run_state"] == "started", r
        assert any(w.startswith("rerun=True: running the chain again") for w in r["warnings"])
        r = follow(rerun=True)                # its failure is shown, not restarted
        assert r["run_state"] == "finished" and r["returncode"] != 0, r
        fail.unlink()                         # the cause fixed
        r = call(rerun=True)
        assert r["run_state"] == "started", r
        r = follow(rerun=True)
        assert r["run_state"] == "finished" and r["returncode"] == 0 and r["cfgs_written"] == 3, r
        r = call(rerun=True)                  # succeeded: nothing to rerun
        assert r["run_state"] == "finished", r
        assert any(w.startswith("rerun=True had nothing to do") for w in r["warnings"]), r
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[OK] test_failed_run_is_rerun_once_reported")


def test_ended_run_is_not_reported_running(tmp_path: Path):
    """
    The server that starts a run never waits for it, so the ended process
    stays a zombie, which os.kill(pid, 0) still finds. Seen at LPC: a run
    read as running until its pid file was removed by hand.
    """
    import os, socket, subprocess, time
    from tools.background import has_exited
    from tools.central_production.cmsdriver_chain import _bg_state

    proc = subprocess.Popen(["sleep", "30"])
    assert not has_exited(proc.pid)
    proc.kill()
    time.sleep(0.2)
    os.kill(proc.pid, 0)                    # a zombie: still "there" to kill()
    stem = str(tmp_path / "make_cfgs")
    Path(stem + ".pid").write_text(f"{proc.pid} {socket.gethostname()}\n")
    Path(stem + ".sig").write_text("abc")
    st = _bg_state(stem)
    assert st["state"] == "lost", st         # ended without an exit code
    proc.returncode = -9                     # reaped above: keep Popen quiet

    proc = subprocess.Popen(["true"])
    time.sleep(0.2)
    Path(stem + ".pid").write_text(f"{proc.pid} {socket.gethostname()}\n")
    Path(stem + ".rc").write_text("0\n")
    assert _bg_state(stem)["state"] == "finished"
    assert has_exited(proc.pid)
    proc.returncode = 0
    print("[OK] test_ended_run_is_not_reported_running")


def test_mixed_os_groups_are_warned(tmp_path: Path):
    """One script, one shell, one container: an el8+el9 chain cannot share it."""
    steps = _real_steps()
    last_release = steps[-1]["cmssw_release"]
    for st in steps:
        if st["cmssw_release"] == last_release:
            st["scram_arch"] = "el9_amd64_gcc11"
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(steps=steps, prefix="MySig",
                                fragment_path="/nonexistent/frag.py"))
    joined = " ".join(r["warnings"])
    assert "different OS containers" in joined
    assert "does not exist" in joined
    print("[OK] test_mixed_os_groups_are_warned")


def test_run_refused_without_the_wrapper(tmp_path: Path):
    """No cmssw-el8 on PATH or in cvmfs: run/background refused; a dry call warns."""
    import os
    import tools.cms_container as cc
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    saved = (os.environ["PATH"], cc.CMS_COMMON)
    try:
        os.environ["PATH"] = "/usr/bin:/bin"
        cc.CMS_COMMON = str(tmp_path / "no_cvmfs")
        args = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py",
                    final_tier="AOD", work_dir="w", pileup="premix")
        for how in (dict(run=True), dict(background=True)):
            out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(**args, **how)
            assert "Container wrapper not found" in out, out
        assert not (tmp_path / "w" / "make_cfgs.pid").exists()
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(**args))
        assert any("neither on PATH" in w for w in r["warnings"])
        assert r["command"].endswith("cmssw-el8 --command-to-run bash " + r["script"])
    finally:
        os.environ["PATH"], cc.CMS_COMMON = saved
    print("[OK] test_run_refused_without_the_wrapper")


def test_tool_rejects_bad_input(tmp_path: Path):
    """Missing or malformed steps are clean errors, not tracebacks."""
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    assert tool.execute().startswith("Error:")
    assert tool.execute(steps="not json at all").startswith("Error:")
    assert tool.execute(steps=[]).startswith("Error:")
    print("[OK] test_tool_rejects_bad_input")


def _lhe_fragment(gridpack: str) -> str:
    return LHE_FRAGMENT.replace("/cvmfs/some/gridpack.tar.xz", gridpack)


def test_chain_file_replaces_copied_steps(tmp_path: Path):
    """The file MCMChainTool writes is read by path; copying steps stays possible."""
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    chains = tmp_path / "chains"
    chains.mkdir()
    full = {"status": "ok", "schema": "mcm-chain-1.0", "steps": _real_steps()}
    (chains / "c.json").write_text(json.dumps(full))
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(chain_file="chains/c.json", prefix="X", work_dir="w",
                                fragment_path="lhe.py"))
    by_steps = json.loads(tool.execute(steps=_real_steps(), prefix="X", work_dir="w",
                                       fragment_path="lhe.py"))
    assert r["status"] == "ok" and r["cfgs"] == by_steps["cfgs"], r

    (chains / "err.json").write_text(json.dumps({"status": "error", "schema": "mcm-chain-1.0"}))
    (chains / "other.json").write_text(json.dumps({"status": "ok", "steps": []}))
    (chains / "bad.json").write_text("{not json")
    for kw, words in ((dict(chain_file="chains/c.json", steps=_real_steps()), "not both"),
                      (dict(chain_file="chains/none.json"), "cannot read"),
                      (dict(chain_file="../c.json"), "outside base_directory"),
                      (dict(chain_file="chains/err.json"), "not a successful MCMChainTool"),
                      (dict(chain_file="chains/other.json"), "not a successful MCMChainTool"),
                      (dict(chain_file="chains/bad.json"), "is not JSON"),
                      (dict(steps='{"steps": [ {"step": "GEN"'), "chain_file=")):
        out = tool.execute(prefix="Y", work_dir="w2", **kw)
        assert out.startswith("Error") and words in out, (kw, out[:300])
    assert not (tmp_path / "w2").exists()
    print("[OK] test_chain_file_replaces_copied_steps")


def test_gridpack_os_is_checked_against_the_chain(tmp_path: Path):
    """A gridpack built for a newer OS than the chain's first step is refused."""
    first_arch = _real_steps()[0]["scram_arch"]
    assert first_arch.startswith("el8_"), first_arch
    tool = CMSDriverChainTool(base_directory=str(tmp_path))
    el9 = "/g/S1_v2_el9_amd64_gcc11_CMSSW_13_2_9_tarball.tar.xz"
    (tmp_path / "el9.py").write_text(_lhe_fragment(el9))
    out = tool.execute(steps=_real_steps(), prefix="X", work_dir="w", fragment_path="el9.py")
    assert out.startswith("Error") and "will not run in this chain" in out, out[:300]
    assert "el9_amd64_gcc11" in out and first_arch in out
    assert "run_period=" in out and "allow_gridpack_arch_mismatch" in out
    assert not (tmp_path / "w").exists()                          # nothing written
    r = json.loads(tool.execute(steps=_real_steps(), prefix="X", work_dir="w",
                                fragment_path="el9.py", allow_gridpack_arch_mismatch=True))
    assert r["status"] == "ok"
    assert r["warnings"][0].startswith("allow_gridpack_arch_mismatch=True: "), r["warnings"]

    def arch_warnings(gridpack):
        (tmp_path / "f.py").write_text(_lhe_fragment(gridpack))
        r = json.loads(tool.execute(steps=_real_steps(), prefix="X", work_dir="w",
                                    fragment_path="f.py"))
        assert r["status"] == "ok", r
        return [w for w in r.get("warnings", []) if w.startswith(
            ("The gridpack ", "The OS of the gridpack", "The fragment's gridpack",
             "The fragment's ExternalLHEProducer"))]

    w = arch_warnings("/g/S1_slc7_amd64_gcc700_CMSSW_10_6_19_tarball.tar.xz")
    assert any("older OS" in x for x in w), w
    w = arch_warnings("/g/S1_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz")
    assert w == [], w                                          # same OS, not local
    w = arch_warnings("/g/mygridpack.tar.xz")
    assert any("not in its name" in x for x in w), w

    # A local gridpack with no passing test record: a warning, not a refusal.
    local = tmp_path / "S1_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"
    local.write_bytes(b"x")
    w = arch_warnings(str(local))
    assert any("no passing GridpackTestEventsTool record" in x for x in w), w
    from tools.gridpack_records import append_test_record, identity
    append_test_record(str(tmp_path), dict(identity(str(local)), passed=True))
    assert arch_warnings(str(local)) == []
    print("[OK] test_gridpack_os_is_checked_against_the_chain")


def test_pileup_is_required_to_run(tmp_path: Path):
    """
    No default pileup: run and background are refused without it, before
    anything is written; a call that only writes the script warns. (Seen at
    LPC: an agent rebuilt a no-pileup chain without pileup='none', and the
    default premix went into the cfgs the production ran.)
    """
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    args = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py", work_dir="wp")
    for how in (dict(run=True), dict(background=True)):
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(**args, **how)
        assert out.startswith("Error") and "pileup not given" in out, out
        assert "Nothing was written" in out and "pileup='none'" in out
        assert not (tmp_path / "wp").exists()
    r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(**args))
    assert r["status"] == "ok"
    assert any(w.startswith("pileup was not given") for w in r["warnings"]), r
    print("[OK] test_pileup_is_required_to_run")


def test_cfgs_from_other_settings_are_not_replaced(tmp_path: Path):
    """
    Cfgs already written with other settings (pileup, fragment, ...) are not
    replaced unless replace_cfgs=True, and the refusal says what differs.
    Runs before settings were recorded are compared by signature.
    """
    import os
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    (tmp_path / "lhe2.py").write_text(LHE_FRAGMENT + "# edited\n")
    b = _fake_cms_bin(tmp_path)
    saved = os.environ["PATH"]
    os.environ["PATH"] = f"{b}:{saved}"
    try:
        args = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py",
                    final_tier="AOD", work_dir="w", run=True)

        def call(**kw):
            return CMSDriverChainTool(base_directory=str(tmp_path)).execute(**dict(args, **kw))

        r = json.loads(call(pileup="none"))
        assert r["cfgs_written"] == 3, r
        script = tmp_path / "w" / "make_cfgs.sh"
        before = script.read_text()
        settings = json.loads((tmp_path / "w" / "make_cfgs.settings.json").read_text())
        assert settings["pileup"] == "none"

        out = call(pileup="premix")
        assert out.startswith("Error") and "cfgs made with other settings" in out, out
        assert "pileup: 'none' -> 'premix'" in out and "replace_cfgs=True" in out, out
        assert script.read_text() == before          # nothing written
        out = call(pileup="none", fragment_path="lhe2.py")
        assert "fragment_path:" in out and "the fragment's content" in out, out
        r = json.loads(call(pileup="none"))           # the same settings: runs
        assert r["returncode"] == 0, r
        r = json.loads(call(pileup="premix", replace_cfgs=True))
        assert r["returncode"] == 0 and script.read_text() != before, r
        settings = json.loads((tmp_path / "w" / "make_cfgs.settings.json").read_text())
        assert settings["pileup"] == "premix"

        # A run from before settings were recorded: its signature is compared.
        bg = dict(args, run=False, background=True)
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            **dict(bg, work_dir="w3", pileup="premix")))
        for _ in range(100):
            r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
                **dict(bg, work_dir="w3", pileup="premix")))
            if r["run_state"] != "running":
                break
            import time; time.sleep(0.1)
        assert r["run_state"] == "finished" and r["cfgs_written"] == 3, r
        os.replace(tmp_path / "w3" / "make_cfgs.settings.json",
                   tmp_path / "w3" / "old.settings.json")
        out = CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            **dict(bg, work_dir="w3", pileup="none", rerun=True))
        assert "cfgs made with other settings" in out and "not recorded" in out, out
    finally:
        os.environ["PATH"] = saved
    print("[OK] test_cfgs_from_other_settings_are_not_replaced")


def test_cfgs_rewritten_after_the_recorded_run_are_not_its(tmp_path: Path):
    """
    cfgs changed after the recorded run ended are not reported as its output,
    even when this call's script is byte for byte that run's. Seen at LPC
    (2026-12-24): a no-pileup background run finished, another run replaced
    its cfgs with premix ones without touching .sig/.rc, and the next calls
    (pileup='none', then replace_cfgs=True) reported "finished, 5 cfgs" and
    ran nothing. A foreground run now records .sig/.rc as well.
    """
    import os, time
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    b = _fake_cms_bin(tmp_path)
    saved = os.environ["PATH"]
    os.environ["PATH"] = f"{b}:{saved}"
    try:
        bg = dict(steps=_real_steps(), prefix="X", fragment_path="lhe.py",
                  final_tier="AOD", work_dir="w", background=True, pileup="none")

        def call(**kw):
            return CMSDriverChainTool(base_directory=str(tmp_path)).execute(**dict(bg, **kw))

        def follow(**kw):
            r = json.loads(call(**kw))
            for _ in range(100):
                if r["run_state"] not in ("started", "running"):
                    break
                time.sleep(0.1)
                r = json.loads(call(**{k: v for k, v in kw.items() if k != "replace_cfgs"}))
            return r

        r = follow()
        assert r["run_state"] == "finished" and r["cfgs_written"] == 3, r
        w = tmp_path / "w"
        cfgs = sorted(w.glob("*/src/*_cfg.py"))
        assert len(cfgs) == 3, cfgs
        # Another run rewrites one cfg after this one ended, as at LPC.
        later = os.path.getmtime(w / "make_cfgs.rc") + 60
        cfgs[1].write_text("# premix\n")
        os.utime(cfgs[1], (later, later))
        for keep_settings in (True, False):
            if not keep_settings:      # as at LPC: no settings recorded
                os.replace(w / "make_cfgs.settings.json", w / "old.settings.json")
            out = call()
            assert out.startswith("Error") and "cfgs made with other settings" in out, out
            assert cfgs[1].name in out and "after the recorded run ended" in out, out
            assert "replace_cfgs=True" in out, out
            assert cfgs[1].read_text() == "# premix\n"      # nothing replaced
        r = json.loads(call(replace_cfgs=True))
        assert r["run_state"] == "started", r
        assert any("not written by the recorded run" in x for x in r["warnings"]), r
        r = follow()
        assert r["run_state"] == "finished" and r["cfgs_written"] == 3, r
        assert cfgs[1].read_text() != "# premix\n"
        assert "cfgs made with other settings" not in call()   # its own cfgs now

        # A foreground run records its state, so the next call describes it.
        fg = dict(bg, work_dir="f", background=False, run=True)
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(**fg))
        assert r["returncode"] == 0, r
        f = tmp_path / "f"
        assert (f / "make_cfgs.rc").read_text().strip() == "0"
        assert (f / "make_cfgs.sig").exists() and (f / "make_cfgs.pid").exists()
        r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            **dict(fg, run=False, background=True)))
        assert r["run_state"] == "finished" and r["cfgs_written"] == 3, r
        assert "cfgs_with_premix" not in r, r

        # A no-pileup run whose cfgs still mix premix says so.
        os.environ["FAKE_PREMIX"] = "1"
        try:
            r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
                **dict(fg, work_dir="p")))
        finally:
            del os.environ["FAKE_PREMIX"]
        assert r["returncode"] == 0 and len(r["cfgs_with_premix"]) == 3, r
        assert any("not no-pileup cfgs" in x for x in r["warnings"]), r
    finally:
        os.environ["PATH"] = saved
    print("[OK] test_cfgs_rewritten_after_the_recorded_run_are_not_its")


def test_job_submit_is_the_whole_chain_in_one_job(tmp_path: Path):
    """
    job_submit gives CMSSWJobSubmitTool's steps for every release group, each
    reading the step before from scratch, and the last step's output; the
    submit tool accepts them as they are. (Seen at LPC: next_step said one
    cluster per release group, and the second cluster had nothing to read.)
    """
    import os
    from tools.condor.cmssw_condor import CMSSWJobSubmitTool
    (tmp_path / "lhe.py").write_text(LHE_FRAGMENT)
    r = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
        steps=_real_steps(), prefix="X", fragment_path="lhe.py", work_dir="w",
        pileup="none"))
    js = r["job_submit"]
    names = [os.path.basename(st["cfg"]) for st in js["steps"]]
    assert names == [c["python_filename"] for c in r["cfgs"]], js
    assert len({st["cmssw_release"] for st in js["steps"]}) == len(r["release_groups"]) > 1
    assert "input" not in js["steps"][0]
    assert js["steps"][1]["input"] == r["cfgs"][0]["fileout"]
    assert js["steps"][-1]["input"] == r["cfgs"][-2]["fileout"]
    assert js["output_files"] == [r["cfgs"][-1]["fileout"]]
    assert all(not os.path.isabs(st["cfg"]) for st in js["steps"])
    assert "ONE job" in r["next_step"] and "test_events" in r["next_step"]
    assert "each release group as" not in r["next_step"]

    # The cfgs as cmsDriver would leave them: each reads the one before.
    for c, st in zip(r["cfgs"], js["steps"]):
        path = tmp_path / st["cfg"]
        path.parent.mkdir(parents=True, exist_ok=True)
        src = (f"process.source = cms.Source(\"PoolSource\",\n"
               f"    fileNames = cms.untracked.vstring('{c['filein']}'),\n)\n"
               if st.get("input") else 'process.source = cms.Source("EmptySource")\n')
        path.write_text("import FWCore.ParameterSet.Config as cms\n" + src +
                        "process.out = cms.OutputModule(\"PoolOutputModule\",\n"
                        f"    fileName = cms.untracked.string('file:{c['fileout']}'),\n)\n")
    out = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        steps=js["steps"], output_files=js["output_files"], job_dir="jobs",
        test_events=10, allow_nonshared_submit_dir=True))
    assert out["status"] == "ok" and out["test"], out
    print("[OK] test_job_submit_is_the_whole_chain_in_one_job")


def main():
    simple = [
        test_short_tier,
        test_rewrite_chain_repoints_every_input,
        test_rewrite_chain_preserves_campaign_conditions,
        test_nanoedm_eventcontent_becomes_flat_nano_unless_kept,
        test_group_by_release_splits_at_boundaries,
        test_cmsdriver_command_shape,
    ]
    tmp_tests = [
        test_generated_script_is_valid_bash,
        test_tool_end_to_end,
        test_tool_accepts_full_mcm_json,
        test_tool_warns_without_fragment,
        test_tool_returns_container_launch_command,
        test_relative_fragment_is_anchored_to_base_directory,
        test_mixed_os_groups_are_warned,
        test_tool_rejects_fragment_chain_mismatch,
        test_final_tier_and_no_pileup,
        test_run_and_background_write_the_cfgs,
        test_ended_run_is_not_reported_running,
        test_failed_run_is_rerun_once_reported,
        test_run_refused_without_the_wrapper,
        test_tool_rejects_bad_input,
        test_chain_file_replaces_copied_steps,
        test_gridpack_os_is_checked_against_the_chain,
        test_pileup_is_required_to_run,
        test_cfgs_from_other_settings_are_not_replaced,
        test_cfgs_rewritten_after_the_recorded_run_are_not_its,
        test_job_submit_is_the_whole_chain_in_one_job,
    ]

    print("=" * 70)
    print("  CMSDriverChainTool test suite")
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
                test(Path(d))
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
