#!/usr/bin/env python3
"""
# test_cmssw_condor.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for CMSSWJobSubmitTool, CondorJobStatusTool, and their helpers.

No HTCondor installation and no network access is required: condor_submit and
condor_q are substituted where they would be invoked, and every generated
artifact is checked as text.

Run with:
    python test_cmssw_condor.py
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
CONDOR_DIR = SCRIPT_PATH.parent                 # .../heptapod/tools/condor
TOOLS_DIR = CONDOR_DIR.parent                   # .../heptapod/tools
REPO_ROOT = TOOLS_DIR.parent                    # .../heptapod
sys.path.insert(0, str(REPO_ROOT))

from tools.condor import cmssw_condor as mod
from tools.condor.cmssw_condor import (
    CMSSWJobSubmitTool,
    CondorJobStatusTool,
    _build_chain_wrapper,
    _build_jdl,
    _build_wrapper,
    _check_submit_dir,
    _image_for_arch,
    _parse_cluster_id,
    _probe_proxy,
    _proxy_findings,
    _scan_unreachable_inputs,
)

# A cfg stub with the shape the checks care about: an absolute gridpack path
# on a filesystem the worker cannot see.
CFG_WITH_LOCAL_GRIDPACK = """
import FWCore.ParameterSet.Config as cms
process = cms.Process('GEN')
process.externalLHEProducer = cms.EDProducer('ExternalLHEProducer',
  args = cms.vstring('/uscms_data/d2/someone/gridpacks/model_tarball.tar.xz'),
  numberOfParameters = cms.uint32(1),
)
process.source = cms.Source("EmptySource")
"""

CFG_CLEAN = """
import FWCore.ParameterSet.Config as cms
process = cms.Process('GEN')
process.source = cms.Source("EmptySource")
"""


# cmsDriver cfgs of the 2022EE chain, recorded unedited at LPC on 2026-12-24
# (CMSDriverChainTool: CMSSW_12_4_11_patch3 for AOD, CMSSW_13_0_13 for the rest).
FIXTURES = CONDOR_DIR / "tests" / "fixtures"


def _stub_cfg(reads=None, writes=None) -> str:
    """A cfg with cmsDriver's source and output-module shape."""
    src = (f'process.source = cms.Source("PoolSource",\n'
           f"    fileNames = cms.untracked.vstring('file:{reads}'),\n"
           f"    secondaryFileNames = cms.untracked.vstring()\n)\n"
           if reads else 'process.source = cms.Source("EmptySource")\n')
    out = (f'process.OUToutput = cms.OutputModule("PoolOutputModule",\n'
           f"    fileName = cms.untracked.string('file:{writes}'),\n)\n"
           if writes else "")
    return ("import FWCore.ParameterSet.Config as cms\nprocess = cms.Process('X')\n"
            + src + out)


def _write_cfg(tmp: Path, text: str = CFG_CLEAN, name: str = "step1_cfg.py") -> Path:
    path = tmp / name
    path.write_text(text)
    return path


# ====================================================================== #
# ======================= Helper-level tests =========================== #
# ====================================================================== #

def test_image_for_arch():
    """SCRAM_ARCH prefix selects the container image; unknown arch is not guessed."""
    image, os_tag = _image_for_arch("el8_amd64_gcc10")
    assert image.endswith("cms:rhel8"), image
    assert os_tag == "EL8"

    image, os_tag = _image_for_arch("el9_amd64_gcc11")
    assert image.endswith("cms:rhel9"), image
    assert os_tag == "EL9"

    assert _image_for_arch("slc7_amd64_gcc700")[0].endswith("cms:rhel7")

    # Unknown and empty both refuse rather than defaulting.
    assert _image_for_arch("winnt_amd64_gcc99") == (None, None)
    assert _image_for_arch("") == (None, None)
    print("[OK] test_image_for_arch")


def test_check_submit_dir_rejects_node_local_paths():
    """The schedd is a different host, so a /tmp submit dir cannot be read."""
    assert _check_submit_dir("/tmp/jobs") is not None
    assert _check_submit_dir("/var/tmp/jobs") is not None
    assert _check_submit_dir("/dev/shm/jobs") is not None

    # Shared areas pass.
    assert _check_submit_dir("/uscms_data/d2/user/jobs") is None
    assert _check_submit_dir("/uscms/home/user/jobs") is None

    # The message has to name the cause, since condor reports it as ENOENT.
    msg = _check_submit_dir("/tmp/jobs")
    assert "schedd" in msg.lower()
    print("[OK] test_check_submit_dir_rejects_node_local_paths")


def test_scan_unreachable_inputs():
    """Absolute paths on unmounted filesystems are reported; transferred ones differently."""
    findings = _scan_unreachable_inputs(CFG_WITH_LOCAL_GRIDPACK, transferred=[])
    assert len(findings) == 1
    assert "model_tarball.tar.xz" in findings[0]
    assert "transfer_input_files" in findings[0]

    # Same path, but transferred in: the advice changes to "use the basename".
    findings = _scan_unreachable_inputs(
        CFG_WITH_LOCAL_GRIDPACK,
        transferred=["/uscms_data/d2/someone/gridpacks/model_tarball.tar.xz"],
    )
    assert len(findings) == 1
    assert "rewrite it" in findings[0]
    # The old advice ("use a bare filename") is actively wrong -- the helper
    # cds into lheevent/ before untarring -- so the message must warn against it.
    assert "Do NOT" in findings[0]

    # A cvmfs path is reachable and must not be flagged.
    cvmfs_cfg = "args = cms.vstring('/cvmfs/cms.cern.ch/phys_generator/gp.tar.xz')"
    assert _scan_unreachable_inputs(cvmfs_cfg, transferred=[]) == []

    assert _scan_unreachable_inputs(CFG_CLEAN, transferred=[]) == []

    # The usual way a cfg names an input file: PoolSource's "file:" prefix.
    pool = "fileNames = cms.untracked.vstring('file:/uscms_data/d1/someone/in.root')"
    findings = _scan_unreachable_inputs(pool, transferred=[])
    assert len(findings) == 1 and "does not exist on the worker" in findings[0]
    # Transferred in: the job patch does not rewrite it, so use the basename.
    findings = _scan_unreachable_inputs(
        pool, transferred=["/uscms_data/d1/someone/in.root"])
    assert len(findings) == 1 and "'file:in.root'" in findings[0]
    print("[OK] test_scan_unreachable_inputs")


def test_wrapper_seeds_are_per_job():
    """Each job derives its own seed from $1; the patch seeds every RNG module."""
    text = _build_wrapper(
        cfg_files=["/some/where/step1_cfg.py"],
        cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10",
        output_files=["step1.root"],
        first_seed=1000,
    )
    assert 'PROC="$1"' in text
    assert "SEED=$(( 1000 + PROC ))" in text
    # Seeds every registered RNG module rather than naming generator explicitly,
    # so cfgs with externalLHEProducer/VtxSmeared are covered too.
    assert "RandomNumberGeneratorService" in text
    assert "initialSeed" in text
    assert "firstLuminosityBlock" in text
    # Release setup and per-process output naming.
    assert "cmsrel CMSSW_12_4_8" in text
    assert "export SCRAM_ARCH=el8_amd64_gcc10" in text
    assert 'mv "step1.root" "step1_${PROC}.root"' in text
    # No stage-out unless asked.
    assert "xrdcp" not in text
    print("[OK] test_wrapper_seeds_are_per_job")


def test_wrapper_eos_stageout_and_threads():
    """output_eos_dir switches to xrdcp; n_threads reaches the cmsRun call."""
    text = _build_wrapper(
        cfg_files=["step1_cfg.py"],
        cmssw_release="CMSSW_13_0_13",
        scram_arch="el8_amd64_gcc11",
        output_files=["nano.root"],
        first_seed=42,
        output_eos_dir="root://cmseos.fnal.gov//store/user/me/out/",
        n_threads=4,
    )
    assert "cmsRun -n 4 job_cfg_0.py" in text
    assert 'xrdcp -f "nano_${PROC}.root" ' \
           '"root://cmseos.fnal.gov//store/user/me/out/nano_${PROC}.root"' in text
    print("[OK] test_wrapper_eos_stageout_and_threads")


def test_wrapper_local_mode_reuses_release():
    """Local mode fixes the seed and does not rebuild an existing release area."""
    text = _build_wrapper(
        cfg_files=["step1_cfg.py"],
        cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10",
        output_files=["step1.root"],
        first_seed=7,
        local=True,
    )
    assert "PROC=0" in text
    assert "if [ ! -d CMSSW_12_4_8 ]; then cmsrel CMSSW_12_4_8; fi" in text
    print("[OK] test_wrapper_local_mode_reuses_release")


def test_wrapper_runs_multiple_cfgs_in_order():
    """Chained steps share one release setup and keep intermediates on scratch."""
    text = _build_wrapper(
        cfg_files=["/a/digi_cfg.py", "/b/reco_cfg.py"],
        cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10",
        output_files=["aod.root"],
        first_seed=500,
    )
    # Release is set up once, not once per step.
    assert text.count("cmsrel CMSSW_12_4_11_patch3") == 1
    # Both steps run, in the order given, each from its own seeded copy.
    assert text.index("cp digi_cfg.py job_cfg_0.py") < \
           text.index("cp reco_cfg.py job_cfg_1.py")
    assert text.index("cmsRun job_cfg_0.py") < text.index("cmsRun job_cfg_1.py")
    assert text.count("HEPTAPOD_SEED_PATCH") == 4        # 2 per step
    # Only the declared output is renamed for transfer; nothing else leaves.
    assert 'mv "aod.root" "aod_${PROC}.root"' in text
    assert "job_cfg_0.py\"" not in text.split("mv ")[-1]
    print("[OK] test_wrapper_runs_multiple_cfgs_in_order")


def test_job_patch_rewrites_gridpack_path():
    """ExternalLHEProducer args must be absolute at run time, not relative."""
    text = _build_wrapper(
        cfg_files=["gen_cfg.py"],
        cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10",
        output_files=["gs.root"],
        first_seed=1000,
    )
    assert "externalLHEProducer" in text
    assert "os.path.abspath" in text

    # Execute the patch against a stand-in process to prove the behaviour:
    # a transferred tarball becomes absolute, a /cvmfs path is left alone.
    import os as _os, tempfile, types
    start = text.index("<<'HEPTAPOD_SEED_PATCH'") + len("<<'HEPTAPOD_SEED_PATCH'")
    patch = text[start:text.index("HEPTAPOD_SEED_PATCH", start)]

    # The patch imports FWCore for real; stand in for it so the patch text can
    # be executed verbatim here rather than being edited for the test.
    class _VStr(list):
        def __init__(self, *a): super().__init__(a)
    _cms = types.SimpleNamespace(
        vstring=_VStr, untracked=types.SimpleNamespace(uint32=int))
    _fwcore = types.ModuleType("FWCore")
    _ps = types.ModuleType("FWCore.ParameterSet")
    _cfgmod = types.ModuleType("FWCore.ParameterSet.Config")
    _cfgmod.vstring = _VStr
    _cfgmod.untracked = _cms.untracked
    sys.modules.update({"FWCore": _fwcore, "FWCore.ParameterSet": _ps,
                        "FWCore.ParameterSet.Config": _cfgmod})

    class _Obj: pass

    with tempfile.TemporaryDirectory() as d:
        cwd = _os.getcwd()
        _os.chdir(d)
        try:
            open("gp.tar.xz", "w").write("x")     # the transferred gridpack
            proc = _Obj()
            proc.externalLHEProducer = _Obj()
            proc.externalLHEProducer.args = [
                "/login/node/only/gp.tar.xz",      # transferred -> rewritten
                "/cvmfs/cms.cern.ch/other.tar.xz", # real cvmfs -> untouched
            ]
            env = {"os": _os, "process": proc}
            _os.environ["HEPTAPOD_SEED"] = "1234"
            exec(compile(patch, "patch", "exec"), env)
            out = list(proc.externalLHEProducer.args)
        finally:
            _os.chdir(cwd)

    assert out[0] == _os.path.join(_os.path.realpath(d), "gp.tar.xz") or \
           out[0].endswith("/gp.tar.xz"), out[0]
    assert _os.path.isabs(out[0])
    assert out[1] == "/cvmfs/cms.cern.ch/other.tar.xz"      # untouched
    print("[OK] test_job_patch_rewrites_gridpack_path")


def test_job_patch_sets_first_lumi_unconditionally():
    """EmptySource cfgs must get distinct event IDs, not just distinct seeds."""
    import os as _os, types
    text = _build_wrapper(
        cfg_files=["gen_cfg.py"], cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10", output_files=["gs.root"], first_seed=1000,
    )
    start = text.index("<<'HEPTAPOD_SEED_PATCH'") + len("<<'HEPTAPOD_SEED_PATCH'")
    patch = text[start:text.index("HEPTAPOD_SEED_PATCH", start)]

    class _VStr(list):
        def __init__(self, *a): super().__init__(a)
    _cfgmod = types.ModuleType("FWCore.ParameterSet.Config")
    _cfgmod.vstring = _VStr
    _cfgmod.untracked = types.SimpleNamespace(uint32=int)
    sys.modules.update({
        "FWCore": types.ModuleType("FWCore"),
        "FWCore.ParameterSet": types.ModuleType("FWCore.ParameterSet"),
        "FWCore.ParameterSet.Config": _cfgmod})

    class _Src:
        def __init__(self, kind): self._kind = kind
        def type_(self): return self._kind

    class _Obj: pass

    # EmptySource: the parameter does NOT pre-exist (cmsDriver omits it), so a
    # hasattr guard would skip it. It must be set anyway.
    proc = _Obj(); proc.source = _Src("EmptySource")
    assert not hasattr(proc.source, "firstLuminosityBlock")
    _os.environ["HEPTAPOD_SEED"] = "1007"
    exec(compile(patch, "patch", "exec"), {"os": _os, "process": proc})
    assert proc.source.firstLuminosityBlock == 1007

    # PoolSource: firstLuminosityBlock is meaningless, must be left alone.
    proc2 = _Obj(); proc2.source = _Src("PoolSource")
    exec(compile(patch, "patch", "exec"), {"os": _os, "process": proc2})
    assert not hasattr(proc2.source, "firstLuminosityBlock")
    print("[OK] test_job_patch_sets_first_lumi_unconditionally")


def test_job_patch_gives_each_module_its_own_seed():
    """One seed for every module would correlate generator, Geant4, mixing."""
    import os as _os, types
    patch = mod._build_seed_patch()

    class _V(list):
        def __init__(self, *a): super().__init__(a)
    _cfgmod = types.ModuleType("FWCore.ParameterSet.Config")
    _cfgmod.vstring = _V
    _cfgmod.untracked = types.SimpleNamespace(uint32=int, vuint32=_V)
    sys.modules.update({
        "FWCore": types.ModuleType("FWCore"),
        "FWCore.ParameterSet": types.ModuleType("FWCore.ParameterSet"),
        "FWCore.ParameterSet.Config": _cfgmod})

    class _PSet:
        def __init__(self, **kw): self.__dict__.update(kw)

    class _RNG:
        def __init__(self, **mods): self._mods = mods; self.__dict__.update(mods)
        def parameterNames_(self): return list(self._mods)

    class _Proc:
        def __init__(self, name):
            self._name = name
            self.RandomNumberGeneratorService = _RNG(
                externalLHEProducer=_PSet(initialSeed=1), generator=_PSet(initialSeed=1),
                VtxSmeared=_PSet(initialSeed=1), g4SimHits=_PSet(initialSeed=1),
                mix=_PSet(initialSeedSet=_V(1, 1, 1)),
                saveFileName="")                       # not a module: ignored
        def name_(self): return self._name

    def run(seed, name):
        proc = _Proc(name)
        old = _os.environ.get("HEPTAPOD_SEED")
        _os.environ["HEPTAPOD_SEED"] = str(seed)
        try:
            exec(compile(patch, "patch", "exec"), {"os": _os, "process": proc})
        finally:
            if old is None:
                _os.environ.pop("HEPTAPOD_SEED")
            else:
                _os.environ["HEPTAPOD_SEED"] = old
        r = proc.RandomNumberGeneratorService
        single = [int(getattr(r, m).initialSeed)
                  for m in ("externalLHEProducer", "generator", "VtxSmeared", "g4SimHits")]
        return single + [int(x) for x in r.mix.initialSeedSet]

    a = run(1000, "SIM")
    assert len(set(a)) == len(a), a                        # every module and set entry distinct
    assert all(1 <= x <= 900000000 for x in a), a          # Pythia 8 / MadGraph range
    assert run(1000, "SIM") == a                           # reproducible
    other_job = run(1001, "SIM")
    assert set(other_job).isdisjoint(a)                    # next job: all new seeds
    other_step = run(1000, "HLT")
    assert set(other_step).isdisjoint(a)                   # same labels in another step differ
    print("[OK] test_job_patch_gives_each_module_its_own_seed")


# The producer as cmsDriver dumps it (from the LPC LQ run of 2026-12-18, with
# the gridpack's directory replaced by {dir}).
_LHE_CFG = """import FWCore.ParameterSet.Config as cms
process = cms.Process('SIM')
process.externalLHEProducer = cms.EDProducer("ExternalLHEProducer",
    args = cms.vstring('{dir}/S1LQpair_noTch_M1000_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz'),
    nEvents = cms.untracked.uint32(100),
    numberOfParameters = cms.uint32(1),
    outputFile = cms.string('cmsgrid_final.lhe'),
    scriptName = cms.FileInPath('GeneratorInterface/LHEInterface/data/run_generic_tarball_cvmfs.sh')
)
"""


def test_lhe_gridpack_is_found_for_transfer(tmp_path: Path):
    gp_dir = tmp_path / "uscms_data" / "gridpacks"
    gp_dir.mkdir(parents=True)
    gp = gp_dir / "S1LQpair_noTch_M1000_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"
    gp.write_text("x")
    saved = mod._WORKER_INVISIBLE_PREFIXES
    mod._WORKER_INVISIBLE_PREFIXES = (str(tmp_path / "uscms_data") + "/",)
    try:
        cfg = _LHE_CFG.format(dir=gp_dir)
        assert mod._lhe_gridpacks_to_transfer(cfg, []) == [str(gp)]
        # already transferred (by basename, from anywhere): nothing to add
        assert mod._lhe_gridpacks_to_transfer(cfg, ["/elsewhere/" + gp.name]) == []
        # a gridpack on /cvmfs, or one that does not exist here: left alone
        assert mod._lhe_gridpacks_to_transfer(_LHE_CFG.format(dir="/cvmfs/cms.cern.ch/phys_generator"), []) == []
        assert mod._lhe_gridpacks_to_transfer(_LHE_CFG.format(dir=tmp_path / "uscms_data" / "gone"), []) == []
        # a cfg without the producer
        assert mod._lhe_gridpacks_to_transfer(CFG_CLEAN, []) == []
    finally:
        mod._WORKER_INVISIBLE_PREFIXES = saved
    print("[OK] test_lhe_gridpack_is_found_for_transfer")


def test_tool_transfers_the_lhe_gridpack(tmp_path: Path):
    """The gridpack the cfg names reaches the JDL without being listed by hand."""
    gp_dir = tmp_path / "uscms_data" / "gridpacks"
    gp_dir.mkdir(parents=True)
    gp = gp_dir / "S1LQpair_noTch_M1000_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"
    gp.write_text("x")
    _write_cfg(tmp_path, text=_LHE_CFG.format(dir=gp_dir))
    saved = mod._WORKER_INVISIBLE_PREFIXES
    mod._WORKER_INVISIBLE_PREFIXES = (str(tmp_path / "uscms_data") + "/",)
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file="step1_cfg.py", cmssw_release="CMSSW_12_4_11_patch3",
            scram_arch="el8_amd64_gcc10", job_dir="jobs/lhe", n_jobs=2,
            allow_nonshared_submit_dir=True, submit=False))
    finally:
        mod._WORKER_INVISIBLE_PREFIXES = saved
    assert r["status"] == "ok", r
    jdl = (tmp_path / "jobs" / "lhe" / "submit.jdl").read_text()
    line = next(l for l in jdl.splitlines() if l.startswith("transfer_input_files"))
    assert str(gp) in [e.strip() for e in line.split("=", 1)[1].split(",")], line
    joined = " ".join(r.get("warnings", []))
    assert "added " + str(gp) in joined, joined
    assert "does not exist on the worker" not in joined, joined
    print("[OK] test_tool_transfers_the_lhe_gridpack")


def test_tool_anchors_relative_transfer_inputs(tmp_path: Path):
    """A sandbox-relative transfer input must reach the JDL as an absolute path.

    condor_submit runs in job_dir, and HTCondor resolves a relative
    transfer_input_files entry against that directory, not the sandbox.
    """
    _write_cfg(tmp_path)
    (tmp_path / "gridpacks").mkdir()
    (tmp_path / "gridpacks" / "gp.tar.xz").write_text("x")
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    r = json.loads(tool.execute(
        cfg_file="step1_cfg.py", cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10", job_dir="jobs/gen", n_jobs=2,
        transfer_input_files=["gridpacks/gp.tar.xz", "root://eos.example//store/x.root"],
        allow_nonshared_submit_dir=True, submit=False))
    assert r["status"] == "ok", r
    jdl = (tmp_path / "jobs" / "gen" / "submit.jdl").read_text()
    line = next(l for l in jdl.splitlines() if l.startswith("transfer_input_files"))
    entries = [e.strip() for e in line.split("=", 1)[1].split(",")]
    assert str(tmp_path / "gridpacks" / "gp.tar.xz") in entries, entries
    assert "root://eos.example//store/x.root" in entries, entries      # URL untouched
    assert all(os.path.isabs(e) or "://" in e for e in entries), entries

    # A transfer input that does not exist is an error, not a held job later.
    out = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        cfg_file="step1_cfg.py", cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10", job_dir="jobs/gen2",
        transfer_input_files=["gridpacks/missing.tar.xz"],
        allow_nonshared_submit_dir=True, submit=False)
    assert out.startswith("Error") and "missing.tar.xz" in out, out[:300]
    assert not (tmp_path / "jobs" / "gen2").exists()        # no empty job dir left
    # The same for a missing premix list.
    out = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        cfg_file="step1_cfg.py", cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10", job_dir="jobs/gen3", premix_list="missing.txt",
        allow_nonshared_submit_dir=True, submit=False)
    assert out.startswith("Error") and "premix_list not found" in out, out[:300]
    assert not (tmp_path / "jobs" / "gen3").exists()
    print("[OK] test_tool_anchors_relative_transfer_inputs")


def test_chain_wrapper_stages_out_to_eos(tmp_path: Path):
    """Chain mode with output_eos_dir must copy the final output to EOS.

    The JDL transfers nothing back when output_eos_dir is set, so a chain
    wrapper without its own xrdcp loses the output and still exits 0. Runs
    the generated script with stand-in scramv1, cmsRun and xrdcp.
    """
    import stat
    text = mod._build_chain_wrapper(
        steps=[{"cfg": "gs_cfg.py", "cmssw_release": "CMSSW_A", "scram_arch": "el8_amd64_gcc10"},
               {"cfg": "nano_cfg.py", "cmssw_release": "CMSSW_B", "scram_arch": "el8_amd64_gcc11"}],
        first_seed=1000, keep_outputs=["nano.root"], suffix_outputs=True,
        output_eos_dir="root://eos.example//store/user/x/out/")
    assert 'xrdcp -f "nano_${PROC}.root" "root://eos.example//store/user/x/out/nano_${PROC}.root"' in text

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "scramv1": 'if [ "$1" = project ]; then mkdir -p "$3/src"; fi\n',
        "cmsRun": 'touch nano.root\n',                      # every step "writes" the output
        "xrdcp": 'echo "$@" >> "$XRDCP_LOG"; exit "${XRDCP_RC:-0}"\n',
    }
    for name, body in stubs.items():
        f = bin_dir / name
        f.write_text("#!/bin/bash\n" + body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)

    def run(rc):
        work = tmp_path / f"job_rc{rc}"
        work.mkdir()
        for cfg in ("gs_cfg.py", "nano_cfg.py"):
            (work / cfg).write_text("process = None\n")
        (work / "run.sh").write_text(text)
        mod._write_record(str(work / mod.SUBMISSION_RECORD), {"cluster_id": "4242"})
        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                   XRDCP_LOG=str(work / "xrdcp.log"), XRDCP_RC=str(rc))
        done = subprocess.run(["bash", "run.sh", "7", "4242"], cwd=work, env=env,
                              capture_output=True, text=True)
        log = (work / "xrdcp.log").read_text() if (work / "xrdcp.log").exists() else ""
        return done, log

    done, log = run(0)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "nano_7.root root://eos.example//store/user/x/out/nano_7.root" in log, log

    done, log = run(1)                                     # the copy fails
    assert done.returncode == 103, (done.returncode, done.stdout[-500:])
    assert "stage-out of nano_7.root failed" in done.stdout
    print("[OK] test_chain_wrapper_stages_out_to_eos")


def _exec_job_patch(proc, env):
    """Run the job patch verbatim against a stand-in `process`."""
    import os as _os, types
    class _V(list):
        def __init__(self, *a): super().__init__(a)
    cfg = types.ModuleType("FWCore.ParameterSet.Config")
    cfg.vstring = _V
    cfg.untracked = types.SimpleNamespace(uint32=int, int32=int, vuint32=_V)
    cfg.EDAnalyzer = lambda kind: types.SimpleNamespace(kind=kind)
    cfg.EndPath = lambda mod_: types.SimpleNamespace(path_of=mod_)
    sys.modules.update({"FWCore": types.ModuleType("FWCore"),
                        "FWCore.ParameterSet": types.ModuleType("FWCore.ParameterSet"),
                        "FWCore.ParameterSet.Config": cfg})
    saved = {k: _os.environ.get(k) for k in env}
    _os.environ.update(env)
    try:
        exec(compile(mod._build_seed_patch(), "patch", "exec"), {"os": _os, "process": proc})
    finally:
        for k, v in saved.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v


def test_job_patch_sets_events_and_adds_genxsec():
    """events_per_job reaches maxEvents and nEvents of the generation step only."""
    import types
    class _Src:
        def __init__(self, kind): self._k = kind
        def type_(self): return self._k

    def gen_process():
        p = types.SimpleNamespace()
        p.source = _Src("EmptySource")
        p.maxEvents = types.SimpleNamespace(input=50)
        p.externalLHEProducer = types.SimpleNamespace(args=["/cvmfs/gp.tar.xz"], nEvents=5000)
        p.generator = object()
        p.schedule = []
        return p

    p = gen_process()
    _exec_job_patch(p, {"HEPTAPOD_SEED": "1000", "HEPTAPOD_EVENTS": "250"})
    assert p.maxEvents.input == 250 and p.externalLHEProducer.nEvents == 250
    assert p.heptapodGenXSec.kind == "GenXSecAnalyzer"
    assert p.schedule == [p.heptapodGenXSecPath]

    p = gen_process()                                       # unset: the cfg's numbers stand
    _exec_job_patch(p, {"HEPTAPOD_SEED": "1000", "HEPTAPOD_EVENTS": "0"})
    assert p.maxEvents.input == 50 and p.externalLHEProducer.nEvents == 5000
    assert hasattr(p, "heptapodGenXSec")

    later = types.SimpleNamespace(source=_Src("PoolSource"),
                                  maxEvents=types.SimpleNamespace(input=-1), schedule=None)
    _exec_job_patch(later, {"HEPTAPOD_SEED": "1000", "HEPTAPOD_EVENTS": "250"})
    assert later.maxEvents.input == -1                      # later steps read all input
    assert not hasattr(later, "heptapodGenXSec")            # no generator, no analyzer
    print("[OK] test_job_patch_sets_events_and_adds_genxsec")


_GENXSEC_PYTHIA = """------------------------------------
GenXsecAnalyzer:
------------------------------------
Before Filter: total cross section = 3.000e+06 +- 1.500e+04 pb
Filter efficiency (taking into account weights)= (300) / (2000) = 1.500e-01 +- 8.0e-03
Filter efficiency (event-level)= (300) / (2000) = 1.500e-01 +- 8.0e-03    [TO BE USED IN MCM]
After filter: final cross section = 4.500e+05 +- 2.4e+04 pb
"""
_GENXSEC_LHE = """After matching: total cross section = 3.640e-03 +- 1.2e-05 pb
Filter efficiency (event-level)= (250) / (250) = 1.000e+00 +- 0.0e+00    [TO BE USED IN MCM]
After filter: final cross section = 3.640e-03 +- 1.2e-05 pb
"""


def test_genxsec_parse_and_combine():
    one = mod._parse_genxsec(_GENXSEC_PYTHIA + _GENXSEC_PYTHIA)   # printed twice: counted once
    assert one == {"xsec_before_pb": 3.0e6, "xsec_before_err_pb": 1.5e4,
                   "passed": 300.0, "generated": 2000.0,
                   "xsec_final_pb": 4.5e5, "xsec_final_err_pb": 2.4e4}, one
    lhe = mod._parse_genxsec(_GENXSEC_LHE)
    assert lhe["xsec_before_pb"] == 3.64e-3 and lhe["generated"] == 250
    other = dict(one, xsec_before_pb=2.0e6, passed=100.0, generated=1000.0)
    tot = mod._combine_genxsec({"0": one, "1": other, "2": {}})
    assert tot["jobs_reporting"] == 2 and tot["events_generated"] == 3000
    assert abs(tot["filter_efficiency"] - 400 / 3000) < 1e-12
    assert abs(tot["cross_section_before_filter_pb"] - (3.0e6 * 2000 + 2.0e6 * 1000) / 3000) < 1e-6
    assert mod._combine_genxsec({"0": {}}) == {}
    print("[OK] test_genxsec_parse_and_combine")


# Exactly as GenXSecAnalyzer.cc (CMSSW_12_4_X) prints a gridpack sample with NO
# generator filter: no "Filter efficiency" line, so no event count from CMSSW.
_GENXSEC_LHE_NOFILTER = """Before matching: total cross section = 3.640e-03 +- 1.200e-05 pb
After matching: total cross section = 3.640e-03 +- 1.200e-05 pb
Matching efficiency = 100.0 +/- 0.0   [TO BE USED IN MCM]

After filter: final cross section = 3.640e-03 +- 1.200e-05 pb
After filter: final fraction of events with negative weights = 0.000e+00 +- 0.000e+00
"""


def test_genxsec_without_filter_and_with_negative_weights():
    """No filter line: the job's own event count stands in; negative weights warned."""
    one = mod._parse_genxsec("[heptapod] events this job: 250\n" + _GENXSEC_LHE_NOFILTER)
    assert one["generated"] == one["passed"] == 250 and one.get("no_filter")
    two = mod._parse_genxsec("[heptapod] events this job: 150\n" + _GENXSEC_LHE_NOFILTER
                             .replace("3.640e-03 +- 1.200e-05 pb\nAfter matching",
                                      "3.000e-03 +- 1.200e-05 pb\nAfter matching"))
    tot = mod._combine_genxsec({"0": one, "1": two})
    assert tot["events_generated"] == 400 and tot["filter_efficiency"] == 1.0
    assert tot["cross_section_pb"] == 3.64e-3 and "no generator filter" in tot["note"]
    assert "warning" not in tot                                     # no negative weights

    nlo = _GENXSEC_LHE_NOFILTER.replace(
        "negative weights = 0.000e+00", "negative weights = 1.500e-01")
    tot = mod._combine_genxsec({"0": mod._parse_genxsec("[heptapod] events this job: 100\n" + nlo)})
    assert abs(tot["negative_weight_fraction"] - 0.15) < 1e-12 and "genWeight" in tot["warning"]

    # The HepMC filter's line is not the generator filter's.
    hepmc = ("HepMC filter efficiency (event-level)= (40) / (100) = 4.000e-01 +- 4.9e-02\n"
             "[heptapod] events this job: 100\n" + _GENXSEC_LHE_NOFILTER)
    one = mod._parse_genxsec(hepmc)
    assert one["generated"] == 100 and one.get("no_filter")
    # Without the job's count and without a filter, a job is not counted (no guess).
    assert mod._combine_genxsec({"0": mod._parse_genxsec(_GENXSEC_LHE_NOFILTER)}) == {}
    print("[OK] test_genxsec_without_filter_and_with_negative_weights")


_ULOG = """000 (4242.000.000) 2026-12-14 10:00:00 Job submitted from host: <131.225.1.1:9618?addrs=131.225.1.1-9618>
...
000 (4242.001.000) 2026-12-14 10:00:00 Job submitted from host: <131.225.1.1:9618?addrs=131.225.1.1-9618>
...
000 (777.000.000) 2026-12-14 10:00:00 Job submitted from host: <131.225.1.1:9618>
...
001 (4242.000.000) 2026-12-14 10:01:00 Job executing on host: <131.225.2.2:9618>
...
001 (4242.001.000) 2026-12-14 10:01:05 Job executing on host: <131.225.2.3:9618>
...
005 (4242.000.000) 2026-12-14 10:30:00 Job terminated.
\t(1) Normal termination (return value 0)
\t\tUsr 0 00:10:00, Sys 0 00:00:10  -  Run Remote Usage
...
012 (4242.001.000) 2026-12-14 10:20:00 Job was held.
\tError from slot1@node2: Job has gone over memory limit of 6000 megabytes.
\tCode 34 Subcode 0
...
"""


def test_status_tool_reads_the_job_log(tmp_path: Path):
    """Jobs condor_q cannot see (another schedd) are not reported as done."""
    logs = tmp_path / "jobs" / "logs"
    logs.mkdir(parents=True)
    (logs / "job.4242.log").write_text(_ULOG)
    jobs = mod._parse_user_log(_ULOG, "4242")
    assert jobs["0"] == {"status": "completed", "exit_code": "0"}
    assert jobs["1"]["status"] == "held" and "memory limit" in jobs["1"]["hold_reason"]
    assert "777" not in str(jobs) and set(jobs) == {"0", "1"}       # other cluster ignored

    class _Empty:
        returncode, stdout, stderr = 0, "", ""
    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Empty()                  # queue and history see nothing
    try:
        r = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="4242", job_dir="jobs"))
        assert r["done"] is False and "another schedd" in r["note"], r
        assert r["job_log"] == {"n_jobs": 2, "counts": {"completed": 1, "held": 1}}
        assert r["held_jobs"][0]["proc"] == "1" and "memory" in r["held_jobs"][0]["reason"]
        assert r["finished"] == [{"proc": "0", "status": "completed", "exit_code": "0",
                                  "source": "job log"}]

        # the held job is later killed by a signal: all ended, one failed
        (logs / "job.4242.log").write_text(_ULOG + """013 (4242.001.000) 2026-12-14 10:40:00 Job was released.
...
005 (4242.001.000) 2026-12-14 11:00:00 Job terminated.
\t(0) Abnormal termination (signal 9)
...
""")
        r = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="4242", job_dir="jobs"))
        assert r["done"] is True and r["n_succeeded"] == 1 and r["n_failed"] == 1, r
        assert r["all_succeeded"] is False and "held_jobs" not in r
    finally:
        mod.subprocess.run = original
    print("[OK] test_status_tool_reads_the_job_log")


def test_status_tool_adds_up_genxsec(tmp_path: Path):
    job_dir = tmp_path / "jobs"
    (job_dir / "logs").mkdir(parents=True)
    (job_dir / "logs" / "job.7.0.out").write_text("[heptapod] step 1\n" + _GENXSEC_LHE)
    (job_dir / "logs" / "job.7.1.err").write_text(_GENXSEC_LHE.replace("(250) / (250)", "(250) / (250)"))
    (job_dir / "logs" / "job.8.0.out").write_text(_GENXSEC_PYTHIA)   # another cluster: ignored

    class _Completed:
        returncode = 0
        stdout = ""
        stderr = ""
    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Completed()
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="7", job_dir="jobs"))
    finally:
        mod.subprocess.run = original
    g = result["generator"]
    assert g["jobs_reporting"] == 2 and g["events_generated"] == 500, g
    assert g["cross_section_pb"] == 3.64e-3 and g["filter_efficiency"] == 1.0, g
    print("[OK] test_status_tool_adds_up_genxsec")


def test_status_tool_says_when_the_cross_section_is_partial(tmp_path: Path):
    """2 of 3 jobs reporting: the combined number is marked partial."""
    job_dir = tmp_path / "jobs"
    (job_dir / "logs").mkdir(parents=True)
    (job_dir / "logs" / "job.7.0.out").write_text(_GENXSEC_LHE)
    (job_dir / "logs" / "job.7.1.out").write_text(_GENXSEC_LHE)

    class _Completed:
        returncode = 0
        stdout = ""
        stderr = ""
    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Completed()
    try:
        for n, partial in ((3, True), (2, False)):
            (job_dir / mod.SUBMISSION_RECORD).write_text(json.dumps(
                {"state": "submitted", "cluster_id": "7", "n_jobs": n}))
            g = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
                job_dir="jobs"))["generator"]
            assert g["jobs_reporting"] == 2 and g["jobs_expected"] == n, g
            assert ("partial" in g) is partial, g
            if partial:
                assert g["partial"].startswith("partial: 2 of 3 jobs"), g
    finally:
        mod.subprocess.run = original
    print("[OK] test_status_tool_says_when_the_cross_section_is_partial")


def test_tool_events_and_one_job_test(tmp_path: Path):
    """events_per_job reaches the job; test_events makes a one-job test cluster."""
    for n in ("gs_cfg.py", "nano_cfg.py"):
        _write_cfg(tmp_path, name=n)
    steps = [{"cfg": "gs_cfg.py", "cmssw_release": "CMSSW_12_4_11_patch3",
              "scram_arch": "el8_amd64_gcc10", "output": "gs.root"},
             {"cfg": "nano_cfg.py", "cmssw_release": "CMSSW_13_0_13",
              "scram_arch": "el8_amd64_gcc11", "input": "gs.root", "output": "nano.root"}]
    common = dict(steps=steps, output_files=["nano.root"], n_jobs=40, job_dir="jobs/lq",
                  output_eos_dir="root://eos.example//store/user/x/lq",
                  allow_nonshared_submit_dir=True, submit=False)

    r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        events_per_job=250, **common))
    assert r["status"] == "ok" and r["events_per_job"] == 250 and r["n_jobs"] == 40
    wrapper = (tmp_path / "jobs/lq/run_cmssw.sh").read_text()
    assert "export HEPTAPOD_EVENTS=250" in wrapper and "xrdcp" in wrapper
    grep = next(l for l in wrapper.splitlines() if l.startswith("grep -hE") and "step1.log" in l)
    assert "total cross section" in grep and "events this job" in grep

    t = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        events_per_job=250, test_events=20, **common))
    assert t["status"] == "ok" and t.get("test") is True, t
    assert t["n_jobs"] == 1 and t["events_per_job"] == 20
    assert t["job_dir"] == str(tmp_path / "jobs/lq/test")
    test_wrapper = (tmp_path / "jobs/lq/test/run_cmssw.sh").read_text()
    assert "export HEPTAPOD_EVENTS=20" in test_wrapper
    assert "xrdcp" not in test_wrapper                     # outputs come back, not to EOS
    jdl = (tmp_path / "jobs/lq/test/submit.jdl").read_text()
    assert "queue 1" in jdl and "transfer_output_files   = nano.root" in jdl, jdl
    assert (tmp_path / "jobs/lq/run_cmssw.sh").read_text() == wrapper   # production untouched

    bad = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(test_events=0, **common)
    assert bad.startswith("Error") and "test_events" in bad
    print("[OK] test_tool_events_and_one_job_test")


def test_jdl_always_sets_transfer_output_files():
    """Unset, HTCondor would return the whole scratch dir including the release."""
    jdl = _build_jdl(
        executable="run_cmssw.sh",
        transfer_input_files=["/shared/step1_cfg.py", "/shared/gp.tar.xz"],
        output_files=["step1.root"],
        image="/cvmfs/singularity.opensciencegrid.org/cmssw/cms:rhel8",
        n_jobs=25,
        request_cpus=1,
        request_memory_mb=4000,
        request_disk_kb=10_000_000,
        proxy_path="/uscms/home/me/x509up_u1234",
        stage_out_to_eos=False,
    )
    assert "transfer_output_files   = step1_$(Process).root" in jdl
    assert "queue 25" in jdl
    assert '+ApptainerImage         = "/cvmfs/singularity.opensciencegrid.org/cmssw/cms:rhel8"' in jdl
    assert "x509userproxy           = /uscms/home/me/x509up_u1234" in jdl
    assert "arguments               = $(Process)" in jdl
    assert "/shared/gp.tar.xz" in jdl

    # Staging out to EOS means nothing comes back through the schedd.
    jdl_eos = _build_jdl(
        executable="run_cmssw.sh",
        transfer_input_files=[],
        output_files=["step1.root"],
        image="img",
        n_jobs=1,
        request_cpus=1,
        request_memory_mb=4000,
        request_disk_kb=1000,
        proxy_path=None,
        stage_out_to_eos=True,
    )
    # The key is that the directive is still PRESENT and empty, never absent:
    # absent means "return everything in scratch", which is the release area.
    output_lines = [ln for ln in jdl_eos.splitlines()
                    if ln.startswith("transfer_output_files")]
    assert len(output_lines) == 1, output_lines
    assert output_lines[0].split("=", 1)[1].strip() == ""
    assert "no_such_file" not in jdl_eos
    # No proxy given and none inferable here, so the directive is omitted.
    assert "x509userproxy" not in jdl_eos
    print("[OK] test_jdl_always_sets_transfer_output_files")


def test_run_condor_cmd_retries_on_enoexec():
    """Sites ship condor_submit as a shebang-less script; execve rejects it."""
    import errno as _errno
    calls = []

    class _Completed:
        returncode = 0
        stdout = "1 job(s) submitted to cluster 42."
        stderr = ""

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        if len(calls) == 1:                      # first, direct attempt
            raise OSError(_errno.ENOEXEC, "Exec format error", cmd[0])
        return _Completed()

    original = mod.subprocess.run
    mod.subprocess.run = fake_run
    try:
        result = mod._run_condor_cmd(["condor_submit", "submit.jdl"])
    finally:
        mod.subprocess.run = original

    assert result.returncode == 0
    assert len(calls) == 2
    assert calls[0] == ["condor_submit", "submit.jdl"]
    # Retried via /bin/sh, with the script passed as an ARGUMENT (no shell
    # string), so nothing is re-quoted or word-split.
    assert calls[1][0] == "/bin/sh"
    assert calls[1][-1] == "submit.jdl"

    # A different OSError must NOT be swallowed.
    def fake_enoent(cmd, **kw):
        raise OSError(_errno.ENOENT, "No such file", cmd[0])
    mod.subprocess.run = fake_enoent
    try:
        raised = False
        try:
            mod._run_condor_cmd(["condor_submit"])
        except OSError:
            raised = True
        assert raised, "ENOENT should propagate, not be retried"
    finally:
        mod.subprocess.run = original
    print("[OK] test_run_condor_cmd_retries_on_enoexec")


def test_parse_cluster_id():
    assert _parse_cluster_id("1 job(s) submitted to cluster 30052257.") == "30052257"
    assert _parse_cluster_id("nothing useful") is None
    assert _parse_cluster_id("") is None
    print("[OK] test_parse_cluster_id")


# ====================================================================== #
# ========================== Tool-level tests ========================== #
# ====================================================================== #

def test_tool_defaults_to_condor(tmp_path: Path):
    """use_condor defaults True: a JDL is written without being asked for."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_file=str(cfg),
        cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10",
        n_jobs=10,
        output_files=["step1.root"],
        allow_nonshared_submit_dir=True,
    ))

    assert result["status"] == "ok"
    assert result["mode"] == "condor"          # the default, not passed in
    assert result["submitted"] is False        # but nothing fires unsolicited
    assert result["container_os"] == "EL8"
    assert result["seeds"][:3] == [1000, 1001, 1002]
    assert Path(result["written"]["jdl"]).is_file()
    assert Path(result["written"]["wrapper"]).is_file()
    assert os.access(result["written"]["wrapper"], os.X_OK)
    # No command to run by hand: the jobs would refuse to run unrecorded.
    assert "submit_command" not in result
    assert "submit=True" in result["next_step"]
    assert "Do not run condor_submit" in result["next_step"]
    print("[OK] test_tool_defaults_to_condor")


def test_tool_accepts_cfg_files_list(tmp_path: Path):
    """cfg_files chains steps in one job; all cfgs are transferred in."""
    digi = _write_cfg(tmp_path, name="digi_cfg.py")
    reco = _write_cfg(tmp_path, name="reco_cfg.py")
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_files=[str(digi), str(reco)],
        cmssw_release="CMSSW_12_4_11_patch3",
        scram_arch="el8_amd64_gcc10",
        output_files=["aod.root"],
        allow_nonshared_submit_dir=True,
    ))

    assert result["status"] == "ok"
    jdl = Path(result["written"]["jdl"]).read_text()
    assert "digi_cfg.py" in jdl and "reco_cfg.py" in jdl
    # The intermediate is produced and consumed inside the job, so it must not
    # be transferred back -- only the declared output is. This is a single-job
    # cluster, so the name is cmsRun's own (see
    # test_single_job_keeps_cmsrun_filenames).
    assert "transfer_output_files   = aod.root" in jdl

    wrapper = Path(result["written"]["wrapper"]).read_text()
    assert wrapper.index("cmsRun job_cfg_0.py") < wrapper.index("cmsRun job_cfg_1.py")
    print("[OK] test_tool_accepts_cfg_files_list")


def test_tool_cfg_file_is_single_element_alias(tmp_path: Path):
    """The original single-cfg field keeps working unchanged."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    single = json.loads(tool.execute(
        cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10", allow_nonshared_submit_dir=True))
    listed = json.loads(tool.execute(
        cfg_files=[str(cfg)], cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10", allow_nonshared_submit_dir=True))

    assert single["status"] == listed["status"] == "ok"
    assert Path(single["written"]["wrapper"]).read_text() == \
           Path(listed["written"]["wrapper"]).read_text()
    print("[OK] test_tool_cfg_file_is_single_element_alias")


def test_tool_rejects_duplicate_cfg_basenames(tmp_path: Path):
    """Condor flattens transfers, so same-named cfgs would clobber each other."""
    sub_a = tmp_path / "a"; sub_a.mkdir()
    sub_b = tmp_path / "b"; sub_b.mkdir()
    _write_cfg(sub_a, name="step_cfg.py")
    _write_cfg(sub_b, name="step_cfg.py")

    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    out = tool.execute(
        cfg_files=[str(sub_a / "step_cfg.py"), str(sub_b / "step_cfg.py")],
        cmssw_release="CMSSW_12_4_8", scram_arch="el8_amd64_gcc10",
        allow_nonshared_submit_dir=True)
    assert out.startswith("Error:") and "Duplicate cfg filenames" in out
    print("[OK] test_tool_rejects_duplicate_cfg_basenames")


def test_tool_scans_every_cfg_for_unreachable_paths(tmp_path: Path):
    """A bad path in the SECOND cfg is caught too, and attributed to it."""
    good = _write_cfg(tmp_path, CFG_CLEAN, name="first_cfg.py")
    bad = _write_cfg(tmp_path, CFG_WITH_LOCAL_GRIDPACK, name="second_cfg.py")
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_files=[str(good), str(bad)],
        cmssw_release="CMSSW_12_4_8", scram_arch="el8_amd64_gcc10",
        allow_nonshared_submit_dir=True))

    joined = " ".join(result["warnings"])
    assert "second_cfg.py:" in joined
    assert "model_tarball.tar.xz" in joined
    print("[OK] test_tool_scans_every_cfg_for_unreachable_paths")


def test_single_job_keeps_cmsrun_filenames(tmp_path: Path):
    """n_jobs=1 must not suffix outputs, or the next stage cannot find them."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))

    one = json.loads(tool.execute(
        cfg_file=str(cfg), cmssw_release="CMSSW_13_0_13",
        scram_arch="el8_amd64_gcc11", n_jobs=1,
        output_files=["aod.root"], job_dir="one",
        allow_nonshared_submit_dir=True))
    wrapper = Path(one["written"]["wrapper"]).read_text()
    jdl = Path(one["written"]["jdl"]).read_text()
    # cmsRun's own name survives, so a downstream cfg's --filein still resolves.
    assert "aod_${PROC}.root" not in wrapper
    assert "transfer_output_files   = aod.root" in jdl

    # More than one job still needs the suffix to keep outputs apart.
    many = json.loads(tool.execute(
        cfg_file=str(cfg), cmssw_release="CMSSW_13_0_13",
        scram_arch="el8_amd64_gcc11", n_jobs=4,
        output_files=["aod.root"], job_dir="many",
        allow_nonshared_submit_dir=True))
    wrapper = Path(many["written"]["wrapper"]).read_text()
    jdl = Path(many["written"]["jdl"]).read_text()
    assert 'mv "aod.root" "aod_${PROC}.root"' in wrapper
    assert "transfer_output_files   = aod_$(Process).root" in jdl
    print("[OK] test_single_job_keeps_cmsrun_filenames")


def test_tool_local_mode_writes_no_jdl(tmp_path: Path):
    """use_condor=False is the escape hatch: a run script, no submit file."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_file=str(cfg),
        cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10",
        use_condor=False,
    ))

    assert result["mode"] == "local"
    assert "jdl" not in result["written"]
    assert "run_command" in result
    assert "escape hatch" in result["note"]
    print("[OK] test_tool_local_mode_writes_no_jdl")


def test_tool_warns_about_unreachable_gridpack(tmp_path: Path):
    """The commonest silent failure is caught before submission, not after."""
    cfg = _write_cfg(tmp_path, CFG_WITH_LOCAL_GRIDPACK)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_file=str(cfg),
        cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10",
        allow_nonshared_submit_dir=True,
    ))

    assert result["status"] == "ok"
    joined = " ".join(result["warnings"])
    assert "model_tarball.tar.xz" in joined
    assert "does not exist on the worker node" in joined
    print("[OK] test_tool_warns_about_unreachable_gridpack")


def test_tool_rejects_bad_inputs(tmp_path: Path):
    """Unknown arch, missing cfg, and thread/slot mismatch are hard errors."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))

    out = tool.execute(cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
                       scram_arch="winnt_amd64_gcc99")
    assert out.startswith("Error:") and "SCRAM_ARCH" in out

    out = tool.execute(cfg_file=str(tmp_path / "nope.py"),
                       cmssw_release="CMSSW_12_4_8",
                       scram_arch="el8_amd64_gcc10")
    assert out.startswith("Error:") and "cfg not found" in out

    out = tool.execute(cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
                       scram_arch="el8_amd64_gcc10",
                       n_threads=8, request_cpus=1)
    assert out.startswith("Error:") and "oversubscribes" in out

    out = tool.execute(cfg_file=str(cfg))
    assert out.startswith("Error:") and "Missing required input" in out
    print("[OK] test_tool_rejects_bad_inputs")


def test_tool_rejects_node_local_job_dir(tmp_path: Path):
    """A /tmp job_dir is refused for condor, but is fine for a local run."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))

    out = tool.execute(cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
                       scram_arch="el8_amd64_gcc10", job_dir="/tmp/heptapod_jobs")
    assert out.startswith("Error:") and "shared storage" in out

    with tempfile.TemporaryDirectory(dir="/tmp") as local_dir:
        result = json.loads(tool.execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", job_dir=local_dir, use_condor=False))
        assert result["status"] == "ok"
    print("[OK] test_tool_rejects_node_local_job_dir")


def test_tool_submits_when_asked(tmp_path: Path):
    """submit=True shells out to condor_submit and records the cluster id."""
    cfg = _write_cfg(tmp_path)
    calls = []

    class _Completed:
        returncode = 0
        stdout = "2 job(s) submitted to cluster 99887766."
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("cwd")))
        return _Completed()

    original = mod.subprocess.run
    mod.subprocess.run = fake_run
    try:
        tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", n_jobs=2, submit=True,
            allow_nonshared_submit_dir=True))
    finally:
        mod.subprocess.run = original

    assert result["submitted"] is True
    assert result["cluster_id"] == "99887766"
    assert calls and calls[0][0][0] == "condor_submit"
    print("[OK] test_tool_submits_when_asked")


def test_tool_one_cluster_per_job_dir_and_no_repeated_seeds(tmp_path: Path):
    """A job_dir is submitted once; a second production may not reuse seeds."""
    cfg = _write_cfg(tmp_path)
    other_cfg = _write_cfg(tmp_path, name="other_cfg.py")
    calls = []
    outcome = {"rc": 0, "raise": None}

    class _Completed:
        def __init__(self):
            self.returncode = outcome["rc"]
            self.stdout = ("3 job(s) submitted to cluster 4242." if outcome["rc"] == 0
                           else "")
            self.stderr = "ERROR: boom" if outcome["rc"] else ""

    def fake_run(cmd, **kwargs):
        if cmd and cmd[0] == "condor_submit":
            calls.append(kwargs.get("cwd"))
            if outcome["raise"]:
                raise outcome["raise"]
        return _Completed()

    def submit(job_dir, first_seed=100, the_cfg=cfg, **kw):
        out = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(**dict(dict(
            cfg_file=str(the_cfg), cmssw_release="CMSSW_12_4_14_patch3",
            scram_arch="el8_amd64_gcc10", n_jobs=3, first_seed=first_seed,
            job_dir=job_dir, submit=True, allow_nonshared_submit_dir=True), **kw))
        return out if out.startswith("Error") else json.loads(out)

    original = mod.subprocess.run
    mod.subprocess.run = fake_run
    try:
        r = submit("jobs/a")
        assert r["cluster_id"] == "4242", r
        rec = json.loads((tmp_path / "jobs/a" / mod.SUBMISSION_RECORD).read_text())
        assert (rec["state"], rec["first_seed"], rec["last_seed"]) == ("submitted", 100, 102)
        assert r["submission_record"].endswith(mod.SUBMISSION_RECORD)
        wrapper = (tmp_path / "jobs/a" / "run_cmssw.sh").read_text()

        # The same call again (an agent's retry), or just rewriting the files.
        for kw in ({}, {"submit": False}):
            out = submit("jobs/a", **kw)
            assert out.startswith("Error") and "Already submitted" in out, out[:300]
            assert "cluster 4242" in out
        assert len(calls) == 1
        assert (tmp_path / "jobs/a" / "run_cmssw.sh").read_text() == wrapper

        # A second production of the same cfg must not reuse seeds 100-102 ...
        out = submit("jobs/b", first_seed=101)
        assert out.startswith("Error") and "Seeds already used" in out, out[:300]
        assert "first_seed=103" in out and len(calls) == 1
        assert submit("jobs/b", first_seed=101, allow_seed_overlap=True)["cluster_id"]
        r = submit("jobs/c", first_seed=104)                     # above every production
        assert not any("overlap" in w for w in r.get("warnings", [])), r
        # ... while another cfg (another process) only gets a warning.
        r = submit("jobs/d", the_cfg=other_cfg)
        assert any("another cfg" in w and "first_seed=107" in w for w in r["warnings"]), r

        # A test job (its own job_dir/test) neither clashes nor takes seeds.
        r = submit("jobs/e", first_seed=1, test_events=10)
        assert r["cluster_id"] and r["job_dir"].endswith("jobs/e/test")
        r = submit("jobs/e", first_seed=1)
        assert r["cluster_id"] and not any("overlap" in w for w in r.get("warnings", []))

        # condor_submit failed: nothing queued, so the job_dir is free again.
        outcome["rc"] = 1
        r = submit("jobs/f", first_seed=500)
        assert r["submitted"] is False and not (tmp_path / "jobs/f" / mod.SUBMISSION_RECORD).exists()
        outcome["rc"] = 0
        assert submit("jobs/f", first_seed=500)["cluster_id"] == "4242"

        # Timed out: the cluster may exist, so the job_dir stays taken.
        outcome["raise"] = subprocess.TimeoutExpired("condor_submit", 180)
        r = submit("jobs/g", first_seed=600)
        assert r["submitted"] is False and any("condor_q" in w for w in r["warnings"])
        assert json.loads((tmp_path / "jobs/g" / mod.SUBMISSION_RECORD).read_text())["state"] == "unknown"
        outcome["raise"] = None
        out = submit("jobs/g", first_seed=600)
        assert out.startswith("Error") and "did not report a cluster id" in out, out[:300]

        # resubmit=True replaces the job_dir's own cluster, whose seeds are then
        # no clash; jobs/b's (101-103, the same cfg) still are.
        n = len(calls)
        out = submit("jobs/a", resubmit=True)
        assert out.startswith("Error") and "from jobs/b" in out and "from jobs/a" not in out, out[:400]
        r = submit("jobs/a", resubmit=True, allow_seed_overlap=True)
        assert r["cluster_id"] and len(calls) == n + 1
        assert any("resubmit=True" in w for w in r["warnings"]), r
    finally:
        mod.subprocess.run = original

    log = [json.loads(l) for l in (tmp_path / mod.SUBMISSION_LOG).read_text().splitlines()]
    assert [e["job_dir"] for e in log] == ["jobs/a", "jobs/b", "jobs/c", "jobs/d", "jobs/e/test",
                                           "jobs/e", "jobs/f", "jobs/g", "jobs/a"]
    print("[OK] test_tool_one_cluster_per_job_dir_and_no_repeated_seeds")


def test_status_tool_reads_the_cluster_from_job_dir(tmp_path: Path):
    """Given only job_dir, CondorJobStatusTool uses the recorded cluster id."""
    (tmp_path / "jobs/a").mkdir(parents=True)
    rec = tmp_path / "jobs/a" / mod.SUBMISSION_RECORD
    rec.write_text(json.dumps({"state": "submitted", "cluster_id": "777", "host": "h"}))
    seen = []

    def fake_queue(self):
        seen.append(self.cluster_id)
        return {}, [], {}, "stop"
    original = CondorJobStatusTool._queue
    CondorJobStatusTool._queue = fake_queue
    try:
        assert CondorJobStatusTool(base_directory=str(tmp_path)).execute(job_dir="jobs/a") == "stop"
        assert seen == ["777"]
        rec.write_text(json.dumps({"state": "unknown", "cluster_id": None, "host": "h"}))
        out = CondorJobStatusTool(base_directory=str(tmp_path)).execute(job_dir="jobs/a")
        assert out.startswith("Error") and "No cluster id recorded" in out, out
        out = CondorJobStatusTool(base_directory=str(tmp_path)).execute(job_dir="jobs/none")
        assert out.startswith("Error") and "cluster_id must be provided" in out, out
    finally:
        CondorJobStatusTool._queue = original
    print("[OK] test_status_tool_reads_the_cluster_from_job_dir")


def test_tool_reports_missing_condor_binary(tmp_path: Path):
    """A site without HTCondor still gets its files, plus a warning."""
    cfg = _write_cfg(tmp_path)

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("condor_submit")

    original = mod.subprocess.run
    mod.subprocess.run = fake_run
    try:
        tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", submit=True,
            allow_nonshared_submit_dir=True))
    finally:
        mod.subprocess.run = original

    assert result["submitted"] is False
    assert Path(result["written"]["jdl"]).is_file()
    assert any("not found on PATH" in w for w in result["warnings"])
    print("[OK] test_tool_reports_missing_condor_binary")


def test_status_tool_parses_condor_q(tmp_path: Path):
    """Status counts by name and surfaces hold reasons."""
    class _Completed:
        returncode = 0
        stdout = (
            "0 2 1766190000 undefined\n"
            "1 5 undefined Transfer input files failure at access point lpcschedd5\n"
            "2 1 undefined undefined\n"
            "3 5 1766180000 Error from slot1: memory limit exceeded\n"
        )
        stderr = ""

    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Completed()
    try:
        tool = CondorJobStatusTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(cluster_id="12345"))
    finally:
        mod.subprocess.run = original

    assert result["counts"] == {"running": 1, "held": 2, "idle": 1}
    assert len(result["held_jobs"]) == 2
    assert result["held_jobs"][0]["reason"].startswith("Transfer input files")
    assert result["held_jobs"][1]["reason"] == "Error from slot1: memory limit exceeded"
    # Only the running job has a running time, from JobCurrentStartDate.
    assert list(result["running_for_s"]) == ["0"]
    print("[OK] test_status_tool_parses_condor_q")


def test_status_tool_wait_fits_the_call_budget(tmp_path: Path):
    """
    LPC: wait_seconds=40 with tails ran past toolbase's 60 s per-call limit.
    The wait is cut so the rest of the call still fits, and says so.
    """
    original, orig_sleep, orig_time = mod.subprocess.run, mod.time.sleep, mod.time.time
    mod.subprocess.run = _fake_condor(["0 2 1000 undefined\n"])
    clock = {"t": 1000.0}
    mod.time.time = lambda: clock["t"]
    mod.time.sleep = lambda s: clock.__setitem__("t", clock["t"] + s)
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="9", wait_seconds=40, poll_seconds=5, tail_running=5))
        spent = clock["t"] - 1000.0
        long = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="9", wait_seconds=40, poll_seconds=5, tail_running=5,
            call_budget_seconds=900))
    finally:
        mod.subprocess.run, mod.time.sleep, mod.time.time = (
            original, orig_sleep, orig_time)
    # 55 s budget - 10 s (history) - 15 s (tails) = 30 s of waiting at most.
    assert spent <= 30 and "wait_capped" in result, (spent, result)
    assert result["running_for_s"]["0"] >= 0
    assert "wait_capped" not in long
    print("[OK] test_status_tool_wait_fits_the_call_budget")


def test_status_tool_empty_queue_explains_schedd(tmp_path: Path):
    """An empty result is ambiguous, so say so rather than implying success."""
    class _Completed:
        returncode = 0
        stdout = ""
        stderr = ""

    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Completed()
    try:
        tool = CondorJobStatusTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(cluster_id="12345"))
    finally:
        mod.subprocess.run = original

    assert result["counts"] == {}
    assert "schedd" in result["note"]

    tool = CondorJobStatusTool(base_directory=str(tmp_path))
    assert tool.execute().startswith("Error:")
    print("[OK] test_status_tool_empty_queue_explains_schedd")


def test_status_tool_tails_error_logs(tmp_path: Path):
    """Non-empty stderr from logs/ is surfaced with the status."""
    job_dir = tmp_path / "jobs"
    (job_dir / "logs").mkdir(parents=True)
    (job_dir / "logs" / "job.1.0.err").write_text(
        "\n".join(f"line {i}" for i in range(50)))
    (job_dir / "logs" / "job.1.1.err").write_text("")   # empty: skipped

    class _Completed:
        returncode = 0
        stdout = "0 5 held for a reason\n"
        stderr = ""

    original = mod.subprocess.run
    mod.subprocess.run = lambda cmd, **kw: _Completed()
    try:
        tool = CondorJobStatusTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(cluster_id="1", job_dir="jobs"))
    finally:
        mod.subprocess.run = original

    tails = result["error_log_tails"]
    assert "job.1.0.err" in tails
    assert "job.1.1.err" not in tails
    assert tails["job.1.0.err"].count("\n") <= 20
    assert "line 49" in tails["job.1.0.err"]
    print("[OK] test_status_tool_tails_error_logs")


def test_genxsec_combined_error_is_event_weighted():
    """The combined error uses the event weights, not inverse variance.

    The numbers are the two 100-event jobs of a Z/gamma* -> ee run on LPC
    (2026-12-18): inverse variance would give 1734 pb, biased low because each
    job's error scales with its own estimate; event weights give 1744.5 pb.
    """
    def job(xs, err):
        return {"generated": 100.0, "passed": 100.0, "no_filter": True,
                "xsec_before_pb": xs, "xsec_before_err_pb": err,
                "xsec_final_pb": xs, "xsec_final_err_pb": err}
    tot = mod._combine_genxsec({"0": job(1678.0, 95.0), "1": job(1811.0, 111.0)})
    assert abs(tot["cross_section_pb"] - 1744.5) < 1e-9, tot
    assert abs(tot["cross_section_err_pb"] - (95.0 ** 2 + 111.0 ** 2) ** 0.5 / 2) < 1e-9, tot
    assert abs(tot["cross_section_before_filter_err_pb"] - tot["cross_section_err_pb"]) < 1e-12
    # Unequal event counts: errors carry the same weights as the estimates.
    big = dict(job(1700.0, 30.0), generated=900.0, passed=900.0)
    tot = mod._combine_genxsec({"0": job(1678.0, 95.0), "1": big})
    assert abs(tot["cross_section_pb"] - (1678.0 * 100 + 1700.0 * 900) / 1000) < 1e-9
    assert abs(tot["cross_section_err_pb"]
               - ((95.0 * 100) ** 2 + (30.0 * 900) ** 2) ** 0.5 / 1000) < 1e-9
    # A job without an error: no combined error, rather than a wrong one.
    noerr = job(1811.0, 111.0)
    del noerr["xsec_final_err_pb"]
    tot = mod._combine_genxsec({"0": job(1678.0, 95.0), "1": noerr})
    assert "cross_section_err_pb" not in tot and "cross_section_before_filter_err_pb" in tot
    print("[OK] test_genxsec_combined_error_is_event_weighted")


def _fake_tails(answers, clock, calls):
    """
    subprocess.run stand-in for a status call with running jobs: condor_q says
    jobs 0-2 run; condor_tail of job P answers answers[P] = (rc, stdout,
    stderr, seconds_used). A tail that "hangs" uses every second it was given.
    """
    class _R:
        def __init__(self, out, rc=0, err=""):
            self.stdout, self.stderr, self.returncode = out, err, rc

    def fake(cmd, **kw):
        joined = " ".join(cmd)
        m = re.search(r"timeout (\d+) condor_tail (?:-name \S+ )?\S+\.(\d+)", joined)
        if m:
            given, proc = int(m.group(1)), m.group(2)
            calls.append((proc, given))
            rc, out, err, used = answers[proc]
            clock[0] += given if used is None else used
            return _R(out, rc, err)
        if "condor_q" in joined:
            return _R("0 2 undefined\n1 2 undefined\n2 2 undefined\n")
        return _R("")
    return fake


def test_status_tool_tails_share_one_budget(tmp_path: Path):
    """A hung condor_tail cannot push the call past the per-call timeout."""
    clock = [1000.0]
    fake_time = types.SimpleNamespace(time=lambda: clock[0], sleep=lambda s: None)
    calls = []
    answers = {"0": (0, "== step 2/5: digi\n", "", 1),
               "1": (124, "", "", None),               # hangs: uses all it gets
               "2": (0, "never asked\n", "", 1)}
    original_run, original_time = mod.subprocess.run, mod.time
    mod.subprocess.run, mod.time = _fake_tails(answers, clock, calls), fake_time
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="9", include_history=False, tail_running=5))
    finally:
        mod.subprocess.run, mod.time = original_run, original_time
    assert [p for p, _ in calls] == ["0", "1"], calls          # job 2 never tried
    # Each tail is given what is left of the budget; together they use no more.
    assert calls == [("0", mod.TAIL_BUDGET_S), ("1", mod.TAIL_BUDGET_S - 1)], calls
    assert clock[0] - 1000.0 <= mod.TAIL_BUDGET_S, clock
    assert result["live_stdout"] == {"0": "== step 2/5: digi"}
    miss = result["live_stdout_missing"]
    assert "no answer in" in miss["1"] and "budget" in miss["2"], miss
    print("[OK] test_status_tool_tails_share_one_budget")


def test_status_tool_tail_reasons_are_reported(tmp_path: Path):
    """No output, a failed condor_tail and a missing one each say why."""
    clock = [0.0]
    fake_time = types.SimpleNamespace(time=lambda: clock[0], sleep=lambda s: None)
    calls = []
    answers = {"0": (0, "", "", 0),
               "1": (1, "", "Error: job 9.1 is not running\n", 0),
               "2": (127, "", "timeout: failed to run command 'condor_tail'", 0)}
    original_run, original_time = mod.subprocess.run, mod.time
    mod.subprocess.run, mod.time = _fake_tails(answers, clock, calls), fake_time
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="9", include_history=False, tail_running=5))
    finally:
        mod.subprocess.run, mod.time = original_run, original_time
    assert "live_stdout" not in result
    miss = result["live_stdout_missing"]
    assert miss["0"] == "no stdout yet", miss
    assert miss["1"].startswith("condor_tail exited 1") and "not running" in miss["1"], miss
    assert "not found" in miss["2"], miss
    print("[OK] test_status_tool_tail_reasons_are_reported")


# Recorded on cmslpcgenmc, 2026-12-18: the submit event of a cluster's job log,
# and what LPC's condor_history / condor_tail print (stdout, exit 1) without -name.
_LPC_ULOG_SUBMIT = (
    "000 (31410923.000.000) 2026-12-18 15:40:23 Job submitted from host: "
    "<131.225.204.62:9618?addrs=131.225.204.62-9618+[2620-6a-0-8420-f0-0-204-62]-9618"
    "&alias=lpcschedd5.fnal.gov&noUDP&sock=schedd_2311_bb75>\n...\n")
_LPC_NEEDS_NAME = (
    "This command should not be executed without explicitly targeting a single schedd\n"
    "Please run \"condor_q\" to identify the relevant schedd and use -name "
    "<schedd_name> in your command\n")


def _fake_lpc(calls, running=True):
    """condor_q works without -name; condor_history and condor_tail refuse."""
    class _R:
        def __init__(self, out, rc=0):
            self.stdout, self.stderr, self.returncode = out, "", rc

    def fake(cmd, **kw):
        joined = " ".join(cmd)
        calls.append(joined)
        named = "-name lpcschedd5.fnal.gov" in joined
        if "condor_history" in joined:
            return (_R("0 4 0 300 slot1@wn1.fnal.gov\n") if named
                    else _R(_LPC_NEEDS_NAME, 1))
        if "condor_tail" in joined:
            return _R("== step 4/5: nano\n") if named else _R(_LPC_NEEDS_NAME, 1)
        if "condor_q" in joined:
            return _R("0 2 undefined\n" if running else "")
        return _R("")
    return fake


def test_schedd_from_user_log():
    assert mod._schedd_from_user_log(_LPC_ULOG_SUBMIT) == "lpcschedd5.fnal.gov"
    assert mod._schedd_from_user_log("000 (1.000.000) Job submitted from host: "
                                     "<10.0.0.1:9618?sock=schedd_1>\n") is None
    print("[OK] test_schedd_from_user_log")


def test_status_tool_takes_schedd_from_the_job_log(tmp_path: Path):
    """At LPC, condor_history and condor_tail get -name from the job log."""
    jd = tmp_path / "jobs"
    (jd / "logs").mkdir(parents=True)
    (jd / "logs" / "job.31410923.log").write_text(_LPC_ULOG_SUBMIT)
    calls = []
    original = mod.subprocess.run
    mod.subprocess.run = _fake_lpc(calls)
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="31410923", job_dir="jobs", tail_running=2))
    finally:
        mod.subprocess.run = original
    assert result["schedd_name"] == "lpcschedd5.fnal.gov", result
    assert result["schedd_name_from"] == "job log"
    assert result["finished"][0]["exit_code"] == "0" and "history_error" not in result
    assert result["live_stdout"] == {"0": "== step 4/5: nano"}, result
    assert all("-name lpcschedd5.fnal.gov" in c for c in calls
               if "condor_history" in c or "condor_tail" in c), calls
    # The job log saw one job submitted: condor_history stops after it.
    assert any("condor_history" in c and "-limit 1 " in c for c in calls), calls

    # The submission record's n_jobs gives the limit when it is this cluster's.
    (jd / mod.SUBMISSION_RECORD).write_text(json.dumps(
        {"cluster_id": "31410923", "n_jobs": 4, "state": "submitted"}))
    calls.clear()
    mod.subprocess.run = _fake_lpc(calls)
    try:
        CondorJobStatusTool(base_directory=str(tmp_path)).execute(job_dir="jobs")
    finally:
        mod.subprocess.run = original
    assert any("condor_history" in c and "-limit 4 " in c for c in calls), calls
    print("[OK] test_status_tool_takes_schedd_from_the_job_log")


def test_status_tool_reports_a_refused_history_and_tail(tmp_path: Path):
    """Without a schedd, LPC's refusal is reported, never shown as job output."""
    calls = []
    original = mod.subprocess.run
    mod.subprocess.run = _fake_lpc(calls)
    try:
        result = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="31410923", tail_running=2))
    finally:
        mod.subprocess.run = original
    assert "single schedd" in result["history_error"], result
    assert "pass schedd_name" in result["history_error"]
    assert "finished" not in result and "live_stdout" not in result, result
    assert result["live_stdout_missing"]["0"].startswith("condor_tail exited 1"), result
    assert "-name" in result["live_stdout_missing"]["0"]
    print("[OK] test_status_tool_reports_a_refused_history_and_tail")


def _fake_condor(queue_outputs, history="", tail="", calls=None):
    """subprocess.run stand-in: condor_q answers come from a queue (one per poll)."""
    class _R:
        def __init__(self, out, rc=0):
            self.stdout, self.stderr, self.returncode = out, "", rc

    def fake(cmd, **kw):
        joined = " ".join(cmd)
        if calls is not None:
            calls.append(list(cmd))
        if "condor_history" in joined:
            return _R(history)
        if "condor_tail" in joined:
            return _R(tail)
        if "condor_q" in joined:
            return _R(queue_outputs.pop(0) if len(queue_outputs) > 1
                      else queue_outputs[0])
        return _R("")
    return fake


def test_status_tool_wait_polls_until_queue_empty(tmp_path: Path):
    """wait_seconds polls; the result says done and whether all jobs exited 0."""
    history = ("0 4 0 2442 slot1@glidein_1@wn1.example.org\n"
               "1 4 0 2170 slot1@glidein_2@wn2.example.org\n")
    original, orig_sleep = mod.subprocess.run, mod.time.sleep
    mod.subprocess.run = _fake_condor(
        ["0 2 undefined\n1 2 undefined\n", "0 2 undefined\n", ""], history)
    mod.time.sleep = lambda s: None
    try:
        tool = CondorJobStatusTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(
            cluster_id="9", wait_seconds=600, poll_seconds=1))
    finally:
        mod.subprocess.run, mod.time.sleep = original, orig_sleep

    assert result["polls"] == 3 and result["done"] is True
    assert result["n_succeeded"] == 2 and result["n_failed"] == 0
    assert result["all_succeeded"] is True
    assert result["finished"][0]["host"] == "wn1.example.org"
    print("[OK] test_status_tool_wait_polls_until_queue_empty")


def test_status_tool_wait_gives_up_at_deadline(tmp_path: Path):
    """A never-finishing cluster returns (done=False) instead of hanging."""
    original, orig_sleep = mod.subprocess.run, mod.time.sleep
    mod.subprocess.run = _fake_condor(["0 2 undefined\n"])
    clock = {"t": 1000.0}
    orig_time = mod.time.time
    mod.time.time = lambda: clock["t"]
    mod.time.sleep = lambda s: clock.__setitem__("t", clock["t"] + s)
    try:
        tool = CondorJobStatusTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(
            cluster_id="9", wait_seconds=100, poll_seconds=30))
    finally:
        mod.subprocess.run, mod.time.sleep, mod.time.time = (
            original, orig_sleep, orig_time)
    assert result["done"] is False and 3 <= result["polls"] <= 6
    assert "all_succeeded" not in result
    print("[OK] test_status_tool_wait_gives_up_at_deadline")


def test_status_tool_failed_job_is_reported(tmp_path: Path):
    original = mod.subprocess.run
    mod.subprocess.run = _fake_condor(
        [""], "0 4 0 100 a@b@h1\n1 4 1 50 a@b@h2\n")
    try:
        result = json.loads(CondorJobStatusTool(
            base_directory=str(tmp_path)).execute(cluster_id="9"))
    finally:
        mod.subprocess.run = original
    assert result["done"] is True and result["all_succeeded"] is False
    assert result["n_failed"] == 1
    print("[OK] test_status_tool_failed_job_is_reported")


def test_status_tool_remote_and_live_tail(tmp_path: Path):
    """remote_host wraps every condor command in ssh; tail_running adds stdout."""
    calls = []
    original = mod.subprocess.run
    mod.subprocess.run = _fake_condor(
        ["0 2 undefined\n"], tail="line a\n== step 3/7: sim\n", calls=calls)
    try:
        result = json.loads(CondorJobStatusTool(
            base_directory=str(tmp_path)).execute(
                cluster_id="9", remote_host="u@login.example.org",
                include_history=False, tail_running=1))
    finally:
        mod.subprocess.run = original
    assert all(c[0] == "ssh" and "BatchMode=yes" in c for c in calls)
    # argv is: ssh -o ... <host> '<quoted remote command>'
    assert all(c[-2] == "u@login.example.org" for c in calls)
    assert "condor_q" in calls[0][-1] and "condor_tail" in calls[-1][-1]
    assert result["live_stdout"]["0"] == "== step 3/7: sim"
    print("[OK] test_status_tool_remote_and_live_tail")


def test_generated_wrapper_is_valid_bash(tmp_path: Path):
    """The emitted wrapper must at least parse under bash -n."""
    cfg = _write_cfg(tmp_path)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
        scram_arch="el8_amd64_gcc10", n_jobs=3,
        output_files=["step1.root", "nano.root"],
        output_eos_dir="root://cmseos.fnal.gov//store/user/me/out",
        allow_nonshared_submit_dir=True,
    ))
    wrapper = result["written"]["wrapper"]

    completed = subprocess.run(["bash", "-n", wrapper],
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr

    # The seed patch must also be valid python once extracted from the heredoc.
    text = Path(wrapper).read_text()
    start = text.index("<<'HEPTAPOD_SEED_PATCH'") + len("<<'HEPTAPOD_SEED_PATCH'")
    end = text.index("HEPTAPOD_SEED_PATCH", start)
    compile(text[start:end], "seed_patch", "exec")
    print("[OK] test_generated_wrapper_is_valid_bash")


# ====================================================================== #
# ============ Multi-release chain, premix, remote submission ========== #
# ====================================================================== #

CHAIN_STEPS = [
    {"cfg": "gen_cfg.py", "cmssw_release": "CMSSW_10_6_19_patch3",
     "scram_arch": "slc7_amd64_gcc700", "output": "gen.root"},
    {"cfg": "sim_cfg.py", "cmssw_release": "CMSSW_10_6_17_patch1",
     "scram_arch": "slc7_amd64_gcc700", "input": "gen.root", "output": "sim.root"},
    {"cfg": "nano_cfg.py", "cmssw_release": "CMSSW_10_6_26",
     "scram_arch": "slc7_amd64_gcc700", "input": "sim.root", "output": "nano.root"},
]


def test_chain_wrapper_uses_one_subshell_and_release_per_step():
    """Each step gets its own release in a subshell; inputs are cleaned up."""
    text = _build_chain_wrapper(
        steps=CHAIN_STEPS, first_seed=700, premix_list="/x/premix.txt")
    for rel in ("CMSSW_10_6_19_patch3", "CMSSW_10_6_17_patch1", "CMSSW_10_6_26"):
        assert f"run_step {rel} slc7_amd64_gcc700" in text
    # Order preserved.
    assert text.index("run_step CMSSW_10_6_19_patch3") < \
           text.index("run_step CMSSW_10_6_17_patch1") < \
           text.index("run_step CMSSW_10_6_26")
    # The runtime is evaluated inside "( ... )" so releases cannot leak into each other.
    body = text[text.index("run_step() {"):text.index("# --- step 1/3")]
    assert body.count("( export SCRAM_ARCH=$2") == 1 and ")" in body
    # A consumed intermediate is removed; the first step has no input to remove.
    assert "rm -f gen.root" in text and "rm -f sim.root" in text
    # Per-job premix selection is exported.
    assert 'HEPTAPOD_PREMIX_LIST="$WORK/premix.txt"' in text
    assert "XrdSecGSISRVNAMES" in text
    print("[OK] test_chain_wrapper_uses_one_subshell_and_release_per_step")


def test_chain_wrapper_is_valid_bash_and_python(tmp_path: Path):
    text = _build_chain_wrapper(steps=CHAIN_STEPS, first_seed=1,
                                keep_outputs=["nano.root"])
    path = tmp_path / "w.sh"
    path.write_text(text)
    done = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    tag = "<<'HEPTAPOD_SEED_PATCH'"
    start = text.index(tag) + len(tag)
    compile(text[start:text.index("HEPTAPOD_SEED_PATCH", start)], "patch", "exec")
    assert 'mv "nano.root" "nano_${PROC}.root"' in text
    print("[OK] test_chain_wrapper_is_valid_bash_and_python")


def test_premix_patch_picks_distinct_files_per_job(tmp_path: Path):
    """Run the injected premix block for two jobs against a stub `process`."""
    lst = tmp_path / "premix.txt"
    lst.write_text("\n".join(f"/store/premix/f{i}.root" for i in range(40)) + "\n")
    patch = mod._build_seed_patch()
    picked = {}
    for proc in (0, 1):
        ns_code = (
            "import os, types, sys\n"
            "class _V(list):\n"
            "    pass\n"
            "cms = types.ModuleType('cms'); cms.untracked = types.SimpleNamespace("
            "vstring=lambda *a: list(a), uint32=lambda x: x)\n"
            "fwc = types.ModuleType('FWCore'); pc = types.ModuleType('FWCore.ParameterSet'); "
            "cfg = types.ModuleType('FWCore.ParameterSet.Config'); "
            "cfg.untracked = cms.untracked; cfg.vstring = lambda *a: list(a)\n"
            "sys.modules.update({'FWCore': fwc, 'FWCore.ParameterSet': pc, "
            "'FWCore.ParameterSet.Config': cfg}); fwc.ParameterSet = pc; pc.Config = cfg\n"
            "process = types.SimpleNamespace(mixData=types.SimpleNamespace("
            "input=types.SimpleNamespace(fileNames=None)))\n"
            + patch.replace("import FWCore.ParameterSet.Config as cms\n", "from FWCore.ParameterSet import Config as cms\n")
        )
        env = dict(os.environ, HEPTAPOD_SEED=str(100 + proc), HEPTAPOD_PROC=str(proc),
                   HEPTAPOD_PREMIX_LIST=str(lst), HEPTAPOD_PREMIX_N="4",
                   HEPTAPOD_PREMIX_PREFIX="root://xrd.example//")
        script = ns_code + "\nprint('PICK', process.mixData.input.fileNames)\n"
        done = subprocess.run([sys.executable, "-c", script], env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        line = [l for l in done.stdout.splitlines() if l.startswith("PICK")][0]
        picked[proc] = eval(line[len("PICK "):])
    assert len(picked[0]) == 4 and len(set(picked[0])) == 4
    assert all(f.startswith("root://xrd.example///store/premix/") for f in picked[0])
    assert set(picked[0]).isdisjoint(picked[1])
    print("[OK] test_premix_patch_picks_distinct_files_per_job")


def test_jdl_extra_classads_and_native_mode():
    text = _build_jdl(
        executable="run.sh", transfer_input_files=["/a/x.py", "/b/y.txt"],
        output_files=["o.root"], image="/img", n_jobs=2, request_cpus=1,
        request_memory_mb=4000, request_disk_kb=1, proxy_path="/r/proxy",
        stage_out_to_eos=False,
        extra_classads={"REQUIRED_OS": '"rhel7"', "MaxWallTimeMins": "480"},
        flat_inputs=True, use_apptainer_image=False)
    assert '+REQUIRED_OS' in text and '"rhel7"' in text
    assert "+MaxWallTimeMins" in text and "480" in text
    assert "transfer_input_files    = x.py, y.txt" in text
    assert "+ApptainerImage" not in text
    print("[OK] test_jdl_extra_classads_and_native_mode")


def test_tool_chain_mode_writes_one_job(tmp_path: Path):
    for name in ("gen_cfg.py", "sim_cfg.py", "nano_cfg.py"):
        _write_cfg(tmp_path, name=name)
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    result = json.loads(tool.execute(
        steps=[dict(st, cfg=str(tmp_path / st["cfg"])) for st in CHAIN_STEPS],
        n_jobs=3, output_files=["nano.root"], proxy_path="/remote/proxy",
        required_os="rhel7", desired_sites=["T1_US_FNAL", "T2_US_Wisconsin"],
        max_wall_time_mins=480, use_apptainer_image=False,
        allow_nonshared_submit_dir=True))
    assert result["status"] == "ok", result
    jdl = Path(result["written"]["jdl"]).read_text()
    assert 'DESIRED_Sites' in jdl and "T1_US_FNAL,T2_US_Wisconsin" in jdl
    assert "+ApptainerImage" not in jdl and "nano_$(Process).root" in jdl
    wrapper = Path(result["written"]["wrapper"]).read_text()
    assert wrapper.count("run_step CMSSW_") == 3
    print("[OK] test_tool_chain_mode_writes_one_job")


def test_tool_chain_mode_transfers_gridpack_and_keeps_asked_outputs(tmp_path: Path):
    """
    Seen at LPC: steps mode, a GS cfg reading a gridpack under /uscms_data.
    The gridpack must reach transfer_input_files as in cfg_files mode, and an
    intermediate named in output_files must not be deleted before transfer.
    """
    gp_dir = tmp_path / "uscms_data" / "gridpacks"
    gp_dir.mkdir(parents=True)
    gp = gp_dir / "S1LQpair_noTch_M1000_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz"  # _LHE_CFG's
    gp.write_text("x")
    _write_cfg(tmp_path, text=_LHE_CFG.format(dir=gp_dir), name="gen_cfg.py")
    for name in ("sim_cfg.py", "nano_cfg.py"):
        _write_cfg(tmp_path, name=name)
    saved = mod._WORKER_INVISIBLE_PREFIXES
    mod._WORKER_INVISIBLE_PREFIXES = (str(tmp_path / "uscms_data") + "/",)
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            steps=[dict(st, cfg=str(tmp_path / st["cfg"])) for st in CHAIN_STEPS],
            n_jobs=2, output_files=["sim.root", "nano.root"], job_dir="jobs/chain",
            use_apptainer_image=False, allow_nonshared_submit_dir=True, submit=False))
    finally:
        mod._WORKER_INVISIBLE_PREFIXES = saved
    assert r["status"] == "ok", r
    jdl = Path(r["written"]["jdl"]).read_text()
    line = next(l for l in jdl.splitlines() if l.startswith("transfer_input_files"))
    assert str(gp) in [e.strip() for e in line.split("=", 1)[1].split(",")], line
    assert "does not exist on the worker" not in " ".join(r.get("warnings", []))
    wrapper = Path(r["written"]["wrapper"]).read_text()
    assert "rm -f gen.root" in wrapper and "rm -f sim.root" not in wrapper
    assert "sim.root is kept" in wrapper
    out_line = next(l for l in jdl.splitlines() if l.startswith("transfer_output_files"))
    assert "sim_$(Process).root" in out_line and "nano_$(Process).root" in out_line
    print("[OK] test_tool_chain_mode_transfers_gridpack_and_keeps_asked_outputs")


def test_tool_chain_rejects_mixed_os_and_conflicts(tmp_path: Path):
    for name in ("a_cfg.py", "b_cfg.py"):
        _write_cfg(tmp_path, name=name)
    mixed = [
        {"cfg": str(tmp_path / "a_cfg.py"), "cmssw_release": "CMSSW_10_6_17",
         "scram_arch": "slc7_amd64_gcc700"},
        {"cfg": str(tmp_path / "b_cfg.py"), "cmssw_release": "CMSSW_13_0_13",
         "scram_arch": "el8_amd64_gcc11"},
    ]
    tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
    out = tool.execute(steps=mixed, allow_nonshared_submit_dir=True)
    assert out.startswith("Error:") and "operating systems" in out
    out = tool.execute(steps=mixed[:1], cfg_file=str(tmp_path / "a_cfg.py"),
                       allow_nonshared_submit_dir=True)
    assert out.startswith("Error:") and "Conflicting" in out
    out = tool.execute(steps=[{"cfg": "x"}], allow_nonshared_submit_dir=True)
    assert out.startswith("Error:") and "Incomplete steps" in out
    print("[OK] test_tool_chain_rejects_mixed_os_and_conflicts")


def test_remote_submit_rsyncs_flat_and_exports_proxy(tmp_path: Path):
    """No network: record the ssh/rsync argv the remote path would run."""
    calls = []

    class _Done:
        returncode = 0
        stdout = "2 job(s) submitted to cluster 4242."
        stderr = ""

    class _Probe:
        returncode = 0
        stdout = "@@END\n"     # remote_dir is empty
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return _Probe() if "@@END" in cmd[-1] else _Done()

    cfg = _write_cfg(tmp_path)
    original = mod.subprocess.run
    mod.subprocess.run = fake_run
    try:
        tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
        result = json.loads(tool.execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_10_6_17_patch1",
            scram_arch="slc7_amd64_gcc700", n_jobs=2, submit=True,
            remote_host="user@login.example.org", remote_dir="~/jobs",
            proxy_path="/home/user/jobs/x509up", ssh_key="~/.ssh/id_test",
            required_os="rhel7", use_apptainer_image=False,
            allow_nonshared_submit_dir=True))
    finally:
        mod.subprocess.run = original

    assert result["submitted"] is True and result["cluster_id"] == "4242"
    flat = [c for c in calls if c and c[0] == "rsync"]
    assert flat and flat[0][-1] == "user@login.example.org:~/jobs/"
    assert "BatchMode=yes" in " ".join(calls[0])
    last = " ".join(calls[-1])
    assert "export X509_USER_PROXY=/home/user/jobs/x509up" in last
    assert "condor_submit submit.jdl" in last
    assert "transfer_input_files    = step1_cfg.py" in Path(
        result["written"]["jdl"]).read_text()
    print("[OK] test_remote_submit_rsyncs_flat_and_exports_proxy")


class _Proc:
    """A CompletedProcess stand-in."""
    def __init__(self, stdout="", returncode=0, stderr=""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


def _fake_remote(probe_stdout="@@END\n", probe_rc=0, calls=None):
    """ssh/rsync stand-in for a remote submission: probe, prep, rsync, submit."""
    def fake(cmd, **kw):
        if calls is not None:
            calls.append(list(cmd))
        if cmd[0] == "ssh" and "@@END" in cmd[-1]:
            return _Proc(probe_stdout, probe_rc,
                         "" if probe_rc == 0 else "Permission denied")
        if cmd[0] == "ssh" and "condor_submit" in cmd[-1]:
            return _Proc("1 job(s) submitted to cluster 5150.")
        return _Proc()
    return fake


def _remote_submit_call(tmp_path, **extra):
    cfg = _write_cfg(tmp_path)
    args = dict(cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
                scram_arch="el8_amd64_gcc10", submit=True,
                remote_host="lpc", proxy_path="/home/u/x509up",
                allow_nonshared_submit_dir=True)
    args.update(extra)
    orig = mod._probe_proxy
    mod._probe_proxy = lambda proxy, ssh=None, now=None: _fake_info(150, 150)
    try:
        return CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(**args)
    finally:
        mod._probe_proxy = orig


def test_remote_dir_is_one_per_job_dir_and_recorded(tmp_path: Path):
    """Default remote_dir follows job_dir; it is claimed and recorded."""
    calls = []
    original = mod.subprocess.run
    mod.subprocess.run = _fake_remote(calls=calls)
    try:
        r = json.loads(_remote_submit_call(tmp_path, job_dir="prod/zee"))
    finally:
        mod.subprocess.run = original
    assert r["cluster_id"] == "5150", r
    assert r["remote"]["dir"] == "~/heptapod_jobs/prod/zee"
    rsync = [c for c in calls if c[0] == "rsync"][0]
    assert rsync[-1] == "lpc:~/heptapod_jobs/prod/zee/"
    prep = [c[-1] for c in calls if c[0] == "ssh" and "mkdir -p" in c[-1]][0]
    assert mod.REMOTE_ORIGIN in prep and str(tmp_path / "prod" / "zee") in prep
    rec = json.loads((tmp_path / "prod" / "zee" / mod.SUBMISSION_RECORD).read_text())
    assert rec["remote_host"] == "lpc"
    assert rec["remote_dir"] == "~/heptapod_jobs/prod/zee"
    print("[OK] test_remote_dir_is_one_per_job_dir_and_recorded")


def test_remote_dir_of_another_submission_is_refused(tmp_path: Path):
    """A remote_dir with another job_dir's submit.jdl: refused, nothing written."""
    taken = "@@JDL\n@@ORIGIN laptop:/elsewhere/jobs\n@@END\n"
    calls = []
    original = mod.subprocess.run
    mod.subprocess.run = _fake_remote(taken, calls=calls)
    try:
        out = _remote_submit_call(tmp_path, job_dir="j1", remote_dir="~/shared")
        assert out.startswith("Error:") and "allow_remote_dir_reuse" in out, out
        assert not (tmp_path / "j1").exists()
        assert not any(c[0] == "rsync" for c in calls)
        r = json.loads(_remote_submit_call(
            tmp_path, job_dir="j1", remote_dir="~/shared",
            allow_remote_dir_reuse=True))
        assert r["cluster_id"] == "5150", r
    finally:
        mod.subprocess.run = original
    print("[OK] test_remote_dir_of_another_submission_is_refused")


def test_remote_dir_own_claim_is_accepted(tmp_path: Path):
    """The directory this job_dir claimed earlier is not 'another submission'."""
    mine = mod._remote_origin(str(tmp_path / "j2"))
    original = mod.subprocess.run
    mod.subprocess.run = _fake_remote(f"@@JDL\n@@ORIGIN {mine}\n@@END\n")
    try:
        r = json.loads(_remote_submit_call(tmp_path, job_dir="j2"))
    finally:
        mod.subprocess.run = original
    assert r["cluster_id"] == "5150", r
    print("[OK] test_remote_dir_own_claim_is_accepted")


def test_remote_dir_unchecked_is_refused_before_writing(tmp_path: Path):
    """ssh failing, or output without the end marker: refuse, write nothing."""
    original = mod.subprocess.run
    try:
        for stdout, rc in (("", 255), ("motd only\n", 0)):
            mod.subprocess.run = _fake_remote(stdout, rc)
            out = _remote_submit_call(tmp_path, job_dir="j3")
            assert out.startswith("Error:") and "Cannot check remote_dir" in out, out
            assert not (tmp_path / "j3").exists()

        def timeout(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 60)
        mod.subprocess.run = timeout
        out = _remote_submit_call(tmp_path, job_dir="j3")
        assert "timed out" in out and not (tmp_path / "j3").exists()
    finally:
        mod.subprocess.run = original
    out = _remote_submit_call(tmp_path, job_dir="j3", remote_dir="~/a b;rm")
    assert out.startswith("Error:") and "Bad remote_dir" in out
    print("[OK] test_remote_dir_unchecked_is_refused_before_writing")


def _remote_status_fixture(tmp_path: Path, record_extra=None):
    job_dir = tmp_path / "jobs"
    (job_dir / "logs").mkdir(parents=True)
    rec = {"state": "submitted", "cluster_id": "77", "host": "laptop",
           "remote_host": "lpc", "remote_dir": "~/heptapod_jobs/jobs"}
    rec.update(record_extra or {})
    (job_dir / mod.SUBMISSION_RECORD).write_text(json.dumps(rec))
    return job_dir


def test_status_tool_fetches_remote_logs_from_record(tmp_path: Path):
    """job_dir alone: host, dir and cluster from the record; logs rsynced back."""
    job_dir = _remote_status_fixture(tmp_path)
    calls = []

    def fake(cmd, **kw):
        calls.append(list(cmd))
        if cmd[0] == "rsync":
            dest = Path(cmd[-1])
            (dest / "job.77.0.out").write_text(_GENXSEC_LHE)
            (dest / "job.77.1.out").write_text(_GENXSEC_LHE)
            return _Proc()
        if "condor_history" in cmd[-1]:
            return _Proc("0 4 0 100 slot1@wn1\n1 4 0 100 slot1@wn2\n")
        return _Proc("")                     # condor_q: queue empty
    original = mod.subprocess.run
    mod.subprocess.run = fake
    try:
        r = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            job_dir="jobs"))
    finally:
        mod.subprocess.run = original
    assert r["cluster_id"] == "77"
    assert all(c[-2] == "lpc" for c in calls if c[0] == "ssh")
    rsync = [c for c in calls if c[0] == "rsync"][0]
    assert rsync[-2] == "lpc:~/heptapod_jobs/jobs/logs/"
    assert rsync[-1] == str(job_dir / "logs") + "/"
    assert "job.77.*" in rsync
    assert r["remote_logs"]["fetched"] is True
    assert r["generator"]["jobs_reporting"] == 2, r
    print("[OK] test_status_tool_fetches_remote_logs_from_record")


def test_status_tool_remote_log_copy_failures(tmp_path: Path):
    """rsync failing is False, a timeout None; the status itself still answers."""
    _remote_status_fixture(tmp_path, {"remote_dir": None})   # an older record
    original = mod.subprocess.run
    try:
        seen = []

        def failing(cmd, **kw):
            if cmd[0] == "rsync":
                seen.append(cmd[-2])
                return _Proc(returncode=23, stderr="No such file or directory")
            return _Proc("0 2 undefined\n")
        mod.subprocess.run = failing
        r = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            job_dir="jobs", include_history=False))
        assert r["status"] == "ok" and r["counts"] == {"running": 1}
        assert r["remote_logs"]["fetched"] is False
        assert "No such file" in r["remote_logs"]["error"]
        assert seen == ["lpc:~/heptapod_jobs/logs/"]       # the old default

        def slow(cmd, **kw):
            if cmd[0] == "rsync":
                raise subprocess.TimeoutExpired(cmd, 300)
            return _Proc("0 2 undefined\n")
        mod.subprocess.run = slow
        r = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            job_dir="jobs", include_history=False))
        assert r["status"] == "ok" and r["remote_logs"]["fetched"] is None
    finally:
        mod.subprocess.run = original
    print("[OK] test_status_tool_remote_log_copy_failures")


# ====================================================================== #
# ======================== Grid proxy lifetime ========================= #
# ====================================================================== #

def _voms_probe_stdout(timeleft_s, actimeleft_s=None, vo="cms"):
    """What _PROXY_PROBE prints on a host with voms-proxy-info."""
    ac = "" if actimeleft_s is None else str(actimeleft_s)
    return (f"{timeleft_s}\n@@\n{ac}\n@@\n{vo or ''}\n@@\n"
            "notAfter=Jan  1 00:00:00 2030 GMT\n@@\nreadable\n")


def _fake_info(hours, voms_hours=None, vo="cms", tool="voms-proxy-info"):
    return {"path": "/tmp/x509up_u1", "hours_left": hours,
            "voms_hours_left": voms_hours, "vo": vo,
            "readable": True, "checked_with": tool}


def test_probe_proxy_parses_voms_output():
    """Both lifetimes and the VO come out of voms-proxy-info's output."""
    class _Done:
        returncode = 0
        stdout = _voms_probe_stdout(500_000, 3600)
    original = mod.subprocess.run
    seen = []
    mod.subprocess.run = lambda cmd, **kw: (seen.append(cmd), _Done())[1]
    try:
        info = _probe_proxy("/tmp/x509up_u1")
        remote = _probe_proxy("/home/u/x509up", ssh=["ssh", "u@h"])
    finally:
        mod.subprocess.run = original
    assert abs(info["hours_left"] - 500_000 / 3600) < 1e-6
    assert info["voms_hours_left"] == 1.0 and info["vo"] == "cms"
    assert info["checked_with"] == "voms-proxy-info" and info["readable"]
    assert seen[0][:2] == ["sh", "-c"]
    assert seen[1][:2] == ["ssh", "u@h"] and "/home/u/x509up" in seen[1][2]
    print("[OK] test_probe_proxy_parses_voms_output")


def test_probe_proxy_openssl_fallback(tmp_path: Path):
    """
    Without voms-proxy-info (this Mac, many laptops) the proxy's own cert
    still gives the lifetime via openssl. A real 1-day cert stands in.
    """
    import shutil as _sh
    if not _sh.which("openssl"):
        print("[SKIP] test_probe_proxy_openssl_fallback: no openssl")
        return
    key, crt = tmp_path / "k.pem", tmp_path / "c.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-days", "1", "-subj", "/CN=heptapod-test",
                    "-keyout", str(key), "-out", str(crt)],
                   check=True, capture_output=True)
    proxy = tmp_path / "x509up"
    proxy.write_text(crt.read_text() + key.read_text())
    info = _probe_proxy(str(proxy))
    if info["checked_with"] == "voms-proxy-info":
        # A host whose voms-proxy-info accepts a plain cert: still a lifetime.
        assert info["hours_left"] is not None
    else:
        assert info["checked_with"] == "openssl"
        assert 23.0 < info["hours_left"] <= 24.0
    missing = _probe_proxy(str(tmp_path / "nope"))
    assert missing["readable"] is False and missing["hours_left"] is None
    print("[OK] test_probe_proxy_openssl_fallback")


def test_proxy_findings_policy():
    """What blocks a submission, and what is only advice."""
    ok_b, ok_a = _proxy_findings(_fake_info(150, 150), 72, needs_voms=True)
    assert ok_b == [] and ok_a == []

    short_b, _ = _proxy_findings(_fake_info(10, 10), 72, needs_voms=False)
    assert short_b and "10.0 h left" in short_b[0]
    assert "-valid 192:00" in short_b[0]

    expired_b, _ = _proxy_findings(_fake_info(0, 0), 72, needs_voms=False)
    assert "expired" in expired_b[0]

    # The proxy outlives its VOMS attributes: fatal only for premix reads.
    b, a = _proxy_findings(_fake_info(150, 5), 72, needs_voms=True)
    assert b and "VOMS attributes" in b[0]
    b, a = _proxy_findings(_fake_info(150, 5), 72, needs_voms=False)
    assert not b and a and "VOMS attributes" in a[0]

    # A plain grid proxy, no AC at all.
    b, _ = _proxy_findings(_fake_info(150, None, vo=None), 72, needs_voms=True)
    assert b and "no VOMS attributes" in b[0]

    # Undeterminable lifetime never blocks.
    info = _fake_info(None, tool=None)
    b, a = _proxy_findings(info, 72, needs_voms=True)
    assert not b and "Could not determine" in a[0]

    # Missing file blocks.
    info = dict(_fake_info(None, tool=None), readable=False)
    b, _ = _proxy_findings(info, 72, needs_voms=False)
    assert b and "does not exist" in b[0]
    print("[OK] test_proxy_findings_policy")


def test_tool_refuses_submit_on_short_proxy(tmp_path: Path):
    """
    submit=True with a proxy shorter than the production is refused before
    condor_submit runs; the files are still written. submit=False warns.
    """
    cfg = _write_cfg(tmp_path)
    calls = []
    orig_probe, orig_run = mod._probe_proxy, mod.subprocess.run
    mod._probe_proxy = lambda proxy, ssh=None, now=None: _fake_info(10, 10)
    class _Done:
        returncode = 0
        stdout = "2 job(s) submitted to cluster 55."
        stderr = ""
    mod.subprocess.run = lambda cmd, **kw: (calls.append(cmd), _Done())[1]
    try:
        tool = CMSSWJobSubmitTool(base_directory=str(tmp_path))
        kw = dict(cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
                  scram_arch="el8_amd64_gcc10", n_jobs=2,
                  proxy_path="/tmp/x509up_u1",
                  allow_nonshared_submit_dir=True)
        refused = tool.execute(submit=True, **kw)
        written = json.loads(tool.execute(**kw))
        lowered = tool.execute(submit=True, min_proxy_hours=8, **kw)
    finally:
        mod._probe_proxy, mod.subprocess.run = orig_probe, orig_run

    assert refused.startswith("Error: Grid proxy too short-lived")
    assert "10.0 h left" in refused and "nothing was submitted" in refused
    assert (tmp_path / "condor_jobs" / "submit.jdl").is_file()
    assert written["submitted"] is False
    assert written["proxy"]["hours_left"] == 10.0
    assert written["proxy"]["required_hours"] == 72.0
    assert any("10.0 h left" in w for w in written["warnings"])
    # With the requirement lowered below 10 h, condor_submit is reached.
    assert json.loads(lowered)["cluster_id"] == "55"
    assert calls and calls[-1][0] == "condor_submit"
    print("[OK] test_tool_refuses_submit_on_short_proxy")


def test_tool_proxy_requirement_follows_wall_time(tmp_path: Path):
    """A 96 h wall-time limit needs more than the 72 h default."""
    cfg = _write_cfg(tmp_path)
    orig = mod._probe_proxy
    mod._probe_proxy = lambda proxy, ssh=None, now=None: _fake_info(100, 100)
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", proxy_path="/tmp/x509up_u1",
            max_wall_time_mins=96 * 60, allow_nonshared_submit_dir=True))
    finally:
        mod._probe_proxy = orig
    assert r["proxy"]["required_hours"] == 120.0
    assert any("100.0 h left" in w for w in r["warnings"])
    print("[OK] test_tool_proxy_requirement_follows_wall_time")


def test_tool_premix_needs_voms(tmp_path: Path):
    """A cfg with mixData makes a lapsed VOMS AC fatal on submit."""
    cfg = _write_cfg(tmp_path, CFG_CLEAN + "process.mixData = cms.EDProducer('X')\n")
    orig = mod._probe_proxy
    mod._probe_proxy = lambda proxy, ssh=None, now=None: _fake_info(150, 2)
    try:
        r = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", proxy_path="/tmp/x509up_u1",
            submit=True, allow_nonshared_submit_dir=True)
    finally:
        mod._probe_proxy = orig
    assert r.startswith("Error:") and "VOMS attributes" in r
    print("[OK] test_tool_premix_needs_voms")


def test_tool_remote_proxy_probed_only_on_submit(tmp_path: Path):
    """Writing files for a remote host must not open an ssh connection."""
    cfg = _write_cfg(tmp_path)
    probed = []
    orig = mod._probe_proxy
    mod._probe_proxy = lambda proxy, ssh=None, now=None: (
        probed.append(ssh), _fake_info(150, 150))[1]
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", proxy_path="/home/u/x509up",
            remote_host="u@login.example.org", allow_nonshared_submit_dir=True))
    finally:
        mod._probe_proxy = orig
    assert probed == [] and "proxy" not in r
    print("[OK] test_tool_remote_proxy_probed_only_on_submit")


def test_tool_anchors_relative_proxy_path(tmp_path: Path):
    """
    A proxy under base_directory arrives relative (sandbox path rewriting).
    Both the probe and the JDL's x509userproxy must see it absolute, since
    condor_submit runs in job_dir, not base_directory.
    """
    cfg = _write_cfg(tmp_path)
    (tmp_path / "x509up").write_text("not a real proxy\n")
    probed = []
    orig = mod._probe_proxy
    mod._probe_proxy = lambda proxy, ssh=None, now=None: (
        probed.append(proxy), _fake_info(150, 150))[1]
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8",
            scram_arch="el8_amd64_gcc10", proxy_path="x509up",
            allow_nonshared_submit_dir=True))
    finally:
        mod._probe_proxy = orig
    want = str(tmp_path / "x509up")
    assert probed == [want]
    assert f"x509userproxy           = {want}" in Path(
        r["written"]["jdl"]).read_text()
    print("[OK] test_tool_anchors_relative_proxy_path")


def test_cfg_inputs_and_outputs_are_read():
    """The real cfgs: the source's file: input, the output modules' files."""
    assert mod._cfg_local_inputs((FIXTURES / "chain_MiniAOD_cfg.py").read_text()) == ["chain_AOD.root"]
    assert mod._cfg_outputs((FIXTURES / "chain_NanoAOD_cfg.py").read_text()) == ["chain_NanoAOD.root"]
    assert mod._cfg_outputs((FIXTURES / "chain_AOD_cfg.py").read_text()) == ["chain_AOD.root"]
    # Pileup is not an input; absolute and dbs inputs are left to other checks.
    mix = ("process.source = cms.Source(\"PoolSource\",\n    fileNames = cms.untracked."
           "vstring('file:/abs/in.root', 'dbs:/X/Y/Z'),\n)\n"
           "process.mixData.input.fileNames = cms.untracked.vstring(['file:pu.root'])\n")
    assert mod._cfg_local_inputs(mix) == []
    assert mod._cfg_local_inputs(CFG_CLEAN) == [] and mod._cfg_outputs(CFG_CLEAN) == []
    print("[OK] test_cfg_inputs_and_outputs_are_read")


def test_cfg_reading_a_file_the_job_lacks_is_refused(tmp_path: Path):
    """
    Seen at LPC (2026-12-24): MiniAOD and NanoAOD as their own cluster, after
    a GS-to-AOD cluster: each job started without the AOD, failed and was
    held. Refused before anything is written, pointing at steps.
    """
    import shutil
    for f in ("chain_MiniAOD_cfg.py", "chain_NanoAOD_cfg.py"):
        shutil.copy(FIXTURES / f, tmp_path / f)
    args = dict(cfg_files=["chain_MiniAOD_cfg.py", "chain_NanoAOD_cfg.py"],
                cmssw_release="CMSSW_13_0_13", scram_arch="el8_amd64_gcc11",
                n_jobs=40, job_dir="job_full_13", allow_nonshared_submit_dir=True)
    out = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(**args)
    assert out.startswith("Error") and "will not have" in out, out
    assert "chain_MiniAOD_cfg.py reads file:chain_AOD.root" in out
    assert "steps=" in out and "Nothing was written" in out
    assert not (tmp_path / "job_full_13").exists()
    # Given the file, the job can run; NanoAOD's output is the default.
    (tmp_path / "chain_AOD.root").write_text("")
    r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        transfer_input_files=["chain_AOD.root"], **args))
    assert r["status"] == "ok", r
    jdl = (tmp_path / "job_full_13" / "submit.jdl").read_text()
    assert "transfer_output_files   = chain_NanoAOD_$(Process).root" in jdl
    print("[OK] test_cfg_reading_a_file_the_job_lacks_is_refused")


def test_output_files_are_the_cfgs_own(tmp_path: Path):
    """
    Seen at LPC (2026-12-24): a test job with the default step1.root and a
    production asking for chain_NanoAOD.root from cfgs that stop at AOD; every
    job ran to the end and was held at output transfer. The default is now the
    last cfg's output, and a name no cfg writes is refused.
    """
    import shutil
    (tmp_path / "chain_GS_cfg.py").write_text(_stub_cfg(None, "chain_GS.root"))
    (tmp_path / "chain_DR_cfg.py").write_text(_stub_cfg("chain_GS.root", "chain_DR.root"))
    shutil.copy(FIXTURES / "chain_AOD_cfg.py", tmp_path / "chain_AOD_cfg.py")
    args = dict(cfg_files=["chain_GS_cfg.py", "chain_DR_cfg.py", "chain_AOD_cfg.py"],
                cmssw_release="CMSSW_12_4_11_patch3", scram_arch="el8_amd64_gcc10",
                allow_nonshared_submit_dir=True)
    out = CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        output_files=["chain_NanoAOD.root"], n_jobs=40, job_dir="job_full_12", **args)
    assert out.startswith("Error") and "no cfg writes" in out, out
    assert "chain_GS.root, chain_DR.root, chain_AOD.root" in out and "steps=" in out
    assert not (tmp_path / "job_full_12").exists()
    r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        test_events=10, job_dir="job_test", **args))
    assert r["status"] == "ok" and "warnings" not in r or not any(
        "step1.root" in w for w in r["warnings"]), r
    jdl = (tmp_path / "job_test" / "test" / "submit.jdl").read_text()
    assert "transfer_output_files   = chain_AOD.root\n" in jdl, jdl
    # An intermediate may be asked for too.
    r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        output_files=["chain_DR.root", "chain_AOD.root"], job_dir="j2", **args))
    assert r["status"] == "ok", r
    # No output module to read: step1.root, with a warning saying so.
    cfg = _write_cfg(tmp_path)
    r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
        cfg_file=str(cfg), cmssw_release="CMSSW_12_4_8", scram_arch="el8_amd64_gcc10",
        job_dir="j3", allow_nonshared_submit_dir=True))
    assert any("defaults to step1.root" in w for w in r["warnings"]), r
    print("[OK] test_output_files_are_the_cfgs_own")


def test_hand_submitted_jobs_run_nothing(tmp_path: Path):
    """
    Seen at LPC (2026-12-24): files written with submit=False were submitted
    with condor_submit by hand, unrecorded. The job now takes the record with
    it and runs only if the record names its cluster.
    """
    (tmp_path / "gs_cfg.py").write_text(_stub_cfg(None, "gs.root"))
    (tmp_path / "nano_cfg.py").write_text(_stub_cfg("gs.root", "nano.root"))
    single = dict(cfg_file="gs_cfg.py", cmssw_release="CMSSW_12_4_8",
                  scram_arch="el8_amd64_gcc10")
    chain = dict(steps=[{"cfg": "gs_cfg.py", "cmssw_release": "CMSSW_A",
                         "scram_arch": "el8_amd64_gcc10"},
                        {"cfg": "nano_cfg.py", "cmssw_release": "CMSSW_B",
                         "scram_arch": "el8_amd64_gcc11", "input": "gs.root"}])
    for name, how in (("single", single), ("chain", chain)):
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            job_dir=name, allow_nonshared_submit_dir=True, **how))
        assert "submit_command" not in r and "Do not run condor_submit" in r["next_step"]
        jd = tmp_path / name
        jdl = (jd / "submit.jdl").read_text()
        assert "arguments               = $(Process) $(Cluster)" in jdl
        assert str(jd / mod.SUBMISSION_RECORD) in jdl
        rec = jd / mod.SUBMISSION_RECORD

        def run(*argv):
            done = subprocess.run(["bash", "run_cmssw.sh", *argv], cwd=jd,
                                  capture_output=True, text=True,
                                  env=dict(os.environ, PATH="/usr/bin:/bin"))
            return done.returncode, done.stderr
        rc, err = run("0", "77")                       # no record: by hand
        assert rc == mod._NOT_SUBMITTED_RC and "not submitted by" in err, (name, rc, err)
        mod._write_record(str(rec), {"state": "submitted", "cluster_id": "76"})
        rc, err = run("0", "77")                       # another cluster's record
        assert rc == mod._NOT_SUBMITTED_RC and "cluster 76" in err, (name, rc, err)
        mod._write_record(str(rec), {"state": "submitted", "cluster_id": "77"})
        rc, err = run("0", "77")                       # its own: past the guard
        assert rc != mod._NOT_SUBMITTED_RC, (name, rc, err)
        mod._write_record(str(rec), {"state": "submitting", "cluster_id": None})
        rc, err = run("0", "77")                       # id not reported yet: runs
        assert rc != mod._NOT_SUBMITTED_RC, (name, rc, err)
        rec.unlink()
    print("[OK] test_hand_submitted_jobs_run_nothing")


def test_schedd_is_recorded_and_found_again(tmp_path: Path):
    """
    Seen at LPC (2026-12-24): the agent passed the worker node from RemoteHost
    as schedd_name; condor_q said "All queues are empty" and the tool crashed
    on it. The schedd condor_submit names is now recorded, found from the
    cluster id alone, and preferred over a wrong one.
    """
    calls = []

    class _P:
        def __init__(self, out="", rc=0):
            self.stdout, self.stderr, self.returncode = out, "", rc

    def fake(cmd, **kw):
        calls.append(list(cmd))
        if cmd[0] == "condor_submit":
            return _P("Querying the CMS LPC pool and trying to find an available schedd...\n\n"
                      "Attempting to submit jobs to lpcschedd6.fnal.gov\n"
                      "Submitting job(s).\n1 job(s) submitted to cluster 4242.\n")
        if cmd[0] == "condor_q":
            if "-name" in cmd and cmd[cmd.index("-name") + 1] != "lpcschedd6.fnal.gov":
                return _P("All queues are empty\n")
            return _P("0 5 1700000000 Transfer output files failure\n")
        return _P()

    (tmp_path / "gs_cfg.py").write_text(_stub_cfg(None, "gs.root"))
    saved = os.environ.pop("X509_USER_PROXY", None)
    original = mod.subprocess.run
    mod.subprocess.run = fake
    try:
        r = json.loads(CMSSWJobSubmitTool(base_directory=str(tmp_path)).execute(
            cfg_file="gs_cfg.py", cmssw_release="CMSSW_12_4_8", scram_arch="el8_amd64_gcc10",
            job_dir="jobs", submit=True, allow_nonshared_submit_dir=True))
        assert r["cluster_id"] == "4242" and r["schedd_name"] == "lpcschedd6.fnal.gov", r
        rec = json.loads((tmp_path / "jobs" / mod.SUBMISSION_RECORD).read_text())
        assert rec["schedd_name"] == "lpcschedd6.fnal.gov"
        assert "CondorJobStatusTool(job_dir=" in r["next_step"]

        calls.clear()                                   # the cluster id alone
        s = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="4242"))
        assert s["job_dir"] == "jobs" and s["schedd_name"] == "lpcschedd6.fnal.gov", s
        q = [c for c in calls if c[0] == "condor_q"][0]
        assert q[q.index("-name") + 1] == "lpcschedd6.fnal.gov", q
        assert s["counts"] == {"held": 1}, s

        s = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="4242", schedd_name="cmswn2204.fnal.gov"))
        assert s["counts"] == {"held": 1}, s            # the record's schedd was used
        assert any("cmswn2204.fnal.gov is not the schedd" in w for w in s["warnings"]), s

        # A cluster nothing records, on a worker name: no crash, and why.
        s = json.loads(CondorJobStatusTool(base_directory=str(tmp_path)).execute(
            cluster_id="999", schedd_name="cmswn2204.fnal.gov"))
        assert s["counts"] == {} and s["condor_q_said"] == "All queues are empty", s
        assert any("not the worker node" in w for w in s["warnings"]), s
    finally:
        mod.subprocess.run = original
        if saved is not None:
            os.environ["X509_USER_PROXY"] = saved
    print("[OK] test_schedd_is_recorded_and_found_again")


def main():
    simple_tests = [
        test_image_for_arch,
        test_check_submit_dir_rejects_node_local_paths,
        test_scan_unreachable_inputs,
        test_wrapper_seeds_are_per_job,
        test_wrapper_eos_stageout_and_threads,
        test_wrapper_local_mode_reuses_release,
        test_wrapper_runs_multiple_cfgs_in_order,
        test_job_patch_rewrites_gridpack_path,
        test_job_patch_sets_first_lumi_unconditionally,
        test_job_patch_gives_each_module_its_own_seed,
        test_job_patch_sets_events_and_adds_genxsec,
        test_genxsec_parse_and_combine,
        test_genxsec_combined_error_is_event_weighted,
        test_schedd_from_user_log,
        test_genxsec_without_filter_and_with_negative_weights,
        test_jdl_always_sets_transfer_output_files,
        test_parse_cluster_id,
        test_run_condor_cmd_retries_on_enoexec,
        test_chain_wrapper_uses_one_subshell_and_release_per_step,
        test_jdl_extra_classads_and_native_mode,
        test_probe_proxy_parses_voms_output,
        test_proxy_findings_policy,
    ]
    tmp_tests = [
        test_tool_defaults_to_condor,
        test_tool_accepts_cfg_files_list,
        test_tool_cfg_file_is_single_element_alias,
        test_tool_rejects_duplicate_cfg_basenames,
        test_tool_scans_every_cfg_for_unreachable_paths,
        test_single_job_keeps_cmsrun_filenames,
        test_tool_local_mode_writes_no_jdl,
        test_tool_warns_about_unreachable_gridpack,
        test_tool_rejects_bad_inputs,
        test_tool_rejects_node_local_job_dir,
        test_lhe_gridpack_is_found_for_transfer,
        test_tool_transfers_the_lhe_gridpack,
        test_tool_anchors_relative_transfer_inputs,
        test_chain_wrapper_stages_out_to_eos,
        test_status_tool_adds_up_genxsec,
        test_status_tool_says_when_the_cross_section_is_partial,
        test_status_tool_reads_the_job_log,
        test_tool_events_and_one_job_test,
        test_tool_submits_when_asked,
        test_tool_one_cluster_per_job_dir_and_no_repeated_seeds,
        test_status_tool_reads_the_cluster_from_job_dir,
        test_tool_reports_missing_condor_binary,
        test_status_tool_parses_condor_q,
        test_status_tool_wait_fits_the_call_budget,
        test_status_tool_empty_queue_explains_schedd,
        test_status_tool_tails_error_logs,
        test_status_tool_wait_polls_until_queue_empty,
        test_status_tool_wait_gives_up_at_deadline,
        test_status_tool_failed_job_is_reported,
        test_status_tool_remote_and_live_tail,
        test_status_tool_tails_share_one_budget,
        test_status_tool_tail_reasons_are_reported,
        test_status_tool_takes_schedd_from_the_job_log,
        test_status_tool_reports_a_refused_history_and_tail,
        test_generated_wrapper_is_valid_bash,
        test_chain_wrapper_is_valid_bash_and_python,
        test_premix_patch_picks_distinct_files_per_job,
        test_tool_chain_mode_writes_one_job,
        test_tool_chain_mode_transfers_gridpack_and_keeps_asked_outputs,
        test_tool_chain_rejects_mixed_os_and_conflicts,
        test_remote_submit_rsyncs_flat_and_exports_proxy,
        test_probe_proxy_openssl_fallback,
        test_tool_refuses_submit_on_short_proxy,
        test_tool_proxy_requirement_follows_wall_time,
        test_tool_premix_needs_voms,
        test_tool_remote_proxy_probed_only_on_submit,
        test_tool_anchors_relative_proxy_path,
        test_remote_dir_is_one_per_job_dir_and_recorded,
        test_remote_dir_of_another_submission_is_refused,
        test_remote_dir_own_claim_is_accepted,
        test_remote_dir_unchecked_is_refused_before_writing,
        test_status_tool_fetches_remote_logs_from_record,
        test_status_tool_remote_log_copy_failures,
        test_cfg_reading_a_file_the_job_lacks_is_refused,
        test_output_files_are_the_cfgs_own,
        test_hand_submitted_jobs_run_nothing,
        test_schedd_is_recorded_and_found_again,
    ]

    print("=" * 70)
    print("  CMSSW/HTCondor tool test suite")
    print("=" * 70)

    simple_tests = list(simple_tests) + [test_cfg_inputs_and_outputs_are_read]
    all_passed = True
    for test in simple_tests:
        try:
            test()
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")
            all_passed = False

    for test in tmp_tests:
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                test(Path(tmp_dir))
            except Exception as e:
                print(f"[FAIL] {test.__name__}: {e}")
                all_passed = False

    print("=" * 70)
    print("Test suite completed successfully! [OK]" if all_passed
          else "Test suite completed with failures! [FAIL]")
    print("=" * 70)
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
