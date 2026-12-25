#!/usr/bin/env python3
"""
# test_pythia_only_chain.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A Pythia-only production (no gridpack) through the tools in the order a user
calls them: GenFragmentTool -> MCMChainTool(run_period) -> CMSDriverChainTool
-> CMSSWJobSubmitTool, each fed the previous tool's output.

McM is replaced by the get_setup scripts of the 2022EE GEN,SIM chain the tool
walks for run_period="2022EE", lhe=False (BPH-Run3Summer22EENanoAODv12-00001
and its ancestors), recorded from McM's public API on 2026-12-14 and not
edited. No network, no CMSSW, no HTCondor.

Run with:
    python test_pythia_only_chain.py
"""

import json
import sys
import tempfile
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import tools.central_production.mcm_chain as mcm
from tools.central_production.gen_fragment import GenFragmentTool
from tools.central_production.mcm_chain import MCMChainTool
from tools.central_production.cmsdriver_chain import CMSDriverChainTool
from tools.condor.cmssw_condor import CMSSWJobSubmitTool

FIXTURES = Path(__file__).resolve().parent / "tests" / "fixtures"
SETUPS = {
    "BPH-Run3Summer22EEGS-00114": "bph_gs_setup.sh",
    "BPH-Run3Summer22EEDRPremix-00134": "bph_drpremix_setup.sh",
    "BPH-Run3Summer22EEMiniAODv4-00001": "bph_mini_setup.sh",
    "BPH-Run3Summer22EENanoAODv12-00001": "bph_nano_setup.sh",
}
# The two dbs: inputs of the chain (MiniAOD and NanoAOD read a finished
# sample's datasets), as McM's requests/produces answers for them.
PRODUCED_BY = {
    "/BdToPsi2SK0s_Unbiased_TuneCP5_13p6TeV_pythia8-evtgen/"
    "Run3Summer22EEDRPremix-124X_mcRun3_2022_realistic_postEE_v1-v2/AODSIM":
        "BPH-Run3Summer22EEDRPremix-00134",
    "/BdToPsi2SK0s_Unbiased_TuneCP5_13p6TeV_pythia8-evtgen/"
    "Run3Summer22EEMiniAODv4-130X_mcRun3_2022_realistic_postEE_v6-v2/MINIAODSIM":
        "BPH-Run3Summer22EEMiniAODv4-00001",
}
DY_EE = ["WeakSingleBoson:ffbar2gmZ = on", "23:onMode = off", "23:onIfAny = 11",
         "PhaseSpace:mHatMin = 50."]


def _offline_mcm():
    """Swap McM's two lookups for the recorded answers; returns the restorer."""
    saved = (mcm._mcm_get_setup, mcm._dataset_mcm_prepid)
    mcm._mcm_get_setup = lambda prepid, timeout=30.0: (FIXTURES / SETUPS[prepid]).read_text()
    mcm._dataset_mcm_prepid = lambda dataset: PRODUCED_BY.get(dataset)

    def restore():
        mcm._mcm_get_setup, mcm._dataset_mcm_prepid = saved
    return restore


def test_pythia_only_chain(tmp_path: Path):
    W = str(tmp_path)

    # 1. The fragment: Pythia makes the events, so no ExternalLHEProducer.
    f = json.loads(GenFragmentTool(base_directory=W).execute(
        output_path="fragments/DYto2E_cff.py", pythia8_settings=DY_EE))
    assert f["status"] == "ok", f
    assert (f["lhe"], f["generator"]) == (False, "Pythia8ConcurrentGeneratorFilter")
    assert '"23:onIfAny = 11"' in f["text"]

    # 2. The period's chain, chosen by the fragment: GEN,SIM, not LHE,GEN,SIM.
    restore = _offline_mcm()
    try:
        c = json.loads(MCMChainTool(base_directory=W).execute(
            run_period="2022EE", fragment_path=f["fragment_path"]))
    finally:
        restore()
    assert c["status"] == "ok", c
    assert (c["lhe"], c["example_request"]) == (False, mcm.RUN_PERIODS["2022EE"]["gen"])
    steps = c["steps"]
    assert all(s["parse_status"] == "ok" for s in steps), steps
    assert [s["step"] for s in steps][0] == "GEN,SIM"
    assert [s["mcm_prepid"] for s in steps] == [
        "BPH-Run3Summer22EEGS-00114", "BPH-Run3Summer22EEDRPremix-00134",
        "BPH-Run3Summer22EEDRPremix-00134", "BPH-Run3Summer22EEMiniAODv4-00001",
        "BPH-Run3Summer22EENanoAODv12-00001"]
    assert steps[0]["cmssw_release"] == "CMSSW_12_4_14_patch3"

    # 3. The cmsDriver commands: our fragment in the GEN,SIM step, no LHE tier,
    #    and the per-job events on the generation step only.
    d = json.loads(CMSDriverChainTool(base_directory=W).execute(
        steps=steps, prefix="DYto2E", events=250, fragment_path=f["fragment_path"],
        work_dir="chain", eventcontent_overrides={"NanoAOD": "NANOAODSIM"},
        pileup="none"))
    assert d["status"] == "ok", d
    script = (tmp_path / "chain" / "make_cfgs.sh").read_text()
    gs = script.split("# step 1: GS", 1)[1].split("# step 2", 1)[0]
    assert "Configuration/GenProduction/python/DYto2E_cff.py" in gs
    assert "--step GEN,SIM" in gs and "-n 250" in gs
    assert "LHE" not in gs and "externalLHEProducer" not in gs
    assert "--pileup NoPileUp" in script and "--datamix" not in script
    assert [x["fileout"] for x in d["cfgs"]] == [
        "DYto2E_GS.root", "DYto2E_DR.root", "DYto2E_AOD.root",
        "DYto2E_MiniAOD.root", "DYto2E_NanoAOD.root"]
    # The upstream BPH datasets McM's MiniAOD/NanoAOD steps read are replaced
    # by our own files, never read.
    assert all("BdToPsi2SK0s" not in (x.get("filein") or "") for x in d["cfgs"])

    # 4. The condor cluster: one job runs the whole chain, with nothing to
    #    transfer (no gridpack), events_per_job set at run time.
    job_steps = []
    for x in d["cfgs"]:
        cfg = tmp_path / "chain" / x["cmssw_release"] / "src" / x["python_filename"]
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("import FWCore.ParameterSet.Config as cms\nprocess = cms.Process('X')\n")
        st = {"cfg": str(cfg), "cmssw_release": x["cmssw_release"],
              "scram_arch": x["scram_arch"], "output": x["fileout"]}
        if (x.get("filein") or "").startswith("file:"):
            st["input"] = x["filein"][len("file:"):]
        job_steps.append(st)
    j = json.loads(CMSSWJobSubmitTool(base_directory=W).execute(
        steps=job_steps, n_jobs=4, first_seed=1000, output_files=["DYto2E_NanoAOD.root"],
        events_per_job=250, job_dir="jobs/DYto2E", submit=False,
        allow_nonshared_submit_dir=True))
    assert j["status"] == "ok", j
    assert (j["seeds"], j["events_per_job"]) == ([1000, 1001, 1002, 1003], 250)
    jdl = Path(j["written"]["jdl"]).read_text()
    assert "tar.xz" not in jdl and "DYto2E_NanoAOD_$(Process).root" in jdl
    wrapper = Path(j["written"]["wrapper"]).read_text()
    assert wrapper.count("run_step CMSSW_") == 5
    print("[OK] test_pythia_only_chain")


def test_job_patch_on_a_pythia_only_step():
    """The generation step without an ExternalLHEProducer: events and GenXSec."""
    from tools.condor.test_cmssw_condor import _exec_job_patch

    class _Src:
        def type_(self):
            return "EmptySource"
    p = types.SimpleNamespace(source=_Src(), maxEvents=types.SimpleNamespace(input=50),
                              generator=object(), schedule=[])
    _exec_job_patch(p, {"HEPTAPOD_SEED": "1003", "HEPTAPOD_EVENTS": "250"})
    assert p.maxEvents.input == 250
    assert not hasattr(p, "externalLHEProducer")
    assert p.source.firstLuminosityBlock == 1003
    assert p.heptapodGenXSec.kind == "GenXSecAnalyzer"     # Pythia's cross section
    print("[OK] test_job_patch_on_a_pythia_only_step")


def main():
    ok = True
    for t in (test_pythia_only_chain, test_job_patch_on_a_pythia_only_step):
        try:
            if t is test_pythia_only_chain:
                with tempfile.TemporaryDirectory() as tmp:
                    t(Path(tmp))
            else:
                t()
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {t.__name__}: {type(e).__name__}: {e}")
            ok = False
    print("Test suite completed successfully! [OK]" if ok
          else "Test suite completed with failures! [FAIL]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
