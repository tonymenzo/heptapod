#!/usr/bin/env python3
"""
# test_mcm_chain.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for MCMChainTool and its parsing/chain-walking helpers.

Fixtures under tests/fixtures/ are real get_setup responses fetched from
McM's public REST API for the TTto2L2Nu_HT-500_NJet-7 central chain (GEN-SIM
-> DIGI-RECO -> MiniAOD -> NanoAODv12), captured 2026-08-12. No network
access is required to run these tests -- everything McM/DAS-facing is
substituted with fixture text or a fake resolver.

Run with:
    python test_mcm_chain.py
"""

import sys
import json
from pathlib import Path

# Path setup
SCRIPT_PATH = Path(__file__).resolve()
CENTRAL_PROD_DIR = SCRIPT_PATH.parent           # .../heptapod/tools/central_production
TOOLS_DIR = CENTRAL_PROD_DIR.parent             # .../heptapod/tools
REPO_ROOT = TOOLS_DIR.parent                    # .../heptapod
sys.path.insert(0, str(REPO_ROOT))

from tools.central_production.mcm_chain import (
    MCMChainTool,
    _parse_mcm_setup_script,
    _resolve_parent_prepid,
    _walk_and_parse_chain,
)

FIXTURES = CENTRAL_PROD_DIR / "tests" / "fixtures"

GENSIM_PREPID = "TOP-Run3Summer22EEwmLHEGS-00001"
DRPREMIX_PREPID = "TOP-Run3Summer22EEDRPremix-00001"
MINI_PREPID = "TOP-Run3Summer22EEMiniAODv4-00001"
NANO_PREPID = "TOP-Run3Summer22EENanoAODv12-00001"

# The dbs: dataset strings actually embedded in the mini/nano fixtures'
# --filein flags (verified against live McM 2026-08-12).
MINI_INPUT_DATASET = (
    "/TTto2L2Nu_HT-500_NJet-7_TuneCP5_13p6TeV_powheg-pythia8/"
    "Run3Summer22EEDRPremix-124X_mcRun3_2022_realistic_postEE_v1-v2/AODSIM"
)
NANO_INPUT_DATASET = (
    "/TTto2L2Nu_HT-500_NJet-7_TuneCP5_13p6TeV_powheg-pythia8/"
    "Run3Summer22EEMiniAODv4-130X_mcRun3_2022_realistic_postEE_v6-v1/MINIAODSIM"
)


def _read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def test_parse_gensim_fragment_step():
    """GEN-SIM: one cmsDriver call, positional fragment arg, no --filein."""
    text = _read_fixture("gensim_setup.sh")
    parsed = _parse_mcm_setup_script(text, GENSIM_PREPID)

    assert parsed["parse_status"] == "ok"
    assert parsed["cmssw_release"] == "CMSSW_12_4_11_patch3"
    assert parsed["scram_arch"] == "el8_amd64_gcc10"
    assert len(parsed["steps"]) == 1

    step = parsed["steps"][0]
    assert step["needs_fragment"] is True
    assert step["fragment_path"] == (
        "Configuration/GenProduction/python/"
        f"{GENSIM_PREPID}-fragment.py"
    )
    assert step["step"] == "LHE,GEN,SIM"
    assert step["conditions"] == "124X_mcRun3_2022_realistic_postEE_v1"
    assert step["filein"] is None
    assert step["requires_grid_proxy"] is False
    print("[OK] test_parse_gensim_fragment_step")


def test_parse_drpremix_two_commands():
    """DIGI-RECO: two cmsDriver calls sharing one prepid (SKILL.md Section 2)."""
    text = _read_fixture("drpremix_setup.sh")
    parsed = _parse_mcm_setup_script(text, DRPREMIX_PREPID)

    assert parsed["parse_status"] == "ok"
    assert len(parsed["steps"]) == 2, "DIGI-RECO must expand into 2 cmsDriver commands"

    digi_step, reco_step = parsed["steps"]

    assert digi_step["step"] == "DIGI,DATAMIX,L1,DIGI2RAW,HLT:2022v14"
    assert digi_step["filein"] == f"file:{GENSIM_PREPID}.root"
    assert digi_step["requires_grid_proxy"] is True, "DIGI step has --pileup_input"
    assert digi_step["pileup_input"] is not None
    assert digi_step["needs_fragment"] is False

    assert reco_step["step"] == "RAW2DIGI,L1Reco,RECO,RECOSIM"
    assert reco_step["filein"] == f"file:{DRPREMIX_PREPID}_0.root"
    assert reco_step["requires_grid_proxy"] is False
    print("[OK] test_parse_drpremix_two_commands")


def test_parse_mini_and_nano_dbs_filein():
    """MiniAOD/NanoAOD: single cmsDriver call, dbs: filein pointing upstream."""
    mini = _parse_mcm_setup_script(_read_fixture("mini_setup.sh"), MINI_PREPID)
    nano = _parse_mcm_setup_script(_read_fixture("nano_setup.sh"), NANO_PREPID)

    assert len(mini["steps"]) == 1
    assert mini["steps"][0]["filein"] == f"dbs:{MINI_INPUT_DATASET}"
    assert mini["steps"][0]["step"] == "PAT"
    assert mini["cmssw_release"] == "CMSSW_13_0_13"

    assert len(nano["steps"]) == 1
    assert nano["steps"][0]["filein"] == f"dbs:{NANO_INPUT_DATASET}"
    assert nano["steps"][0]["step"] == "NANO"
    print("[OK] test_parse_mini_and_nano_dbs_filein")


def test_resolve_parent_prepid_no_filein_is_root():
    parent, warning = _resolve_parent_prepid(None)
    assert parent is None and warning is None
    print("[OK] test_resolve_parent_prepid_no_filein_is_root")


def test_resolve_parent_prepid_local_file():
    # Bare "<PREPID>.root" (GEN-SIM's own output referenced by DIGI-RECO).
    parent, warning = _resolve_parent_prepid(f"file:{GENSIM_PREPID}.root")
    assert parent == GENSIM_PREPID and warning is None

    # "<PREPID>_<N>.root" (RECO command reading DIGI's local output within
    # the same request) -- the trailing "_0" chain-index suffix must be
    # stripped without corrupting the prepid's own hyphenated "-00001".
    parent, warning = _resolve_parent_prepid(f"file:{DRPREMIX_PREPID}_0.root")
    assert parent == DRPREMIX_PREPID and warning is None
    print("[OK] test_resolve_parent_prepid_local_file")


def test_resolve_parent_prepid_dbs():
    calls = []

    def fake_dasgoclient(dataset):
        calls.append(dataset)
        return MINI_PREPID if dataset == MINI_INPUT_DATASET else None

    parent, warning = _resolve_parent_prepid(
        f"dbs:{MINI_INPUT_DATASET}", dasgoclient_fn=fake_dasgoclient
    )
    assert parent == MINI_PREPID and warning is None
    assert calls == [MINI_INPUT_DATASET]

    # Unresolvable dbs: dataset -> stop with a warning, not an exception.
    parent, warning = _resolve_parent_prepid(
        "dbs:/Neutrino_E-10_gun/Run3Summer21PrePremix-.../PREMIX",
        dasgoclient_fn=lambda dataset: None,
    )
    assert parent is None and warning is not None
    print("[OK] test_resolve_parent_prepid_dbs")


def test_walk_and_parse_full_chain():
    """
    End-to-end: starting from the terminal NanoAOD prepid, the walk must
    reconstruct the exact real chain root-first: gensim, drpremix, mini,
    nano -- with 1 + 2 + 1 + 1 = 5 total parsed cmsDriver steps.

    get_setup and dasgoclient are both faked (dict/mapping lookups against
    the four real fixtures) so this needs no network access.
    """
    setup_texts = {
        GENSIM_PREPID: _read_fixture("gensim_setup.sh"),
        DRPREMIX_PREPID: _read_fixture("drpremix_setup.sh"),
        MINI_PREPID: _read_fixture("mini_setup.sh"),
        NANO_PREPID: _read_fixture("nano_setup.sh"),
    }
    # Each dataset resolves to the prepid of the request that *produced* it
    # (not the request that *consumes* it): mini's filein names the AODSIM
    # dataset DRPremix produced; nano's filein names the MINIAODSIM dataset
    # MiniAOD produced.
    dataset_to_prepid = {
        MINI_INPUT_DATASET: DRPREMIX_PREPID,
        NANO_INPUT_DATASET: MINI_PREPID,
    }

    def fake_get_setup(prepid):
        return setup_texts[prepid]

    def fake_resolve_parent(filein):
        return _resolve_parent_prepid(
            filein, dasgoclient_fn=lambda ds: dataset_to_prepid.get(ds)
        )

    chain, warnings = _walk_and_parse_chain(
        NANO_PREPID, get_setup_fn=fake_get_setup, resolve_parent_fn=fake_resolve_parent
    )

    prepids_in_order = [prepid for prepid, _ in chain]
    assert prepids_in_order == [GENSIM_PREPID, DRPREMIX_PREPID, MINI_PREPID, NANO_PREPID], (
        f"Unexpected chain order: {prepids_in_order}"
    )
    assert warnings == [], f"Unexpected warnings on a fully-resolvable chain: {warnings}"

    total_steps = sum(len(parsed["steps"]) for _, parsed in chain)
    assert total_steps == 5, f"Expected 1+2+1+1=5 steps total, got {total_steps}"
    print("[OK] test_walk_and_parse_full_chain")


def test_walk_and_parse_stops_on_unresolvable_parent():
    """A dbs: filein DAS can't resolve should stop the walk with a warning,
    not raise -- the caller still gets everything found so far."""
    setup_texts = {NANO_PREPID: _read_fixture("nano_setup.sh")}

    def fake_get_setup(prepid):
        return setup_texts[prepid]

    def fake_resolve_parent(filein):
        return _resolve_parent_prepid(filein, dasgoclient_fn=lambda ds: None)

    chain, warnings = _walk_and_parse_chain(
        NANO_PREPID, get_setup_fn=fake_get_setup, resolve_parent_fn=fake_resolve_parent
    )
    assert [p for p, _ in chain] == [NANO_PREPID]
    assert len(warnings) == 1 and NANO_PREPID in warnings[0]
    print("[OK] test_walk_and_parse_stops_on_unresolvable_parent")


def test_mcm_chain_tool_end_to_end(tmp_path):
    """Exercise the public Tool interface with mcm_chain's module-level
    network calls monkeypatched -- verifies the JSON envelope shape."""
    import tools.central_production.mcm_chain as mcm_chain_module

    setup_texts = {
        GENSIM_PREPID: _read_fixture("gensim_setup.sh"),
        DRPREMIX_PREPID: _read_fixture("drpremix_setup.sh"),
        MINI_PREPID: _read_fixture("mini_setup.sh"),
        NANO_PREPID: _read_fixture("nano_setup.sh"),
    }
    dataset_to_prepid = {
        "/TTto2L2Nu_HT-500_NJet-7_.../NANOAODSIM": NANO_PREPID,  # tool's own `dataset` input
        NANO_INPUT_DATASET: MINI_PREPID,      # nano's filein -> producer of that dataset
        MINI_INPUT_DATASET: DRPREMIX_PREPID,  # mini's filein -> producer of that dataset
    }

    original_get_setup = mcm_chain_module._mcm_get_setup
    original_dasgoclient = mcm_chain_module._dasgoclient_mcm_prepid
    original_produces = mcm_chain_module._mcm_produces_prepid
    mcm_chain_module._mcm_get_setup = lambda prepid, timeout=30.0: setup_texts[prepid]
    mcm_chain_module._dasgoclient_mcm_prepid = (
        lambda dataset, timeout=60.0: dataset_to_prepid.get(dataset)
    )
    # McM's produces lookup knows nothing here, so the DAS fallback is exercised.
    mcm_chain_module._mcm_produces_prepid = lambda dataset, timeout=30.0: None
    try:
        tool = MCMChainTool(base_directory=str(tmp_path))
        output = tool.execute(dataset="/TTto2L2Nu_HT-500_NJet-7_.../NANOAODSIM")
        result = json.loads(output)

        assert result["status"] == "ok"
        assert result["schema"] == "mcm-chain-1.0"
        assert result["chain_prepids"] == [
            GENSIM_PREPID, DRPREMIX_PREPID, MINI_PREPID, NANO_PREPID
        ]
        assert len(result["steps"]) == 5

        # The result is also a file, named for the request the walk started from,
        # and CMSDriverChainTool reads it by path: no steps copied by hand.
        assert result["chain_file"] == f"chains/{NANO_PREPID}.json"
        written = json.loads((tmp_path / result["chain_file"]).read_text())
        assert written == result
        from tools.central_production.cmsdriver_chain import CMSDriverChainTool
        cfgs = json.loads(CMSDriverChainTool(base_directory=str(tmp_path)).execute(
            chain_file=result["chain_file"], prefix="T", work_dir="w"))
        assert cfgs["status"] == "ok" and cfgs["n_steps"] == 5, cfgs

        r = json.loads(tool.execute(dataset="/TTto2L2Nu_HT-500_NJet-7_.../NANOAODSIM",
                                    output_path="mine/tt.json"))
        assert r["chain_file"] == "mine/tt.json" and (tmp_path / "mine/tt.json").is_file()

        # A bad output_path is refused before McM is asked.
        mcm_chain_module._mcm_get_setup = lambda prepid, timeout=30.0: 1 / 0
        for bad in ("../tt.json", "tt.txt"):
            r = json.loads(tool.execute(dataset="/TTto2L2Nu_HT-500_NJet-7_.../NANOAODSIM",
                                        output_path=bad))
            assert r["status"] == "error" and "output_path" in r["reason"], r

        # No dataset and no request_prepid -> a clean error, not a crash.
        tool2 = MCMChainTool(base_directory=str(tmp_path))
        error_result = json.loads(tool2.execute())
        assert error_result["status"] == "error"
        assert sorted(p.name for p in (tmp_path / "chains").iterdir()) == [f"{NANO_PREPID}.json"]
    finally:
        mcm_chain_module._mcm_get_setup = original_get_setup
        mcm_chain_module._dasgoclient_mcm_prepid = original_dasgoclient
        mcm_chain_module._mcm_produces_prepid = original_produces
    print("[OK] test_mcm_chain_tool_end_to_end")


# What dasgoclient printed on an LPC node, exit code 0, when DAS's McM service
# had no record for a dataset McM itself knows.
_DAS_JSONPARSER_FAILURE = (
    'jsonparser failure of DAS record={"das":{"expire":1797193553,"instance":"prod/global",'
    '"primary_key":"mcm.prepid","record":1,"services":["mcm:mcm4dataset"]},"mcm":[{"das":'
    '{"services":["das:NA"],"status":"ok"},"query":"mcm dataset=/X/Y/MINIAODSIM"}]}'
)


def test_dasgoclient_junk_output_is_not_a_prepid():
    """dasgoclient's DAS-side failure text must raise, not come back as a prepid."""
    import subprocess
    import tools.central_production.mcm_chain as m
    import tools.remote_exec as rx     # runs the command

    original_run = rx.subprocess.run
    rx.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0, stdout=_DAS_JSONPARSER_FAILURE + "\n", stderr="")
    try:
        try:
            m._dasgoclient_mcm_prepid("/X/Y/MINIAODSIM")
        except RuntimeError as e:
            assert "no McM prepid" in str(e) and "jsonparser failure" in str(e)
        else:
            raise AssertionError("junk dasgoclient output was accepted as a prepid")
        rx.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(
            a[0], 0, stdout=f"{MINI_PREPID}\n", stderr="")
        assert m._dasgoclient_mcm_prepid("/X/Y/MINIAODSIM") == MINI_PREPID
    finally:
        rx.subprocess.run = original_run
    print("[OK] test_dasgoclient_junk_output_is_not_a_prepid")


def test_dataset_lookup_prefers_mcm_then_das():
    import tools.central_production.mcm_chain as m

    def boom(msg):
        def f(dataset, timeout=0):
            raise RuntimeError(msg)
        return f

    original = (m._mcm_produces_prepid, m._dasgoclient_mcm_prepid)
    try:
        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = (
            lambda d, timeout=0: MINI_PREPID, boom("DAS down"))
        assert m._dataset_mcm_prepid("/X/Y/MINIAODSIM") == MINI_PREPID

        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = (
            lambda d, timeout=0: None, lambda d, timeout=0: DRPREMIX_PREPID)
        assert m._dataset_mcm_prepid("/X/Y/AODSIM") == DRPREMIX_PREPID

        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = (
            lambda d, timeout=0: None, lambda d, timeout=0: None)
        assert m._dataset_mcm_prepid("/X/Y/AODSIM") is None

        # One lookup failed and the other found nothing: say why.
        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = (
            lambda d, timeout=0: None, boom("DAS down"))
        try:
            m._dataset_mcm_prepid("/X/Y/AODSIM")
        except RuntimeError as e:
            assert "DAS down" in str(e)
        else:
            raise AssertionError("a failed lookup was reported as 'no request'")

        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = (
            boom("McM unreachable"), boom("DAS down"))
        try:
            m._dataset_mcm_prepid("/X/Y/AODSIM")
        except RuntimeError as e:
            assert "McM unreachable" in str(e) and "DAS down" in str(e)
        else:
            raise AssertionError("both lookups failed but no error was raised")
    finally:
        m._mcm_produces_prepid, m._dasgoclient_mcm_prepid = original
    print("[OK] test_dataset_lookup_prefers_mcm_then_das")


def test_mcm_chain_tool_walks_past_broken_das(tmp_path):
    """The LPC failure: DAS's McM service returns junk for every dataset, but
    McM's requests/produces resolves each dbs: hop, so the full chain comes back."""
    import tools.central_production.mcm_chain as m

    setup_texts = {
        GENSIM_PREPID: _read_fixture("gensim_setup.sh"),
        DRPREMIX_PREPID: _read_fixture("drpremix_setup.sh"),
        MINI_PREPID: _read_fixture("mini_setup.sh"),
        NANO_PREPID: _read_fixture("nano_setup.sh"),
    }
    produces = {NANO_INPUT_DATASET: MINI_PREPID, MINI_INPUT_DATASET: DRPREMIX_PREPID}

    def broken_das(dataset, timeout=60.0):
        raise RuntimeError(f"dasgoclient returned no McM prepid: {_DAS_JSONPARSER_FAILURE[:60]}")

    original = (m._mcm_get_setup, m._dasgoclient_mcm_prepid, m._mcm_produces_prepid)
    m._mcm_get_setup = lambda prepid, timeout=30.0: setup_texts[prepid]
    m._dasgoclient_mcm_prepid = broken_das
    m._mcm_produces_prepid = lambda dataset, timeout=30.0: produces.get(dataset)
    try:
        result = json.loads(MCMChainTool(base_directory=str(tmp_path)).execute(
            request_prepid=NANO_PREPID))
        assert result["status"] == "ok", result
        assert result["chain_prepids"] == [GENSIM_PREPID, DRPREMIX_PREPID, MINI_PREPID, NANO_PREPID]
        assert "LHE" in result["steps"][0]["step"] or result["steps"][0]["filein"] is None
        assert not result.get("warnings"), result.get("warnings")

        # With both lookups failing, the walk stops with a warning naming DAS's reply.
        m._mcm_produces_prepid = lambda dataset, timeout=30.0: None
        result = json.loads(MCMChainTool(base_directory=str(tmp_path)).execute(
            request_prepid=NANO_PREPID))
        assert result["chain_prepids"] == [NANO_PREPID]
        assert any("jsonparser failure" in w for w in result["warnings"]), result["warnings"]
    finally:
        m._mcm_get_setup, m._dasgoclient_mcm_prepid, m._mcm_produces_prepid = original
    print("[OK] test_mcm_chain_tool_walks_past_broken_das")


def test_fragment_reads_lhe():
    from tools.central_production.mcm_chain import fragment_reads_lhe
    assert fragment_reads_lhe("x = cms.EDProducer('ExternalLHEProducer', args=cms.vstring())")
    assert fragment_reads_lhe('x = cms.EDProducer(\n    "ExternalLHEProducer",')
    assert not fragment_reads_lhe("# no ExternalLHEProducer: Pythia 8 alone\n"
                                  "generator = cms.EDFilter('Pythia8GeneratorFilter')")
    print("[OK] test_fragment_reads_lhe")


def test_run_period_picks_the_chain(tmp_path):
    """run_period + the fragment (or lhe) chooses the example request walked."""
    import tools.central_production.mcm_chain as m

    walked = []
    def fake_walk(prepid):
        walked.append(prepid)
        first = "LHE,GEN,SIM" if prepid.startswith("TOP-") else "GEN,SIM"
        return [(prepid, {"steps": [{"mcm_prepid": prepid, "step": first,
                                     "parse_status": "ok"}]})], []
    (tmp_path / "mg.py").write_text("g = cms.EDProducer('ExternalLHEProducer')\n")
    (tmp_path / "py8.py").write_text("generator = cms.EDFilter('Pythia8GeneratorFilter')\n")
    original = m._walk_and_parse_chain
    m._walk_and_parse_chain = fake_walk
    try:
        def run(**kw):
            out = MCMChainTool(base_directory=str(tmp_path)).execute(**kw)
            return json.loads(out)

        r = run(run_period="2022EE", fragment_path="mg.py")
        assert r["status"] == "ok", r
        assert (r["run_period"], r["campaign"], r["lhe"]) == ("2022EE", "Run3Summer22EE", True)
        assert walked[-1] == m.RUN_PERIODS["2022EE"]["lhe"]
        assert "warnings" not in r

        r = run(run_period="run3summer23bpix", fragment_path="py8.py")    # campaign name, any case
        assert (r["run_period"], r["lhe"]) == ("2023BPix", False)
        assert walked[-1] == m.RUN_PERIODS["2023BPix"]["gen"]

        r = run(run_period="2024", lhe=True)
        assert walked[-1] == m.RUN_PERIODS["2024"]["lhe"]

        for bad, words in (
            (dict(run_period="2024"), "give lhe"),
            (dict(run_period="2022EE", lhe=True, fragment_path="py8.py"), "has no"),
            (dict(run_period="2018", lhe=True), "Unknown run_period"),
            (dict(run_period="2022", lhe=True, request_prepid="X-Y-00001"), "exactly one"),
            (dict(run_period="2022", fragment_path="../outside.py"), "outside base_directory"),
            (dict(run_period="2022", fragment_path="missing.py"), "does not exist"),
        ):
            r = run(**bad)
            assert r["status"] == "error" and words in r["reason"], (bad, r)

        # A table entry whose chain is of the other type is reported, not trusted.
        saved = dict(m.RUN_PERIODS["2023"])
        m.RUN_PERIODS["2023"]["lhe"] = "BPH-Run3Summer23NanoAODv12-00001"
        try:
            r = run(run_period="2023", lhe=True)
            assert any("table needs updating" in w for w in r["warnings"]), r
        finally:
            m.RUN_PERIODS["2023"] = saved
    finally:
        m._walk_and_parse_chain = original
    print("[OK] test_run_period_picks_the_chain")


def test_cms_skills_are_not_gated_on_other_software():
    """The CMS guides must surface wherever their tools are served.

    toolbase shows a skill only when its `bundle:` is available. The CMS
    bundles need no configured path, so a skill naming a gated bundle (mg5,
    which needs mg5_path) would hide its guide on a CMS node that serves the
    tools it describes.
    """
    import yaml
    bundles = yaml.safe_load((REPO_ROOT / "toolkit.yaml").read_text())["bundles"]
    expected = {"cmssw": "gridpack", "central-production": "central_production",
                "condor": "condor", "cmsconnect": "condor"}
    for skill, bundle in expected.items():
        head = (REPO_ROOT / "skills" / skill / "SKILL.md").read_text().split("---")[1]
        declared = yaml.safe_load(head)["bundle"]
        assert declared == bundle, (skill, declared)
        assert declared in bundles, (skill, declared)
        assert not bundles[declared].get("requires"), (skill, bundles[declared]["requires"])
    print("[OK] test_cms_skills_are_not_gated_on_other_software")


def test_tool_remote_host_reaches_the_das_fallback(tmp_path):
    """remote_host reaches the DAS lookup, for the dataset and for parents."""
    import tools.central_production.mcm_chain as m

    das_calls = []

    def fake_das(dataset, timeout=60.0, **where):
        das_calls.append((dataset, where))
        return "TOP-Run3Summer22EENanoAODv12-00001"

    def fake_walk(prepid, resolve_parent_fn=None):
        # The walk asks for a dbs: parent once, through the tool's resolver.
        parent, _ = resolve_parent_fn("dbs:/A/B-v1/MINIAODSIM")
        return [(prepid, {"steps": [{"mcm_prepid": prepid, "step": "NANO",
                                     "parse_status": "ok"}]})], []

    saved = (m._dasgoclient_mcm_prepid, m._mcm_produces_prepid,
             m._walk_and_parse_chain)
    m._dasgoclient_mcm_prepid = fake_das
    m._mcm_produces_prepid = lambda dataset, timeout=30.0: None
    m._walk_and_parse_chain = fake_walk
    try:
        out = json.loads(MCMChainTool(base_directory=str(tmp_path)).execute(
            dataset="/X/Y-v1/NANOAODSIM", remote_host="lpc",
            proxy_path="/home/u/x509up"))
    finally:
        (m._dasgoclient_mcm_prepid, m._mcm_produces_prepid,
         m._walk_and_parse_chain) = saved
    assert out["status"] == "ok", out
    assert [d for d, _ in das_calls] == ["/X/Y-v1/NANOAODSIM", "/A/B-v1/MINIAODSIM"]
    for _, where in das_calls:
        assert where == {"remote_host": "lpc", "ssh_key": None,
                         "proxy": "/home/u/x509up"}, where
    print("[OK] test_tool_remote_host_reaches_the_das_fallback")


def main():
    import tempfile

    tests = [
        test_parse_gensim_fragment_step,
        test_parse_drpremix_two_commands,
        test_parse_mini_and_nano_dbs_filein,
        test_resolve_parent_prepid_no_filein_is_root,
        test_resolve_parent_prepid_local_file,
        test_resolve_parent_prepid_dbs,
        test_walk_and_parse_full_chain,
        test_walk_and_parse_stops_on_unresolvable_parent,
        test_dasgoclient_junk_output_is_not_a_prepid,
        test_dataset_lookup_prefers_mcm_then_das,
        test_fragment_reads_lhe,
        test_cms_skills_are_not_gated_on_other_software,
    ]

    print("=" * 70)
    print("  MCMChainTool test suite")
    print("=" * 70)

    all_passed = True
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")
            all_passed = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        for test in (test_mcm_chain_tool_end_to_end, test_mcm_chain_tool_walks_past_broken_das,
                     test_run_period_picks_the_chain,
                     test_tool_remote_host_reaches_the_das_fallback):
            sub = Path(tmp_dir) / test.__name__
            sub.mkdir()
            try:
                test(sub)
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
