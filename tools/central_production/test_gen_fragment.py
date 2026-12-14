#!/usr/bin/env python3
"""
# test_gen_fragment.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for GenFragmentTool. McM is replaced by a stand-in; no network.

Run with:
    python test_gen_fragment.py
"""

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import tools.central_production.gen_fragment as gf
from tools.central_production.gen_fragment import (
    FragmentError, GenFragmentTool, render_fragment)
from tools.central_production.mcm_chain import fragment_reads_lhe


def test_pythia_alone():
    text = render_fragment(["HardQCD:all = on", "PhaseSpace:pTHatMin = 50."])
    compile(text, "f", "exec")
    assert 'cms.EDFilter("Pythia8ConcurrentGeneratorFilter"' in text
    assert "MCTunesRun3ECM13p6TeV.PythiaCP5Settings_cfi" in text
    assert '"HardQCD:all = on"' in text and "comEnergy = cms.double(13600.0)" in text
    assert '"pythia8PSweightsSettings", "processParameters"' in text
    assert not fragment_reads_lhe(text)
    assert "ProductionFilterSequence = cms.Sequence(generator)" in text
    run2 = render_fragment(["Top:gg2ttbar = on"], com_energy_gev=13000.0, concurrent=False)
    assert "MCTunes2017.PythiaCP5Settings_cfi" in run2
    assert 'cms.EDFilter("Pythia8GeneratorFilter"' in run2
    print("[OK] test_pythia_alone")


def test_gridpack_plain_and_powheg():
    text = render_fragment(gridpack="/abs/gp.tar.xz")
    compile(text, "f", "exec")
    assert fragment_reads_lhe(text)
    assert 'args = cms.vstring("/abs/gp.tar.xz")' in text
    assert 'cms.EDFilter("Pythia8ConcurrentHadronizerFilter"' in text
    # no settings: no processParameters at all (an empty one crashes cmsRun)
    assert "processParameters" not in text
    pw = render_fragment(["POWHEG:nFinal = 2"], gridpack="/abs/pw.tar.xz", lhe_scheme="powheg")
    assert "Pythia8PowhegEmissionVetoSettings_cfi" in pw
    assert '"pythia8PowhegEmissionVetoSettings", "processParameters"' in pw
    for kw, words in ((dict(gridpack="/g", lhe_scheme="powheg"), "POWHEG:nFinal"),
                      (dict(gridpack="/g", lhe_scheme="mlm"), "MLM"),
                      (dict(), "needs pythia8_settings"),
                      (dict(settings=["A = 1"], com_energy_gev=7000.0), "no CP5 tune"),
                      (dict(settings=["A = 1"], filters="x = 1"), "ProductionFilterSequence")):
        try:
            render_fragment(**kw)
        except FragmentError as exc:
            assert words in str(exc) + exc.suggestion, (kw, str(exc))
        else:
            raise AssertionError(f"accepted {kw}")
    print("[OK] test_gridpack_plain_and_powheg")


def test_filters_replace_the_default_sequence():
    filt = ('mufilter = cms.EDFilter("MCParticlePairFilter", ParticleID1 = cms.untracked.vint32(13),\n'
            '    ParticleID2 = cms.untracked.vint32(13))\n'
            'ProductionFilterSequence = cms.Sequence(generator * mufilter)')
    text = render_fragment(["Charmonium:all = on"], filters=filt)
    compile(text, "f", "exec")
    assert text.count("ProductionFilterSequence") == 1
    assert "cms.Sequence(generator * mufilter)" in text
    print("[OK] test_filters_replace_the_default_sequence")


def test_tool_writes_and_fetches():
    official = ('import FWCore.ParameterSet.Config as cms\n'
                'externalLHEProducer = cms.EDProducer("ExternalLHEProducer", args = cms.vstring("/cvmfs/x.tar.xz"))\n'
                'generator = cms.EDFilter("Pythia8ConcurrentHadronizerFilter")\n')

    class _Resp:                       # as McM answers (observed 2026-12-14)
        def __init__(self, text, kind="text/plain"):
            self.text, self.headers = text, {"content-type": kind}
        def raise_for_status(self): pass

    answers = {"TOP-Run3Summer22EEwmLHEGS-00001": _Resp(official),
               "TOP-Run3Summer22EEwmLHEGS-09999": _Resp("<!doctype html><html><title>Exception",
                                                       "text/html; charset=utf-8"),
               "TOP-Run3Summer22EENanoAODv12-00001": _Resp("")}
    original = gf.requests.get
    gf.requests.get = lambda url, timeout=0: answers[url.rsplit("/", 1)[1]]
    try:
        with tempfile.TemporaryDirectory() as d:
            tool = GenFragmentTool(base_directory=d)
            r = json.loads(tool.execute(output_path="frag/qcd_cff.py",
                                        pythia8_settings=["HardQCD:all = on"]))
            assert r["status"] == "ok" and r["lhe"] is False
            assert r["generator"] == "Pythia8ConcurrentGeneratorFilter"
            assert (Path(d) / "frag/qcd_cff.py").read_text() == r["text"]

            r = json.loads(tool.execute(output_path="frag/gp_cff.py", gridpack="gp.tar.xz"))
            assert r["lhe"] is True
            assert json.dumps(str(Path(d) / "gp.tar.xz")) in r["text"]     # anchored, absolute
            assert any("does not exist" in w for w in r["warnings"])     # not here yet

            r = json.loads(tool.execute(output_path="frag/off_cff.py",
                                        mcm_prepid="TOP-Run3Summer22EEwmLHEGS-00001"))
            assert r["source"].startswith("McM") and r["text"] == official and r["lhe"] is True

            for kw, words in ((dict(mcm_prepid="TOP-Run3Summer22EEwmLHEGS-09999"), "has no request"),
                              (dict(mcm_prepid="TOP-Run3Summer22EENanoAODv12-00001"), "has no fragment"),
                              (dict(mcm_prepid="not-an-id"), "not a McM request id"),
                              (dict(mcm_prepid="TOP-Run3Summer22EEwmLHEGS-00001",
                                    pythia8_settings=["A = 1"]), "Conflicting"),
                              (dict(pythia8_settings=["A = 1"], output_path="../x.py"), "outside")):
                kw.setdefault("output_path", "frag/bad_cff.py")
                out = tool.execute(**kw)
                assert out.startswith("Error") and words in out, (kw, out[:300])
            assert not (Path(d) / "frag/bad_cff.py").exists()
    finally:
        gf.requests.get = original
    print("[OK] test_tool_writes_and_fetches")


def test_settings_checked_against_pythia():
    """Misspelt keys are refused with a suggestion; BSM ids pass with a gridpack."""
    with tempfile.TemporaryDirectory() as d:
        tool = GenFragmentTool(base_directory=d)
        out = tool.execute(output_path="f_cff.py",
                           pythia8_settings=["HardQCD:al = on", "PhaseSpace:pTHatMin = 50."])
        assert out.startswith("Error") and "HardQCD:al" in out and "HardQCD:all" in out, out[:400]
        assert not (Path(d) / "f_cff.py").exists()
        out = tool.execute(output_path="f_cff.py", pythia8_settings=["443:onMod = off"])
        assert out.startswith("Error") and "onmod" in out.lower(), out[:300]
        # Pythia names are case-insensitive: not a typo
        r = json.loads(tool.execute(output_path="f_cff.py",
                                    pythia8_settings=["HardQCD:all = on", "PhaseSpace:pTHatmin = 50."]))
        assert r["status"] == "ok" and r["settings_checked_against"].startswith("Pythia 8.")
        # a BSM particle id: an error for Pythia alone, a warning with a gridpack
        out = tool.execute(output_path="g_cff.py", pythia8_settings=["9000005:mayDecay = off"])
        assert out.startswith("Error") and "9000005" in out
        r = json.loads(tool.execute(output_path="g_cff.py", gridpack="/cvmfs/x/gp.tar.xz",
                                    pythia8_settings=["9000005:mayDecay = off"]))
        assert r["status"] == "ok" and any("9000005" in w for w in r["warnings"]), r
    print("[OK] test_settings_checked_against_pythia")


def main():
    tests = [test_pythia_alone, test_gridpack_plain_and_powheg,
             test_filters_replace_the_default_sequence, test_tool_writes_and_fetches,
             test_settings_checked_against_pythia]
    ok = True
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {t.__name__}: {type(e).__name__}: {e}")
            ok = False
    print("Test suite completed successfully! [OK]" if ok
          else "Test suite completed with failures! [FAIL]")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
