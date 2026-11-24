"""
MadGraphFromRunCard reports the final (refine) results.

When the card's ``output``/``launch`` name an absolute process directory
outside data_dir, the tool must find the LHE file there and report the
refine summary (``Width : 3.006e-19 +- 2.841e-22``, 20000 events), not
the survey summary (``Width : 3.017e-19``, ``Nb of events : 0``) as
``lhe_file=null, note="nevents=0"``.

A fake mg5_aMC replays that log, so no MadGraph install is needed.
"""
import json
import os
import stat
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.mg5.mg5 import (  # noqa: E402
    MadGraphFromRunCardTool,
    _decay_chain_warnings,
    _parse_run_summary,
    _parse_width_from_log,
)

# Verbatim structure of results/work/mg_run/mg5_run.log in muon-gpt56-3
# (ANSI colour codes included, as MG5 writes them).
LOG = """\
Generating 20000 events with run name run_01
survey  run_01
INFO: Running Survey
  === Results Summary for run: run_01 tag: tag_1 ===

     Width :   3.017e-19 +- 3.406e-21 GeV
     Nb of events :  0

INFO: End survey
refine 20000
\x1b[1mINFO: Refine results to 20000 \x1b[0m
- Current estimate of cross-section: 3.017e-19 +- 3.4062e-21
INFO: finish refine
refine 20000 --treshold=0.9
No need for second refine due to stability of cross-section
INFO: Combining Events
  === Results Summary for run: run_01 tag: tag_1 ===

     Width :   3.006e-19 +- 2.841e-22 GeV
     Nb of events :  20000

store_events
INFO: Done
quit
INFO:
more information in {procdir}/index.html
quit
"""

FAKE_MG5 = textwrap.dedent('''\
    #!{python}
    import os, sys, gzip
    card = open(sys.argv[1]).read().split("\\n")
    proc = [l.split()[1] for l in card if l.startswith("output ")][0]
    proc = proc if os.path.isabs(proc) else os.path.join(os.getcwd(), proc)
    ev = os.path.join(proc, "Events", "run_01")
    os.makedirs(ev, exist_ok=True)
    if not os.environ.get("FAKE_MG5_NO_EVENTS"):
        with gzip.open(os.path.join(ev, "unweighted_events.lhe.gz"), "wt") as f:
            f.write("<LesHouchesEvents version=\\"3.0\\">\\n</LesHouchesEvents>\\n")
    sys.stdout.write(open(os.environ["FAKE_MG5_LOG"]).read().replace("{{procdir}}", proc))
''')


def _fake_mg5(tmp_path: Path) -> Path:
    root = tmp_path / "MG5_fake"
    (root / "bin").mkdir(parents=True)
    exe = root / "bin" / "mg5_aMC"
    exe.write_text(FAKE_MG5.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    logf = tmp_path / "replay.log"
    logf.write_text(LOG)
    os.environ["FAKE_MG5_LOG"] = str(logf)
    return root


def test_parse_run_summary_takes_final_block(tmp_path):
    log = tmp_path / "mg5_run.log"
    log.write_text(LOG.format(procdir="/x/y"))
    info = _parse_run_summary(str(log))
    assert info == {
        "width_gev": 3.006e-19,
        "width_gev_error": 2.841e-22,
        "nevents": 20000,
        "run_name": "run_01",
    }
    assert _parse_width_from_log(str(log)) == {"width_gev": 3.006e-19, "width_gev_error": 2.841e-22}


def test_parse_run_summary_cross_section(tmp_path):
    log = tmp_path / "mg5_run.log"
    log.write_text(
        "  === Results Summary for run: run_01 tag: tag_1 ===\n"
        "     Cross-section :   1.0e+02 +- 5.0e+00 pb\n     Nb of events :  0\n"
        "  === Results Summary for run: run_01 tag: tag_1 ===\n"
        "     Cross-section :   9.87e+01 +- 1.2e-01 pb\n     Nb of events :  10000\n"
    )
    info = _parse_run_summary(str(log))
    assert info["cross_section_pb"] == 98.7
    assert info["cross_section_pb_error"] == 0.12
    assert info["nevents"] == 10000


def test_tool_reports_refine_results_and_lhe_outside_data_dir(tmp_path):
    base = tmp_path / "workspace"
    (base / "cards").mkdir(parents=True)
    procdir = base / "results" / "work" / "mg5_mudecay"  # outside data_dir
    (base / "cards" / "mu_decay.mg5").write_text(
        "import model sm\n"
        "generate mu- > ve~ e- vm\n"
        f"output {procdir}\n"
        f"launch {procdir}\n"
        "set nevents 20000\n"
        "done\n"
    )
    tool = MadGraphFromRunCardTool(mg5_path=str(_fake_mg5(tmp_path)), base_directory=str(base))
    out = json.loads(tool.execute(data_dir="results/work/mg_run", command_card="cards/mu_decay.mg5"))

    assert out["status"] == "ok"
    assert out["lhe_file"] == "results/work/mg5_mudecay/Events/run_01/unweighted_events.lhe.gz"
    assert out["nevents"] == 20000
    assert out["width_gev"] == 3.006e-19
    assert out["width_gev_error"] == 2.841e-22
    assert "note" not in out

    manifest = json.loads((base / out["manifest_json"]).read_text())
    assert manifest["results"]["nevents"] == 20000
    assert manifest["outputs"]["lhe_path"] == out["lhe_file"]


def test_tool_relative_output_inside_data_dir_still_works(tmp_path):
    base = tmp_path / "workspace"
    (base / "cards").mkdir(parents=True)
    (base / "cards" / "c.mg5").write_text("generate mu- > ve~ e- vm\noutput proc\nlaunch proc\ndone\n")
    tool = MadGraphFromRunCardTool(mg5_path=str(_fake_mg5(tmp_path)), base_directory=str(base))
    out = json.loads(tool.execute(data_dir="run", command_card="cards/c.mg5"))
    assert out["lhe_file"] == "run/proc/Events/run_01/unweighted_events.lhe.gz"
    assert out["nevents"] == 20000


# The final summary of leptons-1 in dp-darkhiggs-codex-shake-3: 1 event of
# the 1500 asked for, which the tool used to report as status ok.
SHORT_LOG = """\
  === Results Summary for run: run_01 tag: tag_1 ===

     Cross-section :   8.446e+04 +- 6.999e+10 pb
     Nb of events :  {n}

INFO: Done
more information in {{procdir}}/index.html
quit
"""


def _short_run(tmp_path, n, card_nevents="set nevents 1500\n", **kwargs):
    base = tmp_path / "workspace"
    (base / "cards").mkdir(parents=True)
    (base / "cards" / "c.mg5").write_text(
        "generate e+ e- > mu+ mu-\noutput proc\nlaunch proc\n" + card_nevents + "done\n"
    )
    root = _fake_mg5(tmp_path)
    (tmp_path / "replay.log").write_text(SHORT_LOG.format(n=n))
    tool = MadGraphFromRunCardTool(mg5_path=str(root), base_directory=str(base))
    return base, tool.execute(data_dir="run", command_card="cards/c.mg5", **kwargs)


def test_tool_fails_a_run_that_stored_one_event_of_1500(tmp_path):
    base, out = _short_run(tmp_path, 1)
    assert out.startswith("Error: Too Few Events")
    assert "1 of the 1500 events" in out
    assert "run/proc/Events/run_01/unweighted_events.lhe.gz" in out
    manifest = json.loads((base / "run" / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["results"]["nevents"] == 1
    assert manifest["results"]["nevents_requested"] == 1500


def test_the_tools_nevents_is_the_request(tmp_path):
    # the tool's nevents replaces the card's 'set nevents'
    _, out = _short_run(tmp_path, 3, nevents=1500, card_nevents="set nevents 2\n")
    assert out.startswith("Error: Too Few Events")


def test_tool_warns_on_a_small_shortfall(tmp_path):
    _, out = _short_run(tmp_path, 1300)
    out = json.loads(out)
    assert out["status"] == "warning"
    assert out["nevents"] == 1300 and out["nevents_requested"] == 1500
    assert "1300 of the 1500" in out["warnings"][0]


def test_tool_accepts_a_full_run_and_one_without_a_request(tmp_path):
    _, out = _short_run(tmp_path, 1500)
    out = json.loads(out)
    assert out["status"] == "ok" and "warnings" not in out
    assert out["nevents_requested"] == 1500
    _, out = _short_run(tmp_path / "b", 1, card_nevents="")
    assert json.loads(out)["status"] == "ok"


# The survey of e+ e- > Ap hp with lpp1 = 3: the positron beam given the
# electron's ISR PDF (dp-darkhiggs claude-rep-3, mg5_run.log).
ZERO_LOG = """\
\x1b[1;31mSurvey return zero cross section.
   Typical reasons are the following:
   1) A massive s-channel particle has a width set to zero.
   2) The pdf are zero for at least one of the initial state particles
\x1b[0m
quit
"""


def _zero_run(tmp_path, lpp1, lpp2):
    base = tmp_path / "workspace"
    (base / "cards").mkdir(parents=True)
    (base / "cards" / "c.mg5").write_text(
        "generate e+ e- > mu+ mu-\noutput proc\nlaunch proc\nset lpp1 %d\nset lpp2 %d\n"
        "set pdlabel isronlyll\ndone\n" % (lpp1, lpp2))
    root = _fake_mg5(tmp_path)
    (tmp_path / "replay.log").write_text(ZERO_LOG)
    os.environ["FAKE_MG5_NO_EVENTS"] = "1"
    try:
        return MadGraphFromRunCardTool(mg5_path=str(root), base_directory=str(base)).execute(
            data_dir="run", command_card="cards/c.mg5")
    finally:
        os.environ.pop("FAKE_MG5_NO_EVENTS")


def test_a_zero_cross_section_names_a_lepton_beam_of_the_wrong_sign(tmp_path):
    """Regression: the run wrote no events and the tool said only 'Output
    Missing'; the log's zero cross section came from lpp1 = 3 (e-) on the e+
    beam of 'generate e+ e- > ...'."""
    out = _zero_run(tmp_path, 3, -3)
    assert out.startswith("Error: Zero Cross Section")
    assert "beam 1 is e+" in out and "lpp1 = 3 selects the e- ISR PDF" in out and "lpp1 = -3, lpp2 = 3" in out


def test_a_zero_cross_section_with_matching_beams_names_madgraphs_causes(tmp_path):
    out = _zero_run(tmp_path, -3, 3)
    assert out.startswith("Error: Zero Cross Section") and "beam 1" not in out and "zero width" in out


def test_a_top_level_decay_of_a_particle_another_decay_makes_is_flagged():
    """Regression (dp-darkhiggs claude-rep-3): 'e+ e- > Ap hp, hp > Ap Ap, Ap > e+ e-' decayed only the Ap made
    with the hp; the two from the hp stayed undecayed, and the cascade was redone by hand."""
    (w,) = _decay_chain_warnings("generate e+ e- > Ap hp, hp > Ap Ap, Ap > e+ e-\noutput x\n")
    assert "'Ap > e+ e-' applies to the Ap of the core process only" in w
    assert "(hp > Ap Ap, Ap > e+ e-)" in w
    assert _decay_chain_warnings("generate e+ e- > Ap hp, Ap > e+ e-, (hp > Ap Ap, Ap > e+ e-)") == []
    assert _decay_chain_warnings("generate p p > z h, z > l+ l-, h > b b~ @1") == []
