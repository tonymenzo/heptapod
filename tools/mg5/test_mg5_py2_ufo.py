"""
MG5 2.9 refusing a Python 2 UFO, and a relative mg5_path.

test_files/logs/mg5_2_9_18_py2_ufo.txt is the output of MG5_aMC 2.9.18
(Python 3.13) importing the original LO_LQ_S1 UFO, recorded on cmslpcgenmc
on 2026-12-18. One edit: the scratch directory's path was replaced by
/work/scratch_py2ufo. MG5 exits 0 after the refusal, and the line that holds
the model path (`\\tconvert model <path>`) matches none of _distill_mg5_log's
markers, so before this check an agent saw the advice cut off before the path.
"""
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.mg5.mg5 import (  # noqa: E402
    MadGraphFromRunCardTool,
    _classify_mg5_log,
    _distill_mg5_log,
    _resolve_mg5_exec,
)

LOG = Path(__file__).parent / "test_files" / "logs" / "mg5_2_9_18_py2_ufo.txt"
MODEL = "/work/scratch_py2ufo/LO_LQ_S1"


def test_distilled_log_alone_loses_the_path():
    # Why the classifier is needed: the generic distillation drops the path.
    assert MODEL not in _distill_mg5_log(str(LOG))


def test_classifier_names_the_model_and_a_copy():
    found = _classify_mg5_log(str(LOG))
    assert found["error"] == "UFO Model Is Python 2"
    assert MODEL in found["reason"]
    assert "copy" in found["suggestion"] and "in place" in found["suggestion"]


def test_classifier_does_not_call_it_a_bad_set_command(tmp_path):
    # The refusal says 'type "set auto_convert_model T"'; with the 'set'
    # pulled onto the InvalidCmd line it would match the misplaced-set class.
    one_line = tmp_path / "mg5.log"
    one_line.write_text(LOG.read_text().replace(
        "convert it via the command \n", "convert it via the command; set it \n"))
    assert _classify_mg5_log(str(one_line))["error"] == "UFO Model Is Python 2"


FAKE_MG5 = """#!{python}
import sys
sys.stdout.write(open({log!r}).read())
"""


def test_madgraph_from_run_card_reports_it(tmp_path):
    root = tmp_path / "MG5_fake"
    (root / "bin").mkdir(parents=True)
    exe = root / "bin" / "mg5_aMC"
    exe.write_text(FAKE_MG5.format(python=sys.executable, log=str(LOG)))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    base = tmp_path / "workspace"
    (base / "cards").mkdir(parents=True)
    (base / "cards" / "lq.mg5").write_text(
        f"import model {MODEL}\ngenerate p p > s1 s1~\noutput proc\nlaunch proc\ndone\n")
    tool = MadGraphFromRunCardTool(mg5_path=str(root), base_directory=str(base))
    out = tool.execute(data_dir="run", command_card="cards/lq.mg5")
    assert "UFO Model Is Python 2" in out, out
    assert MODEL in out
    assert "Output Missing" not in out


def test_relative_mg5_path_says_what_it_was_resolved_against(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        _resolve_mg5_exec("../../devel/MG5_aMC_v2_9_18")
    except ValueError as e:
        msg = str(e)
    else:
        raise AssertionError("no error for a missing MG5")
    assert "is relative" in msg and str(tmp_path) in msg
    assert "tb config set heptapod mg5_path" in msg


def test_absolute_mg5_path_error_unchanged(tmp_path):
    try:
        _resolve_mg5_exec(str(tmp_path / "nope"))
    except ValueError as e:
        assert "relative" not in str(e)
