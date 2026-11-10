"""
# test_powheg.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for the POWHEG-BOX-V2 helpers and PowhegBoxFromInputTool. A fake
pwhg_main (a Python script) stands in for POWHEG-BOX: it reads the seed
index from stdin and the stage from powheg.input, and in stage 4 writes a
small LHE file with one negative event, so the whole parallel-stage
workflow runs in a second.
"""

import json
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.powheg import (  # noqa: E402
    PowhegBoxFromInputTool,
    get_powheg_param,
    resolve_pwhg_main,
    scan_lhe,
    set_powheg_param,
    stage_plan,
)

CARD = "numevts 100\nih1 1\nih2 1\nebeam1 6800\nebeam2 6800\n!parallelstage 9\nqmass 172.5\n"

FAKE_PWHG_MAIN = textwrap.dedent(f"""\
    #!{sys.executable}
    import re, sys
    idx = int(sys.stdin.readline())
    card = open("powheg.input").read()
    def par(k):
        m = re.search(r"^" + k + r"\\s+(\\S+)", card, re.M)
        return m.group(1) if m else None
    stage = int(par("parallelstage"))
    if par("manyseeds") != "1":
        sys.exit(3)
    tag = "%04d" % idx
    if stage == 1:
        open("pwg-xg%s-xgrid-btl-%s.dat" % (par("xgriditeration"), tag), "w").write("x")
    elif stage == 2:
        open("pwg-%s-stat.dat" % tag, "w").write("761.4 +- 1.5")
    elif stage == 3:
        open("pwgfullgrid-%s.dat" % tag, "w").write("u")
    elif stage == 4:
        n = int(par("numevts"))
        with open("pwgevents-%s.lhe" % tag, "w") as f:
            f.write("<LesHouchesEvents version=\\"3.0\\">\\n<init>\\n")
            f.write(" 2212 2212 6.8E+03 6.8E+03 -1 -1 -1 -1 -4 1\\n")
            f.write(" 7.61463E+02 3.57924E-01 1.0E+00 10001\\n</init>\\n")
            for i in range(n):
                w = -768.3 if i == 0 else 768.3
                f.write("<event>\\n 3 10001 %g 1.45E+02 -1 0.1155\\n" % w)
                f.write(" 21 -1 0 0 501 502 0 0 100 100 0 0 9\\n")
                f.write(" 6 1 1 1 501 0 0 0 50 180 172.5 0 9\\n")
                f.write(" -6 1 1 1 0 502 0 0 50 180 172.5 0 9\\n")
                f.write("#rwgt 1 1 1312.88 1001 40 0\\n</event>\\n")
            f.write("</LesHouchesEvents>\\n")
    print("Done")
""")

CARD = "numevts 100\nih1 1\nih2 1\nebeam1 6800\nebeam2 6800\n!parallelstage 9\nqmass 172.5\n"


LHE = """<LesHouchesEvents version="3.0">
<init>
 2212 2212 6.8E+03 6.8E+03 -1 -1 -1 -1 -4 1
 7.61463E+02 3.57924E-01 1.0E+00 10001
</init>
<event>
 1 10001 -768.3 1.45E+02 -1 0.1155
 6 1 1 1 501 0 0 0 50 180 172.5 0 9
#rwgt 1 1 1312.88 1001 40 0
</event>
<event>
 1 10001 768.3 1.45E+02 -1 0.1155
 6 1 1 1 501 0 0 0 50 180 172.5 0 9
</event>
</LesHouchesEvents>
"""


class TestCardEditing(unittest.TestCase):
    def test_replace_and_append(self):
        card = set_powheg_param(CARD, "numevts", 7)
        self.assertEqual(get_powheg_param(card, "numevts"), "7")
        card = set_powheg_param(card, "parallelstage", 2)
        self.assertEqual(get_powheg_param(card, "parallelstage"), "2")
        self.assertIn("!parallelstage 9", card)  # comment kept

    def test_duplicates_dropped(self):
        card = set_powheg_param("numevts 1\nnumevts 2\n", "numevts", 5)
        self.assertEqual(card.count("numevts"), 1)

    def test_stage_plan(self):
        labels = [p[0] for p in stage_plan(2)]
        self.assertEqual(labels, ["stage1_it1", "stage1_it2", "stage2", "stage3", "stage4"])


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_lhe(self):
        (self.root / "a.lhe").write_text(LHE)
        s = scan_lhe(str(self.root / "a.lhe"))
        self.assertEqual((s["n_events"], s["n_negative"]), (2, 1))
        self.assertAlmostEqual(s["xsec_pb"], 761.463)
        self.assertAlmostEqual(s["xsec_err_pb"], 0.357924)

    def test_log_excerpt_keeps_the_cause_above_a_backtrace(self):
        from tools.powheg.powheg import _log_excerpt

        cause = ("libc++abi: terminating due to uncaught exception of type "
                 "LHAPDF::ReadError: Info file not found for PDF set 'X'\n")
        frames = "".join(f"#{i}  0x{i:08x}\n" for i in range(14))
        log = self.root / "log_stage1_it1_0001.txt"
        log.write_text(cause + "\nProgram received signal SIGABRT\n\n"
                       "Backtrace for this error:\n" + frames)
        out = _log_excerpt(str(log))
        self.assertTrue(out.startswith(cause))
        self.assertEqual(out.count("LHAPDF::ReadError"), 1)
        self.assertTrue(out.endswith(frames))
        # A short log is its own tail; nothing is repeated.
        log.write_text("ERROR: x\nlast\n")
        self.assertEqual(_log_excerpt(str(log)), "ERROR: x\nlast\n")
        self.assertEqual(_log_excerpt(str(self.root / "none.txt")), "")

    def test_resolve_pwhg_main(self):
        exe = self.root / "hvq" / "pwhg_main"
        exe.parent.mkdir()
        exe.write_text("#!/bin/sh\n")
        with self.assertRaisesRegex(ValueError, "not executable"):
            resolve_pwhg_main(str(self.root), "hvq")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.assertEqual(resolve_pwhg_main(str(self.root), "hvq"), str(exe))
        for bad in ("nope", "../hvq", ""):
            with self.assertRaises(ValueError):
                resolve_pwhg_main(str(self.root), bad)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.base = root / "work"
        self.base.mkdir()
        box = root / "POWHEG-BOX-V2" / "hvq"
        box.mkdir(parents=True)
        exe = box / "pwhg_main"
        exe.write_text(FAKE_PWHG_MAIN)
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.box_root = str(box.parent)
        (self.base / "powheg.input").write_text(CARD)

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, **kw):
        """Set the runtime fields and run, as BaseTool.execute does. (Calling
        _run directly keeps the test independent of the orchestral version:
        releases before 1.10 reject None for optional runtime fields.)"""
        tool = PowhegBoxFromInputTool(powheg_box_path=self.box_root,
                                      base_directory=str(self.base))
        args = dict(process="hvq", input_card="powheg.input", data_dir="run1",
                    n_seeds=4, n_events_total=40, n_workers=None,
                    xgrid_iterations=2, seed_base=1001,
                    lhapdf_data_path=None, timeout_s=None)
        args.update(kw)
        for key, value in args.items():
            object.__setattr__(tool, key, value)
        out = tool._run()
        # Success is JSON; BaseTool.format_error returns plain text.
        return json.loads(out) if out.startswith("{") else {"error": out}

    def test_full_workflow(self):
        out = self.run_tool()
        self.assertEqual(out["status"], "ok", out)
        self.assertEqual(len(out["lhe_files"]), 4)
        self.assertEqual(out["n_events"], 40)
        self.assertAlmostEqual(out["xsec_pb"], 761.463)
        self.assertAlmostEqual(out["negative_weight_fraction"], 4 / 40)
        self.assertEqual([s["label"] for s in out["stages"]],
                         ["stage1_it1", "stage1_it2", "stage2", "stage3", "stage4"])
        seeds = (self.base / "run1" / "pwgseeds.dat").read_text().split()
        self.assertEqual(seeds, ["1001", "1002", "1003", "1004"])
        card = (self.base / "run1" / "powheg.input").read_text()
        self.assertEqual(get_powheg_param(card, "numevts"), "10")
        self.assertTrue((self.base / "run1" / "manifest.json").is_file())

    def test_refuses_existing_output(self):
        self.assertEqual(self.run_tool()["status"], "ok")
        out = self.run_tool()
        self.assertIn("Output Exists", out["error"])

    def test_missing_executable(self):
        out = self.run_tool(process="nope")
        self.assertIn("POWHEG-BOX Not Found", out["error"])

    def test_path_escape(self):
        out = self.run_tool(data_dir="../outside")
        self.assertIn("Access Denied", out["error"])

    def test_scan_lhe(self):
        self.run_tool()
        s = scan_lhe(str(self.base / "run1" / "pwgevents-0001.lhe"))
        self.assertEqual((s["n_events"], s["n_negative"]), (10, 1))


if __name__ == "__main__":
    unittest.main()
