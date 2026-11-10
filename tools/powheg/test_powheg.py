"""
# test_powheg.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for the POWHEG-BOX-V2 helpers in tools/powheg.
"""

import stat
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.powheg import (  # noqa: E402
    get_powheg_param,
    resolve_pwhg_main,
    scan_lhe,
    set_powheg_param,
    stage_plan,
)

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


if __name__ == "__main__":
    unittest.main()
