"""
# test_powheg_hooks.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The Python interface cannot attach PowhegHooks, so a POWHEG-veto card must
be refused instead of run as a double-counting power shower. A fake Pythia
module stands in for pythia8mc.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.pythia import generate  # noqa: E402


class _Settings:
    def __init__(self, modes):
        self.modes = modes

    def isMode(self, key):
        return key in self.modes

    def mode(self, key):
        return self.modes[key]


class _FakePythia:
    def __init__(self, modes):
        self.settings = _Settings(modes)

    def readString(self, s):
        return True

    def readFile(self, f):
        return True

    def init(self):
        return True


class _FakeModule:
    def __init__(self, modes):
        self.modes = modes

    def Pythia(self, *a, **k):
        return _FakePythia(self.modes)


@pytest.mark.parametrize("modes, wanted", [
    ({"POWHEG:veto": 1}, True),
    ({"POWHEG:veto": 0, "POWHEG:MPIveto": 1}, True),
    ({"POWHEG:veto": 0}, False),
    ({}, False),
])
def test_veto_detection(modes, wanted):
    assert generate.powheg_veto_requested(_FakePythia(modes)) is wanted


def test_python_source_refuses_a_veto_card(tmp_path):
    log = str(tmp_path / "pythia.log")
    source = generate._PythonSource(
        _FakeModule({"POWHEG:veto": 1}), "card", log, lhe=True
    )
    with pytest.raises(generate.PowhegHooksUnavailable):
        source.start()


def test_python_source_runs_a_card_without_the_veto(tmp_path):
    log = str(tmp_path / "pythia.log")
    source = generate._PythonSource(
        _FakeModule({"POWHEG:veto": 0}), "card", log, lhe=True
    )
    try:
        source.start()
    except generate.PowhegHooksUnavailable:
        pytest.fail("a card without POWHEG:veto must not be refused")
    except Exception:
        pass  # the fake has no beam info; only the guard is tested
