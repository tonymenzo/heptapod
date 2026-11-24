"""
# test_slha.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The run card's forced decays win over the DECAY blocks of an LHE header's
SLHA. A MadGraph LHE writes `DECAY 9000101 0.0` for a particle it left
undecayed, and Pythia, reading the header at init, made the particle stable
whatever the card's oneChannel said (dp-darkhiggs-codex-shake-3). Pythia is
not run: the tool's source is replaced by a stand-in.
"""

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.pythia import slha  # noqa: E402

SLHA = """BLOCK MASS #
      6 1.730000e+02 # mt
     23 9.118800e+01 # mz
      9000101 7.750000e-01 # map
      9000102 3.000000e+00 # mhp
DECAY 6 1.508336e+00 # wt
DECAY 23 2.495200e+00 # wz
DECAY 9000101 0.000000e+00 # ap : 0.0
DECAY 9000102 0.000000e+00 # hp : 0.0
BLOCK QNUMBERS 9000101 #  ap
      1 0 # 3 times electric charge
      2 3 # number of spin states (2s+1)
BLOCK QNUMBERS 9000102 #  hp
      1 0 # 3 times electric charge
      2 1 # number of spin states (2s+1)
"""

LHE = (
    '<LesHouchesEvents version="3.0">\n<header>\n<slha>\n'
    + SLHA
    + """</slha>
</header>
<init>
-11 11 5.29 5.29 0 0 247000 247000 -4 1
1.0e-03 1.0e-06 1.0e-03 1
</init>
<event>
 4 1 +1.0e-03 1.0e+01 7.3e-03 1.7e-01
 -11 -1 0 0 0 0 0. 0. 5.29 5.29 5.11e-04 0. 1.
 11 -1 0 0 0 0 0. 0. -5.29 5.29 5.11e-04 0. -1.
 9000101 1 1 2 0 0 0. 4.8 -0.2 4.89 0.775 0. 0.
 9000102 1 1 2 0 0 0. -4.8 0.2 5.69 3.0 0. 0.
</event>
</LesHouchesEvents>
"""
)

CARD = """PartonLevel:ISR = off
9000101:new = Ap void 3 0 0 0.775 0.0 0.0 0.0 0.0
9000102:new = hp void 1 0 0 3.0 0.0 0.0 0.0 0.0
9000101:oneChannel = 1 1.0 0 211 -211
9000102:oneChannel = 1 1.0 0 9000101 9000101
9000101:mayDecay = on
23:onMode = off
23:onIfAny = 13
211:mayDecay = off
"""


def test_card_particles_reads_forced_decays_and_masses():
    forced, massed, settings = slha.card_particles(
        CARD + "6:2:onMode = off\n25:mayDecay = off\nSLHA:minMassSM = 50\n"
    )
    assert forced == {9000101, 9000102, 23, 6}
    assert massed == {9000101, 9000102}
    assert settings == {"slha:minmasssm": "50"}


@pytest.mark.parametrize("gz", [False, True])
def test_lhe_slha_reads_the_header_block(tmp_path, gz):
    path = tmp_path / ("ev.lhe.gz" if gz else "ev.lhe")
    if gz:
        with gzip.open(path, "wt") as fh:
            fh.write(LHE)
    else:
        path.write_text(LHE)
    text = slha.lhe_slha(str(path))
    assert text is not None and "DECAY 9000101" in text
    assert slha.decay_ids(text) == {6, 23, 9000101, 9000102}
    bare = tmp_path / "bare.lhe"
    bare.write_text(LHE.split("<header>")[0] + LHE.split("</header>\n")[1])
    assert slha.lhe_slha(str(bare)) is None


def test_card_precedence_strips_only_what_the_card_forces(tmp_path):
    path = tmp_path / "ev.lhe"
    path.write_text(LHE)
    out = slha.card_precedence(CARD, str(path))
    # 23 is protected by Pythia's minMassSM, so it is neither flagged nor
    # touched; 6 is not forced.
    assert out["ids"] == [9000101, 9000102]
    text = out["slha"]
    assert slha.decay_ids(text) == {6, 23}
    # the card sets their masses, so the SLHA's MASS and QNUMBERS go too
    assert "9000101 7.75" not in text and "QNUMBERS" not in text
    assert "6 1.730000e+02" in text and "23 9.118800e+01" in text


def test_card_precedence_keeps_the_mass_the_card_does_not_set(tmp_path):
    path = tmp_path / "ev.lhe"
    path.write_text(LHE)
    out = slha.card_precedence("6:oneChannel = 1 1.0 0 24 3\n", str(path))
    assert out["ids"] == [6]
    assert slha.decay_ids(out["slha"]) == {23, 9000101, 9000102}
    assert "6 1.730000e+02" in out["slha"]


@pytest.mark.parametrize(
    "card",
    [
        CARD + "SLHA:readFrom = 0\n",
        CARD + "slha:readfrom = 1\n",
        "PartonLevel:ISR = off\n9000101:mayDecay = off\n",
        "23:onMode = off\n23:onIfAny = 13\n",
    ],
)
def test_nothing_at_stake_leaves_the_header_alone(tmp_path, card):
    path = tmp_path / "ev.lhe"
    path.write_text(LHE)
    assert slha.card_precedence(card, str(path)) is None


class _FakeSource:
    """Stands in for Pythia: initialises, then has no events."""

    beams = []
    lhe_exhausted = True
    failed = 0
    version = "fake"
    notes = []
    pythia = None

    def __init__(self, card):
        self.card = card

    def start(self):
        return True

    def next_batch(self, want):
        return []

    def finish(self):
        pass

    def abort(self):
        pass

    def weight_names(self):
        return []

    def cross_section_pb(self):
        return {}

    def cross_section(self):
        return {}

    def describe(self):
        return {"backend": "fake"}


@pytest.fixture()
def fake_pythia(monkeypatch):
    pytest.importorskip("awkward", reason="awkward not installed")
    from tools.pythia.generate import PythiaFromRunCardTool

    monkeypatch.setattr(PythiaFromRunCardTool, "_locate", lambda self: None)
    monkeypatch.setattr(
        PythiaFromRunCardTool,
        "_source",
        lambda self, *, card, **kw: _FakeSource(card),
    )
    return PythiaFromRunCardTool


def _run(tool_cls, tmp_path, card):
    (tmp_path / "ev.lhe").write_text(LHE)
    (tmp_path / "run.cmnd").write_text(card)
    tool = tool_cls(base_directory=str(tmp_path))
    out = tool.execute(
        cmnd_path="run.cmnd",
        data_dir="out",
        n_events=5,
        shower_lhe=True,
        lhe_path="ev.lhe",
        output_format="jsonl",
    )
    return json.loads(out)


def test_tool_makes_the_card_win_and_says_so(tmp_path, fake_pythia):
    result = _run(fake_pythia, tmp_path, CARD)
    assert result["status"] == "ok", result
    assert result["slha_card_precedence"] == [9000101, 9000102]
    assert any("lhe_header.slha" in w for w in result["warnings"])
    run_card = (tmp_path / "out" / "run.cmnd").read_text()
    tail = run_card.split("overrides anything above")[1]
    assert "SLHA:readFrom = 2" in tail
    header = tmp_path / "out" / "lhe_header.slha"
    assert f"SLHA:file = {header}" in tail
    assert slha.decay_ids(header.read_text()) == {6, 23}
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["inputs"]["slha_card_precedence"] == [9000101, 9000102]


def test_tool_leaves_a_card_that_chose_its_slha_source(tmp_path, fake_pythia):
    result = _run(fake_pythia, tmp_path, CARD + "SLHA:readFrom = 0\n")
    assert result["status"] == "ok", result
    assert "slha_card_precedence" not in result
    assert not (tmp_path / "out" / "lhe_header.slha").exists()
    assert "SLHA:readFrom = 2" not in (tmp_path / "out" / "run.cmnd").read_text()
