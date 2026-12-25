"""
# test_lhe.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The LHE reader and summary: the cross section, the compositions, a decayed
intermediate, negative weights, gzip, and the tools that read through it.
"""

import gzip
import json
import os
import sys

import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from tools.analysis.conversions import LHEToJSONLTool  # noqa: E402
from tools.events.lhe import iter_events, read_init, summarize  # noqa: E402
from tools.events.lhe_tool import SummarizeLHETool  # noqa: E402

HEAD = """<LesHouchesEvents version="3.0">
<header>
</header>
<init>
2212 2212 6500 6500 0 0 247000 247000 -4 2
0.5 0.003 0.5 1
0.25 0.004 0.25 2
</init>
"""
# pp > Z' > mu+ mu-, with the Z' written as a decayed intermediate (status 2)
ZP = """<event>
 5 1 +7.5e-01 5.0e+02 7.5e-03 1.1e-01
 2 -1 0 0 501 0 0 0 +2.5e2 2.5e2 0 0 -1
 -2 -1 0 0 0 501 0 0 -2.5e2 2.5e2 0 0 1
 9900032 2 1 2 0 0 0 0 0 5.0e2 5.0e2 0 0
 13 1 3 3 0 0 +40 +30 +100 1.15758e2 0 0 1
 -13 1 3 3 0 0 -40 -30 -100 1.15758e2 0 0 -1
</event>
"""
# the same process with the Z' left undecayed, and a negative weight
STABLE = """<event>
 3 2 -7.5e-01 5.0e+02 7.5e-03 1.1e-01
 2 -1 0 0 501 0 0 0 +2.5e2 2.5e2 0 0 -1
 -2 -1 0 0 0 501 0 0 -2.5e2 2.5e2 0 0 1
 9900032 1 1 2 0 0 0 0 0 5.0e2 5.0e2 0 0
</event>
"""


@pytest.fixture
def lhe(tmp_path):
    p = tmp_path / "events.lhe.gz"
    with gzip.open(p, "wt") as fh:
        fh.write(HEAD + ZP + ZP + ZP + STABLE + "</LesHouchesEvents>\n")
    return p


def test_reader(lhe):
    init = read_init(str(lhe))
    assert [p["xsec_pb"] for p in init["processes"]] == [0.5, 0.25]
    assert init["beams"][0] == {"id": 2212, "energy_gev": 6500.0}
    ev = next(iter_events(str(lhe)))
    assert ev["weight"] == 0.75 and len(ev["particles"]) == 5
    assert (
        ev["particles"][3]["mother1"] == 3
        and ev["particles"][2]["status"] == 2
    )


@pytest.mark.parametrize("zipped", [True, False])
def test_colour_codes_in_the_header_are_read_past(tmp_path, zipped):
    """MadGraph can copy a coloured banner line into <header>; the escape
    byte is not XML, and the file is otherwise whole."""
    banner = "<header>\n<!--\n\x1b[1;31m#* WARNING: DO NOT USE FOR PRODUCTION *\x1b[1;0m\n-->\n</header>"
    text = HEAD.replace("<header>\n</header>", banner) + ZP + STABLE + "</LesHouchesEvents>\n"
    p = tmp_path / ("events.lhe.gz" if zipped else "events.lhe")
    with (gzip.open if zipped else open)(p, "wt") as fh:
        fh.write(text)
    assert [q["xsec_pb"] for q in read_init(str(p))["processes"]] == [0.5, 0.25]
    assert len(list(iter_events(str(p)))) == 2


def test_summary(lhe):
    s = summarize(str(lhe))
    assert s["n_events"] == 4 and s["xsec_pb"] == pytest.approx(0.75)
    assert s["weights"]["negative_fraction"] == 0.25
    assert s["n_compositions"] == 2
    assert s["final_states"][0] == {
        "multiplicity": {"13": 2},
        "events": 3,
        "fraction": 0.75,
    }
    assert s["final_states"][1]["multiplicity"] == {"9900032": 1}
    assert s["intermediates_per_event"] == {"9900032": 0.75}
    assert s["intermediate_mass_gev"] == {
        "9900032": {"median": 500.0, "interval_68": [500.0, 500.0], "n": 3}
    }
    assert s["median_pt_gev"]["13"] == pytest.approx(50.0)
    assert summarize(str(lhe), max_events=1)["n_events"] == 1


def test_tools_read_through_it(lhe, tmp_path):
    tool = SummarizeLHETool(base_directory=str(tmp_path))
    out = json.loads(tool.execute(lhe_path=lhe.name))
    assert out["status"] == "ok" and out["n_events"] == 4
    assert "escapes" in tool.execute(lhe_path="../x.lhe")
    res = json.loads(
        LHEToJSONLTool(base_directory=str(tmp_path)).execute(
            lhe_path=lhe.name, jsonl_path="events.jsonl", full_history=True
        )
    )
    assert res["n_events"] == 4
    first = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert [p["id"] for p in first["data"]["particles"]] == [13, -13]


def test_known_answers_on_a_madgraph_sample():
    """20 events of t t~ with one top decaying through a heavy scalar to two
    light scalars, each to two gluons, from MadGraph: one phi and two a per
    event, four gluons in every final state, two subprocesses."""
    path = os.path.join(
        os.path.dirname(__file__), "test_files", "tt_6p_20ev.lhe"
    )
    s = summarize(path)
    assert s["n_events"] == 20 and len(s["processes"]) == 2
    assert s["intermediates_per_event"]["9000025"] == 1.0
    assert s["intermediates_per_event"]["9000036"] == 2.0
    # the param_card in the header: mphl = 30, maxl = 10 (GeV)
    phi, a = (s["intermediate_mass_gev"][k] for k in ("9000025", "9000036"))
    assert phi["n"] == 20 and a["n"] == 40
    assert phi["median"] == pytest.approx(30.0, rel=1e-3)
    assert a["median"] == pytest.approx(10.0, rel=1e-3)
    assert phi["interval_68"][0] <= phi["median"] <= phi["interval_68"][1]
    assert all(c["multiplicity"]["21"] == 4 for c in s["final_states"])
    assert s["xsec_pb"] == pytest.approx(2.2375e-4, rel=1e-3)


DECAY = """<LesHouchesEvents version="3.0">
<init>
9000025 0 30 0 0 0 247000 247000 -4 1
2.471400e-04 5.845900e-13 2.471400e-04 1
</init>
<event>
 3 1 +2.4714e-04 91.188 7.8186e-03 0.1598
9000025 -1 0 0 0 0 0 0 0 30 30 0 0
9000036 1 1 0 0 0 10.8 1.74 -2.26 15 10 0 0
9000036 1 1 0 0 0 -10.8 -1.74 2.26 15 10 0 0
</event>
</LesHouchesEvents>
"""


def test_mass_falls_back_to_the_four_momentum(tmp_path):
    """An intermediate written with m = 0 gets its invariant mass."""
    ev = ZP.replace(" 9900032 2 1 2 0 0 0 0 0 5.0e2 5.0e2 0 0",
                    " 9900032 2 1 2 0 0 0 0 3.0e2 5.0e2 0 0 0")
    p = tmp_path / "m0.lhe"
    p.write_text(HEAD + ev + "</LesHouchesEvents>\n")
    assert summarize(str(p))["intermediate_mass_gev"]["9900032"][
        "median"
    ] == pytest.approx(400.0)


def test_a_decay_sample_reports_a_width(tmp_path, lhe):
    p = tmp_path / "decay.lhe"
    p.write_text(DECAY)
    s = summarize(str(p))
    assert s["kind"] == "decay" and s["decaying"] == 9000025
    assert s["width_gev"] == pytest.approx(2.4714e-4) and "xsec_pb" not in s
    assert s["final_states"][0]["multiplicity"] == {"9000036": 2}
    assert summarize(str(lhe))["kind"] == "scattering"


def run_all_tests() -> bool:
    return pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
