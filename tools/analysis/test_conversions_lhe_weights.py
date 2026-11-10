"""
# test_conversions_lhe_weights.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

LHEToJSONLTool keeps the event weight and scale: signed POWHEG weights and
SCALUP used to be dropped.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.analysis.conversions import LHEToJSONLTool

LHE = """<LesHouchesEvents version="3.0">
<header>
<initrwgt>
<weightgroup name="scale">
<weight id="muR2"> muR=2 </weight>
<weight id="muR05"> muR=0.5 </weight>
</weightgroup>
</initrwgt>
</header>
<init>
 2212 2212 6.8E+03 6.8E+03 -1 -1 -1 -1 -4 1
 7.6E+02 4.0E-01 1.0E+00 322222
</init>
<event>
 5 322222 7.68E+02 1.45E+02 -1.0 0.1155
 21 -1 0 0 501 502 0 0 100 100 0 0 9
 21 -1 0 0 502 503 0 0 -100 100 0 0 9
 6 2 1 2 501 0 10 0 0 120 172.5 0 9
 -6 2 1 2 0 503 -10 0 0 80 172.5 0 9
 21 1 1 2 0 0 0 0 0 0 0 0 9
<rwgt><wgt id="muR2"> 7.0E+02 </wgt><wgt id="muR05"> 8.1E+02 </wgt></rwgt>
</event>
<event>
 5 322222 -7.68E+02 3.0E+01 -1.0 0.1300
 21 -1 0 0 501 502 0 0 100 100 0 0 9
 21 -1 0 0 502 503 0 0 -100 100 0 0 9
 6 2 1 2 501 0 10 0 0 120 172.5 0 9
 -6 2 1 2 0 503 -10 0 0 80 172.5 0 9
 21 1 1 2 0 0 0 0 0 0 0 0 9
<rwgt><wgt id="muR2"> -7.2E+02 </wgt><wgt id="muR05"> -8.0E+02 </wgt></rwgt>
</event>
</LesHouchesEvents>
"""


def _convert(tmp_path, **kw):
    (tmp_path / "ev.lhe").write_text(LHE)
    out = json.loads(LHEToJSONLTool(base_directory=str(tmp_path)).execute(
        lhe_path="ev.lhe", jsonl_path="ev.jsonl", **kw))
    rows = [json.loads(l) for l in (tmp_path / "ev.jsonl").read_text().splitlines()]
    return out, rows


def test_weight_scale_and_init_are_kept(tmp_path):
    out, rows = _convert(tmp_path)
    assert out["xsec_pb"] == 760.0 and out["idwtup"] == -4
    assert out["n_negative_weights"] == 1 and out["sum_weights"] == 0.0
    assert [r["weight"] for r in rows] == [768.0, -768.0]
    assert [r["scale"] for r in rows] == [145.0, 30.0]
    assert rows[0]["aqcd"] == 0.1155 and rows[0]["process_id"] == 322222
    assert "weights" not in rows[0]


def test_named_weights_on_request(tmp_path):
    out, rows = _convert(tmp_path, named_weights=True)
    assert out["weight_names"] == ["muR2", "muR05"]
    assert rows[1]["weights"] == [-720.0, -800.0]
