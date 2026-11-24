"""
# test_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

ComputeUFOSquaredAmplitude and ComputeUFORate: what the agent sees.
"""

import json
import math

import pytest

from tools.ufoform.amplitude_tools import (
    ComputeUFORate,
    ComputeUFOSquaredAmplitude,
    _parse_orders,
)
from tools.ufoform.model import ModelError


def _call(cls, tmp_path, mg5_dir, **kw):
    out = cls(base_directory=str(tmp_path), mg5_path=mg5_dir, **kw)._run()
    return json.loads(out) if out.lstrip().startswith("{") else out


def test_squared_amplitude_by_model_name(form_available, mg5_dir, tmp_path):
    out = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir,
                model="sm", process="e+ e- > mu+ mu-", exclude=["Z"],
                sqrt_s=100.0, cos_theta=0.0)
    assert out["status"] == "ok"
    assert out["msq_summed"] == "8*Den[s,0,0]^2*ee^4*u^2 + 8*Den[s,0,0]^2*ee^4*t^2"
    assert out["diagrams"] == 1 and out["diagram_channels"] == ["a(1,2)"]
    assert out["averaging"]["initial_states"] == 4
    assert set(out["parameters"]) == {"ee"}
    # At 90 degrees t = u = -s/2: summed |M|^2 = 8 e^4 (1/4 + 1/4) = 4 e^4.
    e = out["parameters"]["ee"]
    assert out["numeric"]["msq_summed"] == pytest.approx(4 * e**4, rel=1e-12)
    assert "Den[q2,M,W]" in out["definitions"]


def test_order_selection_reaches_the_generator(form_available, mg5_dir, tmp_path):
    full = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir, model="sm", process="u u~ > d d~")
    madgraph = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir, model="sm",
                     process="u u~ > d d~", madgraph_order_selection=True)
    qcd = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir, model="sm",
                process="u u~ > d d~", orders="QED=0")
    assert (full["diagrams"], madgraph["diagrams"], qcd["diagrams"]) == (4, 1, 1)


def test_top_width(form_available, mg5_dir, tmp_path):
    out = _call(ComputeUFORate, tmp_path, mg5_dir, model="sm", process="t > b w+")
    assert out["width_GeV"] == pytest.approx(1.4915, abs=5e-5)
    assert out["factors"] == {"initial_states": 6, "identical_final_factor": 1}


def test_cross_section_at_the_z_pole(form_available, mg5_dir, tmp_path):
    out = _call(ComputeUFORate, tmp_path, mg5_dir, model="sm",
                process="e+ e- > mu+ mu-", sqrt_s=91.188)
    p = out["parameters"]
    # Narrow-width peak, 12 pi Gamma_ee Gamma_mumu / (MZ^2 Gamma_Z^2), from
    # the Z couplings alone; the photon adds under a percent at the pole.
    cl = p["ee"] / (p["sw"] * p["cw"]) * (-0.5 + p["sw"] ** 2)
    cr = p["ee"] / (p["sw"] * p["cw"]) * p["sw"] ** 2
    gamma_ll = p["MZ"] * (cl**2 + cr**2) / (24 * math.pi)
    peak = 12 * math.pi * gamma_ll**2 / (p["MZ"] ** 2 * p["WZ"] ** 2) * 0.3893793721e9
    assert out["sigma_pb"] == pytest.approx(peak, rel=0.01)


@pytest.mark.parametrize("kw, fragment", [
    ({"model": "nonexistent", "process": "e+ e- > mu+ mu-"}, "No UFO model"),
    ({"model": "sm", "process": "e+ e- > x1 x1"}, "No particle 'x1'"),
    ({"model": "sm", "process": "e+ e- > mu+ mu-", "orders": "QED>1"}, "coupling order"),
    ({"model": "sm", "process": "e+ e- > mu+ mu-", "gauge": "axial"}, "gauge must be"),
])
def test_errors_are_named(form_available, mg5_dir, tmp_path, kw, fragment):
    out = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir, **kw)
    assert isinstance(out, str) and out.startswith("Error") and fragment in out


def test_goldstones_are_not_offered_in_unitary_gauge(form_available, mg5_dir, tmp_path):
    out = _call(ComputeUFOSquaredAmplitude, tmp_path, mg5_dir, model="sm", process="e+ e- > x1 x1")
    assert "G0" not in out and "W+" in out


def test_rates_need_their_inputs(form_available, mg5_dir, tmp_path):
    out = _call(ComputeUFORate, tmp_path, mg5_dir, model="sm", process="e+ e- > mu+ mu-")
    assert "needs sqrt_s" in out
    out = _call(ComputeUFORate, tmp_path, mg5_dir, model="sm", process="e+ e- > mu+ mu- a",
                sqrt_s=200.0)
    assert "Unsupported Process" in out


def test_order_syntax():
    assert _parse_orders("QED=0, QCD<=2") == {"QED": 0, "QCD": 2}
    assert _parse_orders(None) == {}
    with pytest.raises(ModelError):
        _parse_orders("QED>1")


def test_decay_table_tool(form_available, mg5_dir, tmp_path):
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    out = _call(ComputeUFODecayTable, tmp_path, mg5_dir, model="sm", particle="Z",
                write_card="cards/z.dat")
    assert out["complete"] and len(out["channels"]) == 11
    assert out["total_width_GeV"] == pytest.approx(2.4417, abs=1e-4)
    fc = out["feynrules_comparison"]
    assert len(fc["agreed"]) == 11 and fc["disagreements"] == [] and fc["unchecked"] == []
    assert (tmp_path / "cards" / "z.dat").read_text().startswith("DECAY        23")
    assert out["channels"][0]["width_formula"].startswith("Sqrt[")


def test_gauge_check_tool(form_available, mg5_dir, tmp_path):
    from tools.ufoform.amplitude_tools import CheckUFOGaugeInvariance
    out = _call(CheckUFOGaugeInvariance, tmp_path, mg5_dir, model="sm", process="u u~ > g g")
    assert out["passed"] is True
    assert set(out["ward_identity"]) == {"particle 3 (g)", "particle 4 (g)"}
    assert all(v < 1e-5 for v in out["ward_identity"].values())
    out = _call(CheckUFOGaugeInvariance, tmp_path, mg5_dir, model="sm", process="e+ e- > w+ w-")
    assert out["passed"] is True and out["ward_identity"] == {}
    assert out["gauge_comparison_max_rel_diff"] is not None


def _fake_table(monkeypatch, table):
    """Run ComputeUFODecayTable on ``table`` without FORM or a UFO."""
    from tools.ufoform import amplitude_tools as at
    from tools.ufoform import decays

    class _Model:
        notes = []

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(at, "_resolve_model", lambda *a, **k: "ufo")
    monkeypatch.setattr(at, "Model", _Model)
    monkeypatch.setattr(at, "FormRunner", lambda **k: None)
    monkeypatch.setattr(decays, "decay_table", lambda *a, **k: table)
    monkeypatch.setattr(decays, "compare_with_ufo_decays", lambda *a, **k: [])
    monkeypatch.setattr(decays, "slha_block", lambda *a, **k: "DECAY")


def test_a_width_nothing_could_compute_is_an_error_not_zero(monkeypatch, tmp_path):
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    from tools.ufoform.decays import DecayTable
    _fake_table(monkeypatch, DecayTable("Xalp", 9000102, 30.0, [],
                                        refused={"a a": "its vertex contains a Levi-Civita tensor"}))
    out = ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="Xalp")._run()
    assert "Width Not Computed" in out and "unknown, not zero" in out and "a a: its vertex" in out
    assert '"total_width_GeV"' not in out


def test_a_partial_table_says_its_width_is_a_lower_bound(monkeypatch, tmp_path):
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    from tools.ufoform.decays import Channel, DecayTable
    _fake_table(monkeypatch, DecayTable("S", 9000100, 30.0, [Channel(("b", "b~"), 1e-3, 1.0)],
                                        refused={"a a": "its vertex contains a Levi-Civita tensor"}))
    out = json.loads(ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S")._run())
    assert out["status"] == "incomplete" and not out["complete"]
    assert "lower bound" in out["message"] and "upper bounds" in out["message"]


def test_a_levi_civita_vertex_gives_the_alp_photon_width(form_available, tmp_path):
    """a -> gamma gamma through -(g/4) a F F-dual: Gamma = g^2 m^3 / (64 pi), and FeynRules' own width."""
    import shutil
    from pathlib import Path
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    src = Path(__file__).parent / "data" / "alp_photons_UFO"
    shutil.copytree(src, tmp_path / "alp_UFO")
    out = json.loads(ComputeUFODecayTable(base_directory=str(tmp_path), model="alp_UFO", particle="Xalp")._run())
    assert out["status"] == "ok" and out["complete"]
    [ch] = out["channels"]
    assert sorted(ch["daughters"]) == ["a", "a"]
    g, m = 1e-5, 30.0
    assert ch["width_GeV"] == pytest.approx(g ** 2 * m ** 3 / (64 * math.pi), rel=1e-12)
    assert out["feynrules_comparison"]["agreed"] == [["a", "a"]]


def test_the_decay_table_is_written_to_a_result_file(monkeypatch, tmp_path):
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    from tools.ufoform.decays import Channel, DecayTable
    _fake_table(monkeypatch, DecayTable("S", 9000100, 30.0, [Channel(("b", "b~"), 1e-3, 1.0)]))
    out = json.loads(ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S")._run())
    assert out["result_file"] == "scripts/decay_S_table.json"
    doc = json.loads((tmp_path / out["result_file"]).read_text())
    assert doc["schema"] == "heptapod-ufo-decay-table-1" and doc["inputs"]["particle"] == "S"
    assert doc["channels"] == out["channels"] and doc["particle"] == "S"


def test_the_decay_table_goes_to_output_dir_and_says_to_cite_it_there(monkeypatch, tmp_path):
    """Regression (higgs-exotic): agents moved scripts/<stem>_table.json into tables/, and the call's
    record then named a file that no longer existed."""
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    from tools.ufoform.decays import Channel, DecayTable
    _fake_table(monkeypatch, DecayTable("S", 9000100, 30.0, [Channel(("b", "b~"), 1e-3, 1.0)]))
    out = json.loads(ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S",
                                          script_name="m1_hs", output_dir="tables")._run())
    assert out["result_file"] == "tables/m1_hs_table.json"
    assert (tmp_path / "tables" / "m1_hs_table.json").is_file()
    assert "do not move" in out["result_file_note"] and "output_dir" in out["result_file_note"]
    escaped = ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S",
                                   output_dir="../elsewhere")._run()
    assert escaped.startswith("Error: Access Denied")


def test_an_html_escaped_order_is_read_and_a_bad_one_is_rejected(monkeypatch, tmp_path):
    """Regression (higgs-exotic): orders='NP&lt;=2' was accepted silently by ComputeUFODecayTable."""
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    from tools.ufoform.decays import Channel, DecayTable
    assert _parse_orders("NP&lt;=2, QED=0") == {"NP": 2, "QED": 0}
    try:
        _parse_orders("NP^2<=2")
        raise AssertionError("a squared order was accepted")
    except ModelError as exc:
        assert "NAME<=n" in str(exc)
    _fake_table(monkeypatch, DecayTable("S", 9000100, 30.0, [Channel(("b", "b~"), 1e-3, 1.0)]))
    out = json.loads(ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S",
                                          orders="NP&lt;=2")._run())
    assert any("do not restrict ComputeUFODecayTable" in w for w in out["warnings"])
    bad = ComputeUFODecayTable(base_directory=str(tmp_path), model="m", particle="S", orders="NP>2")._run()
    assert bad.startswith("Error: Invalid Orders") and "NAME=n or NAME<=n" in bad


def test_a_param_card_that_does_not_exist_is_named(tmp_path):
    """Regression (dp-darkhiggs claude-rep-3): a card not yet written gave 'Execution Error ... [Errno 2] ...
    Check tool implementation', which reads as a tool fault."""
    import shutil
    from pathlib import Path
    from tools.ufoform.amplitude_tools import ComputeUFODecayTable
    shutil.copytree(Path(__file__).parent / "data" / "alp_photons_UFO", tmp_path / "alp_UFO")
    out = ComputeUFODecayTable(base_directory=str(tmp_path), model="alp_UFO", particle="Xalp",
                               param_card="cards/pt1.dat")._run()
    assert out.startswith("Error: Param Card Not Found") and "cards/pt1.dat" in out
