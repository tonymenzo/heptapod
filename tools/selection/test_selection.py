"""
# test_selection.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Declared selections: the checks of the format, every kind of cut on small LHE
events, categories and bins, weighted efficiencies, and the tool.
"""

import json
import math
import os
import sys

import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from tools.selection import engine  # noqa: E402


def _p(pt, eta, phi, m=0.0):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    return px, py, pz, math.sqrt(px * px + py * py + pz * pz + m * m)


def _lhe(events):
    """An LHE file: events as (weight, [(pid, (pt, eta, phi))])."""
    out = [
        '<LesHouchesEvents version="3.0">',
        "<init>",
        "2212 2212 6500 6500 0 0 247000 247000 -4 1",
        "1.0 0.001 1.0 1",
        "</init>",
    ]
    for w, parts in events:
        out.append("<event>")
        out.append(f" {len(parts) + 2} 1 {w:+.6e} 9.1e+01 7.5e-03 1.1e-01")
        out.append(" 2 -1 0 0 501 0 0 0 +3e2 3e2 0 0 -1")
        out.append(" -1 -1 0 0 0 501 0 0 -3e2 3e2 0 0 1")
        for pid, kin in parts:
            px, py, pz, e = _p(*kin)
            out.append(
                f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} 0 0 1"
            )
        out.append("</event>")
    out.append("</LesHouchesEvents>")
    return "\n".join(out) + "\n"


def _zpair(m, pt=40.0):
    """Two massless leptons back to back in phi with invariant mass m."""
    eta = math.acosh(m * m / (2 * pt * pt) + 1) / 2
    return (pt, eta, 0.3), (pt, -eta, 0.3 + math.pi * 0 + 0.0)


# Three-lepton events (an e+ e- pair at m_Z, a mu and a neutrino) with weight
# 2, and a two-lepton event with weight 1.
def _wz(weight, mu_pt=30.0):
    a, b = _zpair(91.0)
    return (
        weight,
        [
            (11, a),
            (-11, b),
            (-13, (mu_pt, 0.5, 2.5)),
            (14, (40.0, -0.2, -0.6)),
        ],
    )


EVENTS = [
    _wz(2.0),
    _wz(2.0, mu_pt=12.0),
    (1.0, [(11, (40, 0.1, 0)), (-11, (35, -0.4, 3))]),
]

SEL = {
    "format": "heptapod-selection/1",
    "name": "toy",
    "objects": {"l": {"type": "l", "abs_eta_max": 2.5, "rationale": "x"}},
    "cuts": [
        {
            "name": "three leptons",
            "object": "l",
            "n_min": 3,
            "rationale": "the signature",
        },
        {
            "ossf_pair": {
                "object": "l",
                "closest_to": 91.1876,
                "window": [81, 101],
                "as": "zl",
            },
            "cite": "z",
        },
        {"object": "zl_rest", "n_min": 1, "pt_min": 20, "rationale": "W"},
    ],
    "categories": [{"id": "SR", "cuts": [], "bins": {"edges": [0, 50, 500]}}],
    "observable": {"quantity": "met"},
    "sources": [{"id": "z", "source": "toy", "locator": "1", "quote": "q"}],
}


@pytest.fixture()
def events(tmp_path):
    p = tmp_path / "ev.lhe"
    p.write_text(_lhe(EVENTS))
    return p


def test_check_refuses_what_cannot_run():
    assert engine.check(SEL, require_justification=True) == []
    bad = json.loads(json.dumps(SEL))
    bad["objects"]["l"]["type"] = "lepton"
    bad["objects"]["l"]["foo"] = 1
    bad["cuts"].append({"veto": "a third lepton", "rationale": "y"})
    bad["cuts"].append({"object": "nowhere", "n_min": 1, "cite": "missing"})
    bad["cuts"].append({"met_min": 10})
    found = engine.check(bad, require_justification=True)
    text = "\n".join(found)
    for frag in (
        "is not one of",
        "unknown keys ['foo']",
        "in words",
        "'nowhere' is not a defined object",
        "cite 'missing' is not in sources",
        "cuts[5]: neither a cite nor a rationale",
    ):
        assert frag in text, frag
    assert not [f for f in engine.check(bad) if "neither" in f]


def test_cut_flow_pairs_and_weights(events):
    out = engine.apply(events, SEL, cross_section_pb=1.0, luminosity_fb=1.0)
    flow = [(s["name"], s["raw"], s["sumw"]) for s in out["cutflow"]]
    assert flow[0] == ("all events", 3, 5.0)
    assert flow[1] == ("three leptons", 2, 4.0)
    assert flow[2][1:] == (2, 4.0)  # the e+ e- pair at 91 GeV
    assert flow[3][1:] == (1, 2.0)  # the 12 GeV muon fails pT > 20
    sr = out["categories"]["SR"]
    assert sr["efficiency"] == pytest.approx(2.0 / 5.0)
    assert sr["events"] == pytest.approx(1e3 * 2.0 / 5.0)
    assert sr["efficiency_per_bin"] == pytest.approx([2.0 / 5.0, 0.0])
    assert out["cutflow"][2]["cite"] == ["z"]
    assert out["objects"][0]["rationale"] == "x"


def test_each_kind_of_cut(events):
    def run(*cuts, objects=None):
        sel = {
            "format": "heptapod-selection/1",
            "objects": objects
            or {"l": {"type": "l"}, "mu": {"type": "mu"}, "e": {"type": "e"}},
            "cuts": list(cuts),
        }
        return engine.apply(events, sel)["cutflow"][-1]["raw"]

    # the two-lepton event's pair is at 77 GeV
    assert run({"objects": ["e", "e"], "mass_window": [85, 95]}) == 2
    assert run({"objects": ["e", "e"], "mass_min": 100}) == 0
    assert (
        run(
            {"objects": ["e", "e"], "same_flavour": True, "charge": "opposite"}
        )
        == 3
    )
    assert run({"objects": ["e", "mu"], "same_flavour": True}) == 0
    assert run({"ossf_veto": {"object": "l", "window": [81, 101]}}) == 1
    assert run({"met_min": 30}) == 2
    assert run({"objects": ["mu"], "mt_min": 1}) == 2
    assert run({"within": "e", "delta_r_min": 0.1}) == 3
    assert run({"between": ["e", "mu"], "delta_r_min": 10}) == 1
    assert run({"object": "l", "n_min": 3, "pt_min": 20}) == 1
    assert run({"object": "l", "n_max": 2}) == 1
    assert run({"object": "mu", "n_min": 1, "charge": "-"}) == 0
    assert (
        run(
            {"object": "mu", "n_min": 1},
            objects={"mu": {"type": "mu", "keep_leading": 0}},
        )
        == 0
    )


def _run(events, *cuts, objects=None, **extra):
    sel = {
        "format": "heptapod-selection/1",
        "objects": objects
        or {"l": {"type": "l"}, "mu": {"type": "mu"}, "e": {"type": "e"}},
        "cuts": list(cuts),
        **extra,
    }
    return engine.apply(events, sel)


def test_scalar_sums_over_several_objects(events):
    def raw(*cuts):
        return _run(events, *cuts)["cutflow"][-1]["raw"]

    # sum pT over e and mu: 110, 92, 75 GeV; the missing pT is 40, 40, 0
    assert raw({"ht_min": 100, "object": "l"}) == 1
    assert raw({"ht_min": 100, "objects": ["e", "mu"]}) == 1
    assert raw({"ht_min": 130, "objects": ["e", "mu"], "met": True}) == 2
    assert raw({"ht_min": 130, "objects": ["e", "mu"], "met": False}) == 0
    assert raw({"ht_max": 79, "object": "e"}) == 1
    assert raw({"ht_min": 90, "ht_max": 100, "objects": ["e", "mu"]}) == 1
    # an object in two collections is counted once
    assert raw({"ht_min": 100, "objects": ["l", "e", "mu"]}) == 1
    out = _run(
        events,
        categories=[{"id": "all", "cuts": [], "bins": {"edges": [0, 100, 140, 200]}}],
        observable={"quantity": "ht", "objects": ["e", "mu"], "met": True},
    )
    assert out["categories"]["all"]["efficiency_per_bin"] == pytest.approx(
        [1 / 5, 2 / 5, 2 / 5]
    )
    rows, _, _ = engine.per_event(
        events,
        {
            "format": "heptapod-selection/1",
            "objects": {"l": {"type": "l"}},
            "observable": {"quantity": "ht", "object": "l"},
        },
    )
    assert [r[1] for r in rows] == pytest.approx([110, 92, 75], abs=1e-6)


def test_pairs_of_any_charge_and_flavour(events):
    def raw(*cuts):
        return _run(events, *cuts)["cutflow"][-1]["raw"]

    # events 1, 2: e- e+ at 91 GeV and a mu+; event 3: e- e+ at 77 GeV
    same_sign = {"object": "l", "charge": "same", "flavour": "any"}
    assert raw({"pair_veto": same_sign}) == 1
    assert raw({"pair": same_sign}) == 2
    assert raw({"pair": {**same_sign, "flavour": "same"}}) == 0
    assert raw({"pair_veto": {**same_sign, "window": [None, 1.0]}}) == 3
    ossf = {"object": "l", "charge": "opposite", "flavour": "same"}
    assert raw({"pair_veto": {**ossf, "window": [81, 101]}}) == 1
    assert raw({"ossf_veto": {"object": "l", "window": [81, 101]}}) == 1
    assert raw({"pair_veto": {**ossf, "window": [70, None]}}) == 0
    # any pair in a window, the closest taken, the rest kept
    assert (
        raw(
            {"pair": {"object": "l", "charge": "any", "flavour": "any",
                      "window": [85, 95], "closest_to": 91.1876, "as": "z"}},
            {"object": "z_rest", "n_min": 1},
        )
        == 2
    )
    # pair with opposite charge and same flavour is ossf_pair
    general = json.loads(json.dumps(SEL))
    p = general["cuts"][1].pop("ossf_pair")
    general["cuts"][1]["pair"] = {**p, "charge": "opposite", "flavour": "same"}
    a = engine.apply(events, SEL)["cutflow"]
    b = engine.apply(events, general)["cutflow"]
    assert [(s["raw"], s["sumw"]) for s in a] == [(s["raw"], s["sumw"]) for s in b]


def test_check_refuses_bad_pairs_and_sums():
    base = {"format": "heptapod-selection/1", "objects": {"l": {"type": "l"}}}

    def problems(*cuts, **extra):
        return "\n".join(engine.check({**base, "cuts": list(cuts), **extra}))

    assert problems(
        {"pair": {"object": "l", "charge": "same", "flavour": "any",
                  "window": [None, 12]}},
        {"ht_min": 100, "objects": ["l"], "met": True, "met_min": 20},
        {"ossf_pair": {"object": "l", "window": [81, 101], "as": "z"}},
        {"object": "z_rest", "n_min": 1},
        observable={"quantity": "ht", "objects": ["l", "z"], "met": True},
    ) == ""
    text = problems(
        {"pair": {"object": "l", "flavour": "both"}},
        {"pair_veto": {"object": "l", "charge": "any", "flavour": "any",
                       "window": [12, 4], "as": "x"}},
        {"ossf_veto": {"object": "l", "window": [80], "charge": "same"}},
        {"ht_min": "100", "objects": ["l", "nowhere"]},
        {"ht_min": 100, "objects": ["l"], "mass_max": 10},
        {"ht_min": 100, "object": "l", "objects": ["l"]},
        {"met": True, "met_min": 10},
        observable={"quantity": "met", "met": True},
    )
    for frag in (
        "cuts[0].pair.charge: one of opposite, same, any",
        "cuts[0].pair.flavour: one of same, any",
        "cuts[1].pair_veto: unknown keys ['as']",
        "cuts[1].pair_veto.window: [lo, hi]",
        "cuts[2].ossf_veto: unknown keys ['charge']",
        "cuts[2].ossf_veto.window: [lo, hi]",
        "cuts[3].ht_min: a number",
        "cuts[3]: 'nowhere' is not a defined object",
        "cuts[4]: an ht cut takes no other cuts, found ['mass_max']",
        "cuts[5]: an ht cut takes object or objects, not both",
        "cuts[6].met: true or false, in an ht cut",
        "observable.met: true or false, with quantity ht",
    ):
        assert frag in text, frag
    assert "'nowhere' is not a defined object" in problems(
        observable={"quantity": "ht", "objects": ["nowhere"]}
    )


def test_categories_take_the_first_match(events):
    sel = json.loads(json.dumps(SEL))
    sel["cuts"] = sel["cuts"][:1]
    sel["categories"] = [
        {"id": "hard", "cuts": [{"object": "l", "n_min": 3, "pt_min": 25}]},
        {"id": "soft", "cuts": []},
    ]
    out = engine.apply(events, sel)
    assert out["categories"]["hard"]["raw"] == 1
    assert out["categories"]["soft"]["raw"] == 1
    rows, _, _ = engine.per_event(events, sel)
    assert [r[0] for r in rows] == ["hard", "soft", None]
    assert rows[2][2] == 1.0


def test_tool_writes_and_guards(tmp_path, events):
    from tools.selection import ApplySelectionTool

    (tmp_path / "sel.json").write_text(json.dumps(SEL))
    tool = ApplySelectionTool(base_directory=str(tmp_path))
    out = json.loads(
        tool.execute(
            events_path="ev.lhe",
            selection_path="sel.json",
            output_path="out/result.json",
            require_justification=True,
        )
    )
    assert out["categories"]["SR"]["raw"] == 1
    assert (tmp_path / "out" / "result.json").exists()
    assert "escapes" in tool.execute(
        events_path="../x.lhe", selection_path="sel.json"
    )
    bad = json.loads(json.dumps(SEL))
    del bad["cuts"][0]["rationale"]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    msg = tool.execute(
        events_path="ev.lhe",
        selection_path="bad.json",
        require_justification=True,
    )
    assert "neither a cite nor a rationale" in msg


# ------------------------------------------------------------- Delphes


def _delphes_root(path):
    """A Delphes-layout ROOT file (branches nested as in Delphes's tree) of
    three events: weight 2 with two muons (isolations 0.05 and 0.3), a
    b-tagged jet, a tau-tagged jet and 80 GeV of missing pT; weight 1 with an
    electron, a muon, a photon and a jet tagged at the second b-tag working
    point only; weight 1 and empty."""
    ak = pytest.importorskip("awkward")
    uproot = pytest.importorskip("uproot")

    def lep(rows):
        keys = ("PT", "Eta", "Phi", "Charge", "IsolationVar",
                "IsolationVarRhoCorr")
        return ak.zip(
            {k: ak.Array([[r[i] for r in ev] for ev in rows])
             for i, k in enumerate(keys)}
        )

    tree = {
        "Event": ak.zip({"Weight": ak.Array([[2.0], [1.0], [1.0]])}),
        "Muon": lep([
            [(50.0, 0.5, 0.0, -1, 0.05, 0.4), (40.0, -0.5, 3.0, 1, 0.3, 0.3)],
            [(25.0, 1.0, 1.0, 1, 0.0, 0.0)],
            [],
        ]),
        "Electron": lep([[], [(30.0, -1.0, 2.0, 1, 0.0, 0.0)], []]),
        "Photon": ak.zip({
            "PT": ak.Array([[], [20.0], []]),
            "Eta": ak.Array([[], [0.2], []]),
            "Phi": ak.Array([[], [-2.0], []]),
            "IsolationVar": ak.Array([[], [0.1], []]),
            "IsolationVarRhoCorr": ak.Array([[], [0.1], []]),
        }),
        "Jet": ak.zip({
            "PT": ak.Array([[60.0, 30.0], [45.0], []]),
            "Eta": ak.Array([[0.1, 1.5], [-0.3], []]),
            "Phi": ak.Array([[1.5, -1.0], [-1.0], []]),
            "Mass": ak.Array([[8.0, 1.5], [6.0], []]),
            "BTag": ak.Array([[1, 0], [2], []]),
            "TauTag": ak.Array([[0, 1], [0], []]),
            "Charge": ak.Array([[0, -1], [1], []]),
        }),
        "MissingET": ak.zip({
            "MET": ak.Array([[80.0], [10.0], [0.0]]),
            "Phi": ak.Array([[0.0], [2.0], [0.0]]),
        }),
    }
    with uproot.recreate(str(path)) as f:
        f["Delphes"] = tree
    return path


@pytest.fixture()
def delphes(tmp_path):
    return _delphes_root(tmp_path / "delphes.root")


def _reco(objects, *cuts, **extra):
    return {"format": "heptapod-selection/1", "objects": objects,
            "cuts": list(cuts), **extra}


def test_delphes_objects_and_weights(delphes):
    def run(objects, *cuts, **extra):
        out = engine.apply(delphes, _reco(objects, *cuts, **extra))
        return [(s["raw"], s["sumw"]) for s in out["cutflow"]]

    mu = {"mu": {"type": "mu", "pt_min": 20}}
    assert run(mu)[0] == (3, 4.0)
    assert run(mu, {"object": "mu", "n_min": 1})[-1] == (2, 3.0)
    # iso_max reads IsolationVar: the 40 GeV muon (0.3) fails 0.1
    iso = {"mu": {"type": "mu", "iso_max": 0.1}}
    assert run(iso, {"object": "mu", "n_min": 2})[-1] == (0, 0.0)
    assert run(iso, {"object": "mu", "n_min": 1})[-1] == (2, 3.0)
    # the pile-up corrected variable when the delphes block asks for it
    assert run(iso, {"object": "mu", "n_min": 1},
               delphes={"isolation": "IsolationVarRhoCorr"})[-1] == (1, 1.0)
    pair = {"mu": {"type": "mu"}}
    assert run(pair, {"objects": ["mu", "mu"], "charge": "opposite",
                      "same_flavour": True, "mass_min": 50})[-1] == (1, 2.0)
    assert run({"l": {"type": "l"}}, {"object": "l", "n_min": 2})[-1] == (
        2, 3.0)
    assert run({"e": {"type": "e", "charge": "+"}},
               {"object": "e", "n_min": 1})[-1] == (1, 1.0)
    assert run({"g": {"type": "gamma", "iso_max": 0.2}},
               {"object": "g", "n_min": 1})[-1] == (1, 1.0)
    # b-tag bit 0 by default; the second working point is bit 1
    b = {"b": {"type": "b-jet", "pt_min": 30}}
    assert run(b, {"object": "b", "n_min": 1})[-1] == (1, 2.0)
    assert run(b, {"object": "b", "n_min": 1},
               delphes={"btag_bit": 1})[-1] == (1, 1.0)
    assert run({"j": {"type": "jet"}}, {"ht_min": 80, "object": "j"})[
        -1] == (1, 2.0)
    assert run({"t": {"type": "tau_h", "charge": "-"}},
               {"object": "t", "n_min": 1})[-1] == (1, 2.0)
    assert run(mu, {"met_min": 50})[-1] == (1, 2.0)
    # the 50 GeV muon is collinear with the missing pT, so mT = 0
    assert run(mu, {"objects": ["mu"], "mt_max": 10})[-1] == (1, 2.0)


def test_delphes_refuses_truth_only_cuts(delphes, tmp_path):
    for objects, cut, frag in (
        ({"mu": {"type": "mu", "prompt": True}}, {}, "prompt"),
        ({"mu": {"type": "mu", "iso_max": 0.1, "iso_cone": 0.4}}, {},
         "iso_cone"),
        ({"t": {"type": "tau"}}, {}, "tau_h is the tau-tagged jets"),
        ({"mu": {"type": "mu"}}, {"object": "mu", "n_min": 1,
                                  "from_tau": False}, "from_tau"),
    ):
        with pytest.raises(engine.SelectionError, match=frag):
            engine.apply(delphes, _reco(objects, *([cut] if cut else [])))
    with pytest.raises(ValueError, match="no isolation"):
        engine.apply(delphes, _reco({"j": {"type": "jet", "iso_max": 0.1}}))
    reco = tmp_path / "reco.jsonl"
    reco.write_text(json.dumps({"schema": "recojsonl-1.0", "event_id": 0,
                                "data": {}}) + "\n")
    with pytest.raises(engine.SelectionError, match="Delphes ROOT file"):
        engine.apply(reco, _reco({"mu": {"type": "mu"}}))


def test_tool_reads_delphes(tmp_path, delphes):
    from tools.selection import ApplySelectionTool

    sel = _reco(
        {"mu": {"type": "mu", "pt_min": 20, "iso_max": 0.1,
                "rationale": "isolated muons"}},
        {"object": "mu", "n_min": 1, "rationale": "one muon"},
        {"met_min": 50, "rationale": "the neutrino"},
    )
    (tmp_path / "sel.json").write_text(json.dumps(sel))
    tool = ApplySelectionTool(base_directory=str(tmp_path))
    out = json.loads(tool.execute(
        events_path="delphes.root", selection_path="sel.json",
        cross_section_pb=2.0, luminosity_fb=1.0, require_justification=True,
    ))
    assert out["events"] == 3
    assert out["cutflow"][-1]["efficiency"] == pytest.approx(0.5)
    assert out["categories"]["all"]["events"] == pytest.approx(1e3)


STORE = os.environ.get("HEPTAPOD_TEST_BACKGROUND_STORE", "")
TWO_L = {
    "format": "heptapod-selection/1",
    "name": "two leptons",
    "objects": {"l": {"type": "l", "pt_min": 20, "abs_eta_max": 2.5, "rationale": "x"}},
    "cuts": [{"name": "two leptons", "object": "l", "n_min": 2, "rationale": "the signature"}],
    "categories": [{"id": "SR", "cuts": [], "bins": {"edges": [0, 100, 1000]}}],
    "observable": {"quantity": "met"},
}


def test_library_sample_inputs_are_checked(tmp_path, events):
    from tools.selection import ApplySelectionTool

    (tmp_path / "sel.json").write_text(json.dumps(TWO_L))
    tool = ApplySelectionTool(base_directory=str(tmp_path))
    lib = {"experiment": "atlas-13tev-run2", "sample": "tt-2l"}
    assert "one of them" in tool.execute(selection_path="sel.json")
    assert "one of them" in tool.execute(
        events_path="ev.lhe", library_sample=lib, selection_path="sel.json"
    )
    msg = tool.execute(
        library_sample={"experiment": "atlas-13tev-run2", "sample": "nope"},
        selection_path="sel.json",
    )
    assert "no sample 'nope'" in msg and "tt-2l" in msg
    assert "background store is not set" in tool.execute(
        library_sample=lib, selection_path="sel.json"
    )


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(STORE, "atlas-13tev-run2", "samples")),
    reason="no background store (set HEPTAPOD_TEST_BACKGROUND_STORE)",
)
def test_library_sample_runs_from_the_store(tmp_path):
    from tools.selection import ApplySelectionTool

    (tmp_path / "sel.json").write_text(json.dumps(TWO_L))
    tool = ApplySelectionTool(base_directory=str(tmp_path), background_store=STORE)
    out = json.loads(
        tool.execute(
            library_sample={"experiment": "atlas-13tev-run2", "sample": "tt-2l"},
            selection_path="sel.json",
            n_events=2000,
            luminosity_fb=139.0,
        )
    )
    ls = out["library_sample"]
    assert ls["id"] == "tt-2l" and ls["experiment"].startswith("atlas-13tev-run2@")
    assert ls["cross_section_used_pb"] == pytest.approx(ls["cross_section_pb"] * ls["k_factor"])
    assert 0 < out["categories"]["SR"]["raw"] <= 2000
    both = json.loads(
        tool.execute(
            library_sample={"experiment": "atlas-13tev-run2", "sample": "tt-2l"},
            selection_paths=["sel.json", "sel.json"],
            n_events=2000,
            luminosity_fb=139.0,
        )
    )
    assert [r["library_sample"]["id"] for r in both] == ["tt-2l", "tt-2l"]
    assert both[0]["categories"]["SR"]["raw"] == out["categories"]["SR"]["raw"]


def run_all_tests() -> bool:
    return pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)


# ------------------------------------------------- the objects cache, batches

_ZLL = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "hepmc_reference", "zll.hepmc.gz")


def _zll(tmp_path):
    import shutil

    path = tmp_path / "zll.hepmc.gz"
    shutil.copy(_ZLL, path)
    return path


def _mu_sel(name="mu", cone=None):
    mu = {"type": "mu", "pt_min": 10, "abs_eta_max": 2.5, "rationale": "test"}
    if cone is not None:
        mu.update(iso_max=0.5, iso_cone=cone)
    return {"format": "heptapod-selection/1", "name": name, "objects": {"mu": mu},
            "cuts": [{"name": "two muons", "object": "mu", "n_min": 2, "rationale": "test"}]}


def test_a_complete_read_caches_the_objects_and_the_cache_gives_the_same_result(tmp_path):
    path = _zll(tmp_path)
    sel = _mu_sel(cone=0.3)
    first = engine.apply(str(path), sel)
    caches = list((tmp_path / engine.CACHE_DIR).glob("*.objects.jsonl.gz"))
    assert len(caches) == 1
    assert engine.apply(str(path), sel) == first
    # a read cut short writes no cache (this sample has three events)
    import shutil
    other = tmp_path / "b"
    other.mkdir()
    p2 = other / "softqcd.hepmc.gz"
    shutil.copy(_ZLL.replace("zll", "softqcd"), p2)
    engine.apply(str(p2), sel, n_events=1)
    assert not list((other / engine.CACHE_DIR).glob("*.objects.jsonl.gz"))


def test_isolation_in_another_cone_reads_the_full_record(tmp_path):
    path = _zll(tmp_path)
    engine.apply(str(path), _mu_sel(cone=0.4))
    assert not (tmp_path / engine.CACHE_DIR).exists() or not list(
        (tmp_path / engine.CACHE_DIR).glob("*.objects.jsonl.gz"))


def test_several_selections_in_one_read_equal_separate_runs(tmp_path):
    path = _zll(tmp_path)
    sels = [_mu_sel("a"), _mu_sel("b", cone=0.3)]
    together = engine.apply_many(str(path), sels)
    other = tmp_path / "c"
    other.mkdir()
    p2 = _zll(other)
    assert together == [engine.apply(str(p2), s) for s in sels]
