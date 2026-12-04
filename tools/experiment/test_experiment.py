"""
# test_experiment.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Experiment descriptions and the screen: the format's checks, the
statistics, the decay probability in a volume, a prompt resonance against a
simulated background, a long-lived particle in a displaced region, the
selections (cascades with pairing, bounds), user-supplied samples, the
statistics-limited background, the statistics-only limit, object threshold
overrides, and the tools.
"""

import copy
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.experiment import format as fmt  # noqa: E402
from tools.experiment import screen as scr  # noqa: E402
from tools.truth import objects as truth  # noqa: E402

SPEC = {
    "format": "heptapod-experiment/1",
    "id": "toy-collider",
    "class": "collider_pp",
    "exposure": {"sqrt_s_gev": 13000, "luminosity_fb": 100, "cite": "lumi"},
    "objects": {
        "mu": {"pt_min": 20, "abs_eta_max": 2.4, "efficiency": 1.0, "mass_resolution": 0.02, "cite": "mu"},
        "e": {"pt_min": 20, "abs_eta_max": 2.5, "efficiency": 1.0, "rationale": "a toy"},
    },
    "triggers": [{"id": "mu50", "objects": [{"type": "mu", "pt_min": 50}], "efficiency": 0.9, "cite": "trig"}],
    "regions": [
        {"id": "prompt", "regime": "prompt", "volume": {"r_max_mm": 1, "rationale": "the beam spot"}},
        {"id": "dv", "regime": "displaced", "volume": {"r_min_mm": 100, "r_max_mm": 1000, "cite": "dv"},
         "objects": {"mu": {"efficiency": 0.5, "cite": "dv"}},
         "background": {"events": 0.0, "cite": "dv"}},
    ],
    "citations": [{"id": k, "source": "toy", "locator": "-", "quote": "-"} for k in ("lumi", "mu", "trig", "dv")],
}


def _p(pt, eta, phi):
    return pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta), pt * math.cosh(eta)


def _lhe(events):
    out = ['<LesHouchesEvents version="3.0">', "<init>", "2212 2212 6500 6500 0 0 247000 247000 -4 1",
           "1.0 0.001 1.0 1", "</init>"]
    for w, parts in events:
        out += ["<event>", f" {len(parts) + 2} 1 {w:+.6e} 9.1e+01 7.5e-03 1.1e-01",
                " 2 -1 0 0 501 0 0 0 +3e2 3e2 0 0 -1", " -1 -1 0 0 0 501 0 0 -3e2 3e2 0 0 1"]
        for pid, kin in parts:
            px, py, pz, e = _p(*kin)
            out.append(f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} 0 0 1")
        out.append("</event>")
    out.append("</LesHouchesEvents>")
    return "\n".join(out) + "\n"


def _dimuon(m, pt):
    """A mu+ mu- pair of invariant mass m, each muon at this pT, at the same
    phi and opposite eta."""
    eta = math.acosh(m * m / (2 * pt * pt) + 1) / 2
    return [(13, (pt, eta, 0.3)), (-13, (pt, -eta, 0.3))]


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


# ---------------------------------------------------------------- format


def test_valid_description_has_no_problems():
    assert fmt.check(SPEC) == []


def test_missing_justification_and_background_are_problems():
    s = copy.deepcopy(SPEC)
    del s["objects"]["mu"]["cite"]
    del s["regions"][1]["background"]
    s["triggers"][0]["cite"] = "nowhere"
    probs = fmt.check(s)
    assert any("objects.mu: no cite or rationale" in p for p in probs)
    assert any("states its own background" in p for p in probs)
    assert any("'nowhere'" in p for p in probs)


def test_table_shape_is_checked():
    s = copy.deepcopy(SPEC)
    s["objects"]["mu"]["efficiency"] = {"axes": ["pt", "abs_eta"], "edges": [[20, 50, 1e9], [0, 1.2, 2.4]],
                                       "values": [[0.9, 0.8]]}
    assert any("shape [2, 2]" in p for p in fmt.check(s))


def test_mass_resolution_table():
    objs = {"mu": {"mass_resolution": {"axes": ["mass"], "edges": [[0, 200, 1000, 1e9]], "values": [0.01, 0.02, 0.04]}}}
    assert scr.mass_resolution(objs, ["mu", "mu"], 150) == 0.01
    assert scr.mass_resolution(objs, ["mu", "mu"], 500) == 0.02
    assert scr.mass_resolution(objs, ["mu", "mu"], 3000) == 0.04
    s = copy.deepcopy(SPEC)
    s["objects"]["mu"]["mass_resolution"] = {"axes": ["pt"], "edges": [[0, 1]], "values": [0.01]}
    assert any("unknown axes" in p for p in fmt.check(s))


# ---------------------------------------------------------------- statistics


def test_threshold_matches_gaussian_limit_and_zero_background():
    b = 1.0e4
    assert scr.threshold_events(b) == pytest.approx(1.645 * math.sqrt(b), rel=0.01)
    assert scr.threshold_events(0.0) == 3.0
    assert scr.threshold_events(1e-3) == 3.0
    # an uncertainty on a large background dominates
    assert scr.threshold_events(b, 0.1) == pytest.approx(1.645 * math.sqrt(b + (0.1 * b) ** 2), rel=0.1)


# ---------------------------------------------------------------- geometry


def test_decay_probability_in_a_shell():
    p = truth.P4(100.0, 0.0, 0.0, math.sqrt(100.0**2 + 10.0**2))   # m = 10, p/m = 10
    lam = 10 * 10.0                                                   # ctau = 10 mm
    vol = {"r_min_mm": 100, "r_max_mm": 1000}
    assert scr.decay_probability(p, 10.0, vol) == pytest.approx(math.exp(-100 / lam) - math.exp(-1000 / lam))
    # along the beam axis the line misses a shell
    q = truth.P4(0.0, 0.0, 100.0, math.sqrt(100.0**2 + 10.0**2))
    assert scr.decay_probability(q, 10.0, vol) == 0.0
    # a forward volume
    assert scr.decay_probability(q, 10.0, {"z_min_mm": 100, "z_max_mm": 1000, "r_max_mm": 50}) == pytest.approx(
        math.exp(-100 / lam) - math.exp(-1000 / lam))


# ---------------------------------------------------------------- the screen


def test_prompt_resonance_against_simulated_background(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 20))
    # background: 10 events in the window, 30 outside it
    bkg_events = [(1.0, _dimuon(300.0, 100.0))] * 10 + [(1.0, _dimuon(600.0, 100.0))] * 30
    bkg = _write(tmp_path, "bkg.lhe", _lhe(bkg_events))
    out = scr.screen(SPEC, sig, {"mu": 2}, signal_rate=0.1, resonance={"mass_gev": 300.0},
                     backgrounds=[{"id": "dy", "path": bkg, "cross_section_pb": 1.0}], background_rel_unc=0.0)
    (r,) = out["regions"]                       # no long-lived particle: the prompt region only
    assert r["region"] == "prompt"
    lo, hi = r["window_gev"]
    assert lo == pytest.approx(300 - 2 * 6.0) and hi == pytest.approx(300 + 2 * 6.0)
    (pt,) = r["points"]
    assert pt["efficiency"] == pytest.approx(0.9)                    # the trigger efficiency
    b = 0.9 * 10 / 40 * 1.0 * 1e5                                    # sigma * eff * L
    assert r["background_events"] == pytest.approx(b)
    assert pt["threshold_events"] == pytest.approx(scr.threshold_events(b), rel=1e-6)
    s = 0.1 * 1e5 * 0.9
    assert pt["signal_events"] == pytest.approx(s)
    assert pt["rate_limit"] == pytest.approx(pt["threshold_events"] / (1e5 * 0.9))
    assert pt["class"] == ("visible" if s / pt["threshold_events"] >= 3 else
                           "invisible" if s / pt["threshold_events"] <= 1 / 3 else "marginal")


def test_zero_selected_background_counts_at_its_bound(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(900.0, 100.0))] * 50))
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0},
                     backgrounds=[{"id": "dy", "path": bkg, "cross_section_pb": 1.0}])
    r = out["regions"][0]
    (c,) = r["background"]
    bound = 1.14 * 1.0 * 1e5 / 50
    assert c["zero_count"] and c["events"] == 0.0 and c["bound_events_68"] == pytest.approx(bound)
    # the bound is reported apart, not as a background estimate
    assert r["background_events"] == 0.0
    assert r["background_zero_count_bounds"]["events"] == pytest.approx(bound)
    assert r["background_zero_count_bounds"]["samples"] == ["dy"]
    assert "not a background prediction" in r["background_zero_count_bounds"]["label"]
    t = r["thresholds"]
    assert t["with_uncertainty"] == 3.0
    assert t["with_zero_count_bounds"] == pytest.approx(scr.threshold_events(bound, 0.3), rel=1e-6)
    assert any("selected no event" in w and "not a prediction of none" in w for w in r["warnings"])


def test_a_library_without_the_final_state_is_named(tmp_path):
    """A screen against a library with no process that makes the final state (four muons here) selects no
    background event, and says that the library lacks the final state rather than that the samples are small."""
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0) + _dimuon(300.0, 80.0))] * 5))
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 50))
    out = scr.screen(SPEC, sig, {"mu": 4}, backgrounds=[{"id": "dy", "path": bkg, "cross_section_pb": 1.0}])
    r = out["regions"][0]
    assert r["background"][0]["final_state_raw"] == 0
    assert any("no event of any background sample has the final state (4 mu)" in w for w in r["warnings"]), r
    # a sample that makes the final state but fails the selection is not this case
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0},
                     backgrounds=[{"id": "dy", "path": _write(tmp_path, "far.lhe",
                                                              _lhe([(1.0, _dimuon(900.0, 100.0))] * 50)),
                                   "cross_section_pb": 1.0}])
    r = out["regions"][0]
    assert r["background"][0]["final_state_raw"] > 0
    assert not any("even before the selection" in w for w in r["warnings"])


def test_zero_selected_background_out_of_reach_counts_as_zero(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(1000.0, 300.0))] * 5))
    low = _write(tmp_path, "low.lhe", _lhe([(1.0, _dimuon(100.0, 40.0))] * 50))
    high = _write(tmp_path, "high.lhe", _lhe([(1.0, _dimuon(3000.0, 600.0))] * 50))
    bkgs = [{"id": "below", "path": low, "cross_section_pb": 1.0, "reach": {"mass_max_gev": 500.0}},
            {"id": "above", "path": high, "cross_section_pb": 1.0, "reach": {"mass_min_gev": 2000.0}},
            {"id": "edge", "path": low, "cross_section_pb": 1.0, "reach": {"mass_max_gev": 970.0}},
            {"id": "open", "path": low, "cross_section_pb": 1.0, "reach": {"mass_min_gev": 50.0}},
            {"id": "unstated", "path": low, "cross_section_pb": 1.0}]
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 1000.0}, backgrounds=bkgs)
    r = out["regions"][0]
    assert r["window_gev"] == pytest.approx([960.0, 1040.0])
    c = {x["id"]: x for x in r["background"]}
    for k in ("below", "above"):
        assert c[k]["out_of_reach"] and c[k]["events"] == 0.0 and "zero_count" not in c[k]
    assert c["below"]["reach_gev"] == pytest.approx([0.0, 500.0 * 1.04])
    assert c["above"]["reach_gev"] == pytest.approx([2000.0 * 0.96, math.inf])
    # within the resolution of the window, an open range, or no stated reach: the 68% bound
    bound = 1.14 * 1.0 * 1e5 / 50
    for k in ("edge", "open", "unstated"):
        assert c[k]["zero_count"] and c[k]["bound_events_68"] == pytest.approx(bound) and "out_of_reach" not in c[k]
    assert r["background_events"] == 0.0
    assert r["background_zero_count_bounds"]["events"] == pytest.approx(3 * bound)


def test_reach_does_not_bound_a_window_with_jets(tmp_path):
    """Jets can come from radiation the reach does not bound, so a window that
    holds them keeps the 68% bound for a sample with no selected event."""
    spec = copy.deepcopy(SPEC)
    spec["objects"]["jet"] = {"pt_min": 30, "abs_eta_max": 2.5, "cite": "mu"}
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(1000.0, 300.0))] * 5))
    low = _write(tmp_path, "low.lhe", _lhe([(1.0, _dimuon(100.0, 40.0))] * 50))
    bkgs = [{"id": "below", "path": low, "cross_section_pb": 1.0, "reach": {"mass_max_gev": 500.0}}]
    out = scr.screen(spec, sig, {"mu": 2}, resonance={"mass_gev": 1000.0, "objects": ["mu", "mu", "jet"]},
                     backgrounds=bkgs)
    (c,) = out["regions"][0]["background"]
    assert c["zero_count"] and "out_of_reach" not in c and "reach_gev" not in c
    assert c["bound_events_68"] == pytest.approx(1.14 * 1.0 * 1e5 / 50)


def test_selected_background_counts_whatever_its_reach(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 10 + [(1.0, _dimuon(600.0, 100.0))] * 30))
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0}, background_rel_unc=0.0,
                     backgrounds=[{"id": "dy", "path": bkg, "cross_section_pb": 1.0, "reach": {"mass_max_gev": 100.0}}])
    (c,) = out["regions"][0]["background"]
    assert c["events"] == pytest.approx(0.9 * 10 / 40 * 1e5) and "out_of_reach" not in c


def _llp_jsonl(n):
    """Events with one long-lived particle (pid 9000005, m = 10 GeV, p = 100
    GeV along x) decaying to mu+ mu-, as a Pythia-style complete record."""
    E = math.sqrt(100.0**2 + 10.0**2)
    gam, bg = E / 10.0, 10.0
    rows = []
    for _ in range(n):
        parts = [
            {"id": 90, "status": -11, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": 0, "E": E},
            {"id": 9000005, "status": -62, "mother1": 0, "mother2": 0, "px": 100.0, "py": 0, "pz": 0, "E": E},
            {"id": 13, "status": 91, "mother1": 1, "mother2": 0, "px": bg * 5, "py": 5.0, "pz": 0, "E": gam * 5},
            {"id": -13, "status": 91, "mother1": 1, "mother2": 0, "px": bg * 5, "py": -5.0, "pz": 0, "E": gam * 5},
        ]
        rows.append(json.dumps({"weight": 1.0, "particles": parts}))
    return "\n".join(rows) + "\n"


def test_long_lived_particle_in_the_displaced_region(tmp_path):
    sig = _write(tmp_path, "llp.jsonl", _llp_jsonl(200))
    ctaus = [1.0, 30.0, 1000.0]
    out = scr.screen(SPEC, sig, {"mu": 2}, signal_rate=1e-3,
                     llp={"pids": [9000005], "ctau_mm": ctaus}, regions=["dv"])
    (r,) = out["regions"]
    assert r["background_events"] == 0.0
    p = truth.P4(100.0, 0.0, 0.0, math.sqrt(100.0**2 + 10.0**2))
    for pt, c in zip(r["points"], ctaus):
        geo = scr.decay_probability(p, c, {"r_min_mm": 100, "r_max_mm": 1000})
        # two muons at 50% each in this region, the trigger at 90%: a sampled efficiency
        assert pt["efficiency"] == pytest.approx(geo * 0.9 * 0.25, rel=0.35)
        assert pt["threshold_events"] == 3.0
    # the decay probability peaks where ctau * p/m is near the volume
    effs = [pt["efficiency"] for pt in r["points"]]
    assert effs[1] > effs[0] and effs[1] > effs[2]


def test_region_exposure_overrides_the_experiment(tmp_path):
    s = copy.deepcopy(SPEC)
    s["regions"][1]["exposure"] = {"luminosity_fb": 50, "cite": "lumi"}
    assert fmt.check(s) == []
    sig = _write(tmp_path, "llp.jsonl", _llp_jsonl(50))
    out = scr.screen(s, sig, {"mu": 2}, llp={"pids": [9000005], "ctau_mm": [30.0]}, regions=["dv"])
    (r,) = out["regions"]
    assert r["exposure_factor"] == 5e4
    pt = r["points"][0]
    assert pt["rate_limit"] == pytest.approx(3.0 / (5e4 * pt["efficiency"]))


def test_signal_without_long_lived_particle_is_prompt_only_and_needs_background(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 3))
    with pytest.raises(scr.ScreenError, match="no background"):
        scr.screen(SPEC, sig, {"mu": 2})


def test_background_free_screen_uses_the_zero_background_bound_and_says_so(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 4))
    with pytest.raises(scr.ScreenError, match="background_free=True"):
        scr.screen(SPEC, sig, {"mu": 2})
    out = scr.screen(SPEC, sig, {"mu": 2}, signal_rate=1e-3, background_free=True)
    for r in out["regions"]:
        assert r["background_assumed_zero"] and r["background_events"] == 0.0
        assert r["background"][0]["source"] == "assumed zero"
        for pt in r["points"]:
            assert pt["threshold_events"] == pytest.approx(scr.ZERO_BACKGROUND_EVENTS)
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 4))
    ignored = scr.screen(SPEC, sig, {"mu": 2}, background_free=True,
                         backgrounds=[{"id": "dy", "path": bkg, "cross_section_pb": 10.0}])
    assert ignored["regions"][0]["background_events"] == 0.0
    assert "not used" in ignored["regions"][0]["background"][0]["note"]


# ---------------------------------------------------------------- tools


def test_ht_trigger_and_b_tag_mistags():
    spec = copy.deepcopy(SPEC)
    spec["objects"]["jet"] = {"pt_min": 30, "abs_eta_max": 2.5, "cite": "mu"}
    spec["objects"]["b-jet"] = {"pt_min": 30, "abs_eta_max": 2.4, "efficiency": 1.0,
                                "mistag_c": 0.0, "mistag_light": 1.0, "cite": "mu"}
    spec["triggers"].append({"id": "ht500", "objects": [{"type": "ht", "pt_min": 500}], "cite": "trig"})
    assert fmt.check(spec) == []
    objs = scr.region_objects(spec, spec["regions"][0])
    ev = truth.TruthEvent(1.0)
    ev.index = 0
    ev.jets = [truth.P4(*_p(300, 0.1, 0.0)), truth.P4(*_p(250, -0.2, 3.0)), truth.P4(*_p(20, 0.0, 1.0))]
    for j in ev.jets:
        j.b, j.c = False, False
    eff, fired = scr.trigger_efficiency(ev, objs, [t for t in spec["triggers"] if t["id"] == "ht500"])
    assert fired == ["ht500"] and eff == 1.0
    ev = scr.region_response(objs).apply(ev)
    assert len(scr._passing(ev, objs, "b-jet")) == 2
    bad = copy.deepcopy(spec)
    bad["objects"]["jet"]["mistag_light"] = 0.1
    assert any("b-jet only" in s for s in fmt.check(bad))


def _lhe_raw(events):
    """An LHE file from (weight, [(pid, px, py, pz, e, m)]) events."""
    out = ['<LesHouchesEvents version="3.0">', "<init>", "11 -11 7 4 0 0 0 0 -4 1",
           "1.0 0.001 1.0 1", "</init>"]
    for w, parts in events:
        out += ["<event>", f" {len(parts) + 2} 1 {w:+.6e} 1.0e+01 7.5e-03 1.1e-01",
                " 11 -1 0 0 0 0 0 0 +7e0 7e0 0 0 1", " -11 -1 0 0 0 0 0 0 -4e0 4e0 0 0 -1"]
        for pid, px, py, pz, e, m in parts:
            out.append(f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} {m:.6e} 0 1")
        out.append("</event>")
    out.append("</LesHouchesEvents>")
    return "\n".join(out) + "\n"


def _recoil_event(m, cos_t, phi=0.4, e1=7.0, e2=4.0):
    """e+ e- -> gamma X in the lab frame, with X of mass m."""
    big_e, big_pz = e1 + e2, e1 - e2
    s = big_e**2 - big_pz**2
    eg = (s - m * m) / 2 / (big_e - big_pz * cos_t)
    sin_t = math.sqrt(1 - cos_t**2)
    g = (eg * sin_t * math.cos(phi), eg * sin_t * math.sin(phi), eg * cos_t, eg)
    x = (-g[0], -g[1], big_pz - g[2], big_e - g[3])
    return [(22, *g, 0.0), (9000001, *x, m)]


def test_missing_mass_against_the_beams(tmp_path):
    spec = copy.deepcopy(SPEC)
    spec["class"] = "collider_ee"
    spec["exposure"] = {"luminosity_fb": 100, "beam1_gev": 7.0, "beam2_gev": 4.0, "cite": "lumi"}
    spec["objects"] = {"gamma": {"e_min": 0.5, "eta_min": -1.3, "eta_max": 1.9, "efficiency": 1.0, "cite": "mu"},
                       "miss": {"mass_resolution": 0.05, "cite": "mu"}}
    spec["triggers"] = [{"id": "g1", "objects": [{"type": "gamma", "e_min": 1.0}], "cite": "trig"}]
    spec["regions"] = [spec["regions"][0]]
    assert fmt.check(spec) == []
    no_beams = copy.deepcopy(spec)
    del no_beams["exposure"]["beam2_gev"]
    assert any("beam1_gev and beam2_gev" in s for s in fmt.check(no_beams))
    sig = _write(tmp_path, "sig.lhe", _lhe_raw([(1.0, _recoil_event(4.0, c)) for c in (-0.5, 0.0, 0.3, 0.6, 0.9)]))
    out = scr.screen(spec, sig, {"gamma": 1, "miss": 1}, resonance={"mass_gev": 4.0, "objects": ["miss"]},
                     backgrounds=[{"id": "b", "events": 10.0}], truth_options={"invisible": [9000001]})
    pt = out["regions"][0]["points"][0]
    # cos 0.9 is eta 1.47 in the lab, inside; all five recoil at 4 GeV
    assert pt["efficiency"] == pytest.approx(1.0)
    assert out["regions"][0]["window_gev"] == pytest.approx([3.6, 4.4])


def _b_decay_jsonl(n):
    """Events with a prompt mu- and a mu+ from the decay of a B+ (from a b
    quark), 300 GeV apart in mass, as a Pythia-style complete record."""
    (_, (pt1, eta1, phi1)), (_, (pt2, eta2, phi2)) = _dimuon(300.0, 100.0)
    m1, m2 = _p(pt1, eta1, phi1), _p(pt2, eta2, phi2)
    b = [m2[0], m2[1], m2[2], math.sqrt(m2[3] ** 2 + 5.28 ** 2)]
    parts = [
        {"id": 90, "status": -11, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": 0, "E": 1000.0},
        {"id": 13, "status": 1, "mother1": 0, "mother2": 0, "px": m1[0], "py": m1[1], "pz": m1[2], "E": m1[3]},
        {"id": 5, "status": -71, "mother1": 0, "mother2": 0, "px": b[0], "py": b[1], "pz": b[2], "E": b[3]},
        {"id": 521, "status": -91, "mother1": 2, "mother2": 0, "px": b[0], "py": b[1], "pz": b[2], "E": b[3]},
        {"id": -13, "status": 91, "mother1": 3, "mother2": 0, "px": m2[0], "py": m2[1], "pz": m2[2], "E": m2[3]},
    ]
    return "\n".join(json.dumps({"weight": 1.0, "particles": parts}) for _ in range(n)) + "\n"


def test_nonprompt_objects_count_only_where_the_object_allows(tmp_path):
    sig = _write(tmp_path, "b.jsonl", _b_decay_jsonl(10))
    bkgs = [{"id": "b", "events": 1.0}]
    out = scr.screen(SPEC, sig, {"mu": 2}, backgrounds=bkgs)
    assert out["regions"][0]["points"][0]["efficiency"] == 0.0
    spec = copy.deepcopy(SPEC)
    spec["objects"]["mu"]["prompt_only"] = False
    assert fmt.check(spec) == []
    out = scr.screen(spec, sig, {"mu": 2}, backgrounds=bkgs)
    assert out["regions"][0]["points"][0]["efficiency"] == pytest.approx(0.9)
    bad = copy.deepcopy(SPEC)
    bad["objects"]["mu"]["prompt_only"] = "no"
    bad["objects"]["jet"] = {"pt_min": 20, "prompt_only": False, "rationale": "a toy"}
    probs = fmt.check(bad)
    assert any('mu.prompt_only: true, false or "vertex"' in s for s in probs)
    assert any("jet.prompt_only: for e, mu and gamma only" in s for s in probs)


def _onium_jsonl(n):
    """Events with a J/psi (from a c quark) decaying to mu+ mu- at the
    collision, and a mu+ from a B+ decay."""
    (_, (pt1, eta1, phi1)), (_, (pt2, eta2, phi2)) = _dimuon(3.1, 5.0)
    m1, m2 = _p(pt1, eta1, phi1), _p(pt2, eta2, phi2)
    j = [m1[k] + m2[k] for k in range(4)]
    b = _p(6.0, 1.0, 2.0)
    parts = [
        {"id": 90, "status": -11, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": 0, "E": 100.0},
        {"id": 4, "status": -71, "mother1": 0, "mother2": 0, "px": j[0], "py": j[1], "pz": j[2], "E": j[3]},
        {"id": 443, "status": -91, "mother1": 1, "mother2": 0, "px": j[0], "py": j[1], "pz": j[2], "E": j[3]},
        {"id": 13, "status": 91, "mother1": 2, "mother2": 0, "px": m1[0], "py": m1[1], "pz": m1[2], "E": m1[3]},
        {"id": -13, "status": 91, "mother1": 2, "mother2": 0, "px": m2[0], "py": m2[1], "pz": m2[2], "E": m2[3]},
        {"id": 5, "status": -71, "mother1": 0, "mother2": 0, "px": b[0], "py": b[1], "pz": b[2], "E": b[3]},
        {"id": 521, "status": -91, "mother1": 5, "mother2": 0, "px": b[0], "py": b[1], "pz": b[2], "E": b[3]},
        {"id": -13, "status": 91, "mother1": 6, "mother2": 0, "px": b[0], "py": b[1], "pz": b[2], "E": b[3]},
    ]
    return "\n".join(json.dumps({"weight": 1.0, "particles": parts}) for _ in range(n)) + "\n"


def test_vertex_keeps_muons_from_the_collision_vertex(tmp_path):
    sig = _write(tmp_path, "onium.jsonl", _onium_jsonl(4))
    rec = next(iter(truth.records(sig)))
    objs = {"mu": {"prompt_only": "vertex"}}
    ev = scr.drop_nonprompt(truth.build(rec, nonprompt=True), objs)
    assert len(ev.muons) == 2 and not any(m.displaced for m in ev.muons)
    assert len(scr.drop_nonprompt(truth.build(rec, nonprompt=True), {"mu": {}}).muons) == 0
    assert len(scr.drop_nonprompt(truth.build(rec, nonprompt=True), {"mu": {"prompt_only": False}}).muons) == 3
    spec = copy.deepcopy(SPEC)
    spec["objects"]["mu"].update(pt_min=1.0, prompt_only="vertex")
    spec["triggers"] = [{"id": "mu1", "objects": [{"type": "mu", "pt_min": 1.0}], "efficiency": 1.0, "cite": "trig"}]
    assert fmt.check(spec) == []
    out = scr.screen(spec, sig, {"mu": 2}, at_most={"mu": 2}, backgrounds=[{"id": "b", "events": 1.0}])
    assert out["regions"][0]["points"][0]["efficiency"] == pytest.approx(1.0)
    bad = copy.deepcopy(spec)
    bad["objects"]["mu"]["prompt_only"] = "vertices"
    assert any('prompt_only: true, false or "vertex"' in x for x in fmt.check(bad))


def test_at_most_bounds_the_counts(tmp_path):
    two = _dimuon(300.0, 100.0)
    third = [(13, (30.0, 0.5, 2.0))]
    sig = _write(tmp_path, "s.lhe", _lhe([(1.0, two)] * 4 + [(1.0, two + third)] * 6))
    bkgs = [{"id": "b", "events": 1.0}]
    eff = {}
    for name, cap in (("none", None), ("two", {"mu": 2}), ("three", {"mu": 3})):
        out = scr.screen(SPEC, sig, {"mu": 2}, at_most=cap, backgrounds=bkgs)
        eff[name] = out["regions"][0]["points"][0]["efficiency"]
    assert eff["none"] == pytest.approx(0.9) and eff["three"] == pytest.approx(0.9)
    assert eff["two"] == pytest.approx(0.9 * 0.4)
    with pytest.raises(scr.ScreenError, match="below the final state's minimum"):
        scr.screen(SPEC, sig, {"mu": 2}, at_most={"mu": 1}, backgrounds=bkgs)
    with pytest.raises(scr.ScreenError, match="unknown objects"):
        scr.screen(SPEC, sig, {"mu": 2}, at_most={"quark": 0}, backgrounds=bkgs)



def _four_muons():
    return [(13, (100.0, 0.2, 0.3)), (-13, (100.0, -0.4, 1.3)), (13, (100.0, 0.6, 2.3)), (-13, (100.0, -0.8, 3.3))]


def test_a_lepton_that_fails_identification_can_remain_a_track(tmp_path):
    sig = _write(tmp_path, "s.lhe", _lhe([(1.0, _four_muons())] * 4))
    rec = next(iter(truth.records(sig)))

    def response(**mu):
        return truth.Response([scr._table("mu", q, v) for q, v in mu.items()])

    def applied(resp, index=0):
        ev = truth.build(rec)
        ev.index = index
        return resp.apply(ev)

    lost = applied(response(efficiency=0.0))
    assert lost.muons == [] and lost.tracks == []
    kept = applied(response(efficiency=0.0, track_efficiency=1.0))
    assert kept.muons == [] and len(kept.tracks) == 4
    for i in range(20):
        a = applied(response(efficiency=0.5), i)
        b = applied(response(efficiency=0.5, track_efficiency=1.0), i)
        assert [m.pt for m in a.muons] == [m.pt for m in b.muons]
        assert len(b.muons) + len(b.tracks) == 4
    spec = copy.deepcopy(SPEC)
    spec["objects"]["mu"].update(efficiency=0.0, track_efficiency=1.0)
    spec["triggers"] = [{"id": "trk", "objects": [{"type": "track", "pt_min": 50}], "efficiency": 1.0, "cite": "trig"}]
    assert fmt.check(spec) == []
    bkgs = [{"id": "b", "events": 1.0}]
    out = scr.screen(spec, sig, {"track": 4}, at_most={"track": 4}, backgrounds=bkgs)
    assert out["regions"][0]["points"][0]["efficiency"] == pytest.approx(1.0)
    out = scr.screen(spec, sig, {"track": 4, "mu": 1}, backgrounds=bkgs)
    assert out["regions"][0]["points"][0]["efficiency"] == 0.0
    del spec["objects"]["mu"]["track_efficiency"]
    out = scr.screen(spec, sig, {"track": 4}, backgrounds=bkgs)
    assert out["regions"][0]["points"][0]["efficiency"] == 0.0
    bad = copy.deepcopy(SPEC)
    bad["objects"]["gamma"] = {"pt_min": 20, "track_efficiency": 1.0, "rationale": "a toy"}
    assert any("gamma.track_efficiency: for e and mu only" in x for x in fmt.check(bad))


def test_at_least_three_of_four_tracks_identified_as_muons(tmp_path):
    n = 4000
    sig = _write(tmp_path, "s.lhe", _lhe([(1.0, _four_muons())] * n))
    spec = copy.deepcopy(SPEC)
    spec["objects"]["mu"].update(efficiency=0.5, track_efficiency=1.0)
    spec["triggers"] = [{"id": "trk", "objects": [{"type": "track", "pt_min": 50}], "efficiency": 1.0, "cite": "trig"}]
    out = scr.screen(spec, sig, {"track": 4, "mu": 3}, at_most={"track": 4},
                     backgrounds=[{"id": "b", "events": 1.0}])
    p = 5 / 16                                   # four or three of four, each identified with probability 1/2
    assert out["regions"][0]["points"][0]["efficiency"] == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / n))

def test_photons_from_a_pi0_are_visible_to_the_missing_mass():
    # a pi0 (from a quark) carrying the whole initial state decays to two
    # photons; the beams are set to the photons' sum
    g1, g2 = (1.0, 0.0, 2.0, math.sqrt(5.0)), (-1.0, 0.0, 1.0, math.sqrt(2.0))
    s = tuple(a + b for a, b in zip(g1, g2))
    rows = [(90, -11, 0, 0, s), (1, -71, 0, 0, s), (111, -91, 1, 0, s), (22, 91, 2, 0, g1), (22, 91, 2, 0, g2)]
    cols = {"id": [r[0] for r in rows], "status": [r[1] for r in rows], "mother1": [r[2] for r in rows],
            "mother2": [r[3] for r in rows], "px": [r[4][0] for r in rows], "py": [r[4][1] for r in rows],
            "pz": [r[4][2] for r in rows], "e": [r[4][3] for r in rows]}
    spec = {"exposure": {"beam1_gev": s[3] / 2 + s[2] / 2, "beam2_gev": s[3] / 2 - s[2] / 2}}
    for prompt_only, mass in ((True, math.sqrt(s[3] ** 2 - s[2] ** 2)), (False, 0.0)):
        objs = scr.region_objects({**spec, "objects": {"gamma": {"e_min": 0.1, "prompt_only": prompt_only},
                                                       "miss": {}}}, {})
        ev = truth.build(truth._pythia_record(cols, 1.0), nonprompt=True)
        scr.drop_nonprompt(ev, objs)
        assert scr._missing(ev, objs).m == pytest.approx(mass, abs=1e-6)


def test_eta_window_and_momentum_cut():
    d = {"pt_min": 0.5, "p_min": 10.0, "eta_min": 2.0, "eta_max": 4.5}
    inside = truth.P4(*_p(1.0, 3.5, 0.0))  # p = 16.5 GeV
    soft = truth.P4(*_p(1.0, 2.5, 0.0))  # p = 6.1 GeV
    central = truth.P4(*_p(20.0, 1.0, 0.0))
    assert scr._accepted(inside, d) and not scr._accepted(soft, d) and not scr._accepted(central, d)
    assert not scr._accepted(truth.P4(*_p(20.0, 1.0, 0.0)), {"abs_eta_min": 1.5})
    bad = copy.deepcopy(SPEC)
    bad["objects"]["mu"]["eta_min"] = 3.0
    bad["objects"]["mu"]["eta_max"] = 2.0
    assert any("eta_min must be below eta_max" in s for s in fmt.check(bad))


def test_long_lived_particle_from_a_meson_decay():
    """pi0 -> gamma A', A' -> mu+ mu-: the muons are prompt only when A' is
    declared long-lived."""
    from tools.truth.objects import Record

    rows = [  # pid, status, mother1, mother2, (px, py, pz, e); row 0 is Pythia's system line
        (90, -11, 0, 0, (0, 0, 0, 13000)),
        (2212, -12, 0, 0, (0, 0, 6500, 6500)),
        (2212, -12, 0, 0, (0, 0, -6500, 6500)),
        (111, -91, 1, 0, (0, 0, 300, 300.0)),
        (22, 91, 3, 0, (0, 0, 100, 100.0)),
        (9000005, -91, 3, 0, (0, 0, 200, 200.0)),
        (13, 91, 5, 0, (5, 1, 90, 90.15)),
        (-13, 91, 5, 0, (-5, -1, 110, 110.12)),
    ]
    status = [r[1] for r in rows]
    parents = truth._pythia_parents(status, [r[2] for r in rows], [r[3] for r in rows])
    rec = Record([r[0] for r in rows], status, *[[r[4][i] for r in rows] for i in range(4)],
                 parents, 1.0, [s > 0 for s in status])
    assert truth.build(rec).muons == []
    assert len(truth.build(rec, long_lived=[9000005]).muons) == 2
    # a malformed record whose parents form a cycle is built, not looped on
    cyc = Record([13, -13], [1, 1], [1, -1], [0, 0], [10, -10], [10.01, 10.01], [[1], [0]], 1.0, [True, True])
    assert len(truth.build(cyc).muons) == 2


def test_charged_hadrons_and_track_trigger():
    spec = copy.deepcopy(SPEC)
    spec["objects"]["h"] = {"p_min": 0.5, "efficiency": 1.0, "cite": "mu"}
    spec["triggers"].append({"id": "two-track", "objects": [{"type": "track", "n_min": 2, "pt_min": 0.3}], "cite": "trig"})
    assert fmt.check(spec) == []
    objs = scr.region_objects(spec, spec["regions"][0])
    ev = truth.TruthEvent(1.0)
    ev.index = 0
    ev.hadrons = [truth.P4(*_p(1.0, 0.2, 0.0), 211, 1), truth.P4(*_p(0.8, -0.3, 3.0), -211, -1)]
    eff, fired = scr.trigger_efficiency(ev, objs, [t for t in spec["triggers"] if t["id"] == "two-track"])
    assert fired == ["two-track"]
    assert len(scr._passing(ev, objs, "track")) == 2


def test_tools(tmp_path):
    from tools.experiment.tool import CheckExperimentTool, ScreenExperimentTool

    (tmp_path / "exp.json").write_text(json.dumps(SPEC))
    _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    ok = json.loads(CheckExperimentTool(base_directory=str(tmp_path)).execute(experiment_path="exp.json"))
    assert ok["ok"]
    out = json.loads(ScreenExperimentTool(base_directory=str(tmp_path)).execute(
        experiment_path="exp.json", signal_path="sig.lhe", final_state={"mu": 2}, signal_rate=0.01,
        resonance={"mass_gev": 300.0}, backgrounds=[{"id": "dy", "path": "bkg.lhe", "cross_section_pb": 0.001}],
        output_path="out/screen.json"))
    assert out["regions"][0]["points"][0]["class"] in ("visible", "marginal", "invisible")
    assert (tmp_path / "out" / "screen.json").exists()
    sel = json.loads(ScreenExperimentTool(base_directory=str(tmp_path)).execute(
        experiment_path="exp.json", signal_path="sig.lhe", final_state={"mu": 2},
        selection=[{"id": "z", "objects": {"mu": 2}, "mass_gev": 300.0}, {"quantity": "met", "max_gev": 60}],
        object_thresholds={"mu": {"pt_min": 25}},
        backgrounds=[{"id": "dy", "path": "bkg.lhe", "cross_section_pb": 0.001, "cite": "a toy"}]))
    r = sel["regions"][0]
    assert r["background"][0]["sample"] == "user-supplied" and set(r["points"][0]["rate_limits"]) == {
        "with_uncertainty", "stat_only", "with_zero_count_bounds", "resolved_with_uncertainty", "resolved_stat_only"}
    assert r["object_thresholds_changed"] == {"mu": {"pt_min": [20, 25]}}
    bad = ScreenExperimentTool(base_directory=str(tmp_path)).execute(
        experiment_path="../exp.json", signal_path="sig.lhe", final_state={"mu": 2})
    assert "Access Denied" in bad


# ---------------------------------------------------------------- selections and backgrounds


def _boost(p, b):
    """The four-vector p = (px, py, pz, e) boosted by the velocity b = (bx, by, bz)."""
    b2 = sum(x * x for x in b)
    if b2 == 0:
        return p
    g = 1 / math.sqrt(1 - b2)
    bp = sum(x * y for x, y in zip(b, p[:3]))
    k = (g - 1) * bp / b2 + g * p[3]
    return tuple(p[i] + k * b[i] for i in range(3)) + (g * (p[3] + bp),)


def _two_body(parent, m, phi):
    """Massless daughters of a parent four-vector of mass m, back to back at azimuth phi in its rest
    frame, in the transverse plane."""
    d = (m / 2 * math.cos(phi), m / 2 * math.sin(phi), 0.0, m / 2)
    b = tuple(x / parent[3] for x in parent[:3])
    return [_boost(d, b), _boost((-d[0], -d[1], 0.0, m / 2), b)]


def _cascade(big_m, m, pid, n, phis=None):
    """n events of a parent of mass big_m at rest decaying to two states of mass m along x, each to two
    massless particles pid in the transverse plane, at rest-frame angles from the state's direction
    between 60 and 120 degrees (so that every particle has pT above 30 GeV for big_m 300, m 50)."""
    p = math.sqrt((big_m / 2) ** 2 - m * m)
    out = []
    for k in range(n):
        a = phis[k] if phis else math.radians(60 + 60 * k / max(n - 1, 1))
        x1, x2 = (p, 0.0, 0.0, big_m / 2), (-p, 0.0, 0.0, big_m / 2)
        parts = _two_body(x1, m, a) + _two_body(x2, m, math.pi - a)
        out.append((1.0, [(pid, *v, 0.0) for v in parts]))
    return out


def _lhe4(events):
    """An LHE file at the LHC from (weight, [(pid, px, py, pz, e, m)]) events."""
    out = ['<LesHouchesEvents version="3.0">', "<init>", "2212 2212 6500 6500 0 0 247000 247000 -4 1",
           "1.0 0.001 1.0 1", "</init>"]
    for w, parts in events:
        out += ["<event>", f" {len(parts) + 2} 1 {w:+.6e} 9.1e+01 7.5e-03 1.1e-01",
                " 21 -1 0 0 501 502 0 0 +3e2 3e2 0 0 -1", " 21 -1 0 0 502 501 0 0 -3e2 3e2 0 0 1"]
        for pid, px, py, pz, e, m in parts:
            out.append(f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} {m:.6e} 0 1")
        out.append("</event>")
    out.append("</LesHouchesEvents>")
    return "\n".join(out) + "\n"


def _photon_spec():
    spec = copy.deepcopy(SPEC)
    spec["objects"]["gamma"] = {"pt_min": 25, "abs_eta_max": 2.4, "efficiency": 1.0, "mass_resolution": 0.02,
                                "cite": "mu"}
    spec["triggers"].append({"id": "g25", "objects": [{"type": "gamma", "pt_min": 25}], "efficiency": 0.9,
                             "cite": "trig"})
    assert fmt.check(spec) == []
    return spec


CASCADE = [{"id": "x1", "objects": {"gamma": 2}, "mass_gev": 50.0},
           {"id": "x2", "objects": ["gamma", "gamma"], "mass_gev": 50.0},
           {"id": "parent", "of": ["x1", "x2"], "mass_gev": 300.0}]


def test_a_two_step_cascade_pairs_like_objects(tmp_path):
    spec = _photon_spec()
    sig = _write(tmp_path, "sig.lhe", _lhe4(_cascade(300.0, 50.0, 22, 20)))
    # four photons at the parent mass with pairs at 120 GeV, and pairs at 50 GeV under a heavier parent
    off_pairs = _write(tmp_path, "pairs.lhe", _lhe4(_cascade(300.0, 120.0, 22, 20)))
    off_parent = _write(tmp_path, "parent.lhe", _lhe4(_cascade(500.0, 50.0, 22, 20)))
    bkgs = [{"id": "pairs", "path": off_pairs, "cross_section_pb": 1.0, "cite": "a toy"},
            {"id": "parent", "path": off_parent, "cross_section_pb": 1.0, "cite": "a toy"}]
    out = scr.screen(spec, sig, {"gamma": 4}, selection=CASCADE, backgrounds=bkgs, background_rel_unc=0.0)
    r = out["regions"][0]
    assert r["points"][0]["efficiency"] == pytest.approx(0.9)        # every event, at the trigger's efficiency
    rng = {c["id"]: c["range_gev"] for c in r["selection_gev"]}
    assert rng["x1"] == pytest.approx([48.0, 52.0]) and rng["parent"] == pytest.approx([288.0, 312.0])
    assert r["window_gev"] is None and out["pairing"] == "best"
    c = {x["id"]: x for x in r["background"]}
    assert c["pairs"]["selected_raw"] == 0 and c["parent"]["selected_raw"] == 0
    # the leading photons do not make a pair at 50 GeV in most events: pairing matters
    lead = scr.screen(spec, sig, {"gamma": 4}, selection=CASCADE, pairing="leading", background_free=True)
    assert lead["regions"][0]["points"][0]["efficiency"] < 0.5
    # without the parent window the heavier parent passes
    two = scr.screen(spec, sig, {"gamma": 4}, selection=CASCADE[:2], backgrounds=bkgs)
    c = {x["id"]: x for x in two["regions"][0]["background"]}
    assert c["parent"]["selected_raw"] == 20 and c["pairs"]["selected_raw"] == 0


def test_upper_bounds_on_a_mass_and_on_met(tmp_path):
    def with_nu(pt):
        return [(1.0, _dimuon(40.0, 30.0) + [(12, (pt, 0.0, 2.0))])] * 10

    sig = _write(tmp_path, "sig.lhe", _lhe(with_nu(10.0)))
    heavy = _write(tmp_path, "heavy.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 10))
    met = _write(tmp_path, "met.lhe", _lhe(with_nu(100.0)))
    bkgs = [{"id": "heavy", "path": heavy, "cross_section_pb": 1.0},
            {"id": "met", "path": met, "cross_section_pb": 1.0}]
    sel = [{"id": "low", "objects": {"mu": 2}, "max_gev": 100.0}, {"quantity": "met", "max_gev": 60.0}]
    spec = copy.deepcopy(SPEC)
    spec["triggers"][0]["objects"][0]["pt_min"] = 20
    out = scr.screen(spec, sig, {"mu": 2}, selection=sel, backgrounds=bkgs)
    r = out["regions"][0]
    assert r["points"][0]["efficiency"] == pytest.approx(0.9)
    c = {x["id"]: x for x in r["background"]}
    assert c["heavy"]["selected_raw"] == 0 and c["met"]["selected_raw"] == 0
    assert {x["id"]: x["range_gev"] for x in r["selection_gev"]} == {"low": [0.0, 100.0], "met-2": [0.0, 60.0]}
    # a lower bound keeps the heavy pair, and the MET cut is what removes the other
    out = scr.screen(spec, sig, {"mu": 2}, selection=[{"objects": ["mu", "mu"], "min_gev": 200.0}], backgrounds=bkgs)
    c = {x["id"]: x for x in out["regions"][0]["background"]}
    assert out["regions"][0]["points"][0]["efficiency"] == 0.0 and c["heavy"]["selected_raw"] == 10
    out = scr.screen(spec, sig, {"mu": 2}, selection=sel[:1], backgrounds=bkgs)
    assert {x["id"]: x["selected_raw"] for x in out["regions"][0]["background"]}["met"] == 10


def test_a_selection_is_checked():
    for sel, msg in [([{"objects": ["mu"], "mass_gev": 1.0, "max_gev": 2.0}], "mass_gev"),
                     ([{"objects": ["mu"]}], "mass_gev"),
                     ([{"of": ["nope"], "mass_gev": 1.0}], "not earlier"),
                     ([{"quantity": "pt", "max_gev": 1.0}], "quantity"),
                     ([{"objects": ["muon"], "min_gev": 1.0}], "unknown objects"),
                     ([{"id": "a", "objects": ["mu"], "min_gev": 1}, {"id": "a", "objects": ["mu"], "min_gev": 1}],
                      "twice")]:
        with pytest.raises(scr.ScreenError, match=msg):
            scr.check_selection(sel)
    with pytest.raises(scr.ScreenError, match="not both"):
        scr.screen(SPEC, "x", {"mu": 2}, resonance={"mass_gev": 1.0}, selection=[{"objects": ["mu"], "min_gev": 1}])


def test_user_supplied_samples_are_marked_and_normalised(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 10 + [(1.0, _dimuon(600.0, 100.0))] * 30))
    s = {"id": "dy", "path": bkg, "cross_section_pb": 1.0, "cite": "a generator run",
         "generator_cuts": "m_mumu > 50 GeV"}
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0}, background_rel_unc=0.0,
                     backgrounds=[s, dict(s, id="dy-filtered", n_generated=80), {"id": "pub", "events": 2.0, "cite": "x"}])
    c = {x["id"]: x for x in out["regions"][0]["background"]}
    assert c["dy"]["sample"] == "user-supplied" and c["dy"]["cite"] == "a generator run"
    assert c["dy"]["generator_cuts"] == "m_mumu > 50 GeV" and "note" not in c["dy"]
    assert c["dy"]["events"] == pytest.approx(0.9 * 10 / 40 * 1e5)
    assert c["dy"]["events_per_generated"] == pytest.approx(1e5 / 40)
    # the file keeps 40 of 80 generated events: half the efficiency
    assert c["dy-filtered"]["events"] == pytest.approx(c["dy"]["events"] / 2)
    assert c["dy-filtered"]["n_generated"] == 80
    assert c["pub"]["source"] == "published" and c["pub"]["sample"] == "user-supplied"
    out = scr.screen(SPEC, sig, {"mu": 2}, backgrounds=[dict(s, cite=None)])
    assert "no cite" in out["regions"][0]["background"][0]["note"]
    with pytest.raises(scr.ScreenError, match="n_generated"):
        scr.screen(SPEC, sig, {"mu": 2}, backgrounds=[dict(s, n_generated=10)])


def test_statistics_limited_background_is_reported_apart(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    resolved = _write(tmp_path, "resolved.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 20 + [(1.0, _dimuon(600.0, 100.0))] * 80))
    few = _write(tmp_path, "few.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 2 + [(1.0, _dimuon(600.0, 100.0))] * 98))
    none = _write(tmp_path, "none.lhe", _lhe([(1.0, _dimuon(900.0, 100.0))] * 50))
    bkgs = [{"id": "resolved", "path": resolved, "cross_section_pb": 0.01},
            {"id": "few", "path": few, "cross_section_pb": 0.01},
            {"id": "none", "path": none, "cross_section_pb": 1.0}]
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0}, backgrounds=bkgs, background_rel_unc=0.0)
    r = out["regions"][0]
    c = {x["id"]: x for x in r["background"]}
    assert c["none"]["zero_count"] and c["few"]["few_count"] and not c["resolved"].get("few_count")
    b_res = 0.9 * 20 / 100 * 0.01 * 1e5                      # 180 events
    b_few = 0.9 * 2 / 100 * 0.01 * 1e5                        # 18
    b_zero = 1.14 * 1e5 / 50                                  # 2280
    sl = r["statistics_limited"]
    assert r["background_events"] == pytest.approx(b_res + b_few)          # the bound is not in the estimate
    assert r["background_zero_count_bounds"]["events"] == pytest.approx(b_zero)
    assert sl["events"] == pytest.approx(b_few) and sl["zero_count_bound_events"] == pytest.approx(b_zero)
    assert sl["dominates"] and sl["few_count_below"] == 10
    assert r["background_events_resolved"] == pytest.approx(b_res)
    s = {x["id"]: x for x in sl["samples"]}
    assert set(s) == {"few", "none"}
    assert s["few"]["generated_to_resolve"] == 500                         # 100 x 10 / 2
    assert s["none"]["generated_to_resolve"] == math.ceil(1.14 * 1e5 / (0.1 * b_res))     # bound <= 18 events
    t = r["thresholds"]
    assert t["resolved_stat_only"] == pytest.approx(scr.threshold_events(b_res))
    pt = r["points"][0]
    assert pt["rate_limits"]["with_uncertainty"] == pytest.approx(pt["rate_limit"])
    assert pt["rate_limits"]["resolved_stat_only"] < pt["rate_limit"]
    assert t["with_zero_count_bounds"] == pytest.approx(scr.threshold_events(b_res + b_few + b_zero))
    assert pt["rate_limits"]["with_zero_count_bounds"] > pt["rate_limit"]
    assert any("reported apart (background_zero_count_bounds)" in w for w in r["warnings"])


def test_stat_only_limit_beside_the_limit_with_uncertainty(tmp_path):
    sig = _write(tmp_path, "sig.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 5))
    bkg = _write(tmp_path, "bkg.lhe", _lhe([(1.0, _dimuon(300.0, 100.0))] * 20))
    bkgs = [{"id": "big", "path": bkg, "cross_section_pb": 10.0}]   # 9e5 events in the window
    out = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0}, backgrounds=bkgs, background_rel_unc=0.3)
    r = out["regions"][0]
    b = r["background_events"]
    t = r["thresholds"]
    assert t["with_uncertainty"] == pytest.approx(scr.threshold_events(b, 0.3), rel=1e-6)
    assert t["stat_only"] == pytest.approx(scr.threshold_events(b, 0.0), rel=1e-6)
    assert t["stat_only"] == pytest.approx(1.645 * math.sqrt(b), rel=0.01)
    assert t["with_uncertainty"] > 100 * t["stat_only"]
    pt = r["points"][0]
    assert pt["rate_limits"]["stat_only"] == pytest.approx(t["stat_only"] / (1e5 * pt["efficiency"]))
    assert any("below the stated background uncertainty" in w for w in r["warnings"])
    # a small background with a small uncertainty: no warning
    small = scr.screen(SPEC, sig, {"mu": 2}, resonance={"mass_gev": 300.0}, background_rel_unc=0.05,
                       backgrounds=[dict(bkgs[0], cross_section_pb=1e-4)])
    assert "warnings" not in small["regions"][0]


def test_object_thresholds_change_the_acceptance_and_are_recorded(tmp_path):
    spec = _photon_spec()
    # photons of 20 GeV: below the description's 25 GeV threshold
    ev = [(1.0, [(22, (20.0, 0.0, 0.0)), (22, (20.0, 0.0, 3.0)), (13, (60.0, 0.5, 1.0)), (-13, (60.0, -0.5, 4.0))])]
    sig = _write(tmp_path, "sig.lhe", _lhe(ev * 5))
    base = scr.screen(spec, sig, {"gamma": 2}, background_free=True)
    assert base["regions"][0]["points"][0]["efficiency"] == 0.0
    out = scr.screen(spec, sig, {"gamma": 2}, background_free=True, object_thresholds={"gamma": {"pt_min": 15}})
    r = out["regions"][0]
    assert r["points"][0]["efficiency"] == pytest.approx(0.9)          # the muon trigger fires
    assert out["object_thresholds"] == {"gamma": {"pt_min": 15}}
    assert r["object_thresholds_changed"] == {"gamma": {"pt_min": [25, 15]}}
    assert "object_thresholds" in out["rules"]
    with pytest.raises(scr.ScreenError, match="unknown keys"):
        scr.screen(spec, sig, {"gamma": 2}, background_free=True, object_thresholds={"gamma": {"efficiency": 0.5}})
    with pytest.raises(scr.ScreenError, match="set e and mu"):
        scr.screen(spec, sig, {"gamma": 2}, background_free=True, object_thresholds={"l": {"pt_min": 5}})
    with pytest.raises(scr.ScreenError, match="has no object"):
        scr.screen(SPEC, sig, {"mu": 2}, background_free=True, object_thresholds={"jet": {"pt_min": 5}})


# ---------------------------------------------------------------- the laboratory frame of unequal beams


def _b_factory():
    spec = copy.deepcopy(SPEC)
    spec["class"] = "collider_ee"
    spec["exposure"] = {"luminosity_fb": 100, "beam1_gev": 7.0, "beam2_gev": 4.0, "beam1_pid": 11,
                        "beam2_pid": -11, "cite": "lumi"}
    spec["objects"] = {"mu": {"p_min": 0.5, "eta_min": -0.8, "eta_max": 2.0, "efficiency": 1.0, "cite": "mu"}}
    spec["triggers"] = [{"id": "mu1", "objects": [{"type": "mu", "p_min": 0.5}], "cite": "trig"}]
    spec["regions"] = [spec["regions"][0]]
    return spec


def _ee_lhe(beams, events):
    """An LHE file with these beams ((pid, energy) along +z, along -z) and (pid, (pT, eta, phi)) events."""
    (p1, e1), (p2, e2) = beams
    out = ['<LesHouchesEvents version="3.0">', "<init>", f"{p1} {p2} {e1} {e2} 0 0 0 0 -4 1",
           "1.0 0.001 1.0 1", "</init>"]
    for parts in events:
        out += ["<event>", f" {len(parts) + 2} 1 +1.0e+00 1.0e+01 7.5e-03 1.1e-01",
                f" {p1} -1 0 0 0 0 0 0 {e1:+.6e} {e1:.6e} 0 0 1", f" {p2} -1 0 0 0 0 0 0 {-e2:+.6e} {e2:.6e} 0 0 -1"]
        for pid, kin in parts:
            px, py, pz, e = _p(*kin)
            out.append(f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} 0 0 1")
        out.append("</event>")
    out.append("</LesHouchesEvents>")
    return "\n".join(out) + "\n"


# a muon pair back to back in the c.m. frame at eta +-1: the backward muon is outside eta > -0.8 unless
# boosted along the 7 GeV beam (beta gamma 0.28 shifts the rapidity of a massless particle by 0.276)
_PAIR = [(13, (2.0, 1.0, 0.0)), (-13, (2.0, -1.0, math.pi))]


def test_lab_frame_of_unequal_beams():
    spec = _b_factory()
    beta = 3.0 / 11.0
    cm = scr.lab_frame(spec, ((11, 5.29), (-11, 5.29)))
    assert cm["frame"] == "c.m." and cm["boost_beta_z"] == pytest.approx(beta) and not cm["rotated"]
    assert cm["boost_beta_gamma"] == pytest.approx(0.28, abs=0.005)            # the quoted boost (cite beams)
    assert "warning" not in cm                                                  # 10.58 against 2 sqrt(28) = 10.58
    # MadGraph's e+ e- > ...: the positron is beam 1, along +z; turned so the electron is
    assert scr.lab_frame(spec, ((-11, 5.29), (11, 5.29)))["rotated"]
    assert scr.lab_frame(spec, ((11, 7.0), (-11, 4.0))) == {
        "event_beams_gev": [7.0, 4.0], "event_beam_pids": [11, -11], "laboratory_beams_gev": [7.0, 4.0],
        "frame": "laboratory", "boost_beta_z": 0.0, "rotated": False}
    assert scr.lab_frame(spec, ((-11, 4.0), (11, 7.0)))["rotated"]
    # the laboratory's energies on the wrong particles (a 7 GeV positron): taken as they stand, with a warning
    wrong = scr.lab_frame(spec, ((-11, 7.0), (11, 4.0)))
    assert wrong["frame"] == "laboratory" and not wrong["rotated"] and "pid -11" in wrong["warning"]
    assert "c.m. energy" in scr.lab_frame(spec, ((11, 5.0), (-11, 5.0)))["warning"]
    with pytest.raises(scr.ScreenError, match="neither the experiment's"):
        scr.lab_frame(spec, ((11, 6.0), (-11, 3.0)))
    assert scr.lab_frame(spec, None)["frame"] == "not recorded"
    assert scr.lab_frame(SPEC, ((2212, 6500.0), (2212, 6500.0))) is None        # no beams stated
    # the boost takes the c.m. beams to the laboratory's
    e = 5.29
    rec = truth.Record([11, -11], [-1, -1], [0, 0], [0, 0], [e, -e], [e, e], [[], []])
    scr.to_lab(rec, cm)
    assert rec.e == pytest.approx([7.0, 4.0], rel=2e-3) and rec.pz == pytest.approx([7.0, -4.0], rel=2e-3)


def test_a_cm_frame_signal_is_boosted_to_the_laboratory(tmp_path):
    spec = _b_factory()
    cm = _write(tmp_path, "cm.lhe", _ee_lhe(((11, 5.29), (-11, 5.29)), [_PAIR] * 4))
    out = scr.screen(spec, cm, {"mu": 2}, background_free=True)
    assert out["regions"][0]["points"][0]["efficiency"] == pytest.approx(1.0)
    assert out["signal_frame"]["frame"] == "c.m." and "boosted to the laboratory frame" in out["signal_frame"]["note"]
    assert "frame" in out["rules"]
    # the same events taken as they stand (beams already the laboratory's) lose the backward muon
    lab = _write(tmp_path, "lab.lhe", _ee_lhe(((11, 7.0), (-11, 4.0)), [_PAIR] * 4))
    unboosted = scr.screen(spec, lab, {"mu": 2}, background_free=True)
    assert unboosted["regions"][0]["points"][0]["efficiency"] == 0.0
    assert unboosted["signal_frame"]["frame"] == "laboratory"
    # positron along +z in the c.m. frame (MadGraph's e+ e- > ...): turned, then boosted
    flipped = [[(13, (2.0, -1.0, 0.0)), (-13, (2.0, 1.0, math.pi))]] * 4
    pos = _write(tmp_path, "pos.lhe", _ee_lhe(((-11, 5.29), (11, 5.29)), flipped))
    out = scr.screen(spec, pos, {"mu": 2}, background_free=True)
    assert out["signal_frame"]["rotated"] and out["regions"][0]["points"][0]["efficiency"] == pytest.approx(1.0)
    # a background sample in the c.m. frame is boosted too, and says so
    out = scr.screen(spec, lab, {"mu": 2}, backgrounds=[{"id": "b", "path": cm, "cross_section_pb": 1.0}])
    (c,) = out["regions"][0]["background"]
    assert c["frame"]["frame"] == "c.m." and c["selected_raw"] == 4


def test_beams_of_a_full_record(tmp_path):
    e = 5.29
    rows = [{"id": 90, "status": -11, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": 0, "E": 2 * e},
            {"id": 11, "status": -12, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": e, "E": e},
            {"id": -11, "status": -12, "mother1": 0, "mother2": 0, "px": 0, "py": 0, "pz": -e, "E": e},
            {"id": 13, "status": 1, "mother1": 1, "mother2": 2, "px": 1, "py": 0, "pz": 1, "E": math.sqrt(2)}]
    path = _write(tmp_path, "ev.jsonl", json.dumps({"weight": 1.0, "particles": rows}) + "\n")
    assert scr.file_beams(path) == ((11, e), (-11, e))


# ---------------------------------------------------------------- track and charged-hadron mass resolution


def test_a_mass_of_tracks_has_the_tracks_resolution():
    objs = {"mu": {"mass_resolution": 0.01}, "e": {"mass_resolution": 0.02}, "h": {"resolution": 0.003}}
    assert scr.mass_resolution(objs, ["track", "track"], 1.0) == 0.02
    assert scr.mass_resolution({"h": {"resolution": 0.003}}, ["track", "track"], 1.0) == pytest.approx(0.003 / math.sqrt(2))
    with pytest.raises(scr.ScreenError, match="no mass resolution"):
        scr.mass_resolution({"gamma": {}}, ["track", "track"], 1.0)


def test_belle2_charged_hadrons_have_the_tracks_resolutions():
    from tools.experiment import library

    spec = json.loads((library.find_entry("belle2-run1") / "entry.json").read_text())
    objs = scr.region_objects(spec, spec["regions"][0])
    h, mu = objs["h"], objs["mu"]
    assert h["resolution"] == mu["resolution"] and h["mass_resolution"] == mu["mass_resolution"]
    assert {"pt-res", "mumu-mres"} <= set(h["cite"])
    for m in (0.3, 0.775, 3.0):
        r = scr.mass_resolution(objs, ["h", "h"], m)
        assert r == scr.mass_resolution(objs, ["mu", "mu"], m)
        assert scr.mass_resolution(objs, ["track", "track"], m) == r
    exp = spec["exposure"]
    assert (exp["beam1_gev"], exp["beam2_gev"], exp["beam1_pid"], exp["beam2_pid"]) == (7, 4, 11, -11)
    # a six-track window, as the dark Higgs search asks, compiles
    sel = scr.check_selection([{"id": "a", "objects": {"track": 2}, "mass_gev": 0.775},
                               {"id": "b", "objects": {"track": 2}, "mass_gev": 0.775},
                               {"id": "hp", "of": ["a", "b"], "mass_gev": 3.0}])
    plan = scr.compile_selection(sel, objs)
    assert plan[0]["hi"] - plan[0]["lo"] == pytest.approx(2 * 2 * 0.0087 * 0.775)


def test_beam_pids_are_checked():
    spec = _b_factory()
    assert fmt.check(spec) == []
    spec["exposure"]["beam1_pid"] = "electron"
    assert any("beam1_pid" in p for p in fmt.check(spec))


# ---------------------------------------------------------------- misidentification


def _fake_spec(rate=0.01, rel_unc=0.4, **extra):
    spec = _photon_spec()
    spec["objects"]["gamma"]["pt_min"] = 15
    spec["objects"]["jet"] = {"pt_min": 20, "abs_eta_max": 4.5, "efficiency": 1.0, "rationale": "a toy"}
    spec["misidentification"] = [{"id": "jet-gamma", "from": "jet", "to": "gamma", "rate": rate,
                                  "rel_unc": rel_unc, "working_point": "the toy photon's", "cite": "mu",
                                  "rationale": "a toy", **extra}]
    return spec


def test_misidentification_rate_lookup():
    table = {"axes": ["pt", "abs_eta"], "edges": [[20, 50, 1e9], [0, 1.5, 2.5]],
             "values": [[0.002, 0.004], [0.001, 0.003]]}
    r = scr.MisidRate({"id": "j", "from": "jet", "to": "gamma", "rate": table, "rel_unc": 0.3,
                       "pt_fraction": 0.5})
    jet = truth.P4(*_p(80.0, 0.3, 0.1))
    f = r.fake(jet)
    assert f.pt == pytest.approx(40.0) and f.pid == 22 and f.misidentified == "j"
    assert r.lookup(jet, f) == (pytest.approx(0.002), pytest.approx(1.3), pytest.approx(0.7))  # at 40 GeV
    far = truth.P4(*_p(200.0, 2.0, 0.1))
    assert r.lookup(far, r.fake(far))[0] == pytest.approx(0.003)
    low = truth.P4(*_p(30.0, 0.3, 0.1))
    assert r.lookup(low, r.fake(low))[0] == 0.0  # a 15 GeV photon: below the table
    r2 = scr.MisidRate({"id": "j", "from": "jet", "to": "gamma", "rate": table, "unc_factor": 3.0,
                        "pt_fraction": 0.5, "binned_in": "from"})
    assert r2.lookup(low, r2.fake(low)) == (pytest.approx(0.002), 3.0, pytest.approx(1 / 3))  # at the jet's 30 GeV
    e = scr.MisidRate({"id": "je", "from": "jet", "to": "e", "rate": 0.001, "rel_unc": 0.5})
    assert abs(e.fake(jet).pid) == 11


def test_weighted_assignments_match_a_hand_calculation():
    u = (1.5, 0.5)
    groups = [[("a", 0.1, u, None)], [("a", 0.2, u, None)], [("a", 0.3, u, None)]]
    two = {tuple(i for i, _ in c): (w, up, down) for w, up, down, c in scr.fake_assignments(groups, (2,))}
    assert set(two) == {(0, 1), (0, 2), (1, 2)}
    assert two[(0, 1)][0] == pytest.approx(0.1 * 0.2 * 0.7)
    assert two[(0, 2)][0] == pytest.approx(0.1 * 0.3 * 0.8)
    assert two[(1, 2)][0] == pytest.approx(0.2 * 0.3 * 0.9)
    assert two[(0, 1)][1:] == (pytest.approx(1.5 ** 2), pytest.approx(0.5 ** 2))
    # none or one: with exactly two or three misidentified, the rest of the probability
    w01 = sum(w for w, *_ in scr.fake_assignments(groups, (0, 1)))
    assert w01 == pytest.approx(0.9 * 0.8 * 0.7 + 0.1 * 0.8 * 0.7 + 0.9 * 0.2 * 0.7 + 0.9 * 0.8 * 0.3)
    assert w01 + sum(w for w, *_ in two.values()) + 0.1 * 0.2 * 0.3 == pytest.approx(1.0)
    # a jet that can become a photon or an electron: the outcomes exclude each other
    n = (1.0, 1.0)
    both = [[("g", 0.1, n, None), ("e", 0.05, n, None)], [("g", 0.2, n, None)]]
    got = {(tuple(o[0] for _, o in c), tuple(i for i, _ in c)): w
           for w, _, _, c in scr.fake_assignments(both, (1,))}
    assert got == {(("g",), (0,)): pytest.approx(0.1 * 0.8), (("e",), (0,)): pytest.approx(0.05 * 0.8),
                   (("g",), (1,)): pytest.approx(0.2 * 0.85)}
    assert sum(w for w, *_ in scr.fake_assignments(both, (2,))) == pytest.approx(0.15 * 0.2)


def test_a_bad_misidentification_block_is_checked(tmp_path):
    from tools.experiment.tool import CheckExperimentTool

    assert fmt.check(_fake_spec()) == []
    spec = _fake_spec(rate={"axes": ["pt"], "edges": [[20, 50, 1e9]], "values": [0.01, 1.5]}, rel_unc=-0.1,
                      pt_fraction=1.3, binned_in="sideways")
    spec["misidentification"][0].update(to="mu", working_point="")
    del spec["misidentification"][0]["rationale"]
    spec["misidentification"].append({"id": "jet-gamma", "from": "jet", "to": "jet", "rate": 0.1, "rel_unc": 0.1,
                                      "unc_factor": 0.5, "working_point": "x", "cite": "nowhere", "rationale": "x"})
    problems = fmt.check(spec)
    for want in ("rate: values must lie in [0, 1]", "rel_unc: values must lie in [0, inf]", "pt_fraction",
                 "binned_in", ".to: one of", "no working_point", "no rationale", "the id is used twice",
                 "from and to are the same", "cites 'nowhere'", "rel_unc or unc_factor",
                 "unc_factor: values must lie in [1, inf]"):
        assert any(want in p for p in problems), want
    (tmp_path / "bad.json").write_text(json.dumps(spec))
    out = json.loads(CheckExperimentTool(base_directory=str(tmp_path)).execute(experiment_path="bad.json"))
    assert not out["ok"] and any("misidentification[jet-gamma]" in p for p in out["problems"])


def _objects_file(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _photon(pt, eta, phi):
    return [*_p(pt, eta, phi), 0.0]


def _jet(pt, eta, phi):
    return [*_p(pt, eta, phi), 0, 0]


def test_a_background_with_jets_picks_up_the_expected_fakes(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.4)
    # two photons and three jets: four photons need exactly two of the jets misidentified
    row = {"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0), _photon(50, -0.4, 2.0)],
           "jet": [_jet(40, 0.5, 3.5), _jet(30, -1.0, 5.0), _jet(25, 1.2, 1.0)]}
    bkg = _objects_file(tmp_path, "bkg.objects.jsonl", [row] * 10)
    sig = _objects_file(tmp_path, "sig.objects.jsonl",
                        [{"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0), _photon(50, -0.4, 2.0),
                                                   _photon(40, 0.5, 3.5), _photon(30, -1.0, 5.0)]}] * 10)
    bkgs = [{"id": "aa", "path": bkg, "cross_section_pb": 1.0}]
    r = scr.screen(spec, sig, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    b = r["background"][0]
    p, trig, n = 0.01, 0.9, 100 * 1000.0  # 1 pb at 100 fb-1
    want = 3 * p * p * (1 - p) * trig * n
    assert b["events_genuine"] == pytest.approx(0.0)
    assert b["events_with_fakes"] == pytest.approx(want)
    assert b["events"] == pytest.approx(want) and r["background_events"] == pytest.approx(want)
    assert b["selected_raw_with_fakes"] == 10 and not b.get("zero_count")
    # two misidentified jets, each rate up or down by 40%
    assert b["events_with_fakes_range"] == [pytest.approx(want * 0.36), pytest.approx(want * 1.96)]
    assert b["fakes_rel_unc"] == pytest.approx(0.96)
    assert r["background_fakes"]["events"] == pytest.approx(want)
    assert r["background_fakes"]["fraction"] == pytest.approx(1.0)
    assert any("misidentified" in w for w in r["warnings"])
    # the signal has its four photons and no jet: nothing from fakes, and none or one fake is weighed
    assert "efficiency_from_fakes" not in r["points"][0]
    assert r["points"][0]["efficiency"] == pytest.approx(0.9)
    # without the block the jets never fake, and the screen says so
    del spec["misidentification"]
    plain = scr.screen(spec, sig, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    assert plain["background_events"] == 0.0
    assert any("no misidentification rate to gamma" in w for w in plain["warnings"])


def test_a_misidentified_photon_counts_only_inside_the_acceptance(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.0, pt_fraction=0.5)
    # the second jet would make a 12.5 GeV photon, below the 15 GeV threshold: one candidate only
    row = {"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0), _photon(50, -0.4, 2.0)],
           "jet": [_jet(40, 0.5, 3.5), _jet(25, -1.0, 5.0)]}
    bkg = _objects_file(tmp_path, "bkg.objects.jsonl", [row] * 4)
    out = scr.screen(spec, bkg, {"gamma": 3}, backgrounds=[{"id": "aa", "path": bkg, "cross_section_pb": 1.0}],
                     regions=["prompt"])
    reg = out["regions"][0]
    assert reg["background"][0]["events_with_fakes"] == pytest.approx(0.01 * 0.9 * 1e5)
    assert reg["points"][0]["efficiency_from_fakes"] == pytest.approx(0.01 * 0.9)


def test_the_shipped_lhc_descriptions_misidentify_jets():
    from tools.experiment import library

    for exp in ("atlas-13tev-run2", "cms-13tev-run2"):
        d = library.find_entry(exp)
        spec = json.loads((d / "entry.json").read_text())
        assert fmt.check(spec) == []
        rates = {(r.src, r.dst) for r in scr.misid_rates(spec)}
        assert {("jet", "gamma"), ("jet", "e"), ("e", "gamma")} <= rates
        for m in spec["misidentification"]:
            assert m["working_point"] and m["cite"] and m["rationale"]


# ---------------------------------------------------------------- working points, isolation, completeness


def _wp_spec(loose_efficiency=1.0):
    spec = _fake_spec(rate=0.01, rel_unc=0.0)
    g = spec["objects"]["gamma"]
    g["working_point"] = "tight"
    g["working_points"] = {"loose": {"efficiency": loose_efficiency, "cite": "mu", "rationale": "a toy"}}
    spec["misidentification"].append({"id": "jet-gamma-loose", "from": "jet", "to": "gamma",
                                      "to_working_point": "loose", "rate": 0.1, "rel_unc": 0.0,
                                      "working_point": "the toy's loose", "cite": "mu", "rationale": "a toy"})
    assert fmt.check(spec) == []
    return spec


def _two_photons_two_jets(tmp_path, n=10, name="bkg.objects.jsonl"):
    row = {"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0), _photon(50, -0.4, 2.0)],
           "jet": [_jet(40, 0.5, 3.5), _jet(30, -1.0, 5.0)]}
    return _objects_file(tmp_path, name, [row] * n)


def test_a_working_point_changes_the_efficiency_and_the_rates(tmp_path):
    spec = _wp_spec()
    bkg = _two_photons_two_jets(tmp_path)
    bkgs = [{"id": "aa", "path": bkg, "cross_section_pb": 1.0}]
    n = 0.9 * 1e5  # trigger efficiency times 1 pb at 100 fb-1
    tight = scr.screen(spec, bkg, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    assert tight["background_events"] == pytest.approx(0.01 ** 2 * n)
    assert [r["id"] for r in tight["background_fakes"]["rates"]] == ["jet-gamma"]
    loose = scr.screen(spec, bkg, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"],
                       object_thresholds={"gamma": {"working_point": "loose"}})["regions"][0]
    # the two jets at the loose rate
    assert loose["background_events"] == pytest.approx(0.1 ** 2 * n)
    assert [r["id"] for r in loose["background_fakes"]["rates"]] == ["jet-gamma-loose"]
    assert loose["object_thresholds_changed"] == {"gamma": {"working_point": ["tight", "loose"]}}
    # naming the default changes nothing
    same = scr.screen(spec, bkg, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"],
                      object_thresholds={"gamma": {"working_point": "tight"}})["regions"][0]
    assert same["background_events"] == tight["background_events"] and "object_thresholds_changed" not in same
    with pytest.raises(scr.ScreenError, match="'medium' is not one of the description's"):
        scr.screen(spec, bkg, {"gamma": 4}, backgrounds=bkgs, object_thresholds={"gamma": {"working_point": "medium"}})
    # the working point's efficiency replaces the object's: no genuine photon is kept
    none = scr.screen(_wp_spec(loose_efficiency=0.0), bkg, {"gamma": 2}, background_free=True,
                      object_thresholds={"gamma": {"working_point": "loose"}})["regions"][0]
    assert none["points"][0]["efficiency"] == pytest.approx(0.1 ** 2 * 0.9)  # no genuine photon, two jets


def test_working_points_leave_the_default_screen_unchanged(tmp_path):
    bkg = _two_photons_two_jets(tmp_path)
    bkgs = [{"id": "aa", "path": bkg, "cross_section_pb": 1.0}]
    plain = scr.screen(_fake_spec(rate=0.01, rel_unc=0.0), bkg, {"gamma": 4}, backgrounds=bkgs,
                       regions=["prompt"])["regions"][0]
    with_wps = scr.screen(_wp_spec(), bkg, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    assert with_wps["background_events"] == plain["background_events"]
    assert with_wps["points"][0]["efficiency"] == plain["points"][0]["efficiency"]
    assert with_wps["background"][0]["events_with_fakes"] == plain["background"][0]["events_with_fakes"]


def test_bad_working_points_are_checked():
    spec = _wp_spec()
    spec["objects"]["gamma"]["working_points"]["medium"] = {"efficiency": [0.5], "isolation": {"max_rel": -1},
                                                            "colour": "red"}
    spec["objects"]["gamma"]["working_points"]["tight"] = {"efficiency": 0.8, "cite": "mu", "rationale": "x"}
    spec["misidentification"][1]["to_working_point"] = "vtight"
    spec["misidentification"].append(dict(spec["misidentification"][0], id="again"))
    problems = fmt.check(spec)
    for want in ("medium.efficiency: a number or a table", "medium: no cite", "medium: no rationale",
                 "unknown keys ['colour']", "isolation.max_rel: a number >= 0",
                 "tight: the default working point is the object's own efficiency",
                 "'vtight' is not a working point of gamma", "a second rate from jet to gamma at working point tight"):
        assert any(want in p for p in problems), want
    del spec["objects"]["gamma"]["working_point"]
    assert any("working_points needs working_point" in p for p in fmt.check(spec))


def test_isolation_removes_photons_with_activity_around_them(tmp_path):
    spec = _fake_spec(rate=0.0, rel_unc=0.0)
    row = {"weight": 1.0, "gamma": [[*_p(60, 0.1, 0.0), 1.0], [*_p(50, -0.4, 2.0), 20.0]]}
    sig = _objects_file(tmp_path, "sig.objects.jsonl", [row] * 4)
    two = scr.screen(spec, sig, {"gamma": 2}, background_free=True)["regions"][0]
    assert two["points"][0]["efficiency"] == pytest.approx(0.9)
    iso = scr.screen(spec, sig, {"gamma": 2}, background_free=True,
                     object_thresholds={"gamma": {"isolation": {"max_rel": 0.05}}})["regions"][0]
    assert iso["points"][0]["efficiency"] == 0.0  # 20 GeV around a 50 GeV photon fails 0.05 * pT
    assert iso["object_thresholds_changed"] == {"gamma": {"isolation": [None, {"max_rel": 0.05}]}}
    with pytest.raises(scr.ScreenError, match="null, or"):
        scr.screen(spec, sig, {"gamma": 2}, background_free=True, object_thresholds={"gamma": {"isolation": {}}})


def test_a_multijet_sample_supplies_four_misidentified_photons(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.0)
    row = {"weight": 1.0, "jet": [_jet(60, 0.1, 0.0), _jet(50, -0.4, 2.0), _jet(40, 0.5, 3.5), _jet(30, -1.0, 5.0),
                                  _jet(25, 1.5, 1.0)]}
    jj = _objects_file(tmp_path, "jj.objects.jsonl", [row] * 10)
    r = scr.screen(spec, jj, {"gamma": 4}, backgrounds=[{"id": "jj", "path": jj, "cross_section_pb": 1e6}],
                   regions=["prompt"])["regions"][0]
    p = 0.01
    want = 5 * p ** 4 * (1 - p) * 0.9 * 1e6 * 1e5  # any four of the five jets
    assert r["background"][0]["events_with_fakes"] == pytest.approx(want)
    assert r["background"][0]["fakes_by_count"] == {"4": {"events": pytest.approx(want), "selected_raw": 10}}


def test_missing_processes_make_the_misidentified_part_a_lower_bound(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.0)
    aa = _two_photons_two_jets(tmp_path, 10, "aa.objects.jsonl")
    sig = _objects_file(tmp_path, "sig.objects.jsonl", [{"weight": 1.0}] * 2)
    only = scr.screen(spec, sig, {"gamma": 4}, backgrounds=[{"id": "aa", "path": aa, "cross_section_pb": 1.0}],
                      regions=["prompt"])["regions"][0]
    f = only["background_fakes"]
    assert f["most_needed"] == 4 and f["incomplete"] == [3, 4] and f["lower_bound"]
    assert f["by_count"]["2"]["status"] == "resolved" and f["by_count"]["4"]["status"] == "absent"
    assert only["background_lower_bound"] is True
    assert any("lower bound" in w and "unsimulated rather than predicted small" in w for w in only["warnings"])
    aj = _objects_file(tmp_path, "aj.objects.jsonl",
                       [{"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0)],
                         "jet": [_jet(50, -0.4, 2.0), _jet(40, 0.5, 3.5), _jet(30, -1.0, 5.0)]}] * 10)
    jj = _objects_file(tmp_path, "jj.objects.jsonl",
                       [{"weight": 1.0, "jet": [_jet(60, 0.1, 0.0), _jet(50, -0.4, 2.0), _jet(40, 0.5, 3.5),
                                                _jet(30, -1.0, 5.0)]}] * 3)
    bkgs = [{"id": i, "path": p, "cross_section_pb": 1.0} for i, p in (("aa", aa), ("aj", aj), ("jj", jj))]
    full = scr.screen(spec, sig, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    # the multijet sample has too few selected events to resolve the four-fake part
    assert full["background_fakes"]["incomplete"] == [4]
    assert full["background_fakes"]["by_count"]["4"]["status"] == "unresolved"
    bkgs[2]["path"] = _objects_file(tmp_path, "jj10.objects.jsonl", [json.loads(open(jj).readline())] * 10)
    done = scr.screen(spec, sig, {"gamma": 4}, backgrounds=bkgs, regions=["prompt"])["regions"][0]
    assert done["background_fakes"]["incomplete"] == [] and "background_lower_bound" not in done


def test_the_shipped_libraries_serve_four_photons_with_multijet():
    from tools.experiment import library

    for exp in ("atlas-13tev-run2", "cms-13tev-run2"):
        spec = json.loads((library.find_entry(exp) / "entry.json").read_text())
        lib = json.loads(library.library_path(spec).read_text())
        assert library.matching(lib, {"gamma": 4}) == ["3gamma"]
        ids = [s["id"] for s in lib["final_states"]["3gamma"]["samples"]]
        assert {"aa-pt20-200", "aj-pt20-100", "jj-pt20-100"} <= set(ids)
        assert "aj-pt20-100" not in [s["id"] for s in lib["final_states"]["gamma-gamma"]["samples"]]
        g = spec["objects"]["gamma"]
        assert "loose" in g["working_points"] and g["working_point"] in ("tight", "medium")


def test_a_zero_count_bound_is_also_weighted_by_the_misidentification(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.0)
    aa = _two_photons_two_jets(tmp_path)
    sig = _objects_file(tmp_path, "sig.objects.jsonl", [{"weight": 1.0}] * 2)
    r = scr.screen(spec, sig, {"gamma": 4}, backgrounds=[{"id": "aa", "path": aa, "cross_section_pb": 1.0}],
                   regions=["prompt"], resonance={"mass_gev": 900.0, "mass_resolution": 0.01})["regions"][0]
    b = r["background"][0]
    assert b["zero_count"] and b["bound_events_68"] == pytest.approx(scr.ZERO_COUNT_68 * 1e5 / 10)
    # an event reaches four photons only with both jets misidentified, at 0.01 ** 2, and the trigger's 0.9
    assert b["bound_events_68_weighted"] == pytest.approx(scr.ZERO_COUNT_68 * 1e5 / 10 * 0.01 ** 2 * 0.9)
    z = r["background_zero_count_bounds"]
    assert z["events_weighted"] == pytest.approx(b["bound_events_68_weighted"]) and z["events"] == b["bound_events_68"]


def test_an_electron_from_a_photon_splitting_is_not_misidentified(tmp_path):
    spec = _fake_spec(rate=0.01, rel_unc=0.0)
    eg = {"id": "e-gamma", "from": "e", "to": "gamma", "rate": 0.1, "rel_unc": 0.0, "working_point": "the toy's",
          "cite": "mu", "rationale": "a toy"}
    spec["misidentification"].append(dict(eg))
    assert any("needs source_isolation" in p for p in fmt.check(spec))
    spec["misidentification"][-1]["source_isolation"] = {"max_rel": 0.06}
    assert fmt.check(spec) == []

    def electron(pt, eta, phi, pid, iso):
        return [*_p(pt, eta, phi), pid, 0, iso]

    # an isolated electron beside a photon; and a photon that split in the shower into a close e+ e- pair, each
    # electron inside the other's isolation cone
    isolated = {"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0)], "e": [electron(40, -0.5, 2.5, 11, 0.5)]}
    split = {"weight": 1.0, "gamma": [_photon(60, 0.1, 0.0)],
             "e": [electron(30, -0.5, 2.5, 11, 12.0), electron(12, -0.52, 2.55, -11, 30.0)]}
    sig = _objects_file(tmp_path, "sig.objects.jsonl", [{"weight": 1.0}] * 2)
    n, trig = 1e5, 0.9
    for rows, want in (([isolated] * 10, 0.1 * trig * n), ([split] * 10, 0.0)):
        bkg = _objects_file(tmp_path, "bkg.objects.jsonl", rows)
        r = scr.screen(spec, sig, {"gamma": 2}, backgrounds=[{"id": "b", "path": bkg, "cross_section_pb": 1.0}],
                       regions=["prompt"])["regions"][0]
        assert r["background_events"] == pytest.approx(want)
    # the shipped electron-to-photon rates carry the isolation they were measured with
    from tools.experiment import library

    for exp in ("atlas-13tev-run2", "cms-13tev-run2"):
        s = json.loads((library.find_entry(exp) / "entry.json").read_text())
        assert all(m.get("source_isolation") for m in s["misidentification"] if m["from"] == "e")
