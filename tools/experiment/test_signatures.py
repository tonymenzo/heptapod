"""
# test_signatures.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Signatures in an experiment description: their checks, the yields of a
Python, declared or Rivet implementation, and the sensitivity records built
from yields.
"""

import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.experiment import format as fmt  # noqa: E402
from tools.experiment import sensitivity, signatures, yoda  # noqa: E402
from tools.experiment.library import sha256  # noqa: E402


def _toy(tmp_path, select, origin="designed", **sig):
    d = tmp_path / "toy@0.1.0"
    (d / "analysis").mkdir(parents=True)
    impl = d / "analysis/toy.py"
    impl.write_text(select)
    s = {"id": "s", "origin": origin, "region": "prompt", "trigger": "t",
         "implementation": {"uri": "analysis/toy.py", "sha256": sha256(impl), "options": {"scale": 2.0}},
         "categories": [{"id": "A", "bins": {"edges": [100, 200, 300], "background": [10.0, 5.0], "observed": [9, 6]}},
                        {"id": "B", "bins": {"edges": [0, 100], "background": [1.0], "observed": [1]}}], **sig}
    entry = {"id": "toy", "version": "0.1.0", "class": "collider_pp", "exposure": {"luminosity_fb": 1.0},
             "regions": [{"id": "prompt", "regime": "prompt"}], "triggers": [{"id": "t", "efficiency": 0.5}],
             "response": {"truth": {"builder": "heptapod tools.truth"}, "corrections": []}, "signatures": [s],
             "calibration": [{"signature": "s", "target": "a toy", "tolerance": "none", "passed": False,
                              "result": {"uri": "analysis/toy.py", "sha256": sha256(impl)}}],
             "citations": []}
    (d / "entry.json").write_text(json.dumps(entry))
    return d, impl, entry


TOY_SELECT = ("def select(path, corrections=None, scale=1.0):\n"
              "    return [('A', 150.0, scale), ('A', 250.0, 1.0), None, ('B', 50.0, 1.0)]\n")


def test_a_signature_description_checks(tmp_path):
    d, _, entry = _toy(tmp_path, TOY_SELECT)
    assert fmt.check(entry, d) == []


def test_the_checker_rejects_unknown_cuts_changed_files_and_unsourced_designed_cuts(tmp_path):
    d, impl, entry = _toy(tmp_path, TOY_SELECT, selection=[{"object": "jet", "bdt_min": 0.9}])
    impl.write_text("changed\n")
    found = fmt.check(json.loads((d / "entry.json").read_text()), d)
    assert any("bdt_min" in f for f in found)
    assert any("toy.py" in f and "sha256" in f for f in found)
    assert any("designed cut has neither" in f for f in found)


def test_a_published_signature_names_its_analysis_and_background(tmp_path):
    d, _, entry = _toy(tmp_path, TOY_SELECT, origin="published")
    found = fmt.check(entry, d)
    assert any("names its analysis" in f for f in found) and any("background class" in f for f in found)


def test_the_shipped_crude_descriptions_still_check():
    from tools.experiment import library
    for i in library.available():
        d = library.find_entry(i)
        assert fmt.check(json.loads((d / "entry.json").read_text()), d) == [], i


def test_yields_apply_the_implementation(tmp_path):
    d, impl, _ = _toy(tmp_path, TOY_SELECT)
    ev = tmp_path / "events.txt"
    ev.write_text("events")
    out = signatures.yields(d, "s", ev, signal_pb=2.0)
    # 4 events; trigger 0.5; luminosity 1000 pb^-1; sample 2 pb.
    assert [b["signal"] for b in out["bins"]] == pytest.approx([2.0 * 1000 * 0.5 * 2.0 / 4, 2.0 * 1000 * 0.5 / 4,
                                                                2.0 * 1000 * 0.5 / 4])
    assert [b["background"] for b in out["bins"]] == [10.0, 5.0, 1.0]
    assert [b["observed"] for b in out["bins"]] == [9, 6, 1]
    assert out["entry"] == "toy@0.1.0" and out["events_sha256"] == sha256(ev)
    impl.write_text("def select(path, corrections=None, scale=1.0):\n    return []\n")
    with pytest.raises(ValueError, match="sha256"):
        signatures.yields(d, "s", ev)


def test_the_tools_chain_from_yields_to_a_limit(tmp_path):
    from tools.experiment.sensitivity_tool import YieldsFromSignatureTool
    from tools.experiment.tool import LimitFromYieldsTool
    d, _, _ = _toy(tmp_path, TOY_SELECT)
    (tmp_path / "events.txt").write_text("events")
    out = json.loads(YieldsFromSignatureTool(base_directory=str(tmp_path)).execute(
        experiment_dir="toy@0.1.0", signature="s", events_path="events.txt", output_path="y/yields.json"))
    assert out["acc_eff"]["A"] == pytest.approx(0.5 * 3.0 / 4)
    lim = json.loads(LimitFromYieldsTool(base_directory=str(tmp_path)).execute(yields_path="y/yields.json"))
    assert lim["expected"] > 0 and lim["observed"] > 0
    bad = YieldsFromSignatureTool(base_directory=str(tmp_path)).execute(
        experiment="atlas-13tev-run2", signature="s", events_path="events.txt", output_path="y.json")
    assert "no signature" in bad


def _toy_efficiency_map():
    pts = []
    for mv in (1000, 2000):
        for mx in (100, 300):
            e = 0.1 * mv / 1000 + mx / 3000
            pts.append({'k': {'m_V': mv, 'm_X': mx}, 'n_generated': 1000, 'efficiency': {'A': [e]}, 'stat_unc': {'A': [0.01]},
                        'background': {'A': [10.0]}, 'luminosity_fb': 100.0, 'within_validity': True})
    return {'kind': 'efficiency_map', 'id': 'toy@0.1.0/s/t', 'experiment': 'toy@0.1.0', 'signature': 's',
            'topology': {'id': 't', 'roles': {'V': '', 'X': ''}, 'rate': {}, 'kinematics': ['m_V', 'm_X']},
            'calibration': {'status': 'uncalibrated'}, 'points': pts}


def _yields_file(path, entry, signature, per_bin, n=1000, sigma=1.0, lumi=100.0):
    bins, cats = [], {}
    for cat, effs in per_bin.items():
        cats[cat] = {'acc_eff': sum(effs), 'acc_eff_per_bin': effs, 'edges': list(range(len(effs) + 1))}
        bins += [{'category': cat, 'signal': sigma * lumi * 1e3 * e, 'background': None} for e in effs]
    path.write_text(json.dumps({'entry': entry, 'signature': signature, 'role': 'background', 'n_generated': n,
                                'signal_pb': sigma, 'luminosity_fb': lumi, 'categories': cats, 'bins': bins}))


def test_expected_events_interpolate_inside_and_refuse_outside():
    resp = _toy_efficiency_map()
    rates = [{'point': {'a': 1}, 'k': {'m_V': 1500, 'm_X': 200}, 'rate_pb': 1.0},
             {'point': {'a': 2}, 'k': {'m_V': 1000, 'm_X': 100}, 'rate_pb': 1.0},
             {'point': {'a': 3}, 'k': {'m_V': 3000, 'm_X': 100}, 'rate_pb': 1.0}]
    out = sensitivity.expected_events(resp, rates, {'V': 'Zp', 'X': 'N1'}, 'toy-model')
    mid, grid, outside = out['points']
    assert mid['interpolated'] is True and mid['selected_total'] == pytest.approx(1e5 * (0.15 + 200 / 3000))
    assert grid['interpolated'] is False and grid['selected_total'] == pytest.approx(1e5 * (0.1 + 100 / 3000))
    assert outside['selected_total'] is None and 'outside' in outside['reason']
    with pytest.raises(ValueError, match='roles'):
        sensitivity.expected_events(resp, rates, {'V': 'Zp'})


def test_rate_limit_table_projection_scales_between_sqrt_and_linear():
    resp = _toy_efficiency_map()
    now = sensitivity.rate_limit_table(resp)
    later = sensitivity.rate_limit_table(resp, luminosity_fb=1000.0, status='projected')
    for a, b in zip(now['points'], later['points']):
        r = b['expected'] / a['expected']
        assert 0.1 - 1e-9 <= r <= 10 ** -0.5 + 1e-9


def test_background_model_accounts_for_every_census_item(tmp_path):
    _yields_file(tmp_path / 'wz.json', 'toy@0.1.0', 's', {'A': [0.01, 0.002]}, sigma=4.5)
    _yields_file(tmp_path / 'zz.json', 'toy@0.1.0', 's', {'A': [0.0, 0.0]}, sigma=1.2)
    spec = {'experiment': 'toy@0.1.0', 'signature': 's', 'luminosity_fb': 200.0,
            'census': [{'process': 'p p > w z', 'class': 'irreducible', 'source': 'analysis X, Table 3', 'estimate': 'wz'},
                       {'process': 'p p > z z', 'class': 'irreducible', 'source': 'analysis X, Table 3', 'estimate': 'zz'},
                       {'process': 'Z + jets, one fake lepton', 'class': 'reducible', 'source': 'analysis X, Table 3', 'estimate': 'fakes'},
                       {'process': 't tbar', 'class': 'reducible', 'source': 'analysis X, Table 3', 'dismissed': 'b-veto; 0.1 events in X'}],
            'components': [{'id': 'wz', 'process': 'p p > w z', 'class': 'irreducible', 'method': 'simulated', 'yields': 'wz.json', 'rel_unc': 0.1},
                           {'id': 'zz', 'process': 'p p > z z', 'class': 'irreducible', 'method': 'simulated', 'yields': 'zz.json'},
                           {'id': 'fakes', 'process': 'Z + jets', 'class': 'reducible', 'method': 'quoted', 'per_bin': {'A': [3.0, 1.0]},
                            'cite': 'analysis X, Table 3, scaled by luminosity', 'rel_unc': 0.5}]}
    (tmp_path / 'spec.json').write_text(json.dumps(spec))
    m = sensitivity.background_model(spec, base=tmp_path)
    assert m['ok'], m['findings']
    assert m['total']['A'] == pytest.approx([4.5 * 2e5 * 0.01 + 3.0, 4.5 * 2e5 * 0.002 + 1.0])
    zz = next(c for c in m['components'] if c['id'] == 'zz')
    assert zz['zero_selected_bound'] > 0
    spec['census'].append({'process': 'W gamma', 'class': 'reducible', 'source': 'analysis X'})
    spec['components'][2].pop('cite')
    bad = sensitivity.background_model(spec, base=tmp_path)
    assert not bad['ok']
    assert any('W gamma' in f for f in bad['findings']) and any('fakes' in f for f in bad['findings'])


def test_limits_and_significance_use_the_background_model():
    resp = _toy_efficiency_map()
    model = {'kind': 'background_model', 'id': 'b', 'experiment': 'toy@0.1.0', 'signature': 's', 'ok': True,
             'exposure': {'luminosity_fb': 100.0}, 'total': {'A': [40.0]}, 'total_unc': {'A': [4.0]}}
    with_model = sensitivity.rate_limit_table(resp, background=model)
    entry_bkg = sensitivity.rate_limit_table(resp)
    assert with_model['points'][0]['expected'] > entry_bkg['points'][0]['expected']
    ev = sensitivity.expected_events(resp, [{'point': {}, 'k': {'m_V': 1000, 'm_X': 100}, 'rate_pb': 0.001}], {'V': 'Zp', 'X': 'N1'}, background=model)
    p = ev['points'][0]
    assert p['background_total'] == pytest.approx(40.0) and p['s_over_b'] == pytest.approx(p['selected_total'] / 40.0)
    assert 0 < p['significance'] < p['selected_total'] / 40.0 ** 0.5


YODA = """BEGIN YODA_BINNEDESTIMATE<S>_V3 /TOY/d20-x01-y01
Path: /TOY/d20-x01-y01
ScaledBy: 1.00000000000000000e+00
Type: BinnedEstimate<s>
---
Edges(A1): ["0", "1", "2"]
ErrorLabels: ["stats"]
# value      	errDn(1)     	errUp(1)
nan          	---          	---
1.000000e+01 	-1.0e+00 	1.0e+00
5.000000e+00 	-5.0e-01 	5.0e-01
nan          	---          	---
END YODA_BINNEDESTIMATE<S>_V3

BEGIN YODA_HISTO1D_V3 /TOY/pt
Path: /TOY/pt
Type: Histo1D
---
Edges(A1): [0.000000e+00, 1.000000e+01, 3.000000e+01]
# sumW       	sumW2        	sumW(A1)     	sumW2(A1)    	numEntries
1.0e+00 	1.0e+00 	0 	0 	1
2.0e+00 	4.0e+00 	0 	0 	4
1.0e+00 	1.0e+00 	0 	0 	2
9.0e+00 	9.0e+00 	0 	0 	3
END YODA_HISTO1D_V3

BEGIN YODA_ESTIMATE0D_V3 /_XSEC
Path: /_XSEC
Type: Estimate0D
---
ErrorLabels: ["stats"]
# value      	errDn(1)     	errUp(1)
2.000000e-01 	-1.0e-04	1.0e-04
END YODA_ESTIMATE0D_V3

BEGIN YODA_ESTIMATE0D_V3 /_EVTCOUNT
Path: /_EVTCOUNT
Type: Estimate0D
---
# value      	errDn(1)     	errUp(1)
1.000000e+03 	-1.0e+01	1.0e+01
END YODA_ESTIMATE0D_V3
"""


def test_reader_drops_flow_bins_and_reads_estimates(tmp_path):
    p = tmp_path / 'Rivet.yoda'
    p.write_text(YODA)
    o = yoda.read(p)
    d = o['/TOY/d20-x01-y01']
    assert d['discrete'] and d['edges'] == ['0', '1', '2']
    assert d['values'][:2] == [10.0, 5.0] and d['errors'][:2] == [1.0, 0.5]
    h = o['/TOY/pt']
    assert h['edges'] == [0.0, 10.0, 30.0] and h['values'] == [2.0, 1.0] and h['errors'] == [2.0, 1.0]
    assert yoda.cross_section_pb(o) == pytest.approx(0.2)


def _entry(tmp_path, histograms, edges):
    d = tmp_path / 'toy-rivet@0.1.0'
    (d / 'analysis').mkdir(parents=True)
    src = d / 'analysis/TOY.cc'
    src.write_text('// a toy Rivet analysis\n')
    entry = {
        'id': 'toy-rivet', 'version': '0.1.0', 'class': 'collider_pp',
        'exposure': {'sqrt_s_gev': 13000, 'luminosity_fb': 100},
        'regions': [{'id': 'prompt', 'regime': 'prompt'}], 'citations': [],
        'response': {'truth': {'builder': 'heptapod tools.truth'}},
        'signatures': [{
            'id': 'fid', 'origin': 'designed', 'region': 'prompt',
            'categories': [{'id': 'SR', 'bins': {'edges': edges}}],
            'implementation': {'uri': 'analysis/TOY.cc', 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                               'backend': 'rivet', 'rivet': {'analysis': 'TOY', 'version': '4.1.4',
                                                              'histograms': histograms}}}],
        'calibration': [{'signature': 'fid', 'target': 'a toy', 'tolerance': 'none', 'passed': False,
                         'result': {'uri': 'analysis/TOY.cc', 'sha256': hashlib.sha256(src.read_bytes()).hexdigest()}}],
    }
    (d / 'entry.json').write_text(json.dumps(entry))
    return d


def test_yields_from_a_rivet_run(tmp_path):
    y = tmp_path / 'Rivet.yoda'
    y.write_text(YODA)
    d = _entry(tmp_path, {'SR': {'path': '/TOY/d20-x01-y01', 'units': 'fb', 'scale': 4}}, [-0.5, 0.5, 1.5, 2.5])
    assert fmt.check(json.loads((d / 'entry.json').read_text()), d) == []
    out = signatures.yields(d, 'fid', y, signal_pb=0.2)
    # 10 fb x 4 = 40 fb = 0.04 pb of 0.2 pb in the first bin
    assert out['categories']['SR']['acc_eff_per_bin'] == pytest.approx([0.2, 0.1, 0.0])
    assert [b['signal'] for b in out['bins']] == pytest.approx([0.2 * 1e5 * 0.2, 0.2 * 1e5 * 0.1, 0.0])
    assert out['rivet']['analysis'] == 'TOY' and out['n_generated'] == 1000
    assert any('NaN' in n for n in out['rivet']['notes'])


def test_rivet_histogram_must_match_the_category(tmp_path):
    y = tmp_path / 'Rivet.yoda'
    y.write_text(YODA)
    d = _entry(tmp_path, {'SR': {'path': '/TOY/pt', 'units': 'pb', 'density': True}}, [0, 10, 20])
    with pytest.raises(ValueError, match='edges'):
        signatures.yields(d, 'fid', y)
    d2 = _entry(tmp_path / 'b', {'SR': {'path': '/TOY/pt', 'units': 'pb', 'density': True}}, [0, 10, 30])
    out = signatures.yields(d2, 'fid', y, signal_pb=1.0)
    assert out['categories']['SR']['acc_eff_per_bin'] == pytest.approx([2.0 * 10 / 0.2, 1.0 * 20 / 0.2])


def test_check_wants_units_and_a_histogram_per_category(tmp_path):
    d = _entry(tmp_path, {'SR': {'path': '/TOY/pt'}}, [0, 10, 30])
    assert any('needs units' in f for f in fmt.check(json.loads((d / 'entry.json').read_text()), d))
    d2 = _entry(tmp_path / 'b', {'CR': {'path': '/TOY/pt', 'units': 'fb'}}, [0, 10, 30])
    assert any("no Rivet histogram for category 'SR'" in f for f in fmt.check(json.loads((d2 / 'entry.json').read_text()), d2))


LHE = """<LesHouchesEvents version="3.0">
<init>
2212 2212 6500 6500 0 0 247000 247000 -4 1
0.36 0.001 0.36 1
</init>
<event>
 5 1 +3.6e-01 9.1e+01 7.5e-03 1.1e-01
 2 -1 0 0 501 0 +0.0e+00 +0.0e+00 +3.0e+02 3.0e+02 0.0e+00 0.0e+00 -1.0e+00
 -1 -1 0 0 0 501 +0.0e+00 +0.0e+00 -3.0e+02 3.0e+02 0.0e+00 0.0e+00 1.0e+00
 24 2 1 2 0 0 +1.0e+01 +0.0e+00 +0.0e+00 8.1e+01 8.04e+01 0.0e+00 0.0e+00
 -13 1 3 3 0 0 +3.0e+01 +1.0e+01 +5.0e+00 3.2e+01 0.0e+00 0.0e+00 1.0e+00
 14 1 3 3 0 0 -2.0e+01 -1.0e+01 -5.0e+00 2.3e+01 0.0e+00 0.0e+00 -1.0e+00
</event>
</LesHouchesEvents>
"""


SELECT = '''from tools.truth import objects as truth


def select(path, corrections=None, **options):
    out = []
    for ev in truth.events(path):
        mu = [m for m in ev.muons if m.pt > options.get('pt_min', 20)]
        out.append(('SR', ev.met.pt, ev.weight) if mu else (None, None, ev.weight))
    return out
'''


def test_a_truth_level_selection_runs_with_heptapod_on_its_path(tmp_path):
    d = tmp_path / 'toy-truth@0.1.0'
    (d / 'analysis').mkdir(parents=True)
    src = d / 'analysis/select.py'
    src.write_text(SELECT)
    entry = {
        'id': 'toy-truth', 'version': '0.1.0', 'class': 'collider_pp',
        'exposure': {'sqrt_s_gev': 13000, 'luminosity_fb': 100},
        'regions': [{'id': 'prompt', 'regime': 'prompt'}], 'citations': [],
        'response': {'truth': {'builder': 'heptapod tools.truth'}},
        'signatures': [{'id': 'mu', 'origin': 'designed', 'region': 'prompt',
                        'categories': [{'id': 'SR', 'bins': {'edges': [0, 50, 1000]}}],
                        'implementation': {'uri': 'analysis/select.py', 'sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                                           'options': {'pt_min': 25}}}],
        'calibration': [{'signature': 'mu', 'target': 'a toy', 'tolerance': 'none', 'passed': False,
                         'result': {'uri': 'analysis/select.py', 'sha256': hashlib.sha256(src.read_bytes()).hexdigest()}}],
    }
    (d / 'entry.json').write_text(json.dumps(entry))
    ev = tmp_path / 'ev.lhe'
    ev.write_text(LHE)
    out = signatures.yields(d, 'mu', ev, signal_pb=0.36)
    # one event, a 31.6 GeV muon, missing pT 22.4 GeV: in the first bin
    assert out['categories']['SR']['acc_eff_per_bin'] == pytest.approx([1.0, 0.0])
    src.write_text(SELECT.replace('select(', 'broken('))
    entry['signatures'][0]['implementation']['sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
    (d / 'entry.json').write_text(json.dumps(entry))
    with pytest.raises(ValueError, match='failed'):
        signatures.yields(d, 'mu', ev)


SELECTION = {
    "format": "heptapod-selection/1", "name": "one muon",
    "objects": {"mu": {"type": "mu", "pt_min": 25, "abs_eta_max": 2.4, "rationale": "a toy"}},
    "cuts": [{"name": "one muon", "object": "mu", "n_min": 1, "rationale": "the signature"}],
    "categories": [{"id": "SR", "cuts": [], "bins": {"edges": [0, 50, 1000]}}],
    "observable": {"quantity": "met"},
    "sources": [],
}


def test_a_declared_selection_with_published_bins(tmp_path):
    d = tmp_path / "toy-sel@0.1.0"
    (d / "analysis").mkdir(parents=True)
    sel = d / "analysis/selection.json"
    sel.write_text(json.dumps(SELECTION))
    entry = {"id": "toy-sel", "version": "0.1.0", "class": "collider_pp",
             "exposure": {"luminosity_fb": 100}, "citations": [{"id": "p", "source": "toy", "locator": "Table 1",
                                                                "quote": "background and observed counts"}],
             "regions": [{"id": "prompt", "regime": "prompt"}],
             "response": {"truth": {"builder": "heptapod tools.truth"}},
             "signatures": [{"id": "mu", "origin": "published", "analysis": "a toy", "region": "prompt",
                             "background": {"class": "limited", "treatment": "published", "cite": "p"},
                             "categories": [{"id": "SR", "bins": {"edges": [0, 50, 1000], "background": [20.0, 2.0],
                                                                  "observed": [21, 1]}}],
                             "implementation": {"uri": "analysis/selection.json", "sha256": sha256(sel),
                                                "backend": "selection"}}],
             "calibration": [{"signature": "mu", "target": "a toy", "tolerance": "none", "passed": False,
                              "result": {"uri": "analysis/selection.json", "sha256": sha256(sel)}}]}
    (d / "entry.json").write_text(json.dumps(entry))
    assert fmt.check(entry, d) == []
    ev = tmp_path / "ev.lhe"
    ev.write_text(LHE)
    out = signatures.yields(d, "mu", ev, signal_pb=0.36)
    assert out["categories"]["SR"]["acc_eff_per_bin"] == pytest.approx([1.0, 0.0])
    assert [(b["background"], b["observed"]) for b in out["bins"]] == [(20.0, 21), (2.0, 1)]
