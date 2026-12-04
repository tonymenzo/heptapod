"""
# sensitivity.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Sensitivity records: an efficiency map, a background model, a rate-limit table, and a theory's expected events.

    efficiency_map    the efficiency per category and bin of one signal topology through a signature of an
                      experiment description, on a grid of kinematic parameters k; independent of any theory.
    rate_limit_table  the limit (and discovery rate) on the topology's rate at each grid point, at an exposure,
                      against the signature's background; independent of any theory.
    background_model  the backgrounds of a signature at an exposure: a census of every process that can mimic it,
                      each estimated (simulated through the same selection, or quoted) or dismissed with a reason.
    expected_events   a theory's produced and selected events over its scan: its rate at each point times the
                      exposure times the efficiency map at the point's k; with a background model, also S/B and
                      the discovery significance.

Each is built from YieldsFromSignature files, and every value carries the hash of the file it came from.

CLI
  python -m tools.experiment.sensitivity efficiency-map spec.json -o efficiency_map.json
  python -m tools.experiment.sensitivity limit-table    efficiency_map.json [--luminosity-fb 3000 --status projected] -o table.json
  python -m tools.experiment.sensitivity events         efficiency_map.json rates.json -o events.json
  python -m tools.experiment.sensitivity background     background_spec.json -o background.json
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

from tools.experiment import limits as _limits


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ref(path, base):
    p = Path(path)
    try:
        uri = str(p.resolve().relative_to(Path(base).resolve()))
    except ValueError:
        uri = str(p)
    return {'uri': uri, 'sha256': _sha(p)}


def efficiency_map(spec, base='.'):
    """Build an efficiency map.

    spec: {"id", "topology": {"id", "process", "roles", "rate", "kinematics": [...], "sample"},
           "points": [{"k": {...}, "yields": "<YieldsFromSignature output>", "runs": "<tool-call log>" (optional)}],
           "calibration": {"status": "passed" | "failed" | "uncalibrated", "reference", "validity": {k: [lo, hi]}},
           "provenance": "detector" | "truth" | "quoted" | "geometric"}
    """
    topo = spec['topology']
    kin = topo['kinematics']
    points, categories, experiment, signature = [], None, None, None
    for pt in spec['points']:
        if set(pt['k']) != set(kin):
            raise ValueError(f"point {pt['k']} does not give exactly the kinematic parameters {kin}")
        y = json.loads(Path(base, pt['yields']).read_text())
        if experiment is None:
            experiment, signature = y['entry'], y['signature']
            categories = [{'id': c, 'edges': v['edges']} for c, v in y['categories'].items()]
        elif (y['entry'], y['signature']) != (experiment, signature):
            raise ValueError(f"{pt['yields']} is for {y['entry']}/{y['signature']}, not {experiment}/{signature}")
        n = y['n_generated']
        eff = {c: v['acc_eff_per_bin'] for c, v in y['categories'].items()}
        unc = {c: [math.sqrt(max(e * (1 - e), 0.0) / n) if e < 1 else 0.0 for e in v] for c, v in eff.items()}
        rec = {'k': pt['k'], 'n_generated': n, 'efficiency': eff, 'stat_unc': unc,
               'efficiency_total': sum(sum(v) for v in eff.values()),
               'background': {c: [b['background'] for b in y['bins'] if b['category'] == c] for c in eff},
               'yields': _ref(Path(base, pt['yields']), base), 'events_sha256': y.get('events_sha256')}
        if any('observed' in b for b in y['bins']):
            rec['observed'] = {c: [b.get('observed') for b in y['bins'] if b['category'] == c] for c in eff}
        if pt.get('runs'):
            rec['runs'] = _ref(Path(base, pt['runs']), base)
        rec['trigger_efficiency'] = y.get('trigger_efficiency')
        rec['luminosity_fb'] = y.get('luminosity_fb')
        points.append(rec)
    cal = spec.get('calibration', {'status': 'uncalibrated'})
    validity = cal.get('validity') or {}
    for rec in points:
        rec['within_validity'] = all(lo <= rec['k'][name] <= hi for name, (lo, hi) in validity.items()) if validity else None
    return {'kind': 'efficiency_map', 'id': spec.get('id') or f"{experiment}/{signature}/{topo['id']}",
            'experiment': experiment, 'signature': signature, 'provenance': spec.get('provenance', 'detector'),
            'topology': topo, 'categories': categories, 'points': points, 'calibration': cal,
            'built_by': 'heptapod tools.experiment.sensitivity.efficiency_map'}


CLASSES = ('irreducible', 'reducible', 'instrumental')
METHODS = ('simulated', 'published', 'quoted', 'assumed')


def background_model(spec, base='.'):
    """Build a background model.

    spec: {"experiment", "signature", "luminosity_fb",
           "census": [{"process", "class", "why": "how it mimics the signature",
                       "source": "where the process was identified (an analysis's background table, a census run)",
                       "estimate": "<component id>" | null, "dismissed": "<reason, with its numbers>" | null}],
           "components": [{"id", "process", "class", "method",
                           "yields": "<YieldsFromSignature output for the sample>"        (simulated),
                           "per_bin": {"<category>": [...]}, "cite" | "rationale"   (published, quoted, assumed),
                           "cross_section_pb", "cross_section_source", "rel_unc", "rel_unc_source"}]}

    Every census item is estimated by a component or dismissed with a reason, and every component estimates a
    census item. A simulated component's yields are its cross section x luminosity x efficiency per bin.
    """
    findings = []
    comps, ids = [], set()
    categories = None
    for c in spec['components']:
        if c.get('class') not in CLASSES:
            findings.append(f"component {c.get('id')!r}: class {c.get('class')!r} is not one of {CLASSES}")
        if c.get('method') not in METHODS:
            findings.append(f"component {c.get('id')!r}: method {c.get('method')!r} is not one of {METHODS}")
        rec = {k: c[k] for k in ('id', 'process', 'class', 'method', 'cross_section_pb', 'cross_section_source',
                                 'rel_unc', 'rel_unc_source', 'cite', 'rationale') if k in c}
        if c.get('method') == 'simulated':
            y = json.loads(Path(base, c['yields']).read_text())
            if (y['entry'], y['signature']) != (spec['experiment'], spec['signature']):
                findings.append(f"component {c['id']!r}: yields are for {y['entry']}/{y['signature']}")
            lumi_scale = spec['luminosity_fb'] / y['luminosity_fb']
            per_bin = {}
            for b in y['bins']:
                per_bin.setdefault(b['category'], []).append(b['signal'] * lumi_scale)
            n = y['n_generated']
            mc = {cat: [math.sqrt(max(v['acc_eff_per_bin'][i] * (1 - v['acc_eff_per_bin'][i]), 0.0) / n) * y['signal_pb'] * spec['luminosity_fb'] * 1e3
                        for i in range(len(v['acc_eff_per_bin']))] for cat, v in y['categories'].items()}
            if all(x == 0 for xs in per_bin.values() for x in xs):
                # No selected events: the limit at 68% CL for zero passing events, so a zero is never silent.
                bound = 1.14 / n * y['signal_pb'] * spec['luminosity_fb'] * 1e3
                rec['zero_selected_bound'] = bound
            rec.update({'per_bin': per_bin, 'mc_stat_unc': mc, 'yields': _ref(Path(base, c['yields']), base), 'n_generated': n,
                        'sample_cross_section_pb': y['signal_pb']})
        else:
            if not (c.get('cite') or c.get('rationale')):
                findings.append(f"component {c.get('id')!r}: a {c.get('method')} component needs a cite or a rationale")
            rec['per_bin'] = c['per_bin']
        cats = {k: len(v) for k, v in rec['per_bin'].items()}
        if categories is None:
            categories = cats
        elif cats != categories:
            findings.append(f"component {c.get('id')!r}: bins {cats} differ from {categories}")
        comps.append(rec)
        ids.add(c.get('id'))
    estimated = set()
    for item in spec.get('census', []):
        if item.get('class') not in CLASSES:
            findings.append(f"census {item.get('process')!r}: class {item.get('class')!r} is not one of {CLASSES}")
        if bool(item.get('estimate')) == bool(item.get('dismissed')):
            findings.append(f"census {item.get('process')!r}: needs exactly one of estimate or dismissed")
        if item.get('estimate') and item['estimate'] not in ids:
            findings.append(f"census {item.get('process')!r}: estimate {item['estimate']!r} is not a component")
        if not item.get('source'):
            findings.append(f"census {item.get('process')!r}: no source for the process")
        if item.get('estimate'):
            estimated.add(item['estimate'])
    for i in ids - estimated:
        findings.append(f'component {i!r} estimates no census item')
    if not spec.get('census'):
        findings.append('no census: list every process that can mimic the signature')
    total, unc = {}, {}
    for cat, n in (categories or {}).items():
        total[cat] = [sum(c['per_bin'][cat][i] for c in comps) for i in range(n)]
        unc[cat] = [math.sqrt(sum(((c.get('rel_unc') or 0.0) * c['per_bin'][cat][i]) ** 2 + (c.get('mc_stat_unc', {}).get(cat, [0.0] * n)[i]) ** 2
                                  for c in comps)) for i in range(n)]
    share = {c['id']: sum(sum(v) for v in c['per_bin'].values()) for c in comps}
    grand = sum(share.values())
    return {'kind': 'background_model', 'id': spec.get('id') or f"{spec['experiment']}/{spec['signature']}/background/{spec['luminosity_fb']:g}fb",
            'experiment': spec['experiment'], 'signature': spec['signature'],
            'exposure': {'luminosity_fb': spec['luminosity_fb'], 'status': spec.get('status', 'published')},
            'census': spec.get('census', []), 'components': comps, 'total': total, 'total_unc': unc,
            'composition': {k: (v / grand if grand else None) for k, v in sorted(share.items(), key=lambda kv: -kv[1])},
            'findings': findings, 'ok': not findings, 'built_by': 'heptapod tools.experiment.sensitivity.background_model'}


def _model_background(model, cat, i):
    b = model['total'][cat][i]
    u = model['total_unc'][cat][i]
    return b, (u / b if b > 0 else 0.0)


def rate_limit_table(resp, luminosity_fb=None, background_scale=None, status='published', cl=0.95,
                     background_rel_unc=0.0, signal_rel_unc=0.0, discovery=True, background=None):
    """Limits on the topology's rate (in pb) at every grid point of a response.

    The signal yield in a bin is rate x luminosity x efficiency. luminosity_fb defaults to the description's; at a
    different luminosity the background is scaled by the luminosity ratio unless background_scale is given.
    Observed limits are computed only at the description's own exposure, where the signature carries observed counts.
    With a background model (a designed signature, or an estimate in place of the published background), its
    totals at its own exposure replace the published background, with its uncertainty per bin.
    """
    if background is not None:
        if (background['experiment'], background['signature']) != (resp['experiment'], resp['signature']):
            raise ValueError('the background model is for another experiment or signature')
        if not background.get('ok', True):
            raise ValueError(f"the background model has findings: {background['findings']}")
    rows = []
    for pt in resp['points']:
        lumi0 = pt['luminosity_fb']
        lumi = luminosity_fb or lumi0
        bscale = background_scale if background_scale is not None else lumi / lumi0
        same = abs(lumi - lumi0) < 1e-9 and bscale == 1.0
        bins = []
        if background is not None:
            lumi0 = background['exposure']['luminosity_fb']
            bscale = background_scale if background_scale is not None else lumi / lumi0
            same = False
        for c in pt['efficiency']:
            for i, e in enumerate(pt['efficiency'][c]):
                if background is not None:
                    b, ru = _model_background(background, c, i)
                    ru = math.hypot(ru, background_rel_unc)
                else:
                    b, ru = pt['background'][c][i], background_rel_unc
                    if b is None:
                        raise ValueError('the signature has no published background; give a background model')
                row = {'signal': e * lumi * 1e3, 'background': b * bscale, 'background_rel_unc': ru}
                if same and pt.get('observed') and pt['observed'][c][i] is not None:
                    row['observed'] = pt['observed'][c][i]
                bins.append(row)
        out = {'k': pt['k'], 'within_validity': pt.get('within_validity')}
        if sum(b['signal'] for b in bins) <= 0:
            out.update({'expected': None, 'reason': 'no selected signal at this point'})
        else:
            lim = _limits.limits(bins, signal_rel_unc, cl)
            out.update({'expected': lim['expected'], 'bands': lim.get('expected_bands'), 'observed': lim.get('observed'),
                        'method': lim['method'], **({'warning': lim['warning']} if 'warning' in lim else {})})
            if discovery:
                d = _limits.discovery(bins, signal_rel_unc)
                out.update({'discovery_3sigma': d['mu_3sigma'], 'discovery_5sigma': d['mu_5sigma']})
        rows.append(out)
    lumi_label = luminosity_fb or resp['points'][0]['luminosity_fb']
    return {'kind': 'rate_limit_table', 'id': f"{resp['id']}/{lumi_label:g}fb", 'efficiency_map': resp['id'],
            'experiment': resp['experiment'], 'signature': resp['signature'], 'rate': resp['topology']['rate'], 'unit': 'pb',
            'exposure': {'luminosity_fb': lumi_label, 'status': status},
            'background': {'source': background['id'] if background is not None else 'published background',
                           'scale': 'luminosity ratio' if background_scale is None else background_scale,
                           'rel_unc': background_rel_unc},
            'statistics': {'cl': cl, 'signal_rel_unc': signal_rel_unc},
            'calibration': resp['calibration'], 'points': rows, 'built_by': 'heptapod tools.experiment.sensitivity.rate_limit_table'}


def _grid(resp):
    """Axes and lookup of a rectilinear grid, or None when the points do not form one."""
    kin = resp['topology']['kinematics']
    axes = [sorted({p['k'][n] for p in resp['points']}) for n in kin]
    look = {tuple(p['k'][n] for n in kin): p for p in resp['points']}
    if len(look) != math.prod(len(a) for a in axes):
        return kin, None, look
    return kin, axes, look


def efficiency_at(resp, k):
    """The response at k: exact at a grid point, multilinear inside a full rectilinear grid, else None."""
    kin, axes, look = _grid(resp)
    key = tuple(k[n] for n in kin)
    if key in look:
        p = look[key]
        return p['efficiency'], False
    if axes is None:
        return None, 'the response points do not form a rectilinear grid; only grid points are available'
    brackets = []
    for x, ax in zip(key, axes):
        if x < ax[0] or x > ax[-1]:
            return None, f'outside the response grid ({ax[0]}..{ax[-1]})'
        hi = next(i for i, v in enumerate(ax) if v >= x)
        lo = max(hi - 1, 0)
        f = 0.0 if ax[hi] == ax[lo] else (x - ax[lo]) / (ax[hi] - ax[lo])
        brackets.append(((ax[lo], 1 - f), (ax[hi], f)))
    eff = None
    for corner in itertools.product(*brackets):
        w = math.prod(c[1] for c in corner)
        if w == 0:
            continue
        e = look[tuple(c[0] for c in corner)]['efficiency']
        if eff is None:
            eff = {c: [0.0] * len(v) for c, v in e.items()}
        for c, v in e.items():
            for i, x in enumerate(v):
                eff[c][i] += w * x
    return eff, True


def expected_events(resp, rates, binding, model_id=None, luminosity_fb=None, status='published', background=None):
    """A theory's expected events over its scan.

    rates: [{"point": {...theory parameters...}, "k": {...kinematic parameters...}, "rate_pb": float,
             "sources": [record ids the rate was computed from]}]
    binding: the theory's particle for each role of the topology, e.g. {"V": "Zp", "X": "N1"}.
    """
    missing = set(resp['topology'].get('roles', {})) - set(binding)
    if missing:
        raise ValueError(f'roles without a particle: {sorted(missing)}')
    rows = []
    for r in rates:
        lumi = luminosity_fb or resp['points'][0]['luminosity_fb']
        produced = r['rate_pb'] * lumi * 1e3
        eff, how = efficiency_at(resp, r['k'])
        row = {'point': r['point'], 'k': r['k'], 'rate_pb': r['rate_pb'], 'produced': produced}
        if eff is None:
            row.update({'selected_total': None, 'reason': how})
        else:
            sel = {c: [produced * x for x in v] for c, v in eff.items()}
            row.update({'selected': sel, 'selected_total': sum(sum(v) for v in sel.values()), 'interpolated': how is True})
            if background is not None:
                scale = lumi / background['exposure']['luminosity_fb']
                bins = [{'signal': sel[c][i], 'background': _model_background(background, c, i)[0] * scale,
                         'background_rel_unc': _model_background(background, c, i)[1]}
                        for c in sel for i in range(len(sel[c]))]
                b_tot = sum(x['background'] for x in bins)
                row['background_total'] = b_tot
                row['s_over_b'] = row['selected_total'] / b_tot if b_tot > 0 else None
                row['significance'] = _limits.discovery(bins)['z_at_mu_1'] if row['selected_total'] > 0 else 0.0
        rows.append(row)
    deps = sorted({s for r in rates for s in r.get('sources', [])})
    return {'kind': 'expected_events', 'id': f"{model_id or 'model'}/expected-events/{resp['id']}/{(luminosity_fb or resp['points'][0]['luminosity_fb']):g}fb",
            'model_id': model_id, 'efficiency_map': resp['id'], 'experiment': resp['experiment'], 'signature': resp['signature'],
            'binding': binding, 'rate': resp['topology']['rate'],
            'exposure': {'luminosity_fb': luminosity_fb or resp['points'][0]['luminosity_fb'], 'status': status},
            'background': background['id'] if background is not None else None,
            'calibration': resp['calibration'], 'points': rows, 'depends_on': deps, 'built_by': 'heptapod tools.experiment.sensitivity.expected_events'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('command', choices=['efficiency-map', 'limit-table', 'events', 'background'])
    ap.add_argument('input')
    ap.add_argument('rates', nargs='?')
    ap.add_argument('--luminosity-fb', type=float)
    ap.add_argument('--status', default='published')
    ap.add_argument('--binding', help='JSON object, e.g. {"V": "Zp", "X": "N1"}')
    ap.add_argument('--model-id')
    ap.add_argument('--background', help='a background model record')
    ap.add_argument('-o', '--output', required=True)
    a = ap.parse_args(argv)
    src = json.loads(Path(a.input).read_text())
    bkg = json.loads(Path(a.background).read_text()) if a.background else None
    if a.command == 'efficiency-map':
        out = efficiency_map(src, base=Path(a.input).parent)
    elif a.command == 'background':
        out = background_model(src, base=Path(a.input).parent)
    elif a.command == 'limit-table':
        out = rate_limit_table(src, a.luminosity_fb, status=a.status, background=bkg)
    else:
        out = expected_events(src, json.loads(Path(a.rates).read_text()), json.loads(a.binding or '{}'), a.model_id, a.luminosity_fb, a.status, bkg)
    Path(a.output).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({'kind': out['kind'], 'id': out['id'], 'points': len(out['points'])}))


if __name__ == '__main__':
    sys.exit(main())
