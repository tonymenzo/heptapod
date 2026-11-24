"""
# format.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The experiment description, format heptapod-experiment/1.

An experiment description holds what is fixed about one experiment, for any
final state:

  format       "heptapod-experiment/1"
  id, class    a slug, and collider_pp, collider_ee, collider_ep,
               fixed_target, beam_dump or meson_decay
  exposure     luminosity_fb (a collider: signal rates in pb), or count with
               count_of (produced parents, protons on target: signal rates
               per count); with cite. beam1_gev and beam2_gev (beam 1 along
               +z) give the initial state where it is known, for miss, and
               for unequal beams the laboratory frame a sample generated in
               the c.m. frame is boosted to; beam1_pid and beam2_pid (the
               beams' PDG ids) let the screen turn such a sample so that
               beam 1 is along +z
  objects      per object type (e, mu, gamma, jet, b-jet, tau_h, h for charged
               hadrons, met, and miss for the missing four-momentum against
               the beams): the acceptance (pt_min, p_min, e_min,
               abs_eta_max, abs_eta_min, eta_min, eta_max), an efficiency and
               a resolution (a number, or a table {"axes", "edges",
               "values"} in pt, p, e, eta or abs_eta),
               mass_resolution (the relative width of the invariant mass of
               a pair of these objects: a number, or a table in "mass"; when
               absent it follows from the pT resolution); for b-jet,
               efficiency is the tagging efficiency of a b-labelled jet and
               mistag_c and mistag_light the probabilities that a c-labelled
               or unlabelled jet is tagged; for e and mu, track_efficiency
               (the probability the lepton is reconstructed as a track,
               identified or not; one that fails identification but not
               tracking still counts as a track, at the acceptance of h
               where the experiment has one; default: it is lost);
               for e, mu and gamma, prompt_only
               (default true: only those not from a hadron or tau decay, as
               an isolation requirement keeps; false where the experiment
               records electrons, muons and photons from hadron decays too;
               "vertex" where it keeps those from the collision vertex, an
               impact-parameter requirement: from hadrons that decay there,
               such as a J/psi or a pi0, not from a weakly decaying one);
               for e, mu and gamma, isolation (none by default:
               {"max_gev", "max_rel"}, the scalar pT sum of the visible
               particles within 0.3 at most max_gev + max_rel * pT);
               working_point (the name of the identification its efficiency
               is for) and working_points (other identifications a screen
               may choose instead, {name: {"efficiency", "isolation",
               cite, rationale}});
               cite
  triggers    id, objects [{"type", "n_min", and acceptance keys as for
               objects}] (type may be l for e or mu, track for e, mu or h,
               met, and ht, the scalar sum of the pT of the jets that pass
               the jet thresholds, with pt_min its threshold), efficiency,
               cite
  regions      id, regime (prompt, displaced, far), volume (a cylinder about
               the beam axis in mm: r_min_mm, r_max_mm, z_min_mm, z_max_mm or
               abs_z_max_mm), objects (overrides of the objects' efficiency
               and resolution where the region reconstructs differently),
               triggers (the ids that apply; default all), exposure (when
               the region was recorded with a different exposure: the
               same keys as the experiment's, with cite), background (the
               region's own background when it does not depend on the theory:
               events at the exposure, rel_unc, cite), cite
  misidentification
               optional: a list of rates at which one object is
               reconstructed as another, each {"id", "from" (jet or e),
               "to" (gamma or e, not from), "rate" (the probability that
               one such object is reconstructed and identified as the
               other: a number, or a table in pt, eta or abs_eta),
               "binned_in" ("to", the default: the table's axes are the
               misidentified object's; "from": the source object's),
               "source_isolation" ({"max_gev", "max_rel"}, the isolation
               of the source objects the rate was measured on, required for
               a lepton source: only sources that pass it are
               misidentified, so an electron with a nearby partner from a
               photon splitting in the shower is not),
               "pt_fraction" (the fraction of the source object's momentum
               the misidentified object carries, in (0, 1]; default 1),
               "rel_unc" (the rate's relative uncertainty: a number, or a
               table like the rate's) or "unc_factor" (instead, a factor
               k >= 1: the rate lies between rate / k and rate * k),
               "working_point" (the identification
               the rate is for, in words), "to_working_point" (the target
               object's working point the rate belongs to; default its
               working_point), cite and rationale (both)}. The screen
               applies, in prompt regions, the rates of the working point
               chosen for each target object
  citations    id, source, locator, quote, and the saved file and its sha256

Every object, trigger, region, volume and background carries cite (a
citation id or a list of them) or rationale (why a value no source gives was
chosen).

Beside or instead of this crude part, a description may carry signatures:
the published or designed analyses it can apply, with their
implementations, published backgrounds and calibration (signatures.py).
"""

import math
from pathlib import Path

FORMAT = "heptapod-experiment/1"
CLASSES = {
    "collider_pp",
    "collider_ee",
    "collider_ep",
    "fixed_target",
    "beam_dump",
    "meson_decay",
}
OBJECTS = {"e", "mu", "gamma", "jet", "b-jet", "tau_h", "h", "met", "miss"}
TRIGGER_TYPES = OBJECTS | {"l", "track", "ht"}
PROMPT_OBJECTS = {"e", "mu", "gamma"}
ACCEPTANCE = ("pt_min", "p_min", "e_min", "abs_eta_max", "abs_eta_min", "eta_min", "eta_max")
REGIMES = {"prompt", "displaced", "far"}
AXES = {"pt", "p", "e", "eta", "abs_eta"}
ISOLATION_CONE = 0.3
LEPTON_SOURCES = {"e"}
MISID_FROM = {"jet", "e"}
MISID_TO = {"gamma", "e"}
VOLUME_KEYS = {"r_min_mm", "r_max_mm", "z_min_mm", "z_max_mm", "abs_z_max_mm"}


def _cites(block):
    c = block.get("cite")
    return [c] if isinstance(c, str) else list(c or [])


def _justified(block, where, ids, problems):
    cites = _cites(block)
    if not cites and not block.get("rationale"):
        problems.append(f"{where}: no cite or rationale")
    for c in cites:
        if c not in ids:
            problems.append(f"{where}: cites {c!r}, which is not in citations")


def _shape(values, depth):
    if depth == 0:
        return [] if isinstance(values, (int, float)) else None
    if not isinstance(values, list) or not values:
        return None
    inner = [_shape(v, depth - 1) for v in values]
    if any(s is None or s != inner[0] for s in inner):
        return None
    return [len(values)] + inner[0]


def _check_quantity(q, where, problems, axes=AXES):
    if isinstance(q, (int, float)):
        return
    if not isinstance(q, dict):
        problems.append(f"{where}: a number or a table")
        return
    edges = q.get("edges") or []
    bad = set(q.get("axes") or []) - axes
    if bad:
        problems.append(f"{where}: unknown axes {sorted(bad)}")
    axes = q.get("axes") or []
    if len(axes) != len(edges) or not axes:
        problems.append(f"{where}: one list of edges per axis")
        return
    want = [len(e) - 1 for e in edges]
    if _shape(q.get("values"), len(axes)) != want:
        problems.append(f"{where}: values must have shape {want}")


def _check_objects(objs, where, ids, problems, override=False):
    for name, o in (objs or {}).items():
        w = f"{where}.{name}"
        if name not in OBJECTS:
            problems.append(f"{w}: unknown object type")
            continue
        if not override and not any(k in o for k in ("pt_min", "p_min", "e_min")) and name not in ("met", "miss"):
            problems.append(f"{w}: no pt_min, p_min or e_min")
        _check_acceptance(o, w, problems)
        for q in ("efficiency", "resolution", "mistag_c", "mistag_light"):
            if q in o:
                _check_quantity(o[q], f"{w}.{q}", problems)
        if "track_efficiency" in o:
            if name not in ("e", "mu"):
                problems.append(f"{w}.track_efficiency: for e and mu only")
            else:
                _check_quantity(o["track_efficiency"], f"{w}.track_efficiency", problems)
        if name != "b-jet" and ("mistag_c" in o or "mistag_light" in o):
            problems.append(f"{w}: mistag rates are for b-jet only")
        if "mass_resolution" in o:
            _check_quantity(o["mass_resolution"], f"{w}.mass_resolution", problems, axes={"mass"})
        if "prompt_only" in o:
            if name not in PROMPT_OBJECTS:
                problems.append(f"{w}.prompt_only: for e, mu and gamma only")
            elif not (isinstance(o["prompt_only"], bool) or o["prompt_only"] == "vertex"):
                problems.append(f"{w}.prompt_only: true, false or \"vertex\"")
        if "isolation" in o:
            if name not in PROMPT_OBJECTS:
                problems.append(f"{w}.isolation: for e, mu and gamma only")
            problems.extend(check_isolation(o["isolation"], f"{w}.isolation"))
        _check_working_points(o, w, ids, problems, override)
        _justified(o, w, ids, problems)


def check_isolation(iso, where):
    """The problems with an isolation requirement: None (no requirement), or {"max_gev", "max_rel"} on the
    scalar pT sum of the visible particles within 0.3 of the object, which must be at most
    max_gev + max_rel * pT."""
    if iso is None:
        return []
    if not isinstance(iso, dict) or not iso:
        return [f"{where}: null, or {{'max_gev', 'max_rel'}}"]
    out = []
    bad = set(iso) - {"max_gev", "max_rel", "cone"}
    if bad:
        out.append(f"{where}: unknown keys {sorted(bad)}")
    if iso.get("cone", ISOLATION_CONE) != ISOLATION_CONE:
        out.append(f"{where}.cone: {ISOLATION_CONE} only (the cone an objects file stores)")
    if not ({"max_gev", "max_rel"} & set(iso)):
        out.append(f"{where}: give max_gev, max_rel or both")
    for k in ("max_gev", "max_rel"):
        v = iso.get(k, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            out.append(f"{where}.{k}: a number >= 0")
    return out


def _check_working_points(o, w, ids, problems, override=False):
    wps = o.get("working_points")
    if wps is None:
        return
    if override:
        problems.append(f"{w}.working_points: a region does not redefine working points")
        return
    if not isinstance(wps, dict) or not wps:
        problems.append(f"{w}.working_points: a mapping of names to working points")
        return
    default = o.get("working_point")
    if not isinstance(default, str) or not default:
        problems.append(f"{w}: working_points needs working_point, the name of the one its efficiency is for")
    if "efficiency" not in o:
        problems.append(f"{w}: working_points needs the default working point's efficiency")
    for name, wp in wps.items():
        ww = f"{w}.working_points.{name}"
        if name == default:
            problems.append(f"{ww}: the default working point is the object's own efficiency")
        if not isinstance(wp, dict):
            problems.append(f"{ww}: an object with efficiency, cite and rationale")
            continue
        bad = set(wp) - {"efficiency", "isolation", "cite", "rationale", "comment"}
        if bad:
            problems.append(f"{ww}: unknown keys {sorted(bad)}")
        if "isolation" in wp:
            problems.extend(check_isolation(wp["isolation"], f"{ww}.isolation"))
        if "efficiency" not in wp:
            problems.append(f"{ww}: no efficiency")
        else:
            _check_quantity(wp["efficiency"], f"{ww}.efficiency", problems)
        if not _cites(wp):
            problems.append(f"{ww}: no cite")
        if not wp.get("rationale"):
            problems.append(f"{ww}: no rationale")
        _justified(wp, ww, ids, problems)


def working_point_names(o):
    """The working points an object offers: its default first."""
    names = [o["working_point"]] if o.get("working_point") else []
    return names + [n for n in (o.get("working_points") or {}) if n not in names]


def _flat(values):
    if isinstance(values, (int, float)):
        return [values]
    if isinstance(values, dict):
        return _flat(values.get("values"))
    if isinstance(values, list):
        return [x for v in values for x in _flat(v)]
    return []


def _check_misidentification(block, ids, problems, objects=None):
    if block is None:
        return
    if not isinstance(block, list):
        problems.append("misidentification: a list of rates")
        return
    objects = objects or {}
    seen, pairs = set(), set()
    for i, m in enumerate(block):
        if not isinstance(m, dict):
            problems.append(f"misidentification[{i}]: an object")
            continue
        w = f"misidentification[{m.get('id', i)}]"
        if not m.get("id"):
            problems.append(f"{w}: no id")
        elif m["id"] in seen:
            problems.append(f"{w}: the id is used twice")
        seen.add(m.get("id"))
        src, dst = m.get("from"), m.get("to")
        if src not in MISID_FROM:
            problems.append(f"{w}.from: one of {sorted(MISID_FROM)}")
        if dst not in MISID_TO:
            problems.append(f"{w}.to: one of {sorted(MISID_TO)}")
        if src == dst:
            problems.append(f"{w}: from and to are the same object")
        target = objects.get(dst) or {}
        names = working_point_names(target)
        wp = m.get("to_working_point", target.get("working_point"))
        if "to_working_point" in m and m["to_working_point"] not in names:
            problems.append(f"{w}.to_working_point: {m['to_working_point']!r} is not a working point of {dst} "
                            f"({', '.join(names) or 'it names none'})")
        if (src, dst, wp) in pairs:
            problems.append(f"{w}: a second rate from {src} to {dst}"
                            + (f" at working point {wp}" if wp else ""))
        pairs.add((src, dst, wp))
        if ("rel_unc" in m) == ("unc_factor" in m):
            problems.append(f"{w}: give the rate's uncertainty as rel_unc or unc_factor, one of them")
        unc = ("unc_factor", 1.0, math.inf) if "unc_factor" in m else ("rel_unc", 0.0, math.inf)
        for q, lo, hi in (("rate", 0.0, 1.0), unc):
            if q not in m:
                problems.append(f"{w}: no {q}")
                continue
            before = len(problems)
            _check_quantity(m[q], f"{w}.{q}", problems, axes={"pt", "eta", "abs_eta"})
            if len(problems) == before:
                vals = _flat(m[q])
                if not vals or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi)
                                   for v in vals):
                    problems.append(f"{w}.{q}: values must lie in [{lo:g}, {hi:g}]")
        if m.get("binned_in", "to") not in ("to", "from"):
            problems.append(f"{w}.binned_in: to or from")
        f = m.get("pt_fraction", 1.0)
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not (0 < f <= 1):
            problems.append(f"{w}.pt_fraction: a number in (0, 1]")
        if not m.get("working_point"):
            problems.append(f"{w}: no working_point (the identification the rate is for)")
        if "source_isolation" in m:
            problems.extend(check_isolation(m["source_isolation"], f"{w}.source_isolation"))
        elif src in LEPTON_SOURCES:
            problems.append(f"{w}: a rate from a lepton needs source_isolation, the isolation of the leptons it was "
                            "measured on, so that leptons from a photon splitting in the shower are not sources")
        if not _cites(m):
            problems.append(f"{w}: no cite (a rate needs its source)")
        if not m.get("rationale"):
            problems.append(f"{w}: no rationale")
        _justified(m, w, ids, problems)


def _check_acceptance(o, where, problems):
    for k in ACCEPTANCE:
        if k in o and not isinstance(o[k], (int, float)):
            problems.append(f"{where}.{k}: a number")
    lo, hi = o.get("eta_min"), o.get("eta_max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo >= hi:
        problems.append(f"{where}: eta_min must be below eta_max")


def check(spec, directory=None):
    """The problems with an experiment description, as a list of strings;
    empty when it is complete. A description has its crude part (objects,
    triggers, regions; what ScreenExperiment needs), its signatures
    (signatures.py), or both. With its directory, every file it names is
    checked against its hash."""
    from . import signatures

    crude = "format" in spec or not spec.get("signatures")
    p = _check_crude(spec) if crude else _check_base(spec)
    if spec.get("signatures") or spec.get("response") or spec.get("calibration") or not crude:
        p += signatures.check(spec, crude)
    if directory is not None:
        p += signatures.check_files(spec, directory)
        name = Path(directory).name
        if "@" in name and name != f"{spec.get('id')}@{spec.get('version')}":
            p.append(f"directory {name!r} is not <id>@<version> ({spec.get('id')}@{spec.get('version')})")
    return p


def _check_base(spec):
    p = []
    for k in ("id", "version", "class", "exposure", "citations"):
        if k not in spec:
            p.append(f"{k}: missing")
    if spec.get("class") not in CLASSES:
        p.append(f"class: one of {sorted(CLASSES)}")
    exp = spec.get("exposure") or {}
    if not ("luminosity_fb" in exp or "count" in exp):
        p.append("exposure: luminosity_fb or count")
    return p


def _check_crude(spec):
    p = []
    if spec.get("format") != FORMAT:
        p.append(f"format: must be {FORMAT!r}")
    if not spec.get("id"):
        p.append("id: missing")
    if spec.get("class") not in CLASSES:
        p.append(f"class: one of {sorted(CLASSES)}")
    ids = {c.get("id") for c in spec.get("citations") or []}
    for i, c in enumerate(spec.get("citations") or []):
        for k in ("id", "source", "locator", "quote"):
            if not c.get(k):
                p.append(f"citations[{i}]: no {k}")
    exp = spec.get("exposure") or {}
    if not ("luminosity_fb" in exp or "count" in exp):
        p.append("exposure: luminosity_fb or count")
    if "count" in exp and not exp.get("count_of"):
        p.append("exposure: count needs count_of")
    if exp:
        _justified(exp, "exposure", ids, p)
    beams = "beam1_gev" in exp and "beam2_gev" in exp
    for k in ("beam1_pid", "beam2_pid"):
        if k in exp and (isinstance(exp[k], bool) or not isinstance(exp[k], int)):
            p.append(f"exposure.{k}: a PDG id (an integer)")
    if "miss" in (spec.get("objects") or {}) and not beams:
        p.append("objects.miss: the exposure needs beam1_gev and beam2_gev")
    if not spec.get("objects"):
        p.append("objects: missing")
    _check_objects(spec.get("objects"), "objects", ids, p)
    _check_misidentification(spec.get("misidentification"), ids, p, spec.get("objects"))
    trig_ids = set()
    for i, t in enumerate(spec.get("triggers") or []):
        w = f"triggers[{t.get('id', i)}]"
        trig_ids.add(t.get("id"))
        if not t.get("objects"):
            p.append(f"{w}: no objects")
        for o in t.get("objects") or []:
            if o.get("type") not in TRIGGER_TYPES:
                p.append(f"{w}: unknown object type {o.get('type')!r}")
            _check_acceptance(o, w, p)
        eff = t.get("efficiency", 1.0)
        if not (0 <= eff <= 1):
            p.append(f"{w}: efficiency outside [0, 1]")
        _justified(t, w, ids, p)
    regions = spec.get("regions") or []
    if not regions:
        p.append("regions: at least one")
    for i, r in enumerate(regions):
        w = f"regions[{r.get('id', i)}]"
        if r.get("regime") not in REGIMES:
            p.append(f"{w}: regime one of {sorted(REGIMES)}")
        vol = r.get("volume")
        if not isinstance(vol, dict) or not vol:
            p.append(f"{w}: no volume")
        else:
            bad = set(vol) - VOLUME_KEYS - {"cite", "rationale", "comment"}
            if bad:
                p.append(f"{w}.volume: unknown keys {sorted(bad)}")
            if "r_max_mm" not in vol and "z_max_mm" not in vol and "abs_z_max_mm" not in vol:
                p.append(f"{w}.volume: no outer bound")
            _justified(vol, f"{w}.volume", ids, p)
        _check_objects(r.get("objects"), f"{w}.objects", ids, p, override=True)
        for t in r.get("triggers") or []:
            if t not in trig_ids:
                p.append(f"{w}: trigger {t!r} is not defined")
        rexp = r.get("exposure")
        if rexp is not None:
            if not ("luminosity_fb" in rexp or "count" in rexp):
                p.append(f"{w}.exposure: luminosity_fb or count")
            _justified(rexp, f"{w}.exposure", ids, p)
        bkg = r.get("background")
        if bkg is not None:
            if "events" not in bkg:
                p.append(f"{w}.background: no events")
            _justified(bkg, f"{w}.background", ids, p)
        if r.get("regime") != "prompt" and bkg is None:
            p.append(f"{w}: a {r.get('regime')} region states its own background")
    return p
