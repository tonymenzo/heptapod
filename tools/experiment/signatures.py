"""
# signatures.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Signatures: published or designed analyses held in an experiment description.

A description (heptapod-experiment/1) may carry, beside or instead of its
crude part (objects, triggers, regions), the analyses it can apply:

  signatures   id, origin ("published", naming its analysis, or "designed",
               with a cite or rationale on every object and cut), region,
               trigger, objects and selection in the cut vocabulary below,
               background {class: free, limited or dominated; treatment:
               published, simulated, assumed, none or model}, categories
               [{id, selection, bins {edges, background, observed}}] (a
               published signature carries the published background per
               bin), and its implementation {uri, sha256, backend, ...}:
                 python     a file whose function (default select) is called as
                            select(events, corrections=..., **options) and
                            returns per event (category, observable, weight),
                            (None, None, weight) for a rejected event of a
                            weighted sample, or None
                 selection  a declared selection (heptapod-selection/1), run by
                            the selection engine on truth-level events
                 rivet      a Rivet analysis: rivet {analysis, version,
                            histograms {category: {path, units, density,
                            scale}}}, applied to the YODA file of a run
  response     how events are reconstructed for the signatures: a Delphes
               card, parametric tables, or truth {builder}; corrections
               [{id, value}] passed to every implementation. Required when the
               description has no crude part
  calibration  per signature: target (the published benchmark), tolerance,
               result (a file), passed

Every file the description names ({"uri", "sha256"}) sits in its directory
with that hash.

`yields` applies a signature to simulated events and writes the yield in
each bin of each category beside the published background, in the input
format of LimitFromYields.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .library import sha256

SIG_OBJECTS = {"e", "mu", "l", "tau", "tau_h", "gamma", "jet", "fatjet", "b-jet", "track", "dv", "met", "ht", "h",
               "miss"}
OBJECT_CUTS = {"n_min", "n_max", "pt_min", "et_min", "p_min", "e_min", "abs_eta_max", "abs_eta_min", "eta_min",
               "eta_max", "eta_exclude", "theta_max", "isolated", "iso_max", "id", "charge", "flavour", "radius",
               "msd_min", "r_dv", "n_tracks_min", "mass_min", "pt_max", "iso_cone", "prompt", "from_tau", "decay",
               "prongs", "keep_leading"}
EVENT_CUTS = {"object", "objects", "mass_min", "mass_max", "mass_window", "met_min", "ht_min", "delta_r_min",
              "veto", "overlap_removal", "same_flavour", "charge", "met_max", "mt_min", "mt_max", "within",
              "between", "ossf_pair", "ossf_veto", "pair", "pair_veto", "ht_max", "met"}
META = {"cite", "comment", "rationale", "name"}
ORIGINS = {"published", "designed"}
BACKENDS = {"python", "selection", "rivet"}
BACKGROUND_CLASSES = {"free", "limited", "dominated"}
BACKGROUND_TREATMENTS = {"published", "simulated", "assumed", "none", "model"}
UNITS_PB = {"ab": 1e-6, "fb": 1e-3, "pb": 1.0, "nb": 1e3}
REPO = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("_run_selection.py")


def files(node, path=""):
    """Every {"uri", "sha256"} object in a description, with where it sits."""
    if isinstance(node, dict):
        if "uri" in node:
            yield path, node
        for k, v in node.items():
            yield from files(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from files(v, f"{path}[{i}]")


def cites(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "cite":
                yield from (v if isinstance(v, list) else [v])
            else:
                yield from cites(v)
    elif isinstance(node, list):
        for v in node:
            yield from cites(v)


def object_names(sig):
    """The names a signature's cuts may refer to: its objects, and the
    collections its pair cuts create (name and name_rest)."""
    names = set(sig.get("objects") or {})
    cuts = list(sig.get("selection") or []) + [c for cat in sig.get("categories") or []
                                               for c in cat.get("selection") or []]
    for c in cuts:
        for key in ("ossf_pair", "pair"):
            if isinstance(c.get(key), dict):
                as_ = c[key].get("as", "pair")
                names |= {as_, as_ + "_rest"}
    return names


def _check_selection(sel, where, p, names=()):
    for i, cut in enumerate(sel):
        w = f"{where}[{i}]"
        unknown = set(cut) - EVENT_CUTS - OBJECT_CUTS - META
        if unknown:
            p.append(f"{w}: keys outside the cut vocabulary: {sorted(unknown)} "
                     "(express them in an implementation or a quoted efficiency)")
        obj = cut.get("object")
        if obj is not None and obj not in SIG_OBJECTS and obj not in names:
            p.append(f"{w}: unknown object {obj!r}")


def _check_signature(s, regions, triggers, p):
    w = f"signature {s.get('id')!r}"
    if s.get("region") not in regions:
        p.append(f"{w}: region {s.get('region')!r} is not declared")
    origin = s.get("origin", "published")
    if origin not in ORIGINS:
        p.append(f"{w}: origin {origin!r} is not one of {sorted(ORIGINS)}")
    if origin == "published" and not s.get("analysis"):
        p.append(f"{w}: a published signature names its analysis")
    if origin == "designed":
        for name, cuts in (s.get("objects") or {}).items():
            if not (cuts.get("cite") or cuts.get("rationale")):
                p.append(f"{w}: designed object {name!r} has neither a cite nor a rationale")
        for i, cut in enumerate(s.get("selection") or []):
            if not (cut.get("cite") or cut.get("rationale")):
                p.append(f"{w}.selection[{i}]: a designed cut has neither a cite nor a rationale")
    if s.get("trigger") and s["trigger"] not in triggers:
        p.append(f"{w}: trigger {s['trigger']!r} is not declared")
    for name, cuts in (s.get("objects") or {}).items():
        if cuts.get("type", name) not in SIG_OBJECTS:
            p.append(f"{w}: object {name!r} has unknown type {cuts.get('type', name)!r}")
        unknown = set(cuts) - OBJECT_CUTS - META - {"type"}
        if unknown:
            p.append(f"{w}: object {name!r} has keys outside the vocabulary: {sorted(unknown)}")
    names = object_names(s)
    _check_selection(s.get("selection") or [], f"{w}.selection", p, names)
    bg = s.get("background") or {}
    if origin == "published" and not bg:
        p.append(f"{w}: no background class and treatment")
    if bg and bg.get("class") not in BACKGROUND_CLASSES:
        p.append(f"{w}: background class {bg.get('class')!r} is not one of {sorted(BACKGROUND_CLASSES)}")
    if bg and bg.get("treatment") not in BACKGROUND_TREATMENTS:
        p.append(f"{w}: background treatment {bg.get('treatment')!r} is not one of {sorted(BACKGROUND_TREATMENTS)}")
    if s.get("categories") and not s.get("implementation"):
        p.append(f"{w}: categories but no implementation to apply them")
    impl = s.get("implementation") or {}
    backend = impl.get("backend", "python")
    if impl and backend not in BACKENDS:
        p.append(f"{w}: implementation backend {backend!r} is not one of {sorted(BACKENDS)}")
    if backend == "rivet":
        rv = impl.get("rivet") or {}
        if not rv.get("analysis"):
            p.append(f"{w}: a Rivet implementation names its analysis")
        hist = rv.get("histograms") or {}
        for c in s.get("categories") or []:
            h = hist.get(c.get("id"))
            if not h:
                p.append(f"{w}: no Rivet histogram for category {c.get('id')!r}")
            elif h.get("units") not in UNITS_PB:
                p.append(f"{w}: Rivet histogram of {c.get('id')!r} needs units, one of {sorted(UNITS_PB)}")
    for c in s.get("categories") or []:
        cw = f"{w}.categories[{c.get('id')}]"
        _check_selection(c.get("selection") or [], cw, p, names)
        b = c.get("bins") or {}
        if len(b.get("edges") or []) < 2:
            p.append(f"{cw}: bins need at least two edges")
        elif "background" in b and len(b["edges"]) != len(b["background"]) + 1:
            p.append(f"{cw}: bins need n+1 edges for n background values")
        elif origin == "published" and "background" not in b:
            p.append(f"{cw}: a published signature carries the published background")
        if "observed" in b and len(b["observed"]) != len(b.get("background") or []):
            p.append(f"{cw}: observed and background have different lengths")


def check(spec, crude):
    """The problems with a description's signatures, response and
    calibration. `crude` says whether the description has its crude part,
    which then serves as the response."""
    p = []
    regions = {r.get("id") for r in spec.get("regions") or []}
    triggers = {t.get("id") for t in spec.get("triggers") or []}
    sigs = spec.get("signatures") or []
    if not crude and not sigs:
        p.append("signatures: a description without objects, triggers and regions needs at least one")
    for s in sigs:
        _check_signature(s, regions, triggers, p)
        if not any(cal.get("signature") == s.get("id") for cal in spec.get("calibration") or []):
            p.append(f"signature {s.get('id')!r}: no calibration (give one with passed false when not yet done)")
    resp = spec.get("response")
    if resp is not None or not crude:
        resp = resp or {}
        if not any(k in resp for k in ("delphes_card", "parametric", "truth")):
            p.append("response: a Delphes card, parametric tables or truth-level objects")
        if "truth" in resp and not resp["truth"].get("builder"):
            p.append("response.truth: names its builder")
    for cal in spec.get("calibration") or []:
        for k in ("signature", "target", "tolerance", "result", "passed"):
            if k not in cal:
                p.append(f"calibration of {cal.get('signature')!r}: missing {k!r}")
    ids = {c.get("id") for c in spec.get("citations") or []}
    for c in cites({k: v for k, v in spec.items() if k in ("signatures", "response", "calibration")}):
        if c not in ids:
            p.append(f"cite {c!r} has no citation")
    return p


def check_files(spec, directory):
    """The problems with the files a description names, in its directory."""
    p = []
    d = Path(directory)
    for where, f in files(spec):
        path = d / f["uri"]
        if not path.is_file():
            p.append(f"{where}: {f['uri']} is not in the description's directory")
        elif f.get("sha256") != sha256(path):
            p.append(f"{where}: {f['uri']} does not match its sha256")
    return p


# ---------------------------------------------------------------- yields


def _implementation(d, sig):
    impl = sig.get("implementation")
    if not impl:
        raise ValueError(f"signature {sig.get('id')!r} has no implementation")
    path = d / impl["uri"]
    if not path.is_file() or sha256(path) != impl.get("sha256"):
        raise ValueError(f"{impl['uri']} does not match its sha256; the description has changed or the file was edited")
    return path, impl


def _run_selection(path, impl, events, corrections, python=None):
    """The implementation's per-event output, from a subprocess with HEPTAPOD
    first on its path, so a selection can use `from tools.truth import
    objects`."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    with tempfile.TemporaryDirectory() as tmp:
        req, res = Path(tmp) / "request.json", Path(tmp) / "result.json"
        req.write_text(json.dumps({"implementation": str(path), "backend": impl.get("backend", "python"),
                                   "function": impl.get("function", "select"), "events": str(events),
                                   "corrections": corrections, "options": impl.get("options", {})}))
        r = subprocess.run([python or sys.executable, str(RUNNER), str(req), str(res)], capture_output=True,
                           text=True, env=env, cwd=str(path.parent))
        if r.returncode != 0:
            raise ValueError(f"the selection {path.name} failed:\n{r.stderr.strip()[-2000:]}")
        return json.loads(res.read_text())


def _rivet_efficiencies(sig, impl, yoda_path):
    """Per category, the fraction of the generated cross section in each bin,
    from a Rivet run's YODA file."""
    from . import yoda
    objs = yoda.read(yoda_path)
    xsec = yoda.cross_section_pb(objs)
    if not xsec:
        raise ValueError(f"{yoda_path} has no /_XSEC; it is not the output of a Rivet run")
    rv = impl["rivet"]
    out, notes = {}, []
    for c in sig["categories"]:
        h = rv["histograms"][c["id"]]
        o = objs.get(h["path"])
        if o is None or "values" not in o:
            near = [q for q in objs if q.split("/")[-1] == h["path"].split("/")[-1]]
            raise ValueError(f"{yoda_path} has no histogram {h['path']}" + (f"; found {near}" if near else ""))
        edges = c["bins"]["edges"]
        if len(o["values"]) != len(edges) - 1:
            raise ValueError(f"category {c['id']!r} has {len(edges) - 1} bins and {h['path']} has {len(o['values'])}")
        if not o["discrete"] and any(abs(a - b) > 1e-6 * max(1.0, abs(b)) for a, b in zip(o["edges"], edges)):
            raise ValueError(f"the edges of {h['path']} ({o['edges']}) are not those of category {c['id']!r} ({edges})")
        vals = []
        for k, v in enumerate(o["values"]):
            if v != v:
                notes.append(f"{h['path']} bin {k} is NaN (empty); read as 0")
                v = 0.0
            if h.get("density"):
                v *= (o["edges"][k + 1] - o["edges"][k]) if not o["discrete"] else 1.0
            vals.append(v * UNITS_PB[h["units"]] * h.get("scale", 1.0) / xsec)
        out[c["id"]] = vals
    return out, {"xsec_pb": xsec, "analysis": rv["analysis"], "rivet_version": rv.get("version"), "notes": notes,
                 "event_count": (objs.get("/_EVTCOUNT") or {}).get("value")}


def yields(directory, signature, events, signal_pb=1.0, n_generated=None, role="signal", label=None, python=None):
    """Yields per bin for a sample of cross section signal_pb, with the
    signature's published backgrounds.

    The yield in a bin is signal_pb x luminosity x trigger efficiency x (sum
    of event weights in the bin) / n_generated, so a limit from these yields
    is in units of signal_pb. n_generated defaults to the number of events the
    implementation was given; for a weighted sample (every event returned with
    its weight, a rejected one as (None, None, weight)) the denominator is the
    sum of all the weights. For a Rivet implementation, `events` is the YODA
    file of a Rivet run of the analysis, and the fraction in a bin is the
    bin's cross section over the run's. The same function gives a background
    sample's yields (role "background", signal_pb its cross section).
    """
    d = Path(directory)
    e = json.loads((d / "entry.json").read_text())
    sig = next((s for s in e.get("signatures") or [] if s["id"] == signature), None)
    if sig is None:
        raise ValueError(f"no signature {signature!r}; the description has "
                         f"{[s['id'] for s in e.get('signatures') or []]}")
    impl_path, impl = _implementation(d, sig)
    corrections = {c["id"]: c["value"] for c in (e.get("response") or {}).get("corrections", [])}
    trig = next((t.get("efficiency", 1.0) for t in e.get("triggers") or [] if t["id"] == sig.get("trigger")), 1.0)
    lumi_pb = e["exposure"]["luminosity_fb"] * 1e3
    rivet = None
    if impl.get("backend", "python") == "rivet":
        fractions, rivet = _rivet_efficiencies(sig, impl, events)
        n = n_generated or rivet["event_count"]
    else:
        events_out = _run_selection(impl_path, impl, Path(events).resolve(), corrections, python)
        n = n_generated or len(events_out)
        if events_out and all(ev is not None for ev in events_out):
            total_w = sum(ev[2] for ev in events_out)
            n = total_w * (n_generated / len(events_out) if n_generated else 1.0)
    bins, categories = [], {}
    for c in sig["categories"]:
        edges = c["bins"]["edges"]
        bkg = c["bins"].get("background") or [None] * (len(edges) - 1)
        if rivet is not None:
            eff = [trig * x for x in fractions[c["id"]]]
        else:
            w = [0.0] * (len(edges) - 1)
            for ev in events_out:
                if ev and ev[0] == c["id"]:
                    x = min(ev[1], edges[-1] * (1 - 1e-12))
                    for k in range(len(edges) - 1):
                        if edges[k] <= x < edges[k + 1]:
                            w[k] += ev[2]
                            break
            eff = [trig * x / n for x in w]
        categories[c["id"]] = {"acc_eff": sum(eff), "acc_eff_per_bin": eff, "edges": edges}
        obs = c["bins"].get("observed")
        for i, (x, b) in enumerate(zip(eff, bkg)):
            row = {"category": c["id"], "signal": signal_pb * lumi_pb * x, "background": b}
            if obs is not None:
                row["observed"] = obs[i]
            bins.append(row)
    out = {"entry": f"{e['id']}@{e['version']}", "signature": signature, "role": role, "label": label,
           "events": str(events), "events_sha256": sha256(events), "n_generated": n, "signal_pb": signal_pb,
           "luminosity_fb": e["exposure"]["luminosity_fb"], "trigger_efficiency": trig, "corrections": corrections,
           "categories": categories, "acc_eff_total": sum(c["acc_eff"] for c in categories.values()), "bins": bins}
    if rivet is not None:
        out["rivet"] = rivet
    return out
