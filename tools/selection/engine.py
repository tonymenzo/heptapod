"""
# engine.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Applying a declared selection to events: the format and the engine.

A selection file (format "heptapod-selection/1") says which objects an
analysis uses, the cuts an event must pass, the categories it falls into and
the observable binned in each, and why each object and cut is what it is:

    {"format": "heptapod-selection/1", "name": "three-lepton",
     "truth": {"R": 0.4},
     "objects": {
       "l": {"type": "l", "pt_min": 15, "abs_eta_max": 2.5,
             "prompt": true, "from_tau": false, "cite": "leptons"}},
     "cuts": [
       {"name": "three leptons", "object": "l", "n_min": 3,
        "rationale": "the signature"},
       {"ossf_pair": {"object": "l", "closest_to": 91.1876,
                      "window": [81.1876, 101.1876], "as": "zl"},
        "cite": "z-window"},
       {"objects": ["zl_rest"], "mt_min": 30, "cite": "mt"}],
     "categories": [{"id": "SR", "cuts": [], "bins": {"edges": [0, 1e4]}}],
     "observable": {"quantity": "met"},
     "sources": [{"id": "leptons", "source": "arXiv:...", "locator": "...",
                  "quote": "..."}]}

Objects. Each name defines a collection from a type: e, mu, l (electrons
and muons), tau (every tau), tau_h (hadronic taus, as their visible momentum),
gamma, jet, b-jet; and the cuts every member passes: pt_min, pt_max,
abs_eta_max, eta_exclude (|eta| ranges), iso_max (the scalar pT sum within
iso_cone, default 0.3, over the object's pT), charge ("+", "-", 1 or -1),
prompt, from_tau, decay (a tau's: "e", "mu" or "had"), prongs (a number or a
list), keep_leading (keep the N leading after the other cuts). Collections are
ordered by decreasing pT.

Cuts, in order; an event that fails one is not counted further:
  {"object": name, "n_min": n, "n_max": m, <member cuts>}   how many members
      (passing any further member cuts given inline)
  {"objects": [a, b, ...], "mass_min"/"mass_max"/"mass_window"}   the
      invariant mass of the leading member of each name (a name repeated
      takes the next member); a single name means all its members
  {"objects": [a, b], "same_flavour": true, "charge": "opposite" | "same" | q}
  {"objects": [a, b], "delta_r_min": x}, {"within": a, "delta_r_min": x},
  {"between": [a, b], "delta_r_min": x}   every pair
  {"met_min": x}, {"met_max": x}
  {"ht_min": x, "ht_max": y, "object": name}   the scalar pT sum of a
      collection (default: jets)
  {"ht_min": x, "objects": [a, b, ...], "met": true}   the scalar pT sum over
      every member of several collections (an object in two counted once),
      plus the missing pT with "met" (S_T)
  {"objects": [a], "mt_min": x, "mt_max": y}   transverse mass of the leading
      member of a with the missing momentum
  {"ossf_pair": {"object": name, "closest_to": m, "window": [lo, hi],
                 "as": z}}   requires an opposite-sign same-flavour pair in
      the window, takes the one closest to m as collection z and the rest of
      the object's members as z_rest
  {"ossf_veto": {"object": name, "window": [lo, hi]}}   rejects an event with
      any opposite-sign same-flavour pair in the window
  {"pair": {"object": name, "charge": "opposite" | "same" | "any",
            "flavour": "same" | "any", "window": [lo, hi], "closest_to": m,
            "as": z}}, {"pair_veto": {...}}   the same for any pair of the
      object's members with that charge and flavour; ossf_pair and ossf_veto
      are these with "opposite" and "same". A null window end is open; a
      veto with no window rejects every such pair.

Categories are tried in order, and an event goes to the first whose cuts it
passes. Each category's bins hold the observable: {"quantity": "met" | "pt" |
"mass" | "ht" | "mt" | "count", "objects": [...]}, read as the cuts read
their objects; "ht" sums every member of its objects, plus the missing pT
with "met": true.

Every object and cut may carry "cite" (ids in "sources") and "rationale". The
engine reports them beside each step of the cut flow; with
require_justification it refuses a selection where any is missing. The engine
does not check a quote against its source.

The events are a generator's complete record, through tools.truth.objects;
a selection's "truth" block holds the options of tools.truth.objects.events.

Or they are Delphes output: the ROOT file DelphesFromHepMCTool writes, read
through tools.delphes.events (the JSONL of DelphesROOTToJSONLTool drops the
isolation and the weights, so it is refused). The types are then the
reconstructed objects: e, mu, l, gamma from the Electron, Muon and Photon
branches, jet from Jet, b-jet the jets with the b-tag bit set, tau_h the
tau-tagged jets; met is MissingET and the weight Event.Weight. iso_max cuts
on the IsolationVar Delphes records (the pT sum in the detector card's cone
over the object's pT); the cone is the card's, so iso_cone is refused, as are
the truth-only prompt, from_tau, decay and prongs and the type tau. A
selection's "delphes" block holds the options of tools.delphes.events:
isolation ("IsolationVar" or "IsolationVarRhoCorr") and btag_bit (0).
"""

import gzip
import hashlib
import json
import os
from pathlib import Path

from tools.truth import objects as truth

FORMAT = "heptapod-selection/1"
TYPES = ("e", "mu", "l", "tau", "tau_h", "gamma", "jet", "b-jet")
MEMBER_CUTS = {
    "pt_min",
    "pt_max",
    "abs_eta_max",
    "eta_exclude",
    "iso_max",
    "iso_cone",
    "charge",
    "prompt",
    "from_tau",
    "decay",
    "prongs",
    "keep_leading",
}
WHY = {"cite", "rationale", "comment", "name"}
CUT_KEYS = {
    "object",
    "objects",
    "n_min",
    "n_max",
    "mass_min",
    "mass_max",
    "mass_window",
    "same_flavour",
    "charge",
    "delta_r_min",
    "within",
    "between",
    "met_min",
    "met_max",
    "ht_min",
    "ht_max",
    "met",
    "mt_min",
    "mt_max",
    "ossf_pair",
    "ossf_veto",
    "pair",
    "pair_veto",
} | MEMBER_CUTS
PAIR_CUTS = ("ossf_pair", "ossf_veto", "pair", "pair_veto")
PAIR_KEYS = {"object", "window", "closest_to", "as"}
PAIR_CHARGES = ("opposite", "same", "any")
PAIR_FLAVOURS = ("same", "any")
HT_KEYS = {"ht_min", "ht_max", "object", "objects", "met", "met_min", "met_max"}
OBSERVABLES = ("met", "pt", "mass", "ht", "mt", "count")


class SelectionError(ValueError):
    """A selection that cannot be applied, with the reason."""


# Member cuts and types a Delphes file cannot answer: the generator's
# genealogy is gone, and the isolation cone is the detector card's.
TRUTH_ONLY = ("prompt", "from_tau", "decay", "prongs", "iso_cone")


# ------------------------------------------------------------- checking


def check(sel, require_justification=False):
    """The problems of a selection, as strings; empty when it can run."""
    out = []
    if sel.get("format") != FORMAT:
        out.append(f"format: {sel.get('format')!r} is not {FORMAT!r}")
    objs = sel.get("objects") or {}
    if not isinstance(objs, dict):
        return out + ["objects: a mapping of names to definitions"]
    sources = {s.get("id") for s in sel.get("sources") or []}
    names = set(objs)

    def why(where, d):
        cites = d.get("cite")
        cites = [cites] if isinstance(cites, str) else cites or []
        for c in cites:
            if c not in sources:
                out.append(f"{where}: cite {c!r} is not in sources")
        if require_justification and not (cites or d.get("rationale")):
            out.append(f"{where}: neither a cite nor a rationale")

    for name, d in objs.items():
        if d.get("type") not in TYPES:
            out.append(
                f"objects.{name}.type: {d.get('type')!r} is not one of "
                f"{', '.join(TYPES)}"
            )
        bad = set(d) - MEMBER_CUTS - WHY - {"type"}
        if bad:
            out.append(f"objects.{name}: unknown keys {sorted(bad)}")
        why(f"objects.{name}", d)

    def check_cuts(cuts, where, names):
        names = set(names)
        for i, c in enumerate(cuts):
            w = f"{where}[{i}]"
            bad = set(c) - CUT_KEYS - WHY
            if bad:
                out.append(f"{w}: unknown keys {sorted(bad)}")
            if "veto" in c or "overlap_removal" in c:
                out.append(f"{w}: a cut in words cannot be applied")
            for key in PAIR_CUTS:
                if key in c:
                    p = c[key]
                    if not isinstance(p, dict):
                        out.append(f"{w}.{key}: a mapping")
                        continue
                    general = key in ("pair", "pair_veto")
                    allowed = PAIR_KEYS | ({"charge", "flavour"} if general else set())
                    if key.endswith("_veto"):
                        allowed = allowed - {"closest_to", "as"}
                    bad = set(p) - allowed
                    if bad:
                        out.append(f"{w}.{key}: unknown keys {sorted(bad)}")
                    if p.get("object") not in names:
                        out.append(f"{w}.{key}.object: unknown name")
                    if general:
                        if p.get("charge") not in PAIR_CHARGES:
                            out.append(
                                f"{w}.{key}.charge: one of {', '.join(PAIR_CHARGES)}"
                            )
                        if p.get("flavour") not in PAIR_FLAVOURS:
                            out.append(
                                f"{w}.{key}.flavour: one of {', '.join(PAIR_FLAVOURS)}"
                            )
                    win = p.get("window")
                    if win is not None and not _window_ok(win):
                        out.append(
                            f"{w}.{key}.window: [lo, hi], numbers or null, lo < hi"
                        )
                    if key in ("ossf_pair", "pair"):
                        names |= {
                            p.get("as", "pair"),
                            p.get("as", "pair") + "_rest",
                        }
            if "ht_min" in c or "ht_max" in c:
                bad = set(c) - HT_KEYS - WHY
                if bad:
                    out.append(
                        f"{w}: an ht cut takes no other cuts, found {sorted(bad)}"
                    )
                if "object" in c and "objects" in c:
                    out.append(f"{w}: an ht cut takes object or objects, not both")
                for k in ("ht_min", "ht_max"):
                    if k in c and not _number(c[k]):
                        out.append(f"{w}.{k}: a number")
            if "met" in c and (
                "ht_min" not in c and "ht_max" not in c
                or not isinstance(c["met"], bool)
            ):
                out.append(f"{w}.met: true or false, in an ht cut")
            refs = []
            if "object" in c:
                refs.append(c["object"])
            refs += list(c.get("objects") or [])
            refs += [c["within"]] if "within" in c else []
            refs += list(c.get("between") or [])
            for r in refs:
                if r not in names:
                    out.append(f"{w}: {r!r} is not a defined object")
            why(w, c)
        return names

    names = check_cuts(sel.get("cuts") or [], "cuts", names)
    known = set(names)
    for j, cat in enumerate(sel.get("categories") or []):
        if not cat.get("id"):
            out.append(f"categories[{j}]: needs an id")
        known |= check_cuts(cat.get("cuts") or [], f"categories[{j}].cuts", names)
        edges = (cat.get("bins") or {}).get("edges")
        if edges is not None and (
            len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:]))
        ):
            out.append(f"categories[{j}].bins.edges: increasing, at least two")
    obs = sel.get("observable") or {}
    if obs and obs.get("quantity") not in OBSERVABLES:
        out.append(f"observable.quantity: one of {', '.join(OBSERVABLES)}")
    if obs.get("quantity") == "ht":
        for r in _obs_names(obs):
            if r not in known:
                out.append(f"observable: {r!r} is not a defined object")
    if "met" in obs and (
        obs.get("quantity") != "ht" or not isinstance(obs["met"], bool)
    ):
        out.append("observable.met: true or false, with quantity ht")
    return out


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _window_ok(win):
    if not isinstance(win, (list, tuple)) or len(win) != 2:
        return False
    lo, hi = win
    if not all(v is None or _number(v) for v in win):
        return False
    return lo is None or hi is None or lo < hi


def _obs_names(obs):
    return list(obs.get("objects") or ([obs["object"]] if "object" in obs else []))


# ------------------------------------------------------------- objects


def _members(ev, typ):
    if typ == "e":
        return list(ev.electrons)
    if typ == "mu":
        return list(ev.muons)
    if typ == "l":
        return ev.leptons
    if typ == "gamma":
        return list(ev.photons)
    if typ == "jet":
        return list(ev.jets)
    if typ == "b-jet":
        return [j for j in ev.jets if j.b]
    if typ == "tau":
        return list(ev.taus)
    if typ == "tau_h":
        out = []
        for t in ev.taus:
            if t.decay == "had" and t.visible is not None:
                v = truth.P4(
                    t.visible.px,
                    t.visible.py,
                    t.visible.pz,
                    t.visible.e,
                    t.pid,
                    t.charge,
                )
                v.decay, v.prongs, v.prompt = t.decay, t.prongs, True
                v.index = t.index
                out.append(v)
        return sorted(out, key=lambda o: -o.pt)
    raise SelectionError(f"unknown object type {typ!r}")


def _sign(q):
    return {"+": 1, "-": -1}.get(q, q)


def _passes(ev, o, d):
    pt = o.pt
    if "pt_min" in d and pt < d["pt_min"]:
        return False
    if "pt_max" in d and pt > d["pt_max"]:
        return False
    aeta = abs(o.eta)
    if "abs_eta_max" in d and aeta > d["abs_eta_max"]:
        return False
    ex = d.get("eta_exclude")
    if ex:
        ranges = [ex] if not isinstance(ex[0], (list, tuple)) else ex
        for lo, hi in ranges:
            if (lo is None or aeta >= lo) and (hi is None or aeta <= hi):
                return False
    if "charge" in d:
        q = _sign(d["charge"])
        if q in (1, -1) and (o.charge or 0) * q <= 0:
            return False
    if "prompt" in d and bool(o.prompt) != d["prompt"]:
        return False
    if "from_tau" in d and bool(o.from_tau) != d["from_tau"]:
        return False
    if "decay" in d and o.decay != d["decay"]:
        return False
    if "prongs" in d:
        allowed = (
            d["prongs"] if isinstance(d["prongs"], list) else [d["prongs"]]
        )
        if o.prongs not in allowed:
            return False
    if "iso_max" in d:
        iso = ev.isolation(o, d.get("iso_cone", 0.3))
        if pt <= 0 or iso / pt > d["iso_max"]:
            return False
    return True


def _collection(ev, d):
    out = [o for o in _members(ev, d["type"]) if _passes(ev, o, d)]
    if "keep_leading" in d:
        out = out[: d["keep_leading"]]
    return out


def _pick(cols, names):
    """The leading member of each name in turn (a repeated name takes the
    next member); a single name gives all its members. None if short."""
    if len(names) == 1:
        return list(cols[names[0]])
    used, out = {}, []
    for n in names:
        k = used.get(n, 0)
        if k >= len(cols[n]):
            return None
        out.append(cols[n][k])
        used[n] = k + 1
    return out


def _pairs(objs, charge="opposite", flavour="same"):
    """Every pair of members with the charge ("opposite", "same", "any") and
    flavour ("same", "any") asked; the defaults are opposite-sign
    same-flavour."""
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            if flavour == "same" and abs(a.pid) != abs(b.pid):
                continue
            qq = (a.charge or 0) * (b.charge or 0)
            if charge == "opposite" and not qq < 0:
                continue
            if charge == "same" and not qq > 0:
                continue
            yield a, b


def _pair_spec(c):
    """The pair cut of c as (spec, charge, flavour, is_veto), or None."""
    for key in PAIR_CUTS:
        if key in c:
            p = c[key]
            if key.startswith("ossf"):
                return p, "opposite", "same", key == "ossf_veto"
            return p, p["charge"], p["flavour"], key == "pair_veto"
    return None


def _ht(ev, cols, names, met=False):
    """The scalar pT sum over every member of the named collections (each
    object once), plus the missing pT with met; no names means the jets."""
    if not names:
        members = cols["jet"] if "jet" in cols else list(ev.jets)
    else:
        seen, members = set(), []
        for n in names:
            for o in cols.get(n, []):
                if id(o) not in seen:
                    seen.add(id(o))
                    members.append(o)
    ht = sum(o.pt for o in members)
    return ht + ev.met.pt if met else ht


# ------------------------------------------------------------- cuts


def _cut(ev, cols, c):
    """Whether the event passes the cut; derived collections go into cols."""
    spec = _pair_spec(c)
    if spec and not spec[3]:
        p, charge, flavour, _ = spec
        lo, hi = p.get("window") or [None, None]
        target = p.get("closest_to")
        best = None
        for a, b in _pairs(cols[p["object"]], charge, flavour):
            m = truth.mass(a, b)
            if (lo is not None and m < lo) or (hi is not None and m > hi):
                continue
            score = abs(m - target) if target is not None else 0.0
            if best is None or score < best[0]:
                best = (score, a, b)
        if best is None:
            return False
        name = p.get("as", "pair")
        pair = sorted([best[1], best[2]], key=lambda o: -o.pt)
        cols[name] = pair
        cols[name + "_rest"] = [
            o
            for o in cols[p["object"]]
            if o is not best[1] and o is not best[2]
        ]
        return True
    if spec:
        p, charge, flavour, _ = spec
        lo, hi = p.get("window") or [None, None]
        for a, b in _pairs(cols[p["object"]], charge, flavour):
            m = truth.mass(a, b)
            if (lo is None or m >= lo) and (hi is None or m <= hi):
                return False
        return True
    if "met_min" in c and ev.met.pt < c["met_min"]:
        return False
    if "met_max" in c and ev.met.pt > c["met_max"]:
        return False
    if "ht_min" in c or "ht_max" in c:
        names = c.get("objects") or ([c["object"]] if "object" in c else [])
        ht = _ht(ev, cols, names, c.get("met", False))
        if "ht_min" in c and ht < c["ht_min"]:
            return False
        if "ht_max" in c and ht > c["ht_max"]:
            return False
        return True
    if "within" in c or "between" in c:
        if "within" in c:
            objs = cols[c["within"]]
            pairs = [
                (objs[i], objs[j])
                for i in range(len(objs))
                for j in range(i + 1, len(objs))
            ]
        else:
            a, b = c["between"]
            pairs = [(x, y) for x in cols[a] for y in cols[b] if x is not y]
        return all(
            truth.delta_r(x, y) >= c.get("delta_r_min", 0.0) for x, y in pairs
        )
    if "object" in c and "objects" not in c:
        members = cols[c["object"]]
        inline = {k: v for k, v in c.items() if k in MEMBER_CUTS}
        if inline:
            members = [o for o in members if _passes(ev, o, inline)]
        n = len(members)
        if "n_min" in c and n < c["n_min"]:
            return False
        if "n_max" in c and n > c["n_max"]:
            return False
        return True
    if "objects" in c:
        objs = _pick(cols, c["objects"])
        if not objs:
            return False
        if any(k in c for k in ("mass_min", "mass_max", "mass_window")):
            m = truth.mass(objs)
            lo, hi = c.get("mass_window", [None, None])
            lo = c.get("mass_min", lo)
            hi = c.get("mass_max", hi)
            if (lo is not None and m < lo) or (hi is not None and m > hi):
                return False
        if c.get("same_flavour") and len({abs(o.pid) for o in objs}) != 1:
            return False
        if "charge" in c:
            q = c["charge"]
            qs = [o.charge or 0 for o in objs]
            if q == "opposite" and not (len(qs) == 2 and qs[0] * qs[1] < 0):
                return False
            if q == "same" and len(set(qs)) != 1:
                return False
            if isinstance(q, (int, float)) and sum(qs) != q:
                return False
        if "delta_r_min" in c and len(objs) >= 2:
            if truth.delta_r(objs[0], objs[1]) < c["delta_r_min"]:
                return False
        if "mt_min" in c or "mt_max" in c:
            mt = truth.mt(objs[0], ev.met)
            if "mt_min" in c and mt < c["mt_min"]:
                return False
            if "mt_max" in c and mt > c["mt_max"]:
                return False
        return True
    return True


def _observable(ev, cols, obs):
    q = obs.get("quantity", "met")
    names = _obs_names(obs)
    if q == "met":
        return ev.met.pt
    if q == "count":
        return float(len(cols[names[0]]))
    if q == "ht":
        return _ht(ev, cols, names, obs.get("met", False))
    objs = _pick(cols, names) if names else None
    if not objs:
        return None
    if q == "pt":
        return objs[0].pt
    if q == "mass":
        return truth.mass(objs)
    if q == "mt":
        return truth.mt(objs[0], ev.met)
    raise SelectionError(f"unknown observable {q!r}")


def _label(c):
    if c.get("name"):
        return c["name"]
    parts = [f"{k}={json.dumps(v)}" for k, v in c.items() if k not in WHY]
    return ", ".join(parts)


def _why(d):
    cites = d.get("cite")
    cites = [cites] if isinstance(cites, str) else list(cites or [])
    out = {}
    if cites:
        out["cite"] = cites
    if d.get("rationale"):
        out["rationale"] = d["rationale"]
    return out


# ------------------------------------------------------------- events


def _reco_problems(sel):
    """What a selection asks of a Delphes file that it does not hold."""
    out = []
    for name, d in (sel.get("objects") or {}).items():
        if d.get("type") == "tau":
            out.append(
                f"objects.{name}.type: a Delphes file has no truth taus; "
                "tau_h is the tau-tagged jets"
            )
        out += [
            f"objects.{name}.{k}: not available at detector level"
            for k in TRUTH_ONLY
            if k in d
        ]
    cuts = list(sel.get("cuts") or [])
    for cat in sel.get("categories") or []:
        cuts += cat.get("cuts") or []
    for c in cuts:
        out += [
            f"cut {_label(c)!r}: {k} is not available at detector level"
            for k in TRUTH_ONLY
            if k in c and "object" in c
        ]
    return out


def _events(events, sel, fmt=None, cache=True, also=()):
    """The events of a file as the selection reads them: truth objects from
    a generator's record, or reconstructed objects from Delphes."""
    path = str(events)
    if fmt in (None, "delphes") and path.lower().endswith(".root"):
        from tools.delphes import events as delphes

        if fmt == "delphes" or delphes.is_delphes(path):
            problems = [p for s_ in (sel, *also) for p in _reco_problems(s_)]
            if problems:
                raise SelectionError("; ".join(problems))
            return delphes.events(path, **(sel.get("delphes") or {}))
    if fmt in (None, "jsonl") and ".jsonl" in path.lower():
        with truth._open_text(path) as fh:
            first = fh.readline()
        if '"recojsonl' in first:
            raise SelectionError(
                f"{events} is DelphesROOTToJSONL output, which keeps neither "
                "the isolation nor the weights; give the Delphes ROOT file"
            )
    return _cached_truth_events(path, sel, fmt, cache)


# ---------------------------------------------------- the objects cache
#
# Reading a generator's complete record (HepMC3, or JSONL with store "full")
# builds every event's truth objects from all its particles, which is most of
# the time a selection takes: a 3 GB sample of 30000 tt events took 8 minutes
# a read. The first complete read writes the objects (tools.truth's objects
# format, isolation in a cone of 0.3) to a cache beside the sample, keyed by
# the file (path, size, modification time) and the selection's truth
# options; later selections read the cache. A selection that needs isolation
# in another cone reads the full record.

CACHE_DIR = ".heptapod-objects"


def _cacheable(sel):
    for d in (sel.get("objects") or {}).values():
        if "iso_max" in d and float(d.get("iso_cone", truth._ISO_CONE)) != truth._ISO_CONE:
            return False
    return True


def _cache_path(path, sel):
    st = os.stat(path)
    key = json.dumps([os.path.realpath(path), st.st_size, st.st_mtime_ns, sel.get("truth") or {}],
                     sort_keys=True)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    d = Path(path).resolve().parent / CACHE_DIR
    return d / f"{Path(path).name}.{digest}.objects.jsonl.gz"


def _cached_truth_events(path, sel, fmt=None, cache=True):
    kind = fmt or truth.detect_format(path)
    if not cache or kind not in ("hepmc", "jsonl") or not _cacheable(sel):
        return truth.events(path, fmt=fmt, **(sel.get("truth") or {}))
    cache = _cache_path(path, sel)
    if cache.is_file():
        return truth.events(str(cache), fmt="objects")
    return _writing_cache(truth.events(path, fmt=fmt, **(sel.get("truth") or {})), cache)


def _writing_cache(events, cache):
    """Yield the events, writing their objects to the cache; the cache is kept
    only when every event was read (a run cut short by n_events leaves none)."""
    tmp = cache.with_name(cache.name + f".tmp{os.getpid()}")
    try:
        cache.parent.mkdir(exist_ok=True)
        fh = gzip.open(tmp, "wt")
    except OSError:
        yield from events
        return
    complete = False
    try:
        for ev in events:
            fh.write(json.dumps(truth.to_objects(ev), separators=(",", ":")) + "\n")
            yield ev
        complete = True
    finally:
        fh.close()
        if complete:
            os.replace(tmp, cache)
        else:
            try:
                os.unlink(tmp)
            except OSError:
                pass


# ------------------------------------------------------------- applying


class _Run:
    """One selection's state while events are fed to it."""

    def __init__(self, sel):
        problems = check(sel)
        if problems:
            raise SelectionError("; ".join(problems))
        self.objdefs = sel.get("objects") or {}
        self.cuts = sel.get("cuts") or []
        self.cats = sel.get("categories") or [{"id": "all", "cuts": []}]
        self.obs = sel.get("observable") or {"quantity": "met"}
        self.steps = [
            {"kind": "events", "name": "all events", "raw": 0, "sumw": 0.0}
        ] + [
            {"kind": "cut", "name": _label(c), **_why(c), "raw": 0, "sumw": 0.0}
            for c in self.cuts
        ]
        self.cat_steps = {cat["id"]: {"raw": 0, "sumw": 0.0} for cat in self.cats}
        self.rows = []

    def feed(self, ev):
        w = ev.weight
        steps = self.steps
        steps[0]["raw"] += 1
        steps[0]["sumw"] += w
        cols = {name: _collection(ev, d) for name, d in self.objdefs.items()}
        for i, c in enumerate(self.cuts, start=1):
            if not _cut(ev, cols, c):
                self.rows.append((None, None, w))
                return
            steps[i]["raw"] += 1
            steps[i]["sumw"] += w
        for cat in self.cats:
            local = dict(cols)
            if all(_cut(ev, local, c) for c in cat.get("cuts") or []):
                x = _observable(ev, local, self.obs)
                self.cat_steps[cat["id"]]["raw"] += 1
                self.cat_steps[cat["id"]]["sumw"] += w
                self.rows.append((cat["id"], x, w))
                return
        self.rows.append((None, None, w))


def per_event(events, sel, n_events=None, fmt=None):
    """For each event: (category, observable, weight) when it is selected, or
    (None, None, weight); and the cut flow. Raises SelectionError on a
    selection that cannot run."""
    run = _Run(sel)
    for k, ev in enumerate(_events(events, sel, fmt)):
        if n_events and k >= n_events:
            break
        run.feed(ev)
    return run.rows, run.steps, run.cat_steps


def apply(
    events,
    sel,
    n_events=None,
    cross_section_pb=None,
    luminosity_fb=None,
    require_justification=False,
    fmt=None,
):
    """The cut flow, and each category's efficiency and binned observable;
    with a cross section and a luminosity, the expected events too."""
    problems = check(sel, require_justification)
    if problems:
        raise SelectionError("; ".join(problems))
    rows, steps, cat_steps = per_event(events, sel, n_events, fmt)
    return _summary(sel, rows, steps, cat_steps, cross_section_pb, luminosity_fb)


def apply_many(
    events,
    sels,
    n_events=None,
    cross_section_pb=None,
    luminosity_fb=None,
    require_justification=False,
    fmt=None,
):
    """Several selections on one sample, reading it once: the result of each,
    in order. The selections must share their truth options (they build the
    same objects)."""
    for sel in sels:
        problems = check(sel, require_justification)
        if problems:
            raise SelectionError(f"{sel.get('name')}: " + "; ".join(problems))
    opts = {json.dumps(sel.get("truth") or {}, sort_keys=True) for sel in sels}
    if len(opts) > 1:
        raise SelectionError("the selections build objects with different truth options; "
                             "run those groups separately")
    runs = [_Run(sel) for sel in sels]
    reader = _events(events, sels[0], fmt, cache=all(_cacheable(sel) for sel in sels), also=sels[1:])
    for k, ev in enumerate(reader):
        if n_events and k >= n_events:
            break
        for run in runs:
            run.feed(ev)
    return [_summary(sel, r.rows, r.steps, r.cat_steps, cross_section_pb, luminosity_fb)
            for sel, r in zip(sels, runs)]


def _summary(sel, rows, steps, cat_steps, cross_section_pb, luminosity_fb):
    total = steps[0]["sumw"] or 1.0
    scale = (
        cross_section_pb * luminosity_fb * 1e3
        if cross_section_pb is not None and luminosity_fb is not None
        else None
    )
    prev = steps[0]["sumw"]
    for s in steps:
        s["efficiency"] = s["sumw"] / total
        s["relative"] = s["sumw"] / prev if prev else 0.0
        prev = s["sumw"]
        if scale is not None:
            s["events"] = scale * s["efficiency"]
        if cross_section_pb is not None:
            s["cross_section_pb"] = cross_section_pb * s["efficiency"]
    objects = [
        {
            "name": name,
            "type": d.get("type"),
            "cuts": {k: v for k, v in d.items() if k in MEMBER_CUTS},
            **_why(d),
        }
        for name, d in (sel.get("objects") or {}).items()
    ]
    categories = {}
    for cat in sel.get("categories") or [{"id": "all"}]:
        cs = cat_steps[cat["id"]]
        out = {
            "raw": cs["raw"],
            "sumw": cs["sumw"],
            "efficiency": cs["sumw"] / total,
        }
        edges = (cat.get("bins") or {}).get("edges")
        if edges:
            w = [0.0] * (len(edges) - 1)
            for c, x, wt in rows:
                if c != cat["id"] or x is None:
                    continue
                x = min(x, edges[-1] * (1 - 1e-12))
                for i in range(len(edges) - 1):
                    if edges[i] <= x < edges[i + 1]:
                        w[i] += wt
                        break
            out["edges"] = edges
            out["efficiency_per_bin"] = [x / total for x in w]
            if scale is not None:
                out["events_per_bin"] = [scale * x / total for x in w]
        if scale is not None:
            out["events"] = scale * out["efficiency"]
        categories[cat["id"]] = out
    return {
        "format": FORMAT,
        "selection": sel.get("name"),
        "events": steps[0]["raw"],
        "sumw": steps[0]["sumw"],
        "cross_section_pb": cross_section_pb,
        "luminosity_fb": luminosity_fb,
        "objects": objects,
        "cutflow": steps,
        "categories": categories,
        "stat_note": "efficiencies are weighted sums over the total weight",
    }


def load(path):
    """A selection file."""
    return json.loads(Path(path).read_text())
