"""
# screen.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The crude screen: what an experiment (heptapod-experiment/1) would record of
a signal in a final state, and of the SM background in the same final state.

For each region of the experiment, and each lifetime when the signal has a
long-lived particle:
  1. truth-level objects (tools.truth), with the region's efficiencies and
     resolutions;
  2. the probability that the long-lived particles decay inside the region's
     volume, from each one's momentum, mass and proper decay length, along a
     straight line from the interaction point: every one of them (require
     "all", the default) or at least one ("one", for a far detector);
  3. the triggers: an event is triggered when one of the region's triggers
     fires on its objects, with the largest efficiency among those that fire;
  4. the final state: at least the stated number of each object at the
     experiment's thresholds, and at most the number at_most states (a
     low-multiplicity selection: at most one photon and no track) (pT, momentum, energy and pseudorapidity);
     l counts electrons and muons, track electrons, muons, charged
     hadrons and the electrons and muons reconstructed as tracks but not
     identified (track_efficiency), and miss is the missing four-momentum
     against the beams (the beams minus the electrons, muons, photons,
     charged hadrons and unidentified tracks that pass), whose mass a
     resonance can name as its object;
  5. the selection: a list of constraints, each on the invariant mass of
     named objects (a resonance: a window of half width window_sigma times
     the mass resolution, with the natural width; or explicit lower and
     upper bounds), or on the missing transverse momentum (met) or the
     scalar sum of the jets' pT (ht). A mass constraint can include the
     objects of earlier constraints ("of"), so a cascade is a window per
     intermediate resonance and one on the parent. Each object is used
     once; with pairing "best" (the default) an event passes when some
     assignment of its objects (the leading MAX_CANDIDATES of each kind)
     satisfies every constraint, so like objects are paired as the
     constraints ask; with "leading" each constraint takes the leading
     unused objects in turn. A single `resonance` is the selection of one
     window on the leading objects, as before.
Events are screened in the experiment's laboratory frame. Where its beams
(exposure beam1_gev along +z, beam2_gev) are unequal, an event file whose
beams are equal (generated in the c.m. frame) is boosted along z to it, first
turned (a rotation by pi about x) when its +z beam is the experiment's beam 2
(beam1_pid, beam2_pid); a file in the laboratory frame with its beams
swapped is turned. The result says what was done (frame). A file whose
beams are neither is refused; an objects file, which records no beams, is
taken as it stands.
Electrons, muons and photons from hadron or tau decays count only where the
experiment's object says prompt_only: false, or, for those from the
collision vertex (not from a weakly decaying hadron), "vertex".
object_thresholds replaces an object's acceptance (pT, momentum, energy,
pseudorapidity) for this screen; its efficiencies and resolutions are the
description's, used as they stand.
In prompt regions, where the description gives misidentification rates (a
jet, or an electron, reconstructed as a photon or an electron), objects are
misidentified after step 1: each event is weighted by the probability of
each assignment of misidentified objects among its leading source objects,
exactly as many as the final state lacks (none or one where it lacks none),
and the assignments pass steps 3 to 5 like the event, so small rates need no
large sample. A misidentified object carries the rate's pt_fraction of its
source's momentum, replaces it, and must pass the target's acceptance; the
rate stands for its efficiency. A rate with source_isolation (required for
a lepton source) takes only the sources that pass it (the visible pT sum
within 0.3 at most max_gev + max_rel * pT), as the leptons it was measured
on did: an electron from a photon splitting in the shower, with its partner
in that cone, is not misidentified. Each simulated background sample reports the
part with misidentified objects (events_with_fakes, beside events_genuine)
and its range when the rates move by their uncertainties, and the region
sums it (background_fakes); the signal's part is efficiency_from_fakes.
Where the description has no rate to an object the screen counts, the
region warns that those backgrounds are missing. The rates are those of the
identification working point each target object has in the screen (its
default, or the one object_thresholds names, whose efficiency and isolation
replace the default's). Where the final state can need n >= 2 misidentified
objects per event and the samples select no event, or fewer than
FEW_COUNT, that needs n, background_fakes.incomplete lists n, the region
warns and is marked background_lower_bound.
object_thresholds may also set an isolation on e, mu and gamma: the scalar
pT sum of the visible particles within 0.3, at most max_gev + max_rel * pT,
applied to genuine objects with step 1.
Signal and background pass the same steps. The background is the simulated
SM samples in the final state (prompt region): the library's and those the
user supplies (marked user-supplied, with the source of their cross
section), or the region's own stated background. A sample whose file keeps
only part of the events generated for its cross section states
n_generated. A simulated sample with no selected event adds nothing to the
background estimate; its 68% CL bound is reported apart, unless it states a
reach (the range of invariant mass its hard scattering's products can
have, e.g. a generated mass slice), a mass constraint's objects are all products of a hard scattering (electrons, muons,
photons, hadronic taus, kept only when prompt; jets, missing momentum,
hadrons and the products of hadron decays can come from radiation the reach
does not bound), and that constraint's range lies outside the reach
widened by window_sigma times the mass resolution; such a sample has no
bound and is listed as out of reach.

background_events is the estimate: the samples with selected events, the
published counts and the stated background. The 68% CL bounds of the
samples with no selected event measure the samples' size, not the
background, and are reported apart (background_zero_count_bounds), with the
limit they would give if added (rate_limits.with_zero_count_bounds). The
part of the background that rests on few simulated events, those bounds and
the samples with fewer than FEW_COUNT selected, is reported apart
(statistics_limited), with each sample's events per generated event and the
generated events that would resolve it, and whether it or the rest of the
background dominates.

The result is the efficiency, the threshold number of signal events (the
expected 95% CL exclusion: an Asimov significance of 1.645 with the stated
background uncertainty, or 3 events where the background is zero), and the
rate the experiment excludes (threshold / exposure / efficiency). Beside it,
the limits with statistics only, with the zero-count bounds added, and with
the statistics-limited part of the background left out (rate_limits); a
warning when S/B at the statistics-only limit is below the stated
background uncertainty, which then sets the limit. With a signal rate, the signal events, their ratio to the threshold, and a class:
visible above marginal_factor times the threshold, invisible below
1/marginal_factor, marginal between.
"""

import copy
import itertools
import math

from tools.truth import objects as truth

Z_EXCLUSION = 1.645
ZERO_BACKGROUND_EVENTS = 3.0
# The 68% CL upper bound on a Poisson mean when no event is observed; a
# simulated background with no selected event is counted at this bound.
ZERO_COUNT_68 = 1.14
# A simulated sample (signal or background) with fewer selected events than this rests on its statistics.
FEW_COUNT = 10
# A zero-count bound is resolved when it would be at most this fraction of the rest of the background.
RESOLVE_FRACTION = 0.1
# Beam energies within this relative difference are equal, and an event file's c.m. energy the experiment's.
BEAM_TOLERANCE = 0.01
# The leading objects of each kind that the "best" pairing assigns.
MAX_CANDIDATES = 6
# The event quantities a selection can bound.
QUANTITIES = {"met", "ht"}
ATTR = {
    "e": "electrons",
    "mu": "muons",
    "gamma": "photons",
    "jet": "jets",
    "tau_h": "taus",
    "h": "hadrons",
}


class ScreenError(ValueError):
    """A screen that cannot run as asked."""


# ---------------------------------------------------------------- statistics


def asimov(s, b, rel_unc=0.0):
    """The Asimov discovery significance of s signal over b background with a
    relative background uncertainty rel_unc (Cowan, Cranmer, Gross, Vitells,
    arXiv:1007.1727, with the uncertainty of their eq. 20)."""
    if s <= 0:
        return 0.0
    if b <= 0:
        return math.inf
    sig2 = (rel_unc * b) ** 2
    if sig2 == 0:
        return math.sqrt(max(2 * ((s + b) * math.log(1 + s / b) - s), 0.0))
    t1 = (s + b) * math.log((s + b) * (b + sig2) / (b * b + (s + b) * sig2))
    t2 = b * b / sig2 * math.log(1 + sig2 * s / (b * (b + sig2)))
    return math.sqrt(max(2 * (t1 - t2), 0.0))


def threshold_events(b, rel_unc=0.0, z=Z_EXCLUSION):
    """The signal events at which the Asimov significance reaches z over b, or
    ZERO_BACKGROUND_EVENTS when b is zero."""
    if b <= 0:
        return ZERO_BACKGROUND_EVENTS
    lo, hi = 0.0, max(10.0, 10 * z * math.sqrt(b) + 10 * z * rel_unc * b)
    while asimov(hi, b, rel_unc) < z:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if asimov(mid, b, rel_unc) < z:
            lo = mid
        else:
            hi = mid
    return max(hi, ZERO_BACKGROUND_EVENTS)


# ---------------------------------------------------------------- geometry


def path_interval(p4, vol):
    """The interval of flight distance (mm) along the particle's direction
    inside a cylinder about the beam axis, or None when the line misses it."""
    p = math.sqrt(p4.px**2 + p4.py**2 + p4.pz**2)
    if p == 0:
        return None
    st, ct = math.hypot(p4.px, p4.py) / p, p4.pz / p
    lo, hi = 0.0, math.inf
    r_min, r_max = vol.get("r_min_mm", 0.0), vol.get("r_max_mm", math.inf)
    if st > 0:
        lo, hi = max(lo, r_min / st), min(hi, r_max / st)
    elif r_min > 0:
        return None
    if "abs_z_max_mm" in vol:
        z_min, z_max = -vol["abs_z_max_mm"], vol["abs_z_max_mm"]
    else:
        z_min, z_max = vol.get("z_min_mm", -math.inf), vol.get("z_max_mm", math.inf)
    if ct > 0:
        lo, hi = max(lo, z_min / ct), min(hi, z_max / ct)
    elif ct < 0:
        lo, hi = max(lo, z_max / ct), min(hi, z_min / ct)
    elif not (z_min <= 0 <= z_max):
        return None
    return (lo, hi) if hi > lo else None


def decay_probability(p4, ctau_mm, vol):
    """The probability that a particle of proper decay length ctau_mm decays
    inside the volume, on a straight line from the interaction point."""
    seg = path_interval(p4, vol)
    if seg is None:
        return 0.0
    m = p4.m
    p = math.sqrt(p4.px**2 + p4.py**2 + p4.pz**2)
    if ctau_mm <= 0 or m <= 0:
        return 1.0 if seg[0] == 0 else 0.0
    lam = p / m * ctau_mm
    a = math.exp(-seg[0] / lam)
    b = 0.0 if math.isinf(seg[1]) else math.exp(-seg[1] / lam)
    return a - b


def llp_momenta(rec, pids):
    """The four-momenta of the last copies of the long-lived particles."""
    pids = {abs(int(x)) for x in pids}
    out = []
    for i in range(len(rec)):
        if abs(rec.pid[i]) not in pids:
            continue
        if any(rec.pid[c] == rec.pid[i] for c in rec.children[i]):
            continue
        out.append(rec.p4(i))
    return out


# ---------------------------------------------------------------- frame


def _close(a, b, tol=BEAM_TOLERANCE):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def _lhe_beams(path):
    with truth._open_text(path) as fh:
        for line in fh:
            if line.strip().startswith("<init"):
                t = next(fh).split()
                return (int(t[0]), float(t[2])), (int(t[1]), float(t[3]))
            if line.startswith("<event"):
                break
    return None


def file_beams(path):
    """The beams of an event file, ((pid, energy) along +z, (pid, energy) along -z), or None where the
    file does not record them (an objects file). LHE gives them in its init block; a full record has
    them as particles with HepMC status 4 or Pythia status -12."""
    fmt = truth.detect_format(path)
    if fmt == "objects":
        return None
    if fmt == "lhe":
        return _lhe_beams(path)
    gen = truth.records(path, fmt)
    try:
        rec = next(gen, None)
    finally:
        gen.close()
    if rec is None or isinstance(rec, truth.ObjectsRecord):
        return None
    beams = [i for i in range(len(rec)) if (rec.status[i] == 4 or abs(rec.status[i]) == 12) and not rec.parents[i]]
    fwd = [i for i in beams if rec.pz[i] > 0]
    bwd = [i for i in beams if rec.pz[i] < 0]
    if len(fwd) != 1 or len(bwd) != 1:
        return None
    return tuple((int(rec.pid[i]), float(rec.e[i])) for i in (fwd[0], bwd[0]))


def lab_frame(spec, beams):
    """How events with these beams (file_beams) reach the experiment's laboratory frame: None where the
    experiment's beams are equal or not stated, else a dict with the frame found and, when the events are
    changed, boost_beta_z (the c.m. velocity in the laboratory, along +z) and rotated (turned by pi about
    x first, so that the experiment's beam 1 is along +z). A ScreenError when the beams are neither the
    experiment's nor equal."""
    exp = spec.get("exposure") or {}
    if "beam1_gev" not in exp or "beam2_gev" not in exp:
        return None
    e1, e2 = float(exp["beam1_gev"]), float(exp["beam2_gev"])
    if _close(e1, e2):
        return None
    if beams is None:
        return {"frame": "not recorded", "boost_beta_z": 0.0, "rotated": False,
                "note": "the file records no beams (an objects file): taken to be in the laboratory frame"}
    (pid_f, ef), (pid_b, eb) = beams
    pid1, pid2 = exp.get("beam1_pid"), exp.get("beam2_pid")
    out = {"event_beams_gev": [ef, eb], "event_beam_pids": [pid_f, pid_b], "laboratory_beams_gev": [e1, e2]}
    swapped = pid1 is not None and pid2 is not None and pid1 != pid2
    if _close(ef, e1) and _close(eb, e2):
        out.update(frame="laboratory", boost_beta_z=0.0, rotated=False)
        if swapped and (pid_f, pid_b) == (pid2, pid1):
            out["warning"] = (f"the events' {ef:g} GeV beam along +z is pid {pid_f}, the experiment's is pid {pid1}: "
                              "the energies are the laboratory's, so the events are taken as they stand, but a "
                              "charge-asymmetric distribution is reversed; generate with the experiment's beams")
        return out
    if _close(ef, e2) and _close(eb, e1):
        return {**out, "frame": "laboratory, beams swapped", "boost_beta_z": 0.0, "rotated": True,
                "note": f"the {ef:g} GeV beam is along +z: the events are turned by pi about x, so that the "
                        f"{e1:g} GeV beam is along +z"}
    if not _close(ef, eb):
        raise ScreenError(f"the events' beams ({ef:g} GeV along +z, {eb:g} GeV along -z) are neither the "
                          f"experiment's ({e1:g} GeV along +z, {e2:g} GeV along -z) nor equal (the c.m. frame): "
                          "generate them in either frame")
    beta = (e1 - e2) / (e1 + e2)
    rotated = swapped and pid_f == pid2 and pid_b == pid1
    note = (f"generated in the c.m. frame (equal beams of {ef:g} GeV): boosted to the laboratory frame along +z, "
            f"beta = {beta:.4g} (beta gamma = {beta / math.sqrt(1 - beta * beta):.3g})")
    if rotated:
        note += f", after turning by pi about x so that the beam of pid {pid1} is along +z"
    elif not swapped:
        note += "; the description gives no distinct beam pids, so which beam is along +z is not checked"
    out.update(frame="c.m.", boost_beta_z=beta, boost_beta_gamma=beta / math.sqrt(1 - beta * beta),
               rotated=rotated, note=note)
    sqrt_s, lab = 2 * math.sqrt(ef * eb), 2 * math.sqrt(e1 * e2)
    if not _close(sqrt_s, lab):
        out["warning"] = (f"the events' c.m. energy {sqrt_s:.4g} GeV is not the experiment's {lab:.4g} GeV; "
                          "they are boosted with the experiment's beams")
    return out


def to_lab(rec, frame):
    """A record in the laboratory frame: turned by pi about x when frame says rotated, then boosted along z
    by boost_beta_z. The record is changed in place and returned."""
    beta, rot = frame.get("boost_beta_z") or 0.0, frame.get("rotated")
    if not beta and not rot:
        return rec
    py, pz, e = list(rec.py), list(rec.pz), list(rec.e)
    if rot:
        py, pz = [-y for y in py], [-z for z in pz]
    if beta:
        g = 1.0 / math.sqrt(1.0 - beta * beta)
        pz, e = [g * (z + beta * en) for z, en in zip(pz, e)], [g * (en + beta * z) for z, en in zip(pz, e)]
    rec.px, rec.py, rec.pz, rec.e = list(rec.px), py, pz, e
    return rec


# ---------------------------------------------------------------- response


def _table(obj, quantity, q):
    if isinstance(q, (int, float)):
        return {"object": obj, "quantity": quantity, "axes": ["pt"], "edges": [[0.0, math.inf]], "values": [float(q)]}
    return {"object": obj, "quantity": quantity, "axes": q["axes"], "edges": q["edges"], "values": q["values"]}


def region_objects(spec, region):
    """The object definitions in a region: the experiment's, with the region's
    overrides. The missing four-momentum carries the beams it is measured
    against."""
    out = {k: dict(v) for k, v in (spec.get("objects") or {}).items()}
    for k, v in (region.get("objects") or {}).items():
        out.setdefault(k, {}).update(v)
    if "miss" in out:
        exp = spec.get("exposure") or {}
        out["miss"]["beams_gev"] = (float(exp["beam1_gev"]), float(exp["beam2_gev"]))
    return out


def _accepted(o, d):
    """Whether an object passes acceptance keys d (pt_min, p_min, e_min,
    abs_eta_max, abs_eta_min, eta_min, eta_max)."""
    if o.pt < d.get("pt_min", 0.0) or o.e < d.get("e_min", 0.0):
        return False
    if "p_min" in d and o.p < d["p_min"]:
        return False
    if any(k in d for k in ("abs_eta_max", "abs_eta_min", "eta_min", "eta_max")):
        eta = o.eta
        if not (d.get("abs_eta_min", 0.0) <= abs(eta) <= d.get("abs_eta_max", math.inf)):
            return False
        if not (d.get("eta_min", -math.inf) <= eta <= d.get("eta_max", math.inf)):
            return False
    return True


def _missing(ev, objs):
    e1, e2 = objs["miss"]["beams_gev"]
    vis = [o for k in ("e", "mu", "gamma", "h") if k in objs for o in _passing(ev, objs, k)]
    vis += _unidentified(ev, objs)
    s = truth.total(vis) if vis else truth.P4(0, 0, 0, 0)
    return truth.P4(-s.px, -s.py, e1 - e2 - s.pz, e1 + e2 - s.e)


def region_response(objs, seed=0):
    """A truth.Response with the objects' efficiency and resolution tables."""
    tables = []
    for name, o in objs.items():
        if name in ("met", "miss"):
            continue
        for q in ("efficiency", "resolution", "mistag_c", "mistag_light", "track_efficiency"):
            if q in o:
                tables.append(_table(name, q, o[q]))
    return truth.Response(tables, seed)


# ---------------------------------------------------------------- misidentification

# The event lists of the objects a rate can take from or make.
MISID_ATTR = {"jet": "jets", "e": "electrons", "gamma": "photons"}
# The final-state kinds a misidentified object of each kind counts towards.
MISID_FILLS = {"gamma": ("gamma",), "e": ("e", "l", "track")}
# The leading source objects of each kind an event's assignments consider.
MAX_FAKE_SOURCES = 6
# An event that lacks more objects than this is not rescued by misidentification.
MAX_FAKES = 4


class MisidRate:
    """One misidentification rate of a description: lookup of the rate and of the factors its
    uncertainty moves it by (rel_unc: 1 + u and 1 - u; unc_factor k: k and 1 / k)."""

    def __init__(self, m):
        self.id, self.src, self.dst = m["id"], m["from"], m["to"]
        self.binned_in = m.get("binned_in", "to")
        self.pt_fraction = float(m.get("pt_fraction", 1.0))
        self.working_point = m.get("working_point")
        self.unc = "unc_factor" if "unc_factor" in m else "rel_unc"
        self.source_isolation = m.get("source_isolation")
        self._resp = truth.Response([_table(self.id, "efficiency", m["rate"]),
                                     _table(self.id, "unc", m.get(self.unc, 0.0))])

    def takes(self, o, iso):
        """Whether source object o, with isolation iso (the visible pT sum within 0.3; None for a jet), is one
        the rate applies to: every source when the rate has no source_isolation, else those that pass it."""
        si = self.source_isolation
        if not si or iso is None:
            return True
        return iso <= si.get("max_gev", 0.0) + si.get("max_rel", 0.0) * o.pt

    def fake(self, o):
        """The misidentified object made from source object o."""
        f = self.pt_fraction
        pid = 22 if self.dst == "gamma" else (-11 if getattr(o, "charge", 0) > 0 else 11)
        out = truth.P4(o.px * f, o.py * f, o.pz * f, o.e * f, pid, truth.charge(pid))
        out.prompt, out.displaced, out.from_tau, out.iso03, out.misidentified = True, False, False, 0.0, self.id
        out.constituents, out.index = (), None
        return out

    def lookup(self, o, fake):
        """(rate, up factor, down factor) for source object o and the object it makes."""
        at = fake if self.binned_in == "to" else o
        p = min(max(self._resp.value(self.id, "efficiency", at) or 0.0, 0.0), 1.0)
        u = self._resp.value(self.id, "unc", at)
        if self.unc == "unc_factor":
            k = max(u or 1.0, 1.0)
            return p, k, 1.0 / k
        u = max(u or 0.0, 0.0)
        return p, 1.0 + u, max(1.0 - u, 0.0)


def misid_rates(spec, kinds=None, objs=None):
    """The description's misidentification rates, those whose target is among kinds (all when None) and,
    with the screen's objects, belongs to the working point chosen for the target (a rate without
    to_working_point belongs to the target's default)."""
    default = {k: o.get("working_point") for k, o in (spec.get("objects") or {}).items()}
    out = []
    for m in spec.get("misidentification") or []:
        if kinds is not None and m["to"] not in kinds:
            continue
        chosen = (objs.get(m["to"]) or {}).get("working_point") if objs is not None else default.get(m["to"])
        if m.get("to_working_point", default.get(m["to"])) != chosen:
            continue
        out.append(MisidRate(m))
    return out


def _relevant_kinds(final_state, at_most, plan, triggers):
    """The object kinds a screen counts, with l and track standing for e (and mu, h)."""
    ks = set(final_state) | set(at_most or {})
    for c in plan or []:
        ks |= set(c.get("kinds") or [])
    for t in triggers or []:
        ks |= {o["type"] for o in t["objects"]}
    if ks & {"l", "track"}:
        ks.add("e")
    return ks


def fake_assignments(groups, sizes):
    """The ways a set of source objects can be misidentified, each with its probability.

    groups: per source object, its options [(rate id, probability, (up, down), payload), ...]
    (mutually exclusive outcomes; the object stays what it was with probability 1 - their sum).
    sizes: the numbers of misidentified objects to enumerate. Yields (weight, up, down, chosen), where
    chosen is [(group index, option)], weight the probability that exactly these objects are
    misidentified as chosen and the others are not, and up and down the factors on weight when every
    chosen rate moves up or down by its uncertainty."""
    stay = [max(1.0 - sum(o[1] for o in g), 0.0) for g in groups]
    for s in sizes:
        if s > len(groups):
            continue
        for idx in itertools.combinations(range(len(groups)), s):
            rest = math.prod(stay[i] for i in range(len(groups)) if i not in idx)
            if rest == 0:
                continue
            for opts in itertools.product(*(groups[i] for i in idx)):
                w = rest * math.prod(o[1] for o in opts)
                if w <= 0 and s:
                    continue
                up = math.prod(o[2][0] for o in opts)
                down = math.prod(o[2][1] for o in opts)
                yield w, up, down, list(zip(idx, opts))


def _deficit(ev, objs, final_state, targets):
    """The fewest misidentified objects that could complete the final state, or None when objects no
    rate makes are missing."""
    need = {k: max(int(n) - len(_passing(ev, objs, k)), 0) for k, n in final_state.items()}
    fillable = {k for t in targets for k in MISID_FILLS[t]}
    if any(n > 0 and k not in fillable for k, n in need.items()):
        return None
    return sum(max([need.get(k, 0) for k in MISID_FILLS[t]] or [0]) for t in targets)


def fake_variants(ev, objs, rates, sources, final_state):
    """The event as recorded under each assignment of misidentified objects: [(weight, up, down,
    n_fakes, event)]. sources: {kind: [(key, truth object, isolation)]}, the source objects before the response,
    whose reconstructed copies carry misid_key. An event that already has the final
    state's objects is enumerated with no and with one misidentified object (the second keeps the
    weights summing to one to first order in the rates); one that lacks d objects, with exactly d."""
    targets = sorted({r.dst for r in rates})
    d = _deficit(ev, objs, final_state, targets)
    if d is None or d > MAX_FAKES:
        return []
    groups, payload = [], []
    for kind, objs_k in sources.items():
        for key, o, iso in objs_k[:MAX_FAKE_SOURCES]:
            opts = []
            for r in rates:
                if r.src != kind or not r.takes(o, iso):
                    continue
                f = r.fake(o)
                if not _accepted(f, objs.get(r.dst) or {}):
                    continue
                p, up, down = r.lookup(o, f)
                if p > 0:
                    opts.append((r.id, p, (up, down), (r, f)))
            if opts:
                groups.append(opts)
                payload.append((kind, key))
    if not groups:
        return [(1.0, 1.0, 1.0, 0, ev)] if d == 0 else []
    out = []
    for w, up, down, chosen in fake_assignments(groups, (0, 1) if d == 0 else (d,)):
        if not chosen:
            out.append((w, 1.0, 1.0, 0, ev))
            continue
        var = copy.copy(ev)
        gone = {payload[i] for i, _ in chosen}
        for kind, attr in MISID_ATTR.items():
            if any(k == kind for k, _ in gone):
                setattr(var, attr, [o for o in getattr(ev, attr)
                                    if (kind, o.misid_key) not in gone])
        for _, (_rid, _p, _u, (r, f)) in chosen:
            attr = MISID_ATTR[r.dst]
            setattr(var, attr, sorted(getattr(var, attr) + [f], key=lambda o: -o.pt))
        out.append((w, up, down, len(chosen), var))
    return out


def _tag_sources(ev, rates):
    """Mark the source objects of the rates before the response and keep truth copies of them, with the
    isolation of a lepton or photon source (the visible pT sum within 0.3; None for a jet)."""
    out = {}
    for kind in sorted({r.src for r in rates}):
        objs = getattr(ev, MISID_ATTR[kind])
        out[kind] = []
        for k, o in enumerate(objs):
            o.misid_key = k
            c = truth.P4(o.px, o.py, o.pz, o.e, getattr(o, "pid", 0), getattr(o, "charge", 0))
            iso = ev.isolation(o, 0.3) if kind != "jet" and any(r.src == kind and r.source_isolation
                                                                 for r in rates) else None
            out[kind].append((k, c, iso))
    return out


def drop_nonprompt(ev, objs):
    """Remove the electrons, muons and photons the experiment's object does not
    record: those that are not prompt (prompt_only true, the default), or
    those from a weakly decaying hadron ("vertex")."""
    for name, attr in (("e", "electrons"), ("mu", "muons"), ("gamma", "photons")):
        mode = (objs.get(name) or {}).get("prompt_only", True)
        if mode is True:
            setattr(ev, attr, [o for o in getattr(ev, attr) if getattr(o, "prompt", True)])
        elif mode == "vertex":
            setattr(ev, attr, [o for o in getattr(ev, attr)
                               if getattr(o, "prompt", True) or not getattr(o, "displaced", True)])
    return ev


def apply_isolation(ev, objs):
    """Remove the electrons, muons and photons that fail their object's isolation (when it has one): the
    scalar pT sum of the visible particles within 0.3, above max_gev + max_rel * pT."""
    for name, attr in (("e", "electrons"), ("mu", "muons"), ("gamma", "photons")):
        iso = (objs.get(name) or {}).get("isolation")
        if not iso:
            continue
        a, r = iso.get("max_gev", 0.0), iso.get("max_rel", 0.0)
        setattr(ev, attr, [o for o in getattr(ev, attr) if ev.isolation(o, 0.3) <= a + r * o.pt])
    return ev


def _unidentified(ev, objs):
    """The electrons and muons reconstructed as tracks but not identified,
    within the acceptance of the charged hadrons (h), the experiment's
    tracks, or of their own object where it has no h."""
    out = []
    for o in getattr(ev, "tracks", []):
        name = "h" if "h" in objs else {11: "e", 13: "mu"}.get(abs(o.pid))
        if name in objs and _accepted(o, objs[name]):
            out.append(o)
    return out


def _passing(ev, objs, name):
    if name == "met":
        return [ev.met] if ev.met.pt >= (objs.get("met") or {}).get("pt_min", 0.0) else []
    if name == "ht":
        ht = sum(j.pt for j in _passing(ev, objs, "jet"))
        return [truth.P4(ht, 0.0, 0.0, ht)]
    if name == "miss":
        return [_missing(ev, objs)] if "miss" in objs else []
    if name == "l":
        return sorted(_passing(ev, objs, "e") + _passing(ev, objs, "mu"), key=lambda o: -o.pt)
    if name == "track":
        return sorted(_passing(ev, objs, "e") + _passing(ev, objs, "mu") + _passing(ev, objs, "h")
                      + _unidentified(ev, objs), key=lambda o: -o.pt)
    if name == "b-jet":
        cand = [j for j in ev.jets if getattr(j, "b", False)]
    elif name == "tau_h":
        cand = [t.visible for t in ev.taus if t.decay == "had" and t.visible is not None]
    else:
        cand = getattr(ev, ATTR[name], [])
    return [o for o in cand if _accepted(o, objs.get(name) or {})]


def trigger_efficiency(ev, objs, triggers):
    """The largest efficiency of the triggers that fire, or 0 and no ids."""
    best, fired = 0.0, []
    for t in triggers:
        ok = True
        for need in t["objects"]:
            have = [o for o in _passing(ev, objs, need["type"]) if _accepted(o, need)]
            if len(have) < need.get("n_min", 1):
                ok = False
                break
        if ok:
            fired.append(t["id"])
            best = max(best, t.get("efficiency", 1.0))
    return best, fired


def mass_resolution(objs, kinds, mass):
    """The relative resolution of the invariant mass of objects of these
    kinds at this mass: each kind's mass_resolution (a number, or a table in
    mass), or its pT resolution at pT = mass / 2 over sqrt 2; the largest of
    the kinds. l stands for e and mu, track for e, mu and h (all measured as tracks), each where the
    region has it."""
    out = []
    for k in kinds:
        for kk in {"l": ("e", "mu"), "track": ("e", "mu", "h")}.get(k, (k,)):
            o = objs.get(kk) or {}
            mr = o.get("mass_resolution")
            if isinstance(mr, (int, float)):
                out.append(mr)
                continue
            if isinstance(mr, dict):
                edges, vals = mr["edges"][0], mr["values"]
                b = next((i for i in range(len(edges) - 1) if mass < edges[i + 1]), len(edges) - 2)
                out.append(vals[max(b, 0)])
                continue
            r = o.get("resolution")
            if r is None:
                continue
            if isinstance(r, (int, float)):
                out.append(r / math.sqrt(2))
            else:
                probe = truth.P4(mass / 2, 0, 0, mass / 2)
                v = truth.Response([_table(kk, "resolution", r)]).value(kk, "resolution", probe)
                if v is not None:
                    out.append(v / math.sqrt(2))
    if not out:
        raise ScreenError(f"no mass resolution for {kinds}: give mass_resolution or a resolution")
    return max(out)


def _final_state_ok(ev, objs, final_state, at_most=None):
    for name, n in final_state.items():
        if len(_passing(ev, objs, name)) < n:
            return False
    for name, n in (at_most or {}).items():
        if len(_passing(ev, objs, name)) > n:
            return False
    return True


# ---------------------------------------------------------------- the selection


def _kinds(objects):
    """A constraint's objects as a list of kinds: a list, or counts {"b-jet": 2}."""
    if isinstance(objects, dict):
        return [k for k, n in objects.items() for _ in range(int(n))]
    return list(objects or [])


def check_selection(selection):
    """The selection with each constraint's id and objects filled in, or a ScreenError.

    A constraint is {"quantity": "met" or "ht", "min_gev", "max_gev"}, or a mass constraint
    {"id", "objects" (kinds, with multiplicity, or counts), "of" (ids of earlier mass constraints whose
    objects it includes), and "mass_gev" (with "width_gev", "window_sigma", "mass_resolution") for a
    resonance, or "min_gev" / "max_gev" for bounds}."""
    from . import format as fmt

    known = fmt.OBJECTS | {"l", "track"}
    out, masses = [], set()
    for i, c in enumerate(selection or []):
        c = dict(c)
        cid = c.setdefault("id", f"{c.get('quantity', 'mass')}-{i + 1}")
        where = f"selection[{i}] ({cid})"
        if any(x["id"] == cid for x in out):
            raise ScreenError(f"{where}: the id is used twice")
        lo, hi = c.get("min_gev"), c.get("max_gev")
        if lo is not None and hi is not None and lo > hi:
            raise ScreenError(f"{where}: min_gev {lo} above max_gev {hi}")
        if "quantity" in c:
            if c["quantity"] not in QUANTITIES:
                raise ScreenError(f"{where}: quantity is one of {sorted(QUANTITIES)}")
            if any(k in c for k in ("objects", "of", "mass_gev")):
                raise ScreenError(f"{where}: a quantity takes min_gev and max_gev only")
            if lo is None and hi is None:
                raise ScreenError(f"{where}: give min_gev or max_gev")
        else:
            c["objects"] = _kinds(c.get("objects"))
            c["of"] = list(c.get("of") or [])
            bad = set(c["objects"]) - known
            if bad:
                raise ScreenError(f"{where}: unknown objects {sorted(bad)}")
            missing = [x for x in c["of"] if x not in masses]
            if missing:
                raise ScreenError(f"{where}: 'of' names {missing}, which are not earlier mass constraints")
            if not c["objects"] and not c["of"]:
                raise ScreenError(f"{where}: give objects, or the earlier constraints it is built of")
            if ("mass_gev" in c) == (lo is not None or hi is not None):
                raise ScreenError(f"{where}: give mass_gev (a resonance window) or min_gev / max_gev (bounds)")
            masses.add(cid)
        out.append(c)
    return out


def _leaf_kinds(c, by_id):
    return c["objects"] + [k for r in c["of"] for k in _leaf_kinds(by_id[r], by_id)]


def compile_selection(selection, objs):
    """Each constraint with its range (lo, hi) in GeV in a region with these objects: a resonance's
    window from the mass resolution of all its objects (those of the constraints it includes too)."""
    by_id = {c["id"]: c for c in selection}
    out = []
    for c in selection:
        if "quantity" in c:
            out.append({"id": c["id"], "quantity": c["quantity"], "lo": c.get("min_gev", 0.0),
                        "hi": c.get("max_gev", math.inf)})
            continue
        kinds = _leaf_kinds(c, by_id)
        d = {"id": c["id"], "objects": c["objects"], "of": c["of"], "kinds": kinds,
             "window_sigma": c.get("window_sigma", 2.0)}
        if "mass_gev" in c:
            m = c["mass_gev"]
            rel = c.get("mass_resolution")
            sm = (rel if rel is not None else mass_resolution(objs, kinds, m)) * m
            half = d["window_sigma"] * math.sqrt(sm**2 + (c.get("width_gev", 0.0) / 2) ** 2)
            d.update(mass_gev=m, lo=m - half, hi=m + half)
        else:
            d.update(lo=c.get("min_gev", 0.0), hi=c.get("max_gev", math.inf))
        out.append(d)
    return out


def _choices(need, used, cand, leading):
    """The ways to take need (kinds, with multiplicity) from the unused candidates: one way, the leading
    unused objects in turn, or every combination per kind, each object once."""
    if leading:
        taken, ids = [], set(used)
        for k in need:
            o = next((x for x in cand(k) if id(x) not in ids), None)
            if o is None:
                return
            taken.append(o)
            ids.add(id(o))
        yield taken
        return
    counts = {}
    for k in need:
        counts[k] = counts.get(k, 0) + 1
    kinds = sorted(counts)

    def rec(i, ids, taken):
        if i == len(kinds):
            yield taken
            return
        free = [x for x in cand(kinds[i]) if id(x) not in ids]
        for combo in itertools.combinations(free, counts[kinds[i]]):
            yield from rec(i + 1, ids | {id(x) for x in combo}, taken + list(combo))

    yield from rec(0, frozenset(used), [])


def passes_selection(ev, objs, plan, pairing="best"):
    """Whether an event satisfies every constraint of a compiled selection, each object used once."""
    for c in plan:
        if "quantity" in c:
            v = ev.met.pt if c["quantity"] == "met" else sum(j.pt for j in _passing(ev, objs, "jet"))
            if not (c["lo"] <= v <= c["hi"]):
                return False
    masses = [c for c in plan if "quantity" not in c]
    if not masses:
        return True
    leading = pairing == "leading"
    cache = {}

    def cand(k):
        if k not in cache:
            got = _passing(ev, objs, k)
            cache[k] = got if leading else got[:MAX_CANDIDATES]
        return cache[k]

    def rec(i, used, assigned):
        if i == len(masses):
            return True
        c = masses[i]
        for taken in _choices(c["objects"], used, cand, leading):
            parts = taken + [o for r in c["of"] for o in assigned[r]]
            if not parts or not (c["lo"] <= truth.mass(*parts) <= c["hi"]):
                continue
            if rec(i + 1, used | {id(o) for o in taken}, {**assigned, c["id"]: parts}):
                return True
        return False

    return rec(0, frozenset(), {})


def _apply_thresholds(objs, thresholds):
    """Replace the objects' acceptance keys, and their working point (the efficiency of the one chosen), for
    this screen; the changes, {kind: {key: [was, now]}}."""
    from . import format as fmt

    changed = {}
    for k, keys in (thresholds or {}).items():
        if k not in objs:
            raise ScreenError(f"object_thresholds: the description has no object {k}")
        for key, v in keys.items():
            if key == "working_point":
                names = fmt.working_point_names(objs[k])
                if v not in names:
                    raise ScreenError(f"object_thresholds.{k}.working_point: {v!r} is not one of the description's "
                                      f"({', '.join(names) or 'none'})")
                if v == objs[k].get("working_point"):
                    continue
                changed.setdefault(k, {})[key] = [objs[k].get("working_point"), v]
                wp = objs[k]["working_points"][v]
                objs[k]["efficiency"] = wp["efficiency"]
                if "isolation" in wp and "isolation" not in keys:
                    changed[k]["isolation"] = [objs[k].get("isolation"), wp["isolation"]]
                    objs[k]["isolation"] = wp["isolation"]
                objs[k]["working_point"] = v
                continue
            changed.setdefault(k, {})[key] = [objs[k].get(key), v]
            objs[k][key] = v
    return changed


def _objects(spec, region, thresholds=None):
    objs = region_objects(spec, region)
    _apply_thresholds(objs, thresholds)
    return objs


# ---------------------------------------------------------------- the screen


# Objects a sample's reach bounds: those a hard scattering produces. Jets,
# missing momentum and hadrons can come from radiation the reach does not bound.
REACH_OBJECTS = {"e", "mu", "l", "gamma", "tau_h"}


def _reach_applies(kinds, objs):
    """Whether a sample's reach bounds a window in these objects: products of
    a hard scattering, kept only when prompt."""
    if not set(kinds) <= REACH_OBJECTS:
        return False
    names = {n for k in kinds for n in (("e", "mu") if k == "l" else (k,))}
    return all((objs.get(n) or {}).get("prompt_only", True) is True for n in names if n in ("e", "mu", "gamma"))


def _resonance_kinds(resonance, final_state):
    return resonance.get("objects") or [k for k, n in final_state.items() if k != "met" for _ in range(n)]


def reach_interval(reach, objs, kinds, window_sigma=2.0):
    """The invariant masses (GeV) a background sample can show in the
    resonance's objects: its stated reach (mass_min_gev, mass_max_gev, the
    range of mass its hard scattering's products can have), widened by
    window_sigma times the mass resolution at each edge."""
    lo, hi = reach.get("mass_min_gev"), reach.get("mass_max_gev")
    if lo is not None and hi is not None and lo > hi:
        raise ScreenError(f"reach: mass_min_gev {lo} above mass_max_gev {hi}")
    lo = 0.0 if not lo else lo * max(1.0 - window_sigma * mass_resolution(objs, kinds, lo), 0.0)
    hi = math.inf if hi is None else hi * (1.0 + window_sigma * mass_resolution(objs, kinds, hi))
    return lo, hi


def _sample(path, spec, region, final_state, selection, ctaus, llp_pids, n_events, truth_options, seed,
            require="all", at_most=None, pairing="best", thresholds=None):
    """Weighted efficiencies of one event file in one region, one per
    lifetime (one in all when there is no long-lived particle)."""
    objs = _objects(spec, region, thresholds)
    resp = region_response(objs, seed)
    trig_ids = region.get("triggers")
    triggers = [t for t in spec.get("triggers") or [] if not trig_ids or t["id"] in trig_ids]
    vol = region["volume"]
    plan = compile_selection(selection or [], objs)
    frame = lab_frame(spec, file_beams(path))
    nl = max(len(ctaus), 1)
    sumw, sumw2, raw = [0.0] * nl, [0.0] * nl, [0] * nl
    fake_w, fake_up, fake_down, fake_raw = [0.0] * nl, [0.0] * nl, [0.0] * nl, [0] * nl
    by_n = {}
    w_fs = 0.0
    fs_raw = 0
    total, fired_count, read = 0.0, {}, 0
    rates = (misid_rates(spec, _relevant_kinds(final_state, at_most, plan, triggers), objs)
             if region.get("regime") == "prompt" else [])
    for k, rec in enumerate(truth.records(path)):
        if n_events and k >= n_events:
            break
        read += 1
        if frame and not isinstance(rec, truth.ObjectsRecord):
            to_lab(rec, frame)
        ev = truth.build(rec, **{"long_lived": llp_pids, "nonprompt": True, **truth_options})
        ev.index = k
        drop_nonprompt(ev, objs)
        apply_isolation(ev, objs)
        total += ev.weight
        if llp_pids:
            moms = llp_momenta(rec, llp_pids)
            if not moms:
                raise ScreenError(f"event {k} of {path} has no particle with pid in {sorted(llp_pids)}")
            probs = [[decay_probability(p, c, vol) for p in moms] for c in ctaus]
            if require == "one":
                geo = [1.0 - math.prod(1.0 - q for q in ps) for ps in probs]
            else:
                geo = [math.prod(ps) for ps in probs]
        else:
            geo = [1.0]
        if not any(geo):
            continue
        sources = _tag_sources(ev, rates) if rates else None
        ev = resp.apply(ev)
        variants = fake_variants(ev, objs, rates, sources, final_state) if rates else [(1.0, 1.0, 1.0, 0, ev)]
        c_gen = c_fake = c_up = c_down = 0.0
        c_n = {}
        c_fs = 0.0
        fired_any = set()
        for aw, up, down, nf, var in variants:
            eff, fired = trigger_efficiency(var, objs, triggers)
            if eff == 0 or not _final_state_ok(var, objs, final_state, at_most):
                continue
            c_fs += aw * eff
            if plan and not passes_selection(var, objs, plan, pairing):
                continue
            fired_any.update(fired)
            if nf:
                c_fake += aw * eff
                c_up += aw * eff * up
                c_down += aw * eff * down
                c_n[nf] = c_n.get(nf, 0.0) + aw * eff
            else:
                c_gen += aw * eff
        w_fs = max(w_fs, ev.weight * c_fs)
        fs_raw += c_fs > 0
        if not c_gen and not c_fake:
            continue
        for t in fired_any:
            fired_count[t] = fired_count.get(t, 0) + 1
        for i, g in enumerate(geo):
            w = ev.weight * g * (c_gen + c_fake)
            if w:
                sumw[i] += w
                sumw2[i] += w * w
                raw[i] += 1
            wf = ev.weight * g * c_fake
            if wf:
                fake_w[i] += wf
                fake_up[i] += ev.weight * g * c_up
                fake_down[i] += ev.weight * g * c_down
                fake_raw[i] += 1
        for nf, c in c_n.items():
            row = by_n.setdefault(nf, [0.0, 0])
            row[0] += ev.weight * geo[0] * c
            row[1] += 1
    if total <= 0:
        raise ScreenError(f"{path}: no events or zero total weight")
    return {
        "efficiency": [s / total for s in sumw],
        "stat_rel": [math.sqrt(s2) / s if s > 0 else None for s, s2 in zip(sumw, sumw2)],
        "selected_raw": raw,
        "efficiency_fakes": [s / total for s in fake_w],
        "efficiency_fakes_range": [[d / total, u / total] for d, u in zip(fake_down, fake_up)],
        "selected_raw_fakes": fake_raw,
        "max_weight_final_state": w_fs,
        "final_state_raw": fs_raw,
        "mean_weight": total / read if read else 1.0,
        "fakes_by_count": {n: {"efficiency": w / total, "selected_raw": k} for n, (w, k) in sorted(by_n.items())},
        "misidentification": [r.id for r in rates],
        "events_read": read,
        "triggers_fired": fired_count,
        "selection": plan,
        "frame": frame,
    }


def _exposure_factor(spec, region=None):
    exp = (region or {}).get("exposure") or spec["exposure"]
    if "luminosity_fb" in exp:
        return exp["luminosity_fb"] * 1000.0, "pb"
    return float(exp["count"]), f"per {exp['count_of']}"


def _range(c):
    """A compiled constraint as the result shows it."""
    out = {k: c[k] for k in ("id", "quantity", "objects", "of", "mass_gev") if c.get(k) not in (None, [])}
    return {**out, "range_gev": [c["lo"], c["hi"]]}


def _simulated(s, spec, region, final_state, selection, truth_options, seed, at_most, pairing, thresholds,
               factor, objs, plan):
    """One simulated background sample's row in the composition."""
    n_gen = s.get("n_generated")
    if n_gen and s.get("n_events"):
        raise ScreenError(f"background {s['id']}: n_generated needs the whole file; leave out n_events")
    r = _sample(s["path"], spec, region, final_state, selection, [], [], s.get("n_events"), truth_options, seed,
                at_most=at_most, pairing=pairing, thresholds=thresholds)
    read = r["events_read"]
    if n_gen and n_gen < read:
        raise ScreenError(f"background {s['id']}: n_generated {n_gen} is below the {read} events in its file")
    generated = n_gen or read
    norm = s["cross_section_pb"] * s.get("k_factor", 1.0) * factor
    e = r["efficiency"][0] * read / generated
    raw = r["selected_raw"][0]
    row = {"id": s["id"], "source": "simulated", "sample": s.get("sample", "user-supplied"), "efficiency": e,
           "selected_raw": raw, "events_read": read, "events_per_generated": norm / generated,
           "final_state_raw": r["final_state_raw"]}
    for k in ("cite", "generator_cuts", "n_generated"):
        if s.get(k) is not None:
            row[k] = s[k]
    if row["sample"] == "user-supplied" and not s.get("cite"):
        row["note"] = "no cite: state the source of the cross section"
    reach = s.get("reach")
    bounded = [c for c in plan if "kinds" in c and _reach_applies(c["kinds"], objs)] if reach else []
    spans = [(c, reach_interval(reach, objs, c["kinds"], c["window_sigma"])) for c in bounded]
    outside = [x for c, x in spans if c["hi"] < x[0] or c["lo"] > x[1]]
    if spans:
        row["reach_gev"] = list(outside[0] if outside else spans[0][1])
    if r["frame"] and any(r["frame"].get(k) for k in ("boost_beta_z", "rotated", "warning")):
        row["frame"] = r["frame"]
    if r["misidentification"]:
        scale = read / generated * norm
        fake = r["efficiency_fakes"][0] * scale
        lo, hi = (x * scale for x in r["efficiency_fakes_range"][0])
        row.update(events_genuine=(r["efficiency"][0] - r["efficiency_fakes"][0]) * scale,
                   events_with_fakes=fake, selected_raw_with_fakes=r["selected_raw_fakes"][0],
                   events_with_fakes_range=[lo, hi],
                   fakes_rel_unc=max(hi - fake, fake - lo) / fake if fake > 0 else None,
                   fakes_by_count={str(n): {"events": v["efficiency"] * scale, "selected_raw": v["selected_raw"]}
                                   for n, v in r["fakes_by_count"].items()})
    if raw == 0:
        row["events"] = 0.0
        if outside:
            row["out_of_reach"] = True
        else:
            row["zero_count"] = True
            row["bound_events_68"] = ZERO_COUNT_68 * norm / generated
            row["note"] = ("no selected event: nothing in the estimate; bound_events_68 is the 68% CL bound "
                           "the sample's size allows, reported apart")
            if r["misidentification"]:
                wmax = r["max_weight_final_state"] / (r["mean_weight"] or 1.0)
                row["bound_events_68_weighted"] = ZERO_COUNT_68 * norm / generated * wmax
                row["note"] += ("; bound_events_68_weighted scales it by the largest weight with which an event of "
                                f"the sample reaches the final state's objects ({wmax:.3g}, with misidentified "
                                "objects at the description's rates): what events like these could add")
    else:
        row["events"] = e * norm
        row["stat_rel"] = r["stat_rel"][0]
        if raw < FEW_COUNT:
            row["few_count"] = True
    return row


def _statistics_limited(comp, b):
    """The part of the background from zero-count bounds and few-count samples, each with the generated
    events that would resolve it."""
    rows = [c for c in comp if c.get("zero_count") or c.get("few_count")]
    b_few = sum(c["events"] for c in rows if c.get("few_count"))
    b_bounds = sum(c["bound_events_68"] for c in rows if c.get("zero_count"))
    b_res = b - b_few
    samples = []
    for c in rows:
        generated = c.get("n_generated") or c["events_read"]
        if c.get("zero_count"):
            target = RESOLVE_FRACTION * b_res if b_res > 0 else 1.0
            need = math.ceil(ZERO_COUNT_68 * c["events_per_generated"] * generated / target)
            how = (f"no selected event: not in the estimate, its 68% CL bound reported apart; with {need} "
                   f"generated events the bound would be at most "
                   + (f"{RESOLVE_FRACTION:g} of the rest of the background" if b_res > 0 else "1 event"))
            row = {"bound_events_68": c["bound_events_68"]}
        else:
            need = math.ceil(generated * FEW_COUNT / c["selected_raw"])
            how = f"{c['selected_raw']} selected events; about {need} generated would select {FEW_COUNT}"
            row = {"events": c["events"]}
        samples.append({"id": c["id"], "selected_raw": c["selected_raw"], **row,
                        "events_per_generated": c["events_per_generated"], "generated": generated,
                        "generated_to_resolve": max(need, generated), "resolve": how})
    return {"few_count_below": FEW_COUNT, "events": b_few, "zero_count_bound_events": b_bounds,
            "resolved_events": b_res, "fraction": b_few / b if b > 0 else 0.0,
            "dominates": bool(rows) and b_few + b_bounds > b_res, "samples": samples}


def _fakes_summary(spec, region, comp, b, rel, final_state, at_most, plan, objs):
    """The part of a prompt region's simulated background from misidentified objects, with its range
    when every rate moves by its relative uncertainty (the rates fully correlated across samples), and
    a warning; or, where the description has no rate for an object the screen counts, only the warning."""
    if region.get("regime") != "prompt" or not any(c.get("source") == "simulated" for c in comp):
        return None
    trig_ids = region.get("triggers")
    triggers = [t for t in spec.get("triggers") or [] if not trig_ids or t["id"] in trig_ids]
    kinds = _relevant_kinds(final_state, at_most, plan, triggers) & set(MISID_FILLS)
    if not kinds:
        return None
    rates = misid_rates(spec, kinds, objs)
    missing = sorted(kinds - {r.dst for r in rates})
    note = (f"the description gives no misidentification rate to {', '.join(missing)}: no object is "
            f"reconstructed as {' or '.join(missing)} here, so backgrounds from misidentified jets "
            "(photon plus jets, W plus jets, multijet) are missing from the estimate" if missing else None)
    if not rates:
        return {"events": 0.0, "rates": [], "warning": note}
    rows = [c for c in comp if "events_with_fakes" in c]
    f = sum(c["events_with_fakes"] for c in rows)
    most = min(sum(max([int(final_state.get(k, 0)) for k in MISID_FILLS[t]] or [0]) for t in {r.dst for r in rates}),
               MAX_FAKES)
    by_count = {}
    for n in range(1, most + 1):
        ev = sum((c.get("fakes_by_count") or {}).get(str(n), {}).get("events", 0.0) for c in rows)
        k = sum((c.get("fakes_by_count") or {}).get(str(n), {}).get("selected_raw", 0) for c in rows)
        by_count[str(n)] = {"events": ev, "selected_raw": k,
                            "status": "absent" if k == 0 else "unresolved" if k < FEW_COUNT else "resolved"}
    gaps = [int(n) for n, v in by_count.items() if int(n) >= 2 and v["status"] != "resolved"]
    lo = sum(c["events_with_fakes_range"][0] for c in rows)
    hi = sum(c["events_with_fakes_range"][1] for c in rows)
    u = max(hi - f, f - lo) / f if f > 0 else None
    out = {"events": f, "fraction": f / b if b > 0 else None, "events_range": [lo, hi], "rel_unc": u,
           "most_needed": most, "by_count": by_count, "incomplete": gaps, "lower_bound": bool(gaps),
           "rates": [{"id": r.id, "from": r.src, "to": r.dst, "working_point": r.working_point} for r in rates],
           "label": "background from objects misidentified at the description's rates, in background_events; "
                    "events_range moves every rate by its relative uncertainty"}
    msg = []
    if f > 0:
        msg.append(f"{100 * f / b:.0f}% of the background ({f:.3g} events) has objects misidentified at the "
                   f"description's rates ({', '.join(r.id for r in rates)}); from the rates' uncertainties it "
                   f"lies in {lo:.3g}-{hi:.3g} events (relative uncertainty {u:.2g})"
                   + (f", above the background uncertainty {rel:g}: raise background_rel_unc to it where this "
                      "part dominates" if u > rel and f > 0.5 * b else ""))
    if gaps:
        absent = [n for n in gaps if by_count[str(n)]["status"] == "absent"]
        few = [n for n in gaps if n not in absent]
        msg.append(
            f"the final state can need up to {most} misidentified objects per event, and the samples do not supply "
            "the events that need "
            + " and ".join(x for x in (
                (f"{' or '.join(map(str, absent))} (none selected)" if absent else ""),
                (f"{' or '.join(map(str, few))} (fewer than {FEW_COUNT} selected events)" if few else "")) if x)
            + ": processes with fewer genuine objects (photon plus jets, multijet) are missing or too small, so the "
              "misidentified part is incomplete and the background estimate is a lower bound, small because "
              "unsimulated rather than predicted small (background_fakes.by_count)")
    if note:
        msg.append(note)
    if msg:
        out["warning"] = "; ".join(msg)
    return out


def screen(spec, signal_path, final_state, signal_rate=None, resonance=None, llp=None,
           backgrounds=(), background_rel_unc=0.3, marginal_factor=3.0, n_events=None,
           truth_options=None, seed=0, regions=None, background_free=False, at_most=None,
           selection=None, pairing="best", object_thresholds=None):
    """The screen of a signal against an experiment description: a dict with
    one entry per region (and per lifetime). See the module docstring."""
    from . import format as fmt

    problems = fmt.check(spec)
    if problems:
        raise ScreenError("; ".join(problems))
    if not final_state:
        raise ScreenError("final_state: at least one object, e.g. {'mu': 2}")
    bad = set(final_state) - fmt.OBJECTS - {"l", "track"}
    if bad:
        raise ScreenError(f"final_state: unknown objects {sorted(bad)}")
    at_most = dict(at_most or {})
    bad = set(at_most) - fmt.OBJECTS - {"l", "track"} - {"met", "miss", "ht"}
    if bad:
        raise ScreenError(f"at_most: unknown objects {sorted(bad)}")
    low = {k: n for k, n in at_most.items() if n < final_state.get(k, 0)}
    if low:
        raise ScreenError(f"at_most: below the final state's minimum for {sorted(low)}")
    if resonance and selection:
        raise ScreenError("give resonance or selection, not both: a resonance is one entry of a selection")
    if pairing not in ("best", "leading"):
        raise ScreenError("pairing: best or leading")
    if resonance:
        selection = [{"id": "resonance", "objects": _resonance_kinds(resonance, final_state),
                      **{k: resonance[k] for k in ("mass_gev", "width_gev", "window_sigma") if k in resonance}}]
        pairing = "leading"
    selection = check_selection(selection)
    object_thresholds = {k: dict(v) for k, v in (object_thresholds or {}).items()}
    for k, v in object_thresholds.items():
        if k not in fmt.OBJECTS - {"miss"}:
            raise ScreenError(f"object_thresholds: {k} is not an object of a description"
                              + ("; set e and mu" if k == "l" else ""))
        bad = set(v) - set(fmt.ACCEPTANCE) - {"working_point", "isolation"}
        if bad:
            raise ScreenError(f"object_thresholds.{k}: unknown keys {sorted(bad)}; the keys are "
                              f"{list(fmt.ACCEPTANCE) + ['working_point', 'isolation']}")
        if "isolation" in v:
            if k not in fmt.PROMPT_OBJECTS:
                raise ScreenError(f"object_thresholds.{k}.isolation: for e, mu and gamma only")
            problems = fmt.check_isolation(v["isolation"], f"object_thresholds.{k}.isolation")
            if problems:
                raise ScreenError("; ".join(problems))
    llp = llp or {}
    llp_pids = llp.get("pids") or []
    ctaus = list(llp.get("ctau_mm") or [])
    if llp_pids and not ctaus:
        raise ScreenError("llp: give ctau_mm, the proper decay lengths to screen")
    if llp.get("require", "all") not in ("all", "one"):
        raise ScreenError("llp.require: all or one")
    truth_options = truth_options or {}
    factor, unit = _exposure_factor(spec)
    out = {"experiment": spec["id"], "rate_unit": unit, "signal_frame": None, "final_state": final_state, "at_most": at_most or None,
           "resonance": resonance, "selection": selection or None, "pairing": pairing if selection else None,
           "object_thresholds": object_thresholds or None, "llp": llp or None, "regions": []}
    for region in spec["regions"]:
        if regions and region["id"] not in regions:
            continue
        if region["regime"] != "prompt" and not llp_pids:
            continue
        factor, _ = _exposure_factor(spec, region)
        sig = _sample(signal_path, spec, region, final_state, selection, ctaus, llp_pids, n_events, truth_options, seed,
                      llp.get("require", "all"), at_most, pairing, object_thresholds)
        out["signal_frame"] = sig["frame"]
        own = region.get("background")
        objs = region_objects(spec, region)
        changed = _apply_thresholds(objs, object_thresholds)
        plan = sig["selection"]
        comp = []
        if background_free:
            b, rel = 0.0, 0.0
            comp.append({"id": f"{region['id']}-assumed-zero", "events": 0.0, "source": "assumed zero",
                         "note": "background-free screen requested: no background is counted, "
                                 "so the limit is the zero-background bound and the class is optimistic"
                                 + (f"; {len(backgrounds)} available background sample(s) not used" if backgrounds else "")
                                 + ("; the region's stated background was not used" if own is not None else "")})
        elif own is not None:
            b, rel = float(own["events"]), own.get("rel_unc", background_rel_unc)
            comp.append({"id": f"{region['id']}-stated", "events": b, "source": "stated", "cite": own.get("cite")})
        else:
            if not backgrounds:
                raise ScreenError(f"region {region['id']}: no background samples and no stated background. "
                                  "Give backgrounds (simulated samples, your own or a library's, or published "
                                  "counts), or set background_free=True to screen with zero background, which "
                                  "the result records")
            b, rel = 0.0, background_rel_unc
            for s in backgrounds:
                if "events" in s:
                    row = {"id": s["id"], "events": float(s["events"]), "source": "published",
                           "sample": s.get("sample", "user-supplied"), "cite": s.get("cite")}
                else:
                    row = _simulated(s, spec, region, final_state, selection, truth_options, seed, at_most,
                                     pairing, object_thresholds, factor, objs, plan)
                b += row["events"]
                comp.append(row)
        sl = _statistics_limited(comp, b)
        b_res = sl.pop("resolved_events")
        b_bounds = sl["zero_count_bound_events"]
        thr = threshold_events(b, rel)
        thresholds = {"with_uncertainty": thr, "stat_only": threshold_events(b, 0.0),
                      "with_zero_count_bounds": threshold_events(b + b_bounds, rel),
                      "resolved_with_uncertainty": threshold_events(b_res, rel),
                      "resolved_stat_only": threshold_events(b_res, 0.0)}
        warnings = []
        if sig["frame"] and sig["frame"].get("warning"):
            warnings.append(sig["frame"]["warning"])
        fakes = _fakes_summary(spec, region, comp, b, rel, final_state, at_most, plan, objs)
        if fakes and fakes.get("warning"):
            warnings.append(fakes.pop("warning"))
        simulated = [c for c in comp if c.get("source") == "simulated"]
        if simulated and not any(c.get("final_state_raw") for c in simulated):
            want = ", ".join(f"{n} {k}" for k, n in sorted(final_state.items()))
            warnings.append(f"no event of any background sample has the final state ({want}) even before the "
                            "selection: these samples hold no process that makes it, so the screen cannot test this "
                            "background and its zero is no evidence of a background-free search; estimate the "
                            "background another way (a published search's observed counts scaled by exposure, or a "
                            "sample of the processes that make this final state)")
        zero = [c["id"] for c in comp if c.get("zero_count")]
        if zero:
            warnings.append(f"{len(zero)} background sample(s) selected no event ({', '.join(zero)}): their 68% CL "
                            f"bounds, {b_bounds:.3g} events summed, are reported apart (background_zero_count_bounds) "
                            f"and are not in background_events ({b:.3g}); they measure the samples' size, not the "
                            "background" + (", so the estimate of zero is a lack of simulated events, not a "
                                            "prediction of none" if b == 0 else "")
                            + f"; with them added the limit is {thresholds['with_zero_count_bounds'] / thr:.3g} "
                            "times weaker (rate_limits.with_zero_count_bounds)")
        if b > 0 and rel > 0 and thresholds["stat_only"] / b < rel:
            warnings.append(f"at the statistics-only limit S/B = {thresholds['stat_only'] / b:.3g}, below the stated "
                            f"background uncertainty {rel:g}: the uncertainty sets the limit, "
                            f"{thr / thresholds['stat_only']:.3g} times weaker than with statistics only; "
                            "a shape fit or control region can do better than this counting estimate")
        if sl["events"] > 0 and sl["events"] > b_res:
            warnings.append(f"{100 * sl['fraction']:.0f}% of the background estimate rests on samples with fewer "
                            f"than {FEW_COUNT} selected events: it measures the samples' size more than the "
                            "background; without it the limit is "
                            f"{thr / thresholds['resolved_with_uncertainty']:.3g} times stronger")
        points = []
        for i, eff in enumerate(sig["efficiency"]):
            pt = {"efficiency": eff, "stat_rel": sig["stat_rel"][i], "selected_raw": sig["selected_raw"][i],
                  "threshold_events": thr,
                  "rate_limit": thr / (factor * eff) if eff > 0 else None,
                  "rate_limits": {k: t / (factor * eff) if eff > 0 else None for k, t in thresholds.items()}}
            if ctaus:
                pt["ctau_mm"] = ctaus[i]
            if signal_rate is not None:
                s_ev = signal_rate * factor * eff
                ratio = s_ev / thr
                pt.update({"signal_events": s_ev, "ratio": ratio,
                           "significance": asimov(s_ev, b, rel),
                           "class": "visible" if ratio >= marginal_factor else
                                    "invisible" if ratio <= 1 / marginal_factor else "marginal"})
            if sig["efficiency_fakes"][i] > 0:
                pt["efficiency_from_fakes"] = sig["efficiency_fakes"][i]
            if 0 < sig["selected_raw"][i] < FEW_COUNT:
                pt["warning"] = f"only {sig['selected_raw'][i]} simulated signal events selected; the efficiency is uncertain"
            points.append(pt)
        window = plan[0] if resonance else None
        reg = {"region": region["id"], "regime": region["regime"], "exposure_factor": factor,
               "background_assumed_zero": bool(background_free),
               "background_events": b, "background_rel_unc": rel, "background": comp,
               "background_zero_count_bounds": ({"events": b_bounds, "samples": zero,
                                                 "label": "68% CL upper bounds of the samples with no selected "
                                                          "event, summed: a bound from the samples' size, not a "
                                                          "background prediction, and not in background_events",
                                                 **({"events_weighted": sum(c.get("bound_events_68_weighted", 0.0)
                                                                            for c in comp if c.get("zero_count")),
                                                     "label_weighted": "the same bounds, each scaled by the largest "
                                                                       "weight with which an event of the sample "
                                                                       "reaches the final state's objects through "
                                                                       "misidentified objects"}
                                                    if any("bound_events_68_weighted" in c for c in comp) else {})}
                                                if zero else None),
               "statistics_limited": sl, "background_events_resolved": b_res, "thresholds": thresholds,
               "window_gev": [window["lo"], window["hi"]] if window else None,
               "selection_gev": [_range(c) for c in plan] or None,
               "triggers_fired": sig["triggers_fired"],
               "signal_events_read": sig["events_read"], "points": points}
        if fakes:
            reg["background_fakes"] = fakes
            if fakes.get("lower_bound"):
                reg["background_lower_bound"] = True
        if changed:
            reg["object_thresholds_changed"] = changed
        if warnings:
            reg["warnings"] = warnings
        out["regions"].append(reg)
    if not out["regions"]:
        raise ScreenError("no region applies: a signal without a long-lived particle is screened in prompt regions only")
    out["rules"] = {"exclusion": f"Asimov Z = {Z_EXCLUSION} with the background uncertainty; "
                                 f"{ZERO_BACKGROUND_EVENTS} events where the background is zero; rate_limits gives it "
                                 "also with statistics only, with the zero-count bounds added, and with the "
                                 "statistics-limited background left out",
                    "zero_count": "a simulated background with no selected event adds nothing to background_events; "
                                  f"its 68% CL bound ({ZERO_COUNT_68} times its events per generated event) is reported "
                                  "apart (background_zero_count_bounds), and none is given when a mass constraint, in "
                                  "objects a hard scattering produces, lies outside its stated reach",
                    "statistics_limited": f"zero-count bounds and samples with fewer than {FEW_COUNT} selected events, "
                                          "reported apart; the few-count samples are in background_events, the bounds "
                                          f"are not; a zero-count bound is resolved when at most {RESOLVE_FRACTION:g} "
                                          "of the rest of the background",
                    "frame": "events in the experiment's laboratory frame; a file generated in the c.m. frame of "
                             "unequal beams is boosted to it (signal_frame, and frame on a background sample)",
                    "selection": "each object used once; " + (
                        f"an event passes when some assignment of the leading {MAX_CANDIDATES} objects of each kind "
                        "satisfies every constraint" if pairing == "best" else
                        "each constraint takes the leading unused objects in turn"),
                    "misidentification": ("in prompt regions, the description's rates make photons and electrons "
                                          "from jets (and photons from electrons): each event is weighted by the "
                                          "probability of each assignment of misidentified objects among its leading "
                                          f"{MAX_FAKE_SOURCES} source objects of each kind, exactly as many as the "
                                          "final state lacks (none or one where it lacks none), not sampled; the "
                                          "misidentified object carries pt_fraction of its source's momentum, passes "
                                          "the target's acceptance, and has the rate in place of its efficiency"),
                    "marginal_factor": marginal_factor,
                    "trigger": "the largest efficiency among the region's triggers that fire",
                    "decay": "straight line from the interaction point; "
                             + ("at least one long-lived particle decays in the volume" if llp.get("require") == "one"
                                else "every long-lived particle decays in the volume")}
    if object_thresholds:
        out["rules"]["object_thresholds"] = ("the acceptance replaced for this screen; the description's efficiencies, "
                                             "resolutions and triggers are used as they stand, and a sample generated "
                                             "with cuts above the new threshold does not cover the events below it")
    return out
