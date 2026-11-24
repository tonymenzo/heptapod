"""
# objects.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Truth-level analysis objects from a generator's complete event record.

A truth-level selection is a selection written on the particles the generator
produced, before any detector.
This module builds the objects such a selection needs, with the definitions
Rivet's projections use, so that a
cut written here means what the same cut means in a Rivet analysis:

  final state   status 1 in HepMC and LHE, a positive status in Pythia's own
                record.
  prompt        not descended from a hadron (Rivet's PromptFinalState). A
                lepton from the decay of a prompt
                tau is prompt and carries from_tau = True; a selection that
                wants Rivet's default
                (tau-decay leptons rejected) cuts on it.
  dressed       a prompt electron or muon with the four-momenta of the prompt
                photons (not from a tau decay)
                within dressing_dr (0.1) added, each photon to its nearest
                lepton (Rivet's LeptonFinder with
                PromptFinalState photons).
  flags         every final-state particle carries prompt (no hadron among its
                ancestors) and from_tau (a
                prompt tau among them), so a selection can ask for prompt
                neutrinos, as some Rivet
                analyses do.
  tau           the last copy of a prompt tau, with its decay mode ('e', 'mu',
                'had', or None when the record
                stops at the tau), its number of charged prongs, and its
                visible momentum (the final-state
                descendants other than neutrinos).
  photon        a prompt final-state photon, not from a tau decay, that dressed
                no lepton.
  nonprompt     with build(nonprompt=True), also the final-state electrons and
                muons from hadron decays and the photons from hadron or tau
                decays (a semileptonic B decay, a pi0), with prompt = False;
                they are not dressed and stay in the jets' inputs. Each
                carries displaced: whether a weakly decaying hadron (cτ
                above a micrometre: charged pions and kaons, K_L, K_S, the
                strange, charm and bottom ground-state hadrons; WEAK_HADRONS)
                is among its ancestors, so it comes from a vertex away from
                the collision, while a J/psi, phi, omega, eta or pi0 decays at
                it.
  hadron        a charged final-state hadron (pions, kaons, protons), with
                its prompt flag.
  long-lived    the PDG ids passed as `long_lived` (a BSM particle produced
                in a meson decay, for example) end the ancestry: their
                descendants are prompt when nothing between them and the
                long-lived particle is a hadron.
  invisible     neutrinos and the PDG ids passed as `invisible` (a stable BSM
                state, for example).
  met           the transverse vector sum of the invisibles; met_visible is
                minus the sum of the visible final
                state within |eta| < met_eta_max.
  jet           anti-kt with radius R on the visible final state within |eta| <
                jet_eta_max, without the dressed
                leptons, their photons and the prompt photons; b- and
                c-labelled by the weakly decaying b and c
                hadrons with pT > 5 GeV within dR < 0.3 of the jet axis, each
                hadron to its nearest jet.

The record must keep its genealogy: Pythia's full record (HEPTAPOD `store:
full`, ROOT or JSONL), a HepMC3
file written from it, or an LHE file. An LHE file is parton-level: nothing in
it is a hadron and its taus are
undecayed; `jets` there are anti-kt jets of radius R clustered from the
final-state quarks and gluons (a fixed-order parton-level jet), b- or
c-labelled when a b or c quark is among their constituents, so two partons
closer than R (a boosted W -> qq') make one jet, as they would after the
shower.

An objects file (`.objects.jsonl`, optionally gzipped) holds the objects
themselves, built once from complete records by `write_objects`: each line is
one event's weight and its electrons, muons, photons, taus, jets and missing
momentum, with each lepton's and photon's isolation in a cone of 0.3, a flag on
each one that is not prompt (and whether it is displaced), and, when written
with hadrons=True, the charged hadrons. It is
much smaller than the records, and reading it skips the build; the jets keep
the radius and threshold they were built with, and isolation is available
only in that cone.

A response turns truth objects into reconstructed ones. `Response` reads the
entry's parametric tables
(efficiencies and resolutions in pT and |eta|, per object) and applies them
with a random number stream seeded
per event, so a selection run twice on the same file gives the same yields.

Usage, for example in a selection:

    from tools.truth import objects as truth
    def select(path, corrections=None, **options):
        out = []
        for ev in truth.events(path, R=0.4):
            mu = [l for l in ev.muons if l.pt > 20 and abs(l.eta) < 2.5]
            out.append(('SR', ev.met.pt, ev.weight) if len(mu) >= 3 else None)
        return out

CLI
  python -m tools.truth.objects summary <events> [--n 1000]  # object
  multiplicities, tau decay modes
"""

import argparse
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path

try:
    import numpy as np
except (
    ImportError
):  # the summary and the readers need numpy; the docstring above does not
    np = None

NEUTRINOS = (12, 14, 16)
CHARGED_LEPTONS = (11, 13)
_CHARGE3 = {
    1: -1,
    2: 2,
    3: -1,
    4: 2,
    5: -1,
    6: 2,
    11: -3,
    13: -3,
    15: -3,
    24: 3,
    37: 3,
}


# ------------------------------------------------------------------ four-
# vectors


class P4:
    """A four-momentum with its derived kinematics, and the attributes the
    builder gives it."""

    __slots__ = (
        "px",
        "py",
        "pz",
        "e",
        "pid",
        "charge",
        "prompt",
        "displaced",
        "from_tau",
        "decay",
        "prongs",
        "visible",
        "b",
        "c",
        "index",
        "constituents",
        "iso03",
        "misid_key",
        "misidentified",
    )

    def __init__(self, px, py, pz, e, pid=0, charge=0):
        self.px, self.py, self.pz, self.e = (
            float(px),
            float(py),
            float(pz),
            float(e),
        )
        self.pid, self.charge = int(pid), charge
        self.prompt = self.from_tau = False
        self.decay = self.prongs = self.visible = None
        self.b = self.c = False
        self.index = None
        self.constituents = ()
        self.iso03 = None
        self.misid_key = self.misidentified = None

    def __add__(self, o):
        return P4(self.px + o.px, self.py + o.py, self.pz + o.pz, self.e + o.e)

    @property
    def pt(self):
        return math.hypot(self.px, self.py)

    @property
    def p(self):
        return math.sqrt(self.px**2 + self.py**2 + self.pz**2)

    @property
    def phi(self):
        return math.atan2(self.py, self.px)

    @property
    def eta(self):
        p = math.sqrt(self.px**2 + self.py**2 + self.pz**2)
        if p == abs(self.pz):
            return math.copysign(1e9, self.pz)
        return 0.5 * math.log((p + self.pz) / (p - self.pz))

    @property
    def rapidity(self):
        if self.e <= abs(self.pz):
            return math.copysign(1e9, self.pz)
        return 0.5 * math.log((self.e + self.pz) / (self.e - self.pz))

    @property
    def m(self):
        m2 = self.e**2 - self.px**2 - self.py**2 - self.pz**2
        return math.copysign(math.sqrt(abs(m2)), m2)

    def __repr__(self):
        return (
            f"P4(pid={self.pid}, pt={self.pt:.3g}, eta={self.eta:.3g}, "
            f"phi={self.phi:.3g})"
        )


def total(objs):
    """The sum of a list of four-momenta."""
    s = P4(0, 0, 0, 0)
    for o in objs:
        s = s + o
    return s


def mass(*objs):
    """The invariant mass of the objects (given separately or as one list)."""
    if len(objs) == 1 and isinstance(objs[0], (list, tuple)):
        objs = objs[0]
    return max(total(objs).m, 0.0)


def delta_phi(a, b):
    d = (a.phi - b.phi) % (2 * math.pi)
    return d - 2 * math.pi if d > math.pi else d


def delta_r(a, b, rapidity=False):
    da = (a.rapidity - b.rapidity) if rapidity else (a.eta - b.eta)
    return math.hypot(da, delta_phi(a, b))


def mt(a, b):
    """The transverse mass of two objects (a lepton and the missing momentum,
    for example)."""
    return math.sqrt(
        max(2 * a.pt * b.pt * (1 - math.cos(delta_phi(a, b))), 0.0)
    )


# ------------------------------------------------------------------ PDG
# helpers


def _digits(pid):
    a = abs(int(pid))
    return a % 10, a // 10 % 10, a // 100 % 10, a // 1000 % 10, a // 10000 % 10


def is_hadron(pid):
    """Pythia's isHadron: mesons, baryons, K_L and K_S, and the 9xxxxxx exotic
    hadrons."""
    a = abs(int(pid))
    d1, d2, d3, d4, d5 = _digits(a)
    if a // 1000000 == 9 and a < 10000000:
        return all((d1, d2, d3, d4, d5))
    if a in (130, 310):
        return True
    if a <= 100 or 1000000 <= a <= 9000000 or a >= 9900000:
        return False
    return d1 != 0 and d2 != 0 and d3 != 0


def heavy_flavour(pid):
    """5 for a hadron containing a b quark, 4 for one containing a c quark and
    no b, otherwise 0."""
    if not is_hadron(pid):
        return 0
    _, d2, d3, d4, _ = _digits(pid)
    q = (d2, d3, d4)
    return 5 if 5 in q else 4 if 4 in q else 0


def charge(pid):
    """The electric charge of a PDG id, in units of e, for leptons, quarks,
    bosons and hadrons."""
    a, s = abs(int(pid)), (1 if pid > 0 else -1)
    if a in _CHARGE3:
        return s * _CHARGE3[a] / 3
    if is_hadron(a) and a > 100:
        _, d2, d3, d4, _ = _digits(a)

        def q(d):
            return _CHARGE3.get(d, 0) / 3

        if d4 == 0:  # meson: quark d3, antiquark d2
            return s * (q(d3) - q(d2) if d3 % 2 == 0 else q(d2) - q(d3))
        return s * (q(d4) + q(d3) + q(d2))  # baryon
    return 0.0


# ------------------------------------------------------------------ records


class Record:
    """One event's complete record: arrays over particles, and each particle's
    parents and children."""

    def __init__(
        self, pid, status, px, py, pz, e, parents, weight=1.0, final=None
    ):
        self.pid, self.status = pid, status
        self.px, self.py, self.pz, self.e = px, py, pz, e
        self.parents = parents
        self.weight = weight
        self.final = final if final is not None else [s == 1 for s in status]
        self.children = [[] for _ in pid]
        for i, ps in enumerate(parents):
            for p in ps:
                if 0 <= p < len(pid) and p != i:
                    self.children[p].append(i)

    def __len__(self):
        return len(self.pid)

    def p4(self, i):
        return P4(
            self.px[i],
            self.py[i],
            self.pz[i],
            self.e[i],
            self.pid[i],
            charge(self.pid[i]),
        )


def _pythia_parents(status, m1, m2):
    """Pythia's mother convention: every particle from mother1 to mother2 for
    hadronization (|status| 81-86)
    and R-hadron formation (101-106), otherwise mother1 and mother2 themselves,
    each when non-zero."""
    out = []
    for s, a, b in zip(status, m1, m2):
        s, a, b = abs(int(s)), int(a), int(b)
        if 0 < a < b and (81 <= s <= 86 or 101 <= s <= 106):
            out.append(list(range(a, b + 1)))
        else:
            out.append(sorted({x for x in (a, b) if x > 0}))
    return out


def _open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def detect_format(path):
    p = str(path).lower()
    for ext, fmt in (
        (".objects.jsonl", "objects"),
        (".root", "root"),
        (".jsonl", "jsonl"),
        (".hepmc", "hepmc"),
        (".hepmc3", "hepmc"),
        (".lhe", "lhe"),
    ):
        if p.endswith(ext) or p.endswith(ext + ".gz"):
            return fmt
    raise ValueError(
        f"cannot tell the format of {path}; name it .root, .jsonl, "
        ".objects.jsonl, .hepmc or .lhe (optionally .gz)"
    )


def _pythia_record(cols, weight):
    status = [int(s) for s in cols["status"]]
    final = [s > 0 for s in status]
    parents = _pythia_parents(status, cols["mother1"], cols["mother2"])
    return Record(
        [int(x) for x in cols["id"]],
        status,
        cols["px"],
        cols["py"],
        cols["pz"],
        cols["e"],
        parents,
        weight,
        final,
    )


def _root_records(path):
    import uproot

    with uproot.open(path) as f:
        tree = f["Events"]
        keys = set(tree.keys())
        need = [
            "prt_id",
            "prt_status",
            "prt_mother1",
            "prt_mother2",
            "prt_px",
            "prt_py",
            "prt_pz",
            "prt_e",
        ]
        missing = [k for k in need if k not in keys]
        if missing:
            raise ValueError(
                f"{path} has no genealogy ({', '.join(missing)} missing); "
                "generate with store 'full'"
            )
        for chunk in tree.iterate(
            need + (["weight"] if "weight" in keys else []),
            library="np",
            step_size=2000,
        ):
            n = len(chunk["prt_id"])
            for k in range(n):
                cols = {name[4:]: chunk[name][k] for name in need}
                w = float(chunk["weight"][k]) if "weight" in chunk else 1.0
                yield _pythia_record(cols, w)


def _jsonl_records(path):
    with _open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prt = row.get("data", row).get("particles", [])
            if prt and "mother1" not in prt[0]:
                raise ValueError(
                    f"{path} has no genealogy (no mother1); generate with "
                    "store 'full'"
                )
            cols = {
                k: [
                    p[k if k != "e" else ("E" if "E" in p else "e")]
                    for p in prt
                ]
                for k in (
                    "id",
                    "status",
                    "mother1",
                    "mother2",
                    "px",
                    "py",
                    "pz",
                    "e",
                )
            }
            yield _pythia_record(cols, float(row.get("weight", 1.0)))


def _hepmc_records(path):
    import pyhepmc

    with pyhepmc.open(str(path)) as f:
        for ev in f:
            parts = list(ev.particles)
            index = {p.id: k for k, p in enumerate(parts)}
            parents = []
            for p in parts:
                v = p.production_vertex
                parents.append(
                    [index[q.id] for q in v.particles_in]
                    if v is not None
                    else []
                )
            status = [p.status for p in parts]
            mom = [p.momentum for p in parts]
            w = list(ev.weights)
            yield Record(
                [p.pid for p in parts],
                status,
                [m.px for m in mom],
                [m.py for m in mom],
                [m.pz for m in mom],
                [m.e for m in mom],
                parents,
                w[0] if w else 1.0,
            )


def _lhe_events(path):
    """The particles of each event of an LHE file, as dicts (mothers
    1-based)."""
    ev = None
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("<event"):
                ev, header = [], True
                continue
            if line.startswith("</event"):
                yield ev
                ev = None
                continue
            if ev is None:
                continue
            t = line.split()
            if header:
                header = False
                continue
            if len(t) >= 13 and t[0].lstrip("-").isdigit():
                ev.append(
                    dict(
                        id=int(t[0]),
                        status=int(t[1]),
                        m1=int(t[2]),
                        m2=int(t[3]),
                        px=float(t[6]),
                        py=float(t[7]),
                        pz=float(t[8]),
                        E=float(t[9]),
                    )
                )


def _lhe_records(path):
    with _open_text(path) as fh:
        weights = []
        for line in fh:
            if line.startswith("<event"):
                header = next(fh).split()
                weights.append(float(header[2]))
    for w, ev in zip(weights, _lhe_events(path)):
        yield Record(
            [p["id"] for p in ev],
            [p["status"] for p in ev],
            [p["px"] for p in ev],
            [p["py"] for p in ev],
            [p["pz"] for p in ev],
            [p["E"] for p in ev],
            [[x - 1 for x in (p["m1"], p["m2"]) if x > 0] for p in ev],
            w,
        )


def records(path, fmt=None):
    """The complete records of an event file, one Record per event (for an
    objects file, one ObjectsRecord per event)."""
    fmt = fmt or detect_format(path)
    return {
        "root": _root_records,
        "jsonl": _jsonl_records,
        "objects": _objects_records,
        "hepmc": _hepmc_records,
        "lhe": _lhe_records,
    }[fmt](path)


# ------------------------------------------------------------------ objects
# files

_ISO_CONE = 0.3


def _r(x):
    return round(x, 3)


def _v(o):
    return [_r(o.px), _r(o.py), _r(o.pz), _r(o.e)]


def to_objects(ev, hadrons=False):
    """One event's objects as a JSON-ready dict (a line of an objects
    file). An object that is not prompt carries a trailing 0; the charged
    hadrons are written only with hadrons=True."""

    def flag(o):
        return [] if getattr(o, "prompt", True) else [0, int(bool(getattr(o, "displaced", True)))]

    def lep(o):
        return _v(o) + [o.pid, int(bool(o.from_tau)), _r(ev.isolation(o, _ISO_CONE))] + flag(o)

    def tau(o):
        vis = _v(o.visible) if o.visible is not None else None
        return _v(o) + [o.pid, o.decay, o.prongs, vis]

    out = {
        "weight": ev.weight,
        "e": [lep(o) for o in ev.electrons],
        "mu": [lep(o) for o in ev.muons],
        "gamma": [_v(o) + [_r(ev.isolation(o, _ISO_CONE))] + flag(o) for o in ev.photons],
        "tau": [tau(o) for o in ev.taus],
        "jet": [_v(j) + [int(bool(j.b)), int(bool(getattr(j, "c", False)))] for j in ev.jets],
        "met": [_r(ev.met.px), _r(ev.met.py)],
        "met_visible": [_r(ev.met_visible.px), _r(ev.met_visible.py)],
    }
    if hadrons:
        out["h"] = [_v(o) + [o.pid] + flag(o) for o in ev.hadrons]
    return out


class ObjectsRecord:
    """One line of an objects file; `build` turns it into a TruthEvent."""

    def __init__(self, row):
        self.row = row
        self.weight = float(row.get("weight", 1.0))

    def event(self):
        r = self.row
        ev = TruthEvent(self.weight)

        def p4(v, pid=0):
            return P4(v[0], v[1], v[2], v[3], pid, charge(pid) if pid else 0)

        for key, out in (("e", ev.electrons), ("mu", ev.muons)):
            for v in r.get(key, []):
                o = p4(v, v[4])
                o.prompt, o.from_tau, o.iso03 = len(v) < 8, bool(v[5]), v[6]
                o.displaced = bool(v[8]) if len(v) > 8 else not o.prompt
                out.append(o)
        for v in r.get("gamma", []):
            o = p4(v, 22)
            o.prompt, o.iso03 = len(v) < 6, v[4]
            o.displaced = bool(v[6]) if len(v) > 6 else not o.prompt
            ev.photons.append(o)
        for v in r.get("h", []):
            o = p4(v, v[4])
            o.prompt = len(v) < 6
            o.displaced = bool(v[6]) if len(v) > 6 else not o.prompt
            ev.hadrons.append(o)
        for v in r.get("tau", []):
            o = p4(v, v[4])
            o.prompt, o.decay, o.prongs = True, v[5], v[6]
            o.visible = p4(v[7]) if v[7] is not None else None
            ev.taus.append(o)
        for v in r.get("jet", []):
            j = p4(v)
            j.b, j.c, j.constituents = bool(v[4]), bool(v[5]), ()
            ev.jets.append(j)
        mx, my = r.get("met", [0.0, 0.0])
        ev.met = P4(mx, my, 0, math.hypot(mx, my))
        vx, vy = r.get("met_visible", [0.0, 0.0])
        ev.met_visible = P4(vx, vy, 0, math.hypot(vx, vy))
        return ev


def _objects_records(path):
    with _open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield ObjectsRecord(json.loads(line))


def write_objects(path, events, hadrons=False):
    """Write TruthEvents (an iterable) as an objects file, with the charged
    hadrons when hadrons=True; returns the number written."""
    n = 0
    with (gzip.open(path, "wt") if str(path).endswith(".gz") else open(path, "w")) as fh:
        for ev in events:
            fh.write(json.dumps(to_objects(ev, hadrons), separators=(",", ":")) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------ jets


def antikt(particles, R=0.4, ptmin=0.0, backend="auto"):
    """Anti-kt jets (E-scheme, rapidity-phi distance) from a list of P4,
    hardest first.

    The built-in clustering follows the nearest-neighbour method of Cacciari
    and Salam (hep-ph/0512210): the
    pair with the smallest distance is always a particle and its geometric
    nearest neighbour, so only the
    neighbours of merged particles are recomputed, and an event clusters in
    O(N^2). With backend 'auto' the
    fastjet Python package is used when it is installed; the two give the same
    jets.
    """
    if not particles:
        return []
    if backend in ("auto", "fastjet"):
        try:
            import fastjet
        except ImportError:
            if backend == "fastjet":
                raise
        else:
            inputs = []
            for k, p in enumerate(particles):
                pj = fastjet.PseudoJet(p.px, p.py, p.pz, p.e)
                pj.set_user_index(k)
                inputs.append(pj)
            seq = fastjet.ClusterSequence(
                inputs, fastjet.JetDefinition(fastjet.antikt_algorithm, R)
            )
            out = []
            for j in seq.inclusive_jets(ptmin):
                o = P4(j.px(), j.py(), j.pz(), j.E())
                o.constituents = tuple(
                    c.user_index() for c in j.constituents()
                )
                out.append(o)
            return sorted(out, key=lambda j: -j.pt)
    return _antikt_nn(particles, R, ptmin)


def _antikt_nn(particles, R, ptmin):
    p = np.array([[q.px, q.py, q.pz, q.e] for q in particles], dtype=float)
    n = len(p)
    members = [[k] for k in range(n)]
    R2 = R * R

    def kin(v):
        pt2 = v[..., 0] ** 2 + v[..., 1] ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            y = 0.5 * np.log((v[..., 3] + v[..., 2]) / (v[..., 3] - v[..., 2]))
        y = np.where(np.isfinite(y), y, np.sign(v[..., 2]) * 1e9)
        return pt2, y, np.arctan2(v[..., 1], v[..., 0])

    pt2, y, phi = kin(p)
    diB = np.where(pt2 > 0, 1.0 / np.maximum(pt2, 1e-300), np.inf)
    dphi = np.abs(phi[:, None] - phi[None, :])
    dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
    d2 = (y[:, None] - y[None, :]) ** 2 + dphi**2
    np.fill_diagonal(d2, np.inf)
    active = np.ones(n, dtype=bool)
    nn = np.argmin(d2, axis=1)
    nnd = d2[np.arange(n), nn]
    jets = []
    while active.any():
        score = np.where(active, diB * np.minimum(nnd, R2) / R2, np.inf)
        i = int(np.argmin(score))
        if nnd[i] < R2 and active[nn[i]]:
            j = int(nn[i])
            p[i] = p[i] + p[j]
            members[i] += members[j]
            active[j] = False
            d2[j, :] = np.inf
            d2[:, j] = np.inf
            pt2_i, y_i, phi_i = kin(p[i])
            diB[i] = 1.0 / pt2_i if pt2_i > 0 else np.inf
            y[i], phi[i] = y_i, phi_i
            dp = np.abs(phi - phi_i)
            dp = np.where(dp > np.pi, 2 * np.pi - dp, dp)
            row = (y - y_i) ** 2 + dp**2
            row[~active] = np.inf
            row[i] = np.inf
            d2[i, :] = row
            d2[:, i] = row
            stale = active & ((nn == i) | (nn == j))
            stale[i] = True
            closer = active & (row < nnd)
            nn[closer], nnd[closer] = i, row[closer]
            for k in np.flatnonzero(stale):
                nn[k] = int(np.argmin(d2[k]))
                nnd[k] = d2[k, nn[k]]
        else:
            active[i] = False
            d2[i, :] = np.inf
            d2[:, i] = np.inf
            jets.append(i)
            stale = active & (nn == i)
            for k in np.flatnonzero(stale):
                nn[k] = int(np.argmin(d2[k]))
                nnd[k] = d2[k, nn[k]]
    out = []
    for i in jets:
        o = P4(*p[i])
        if o.pt >= ptmin:
            o.constituents = tuple(members[i])
            out.append(o)
    return sorted(out, key=lambda j: -j.pt)


# ------------------------------------------------------------------ the
# builder


class TruthEvent:
    """The truth-level objects of one event. Every list is ordered by
    decreasing pT."""

    def __init__(self, weight):
        self.weight = weight
        (
            self.electrons,
            self.muons,
            self.taus,
            self.photons,
            self.jets,
            self.invisibles,
        ) = [], [], [], [], [], []
        self.hadrons = []
        self.tracks = []
        self.visible = []
        self.met = self.met_visible = P4(0, 0, 0, 0)
        self.index = None

    @property
    def leptons(self):
        """Electrons and muons together (taus are separate)."""
        return sorted(self.electrons + self.muons, key=lambda o: -o.pt)

    @property
    def bjets(self):
        return [j for j in self.jets if j.b]

    def isolation(self, obj, cone=0.3, exclude=()):
        """The scalar pT sum of the visible final state within `cone` of obj,
        without obj's own constituents. An event read from an objects file
        has no visible final state; its stored isolation answers for the
        cone it was built with."""
        if not self.visible and getattr(obj, "iso03", None) is not None:
            if cone != _ISO_CONE or exclude:
                raise ValueError(
                    f"an objects file stores isolation in a cone of {_ISO_CONE} only"
                )
            return obj.iso03
        skip = set(getattr(obj, "constituents", ()) or ()) | set(exclude)
        if obj.index is not None:
            skip.add(obj.index)
        return sum(
            v.pt
            for v in self.visible
            if v.index not in skip and delta_r(v, obj) < cone
        )


# The weakly decaying hadrons with a proper decay length above a micrometre: a
# particle descending from one comes from a vertex away from the collision.
WEAK_HADRONS = frozenset({
    211, 321, 130, 310,                                  # pi+-, K+-, K_L, K_S
    3122, 3222, 3112, 3322, 3312, 3334,                  # Lambda, Sigma+-, Xi0, Xi-, Omega-
    411, 421, 431, 4122, 4232, 4132, 4332,               # D+, D0, D_s, Lambda_c, Xi_c+, Xi_c0, Omega_c
    511, 521, 531, 541, 5122, 5132, 5232, 5332,          # B0, B+, B_s, B_c, Lambda_b, Xi_b-, Xi_b0, Omega_b
})


def _displaced(rec, i):
    """Whether a weakly decaying hadron is among the ancestors of particle i."""
    stack, seen = list(rec.parents[i]), set()
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        if abs(rec.pid[k]) in WEAK_HADRONS:
            return True
        stack.extend(rec.parents[k])
    return False


def _ancestry(rec, stop=frozenset()):
    """For every particle: whether a hadron other than a beam is among its
    ancestors, and the tau it descends
    from. A beam is a hadron with no parents. The ancestry stops at a particle
    whose |PDG id| is in `stop`. A malformed record whose parents form a
    cycle does not loop: a parent still being walked counts as no hadron."""
    n = len(rec)
    hadron_anc = [None] * n
    tau_anc = [None] * n
    pending = set()

    def walk(i):
        stack, order, seen = [i], [], set()
        while stack:
            k = stack.pop()
            if hadron_anc[k] is not None or k in seen or k in pending:
                continue
            seen.add(k)
            order.append(k)
            stack.extend(p for p in rec.parents[k] if hadron_anc[p] is None)
        pending.update(order)
        for k in reversed(order):
            if hadron_anc[k] is not None:
                continue
            h, t = False, None
            for p in rec.parents[k]:
                if abs(rec.pid[p]) in stop or p == k:
                    continue
                if hadron_anc[p] is None and p not in pending:
                    walk(p)
                h = (
                    h
                    or bool(hadron_anc[p])
                    or (is_hadron(rec.pid[p]) and bool(rec.parents[p]))
                )  # beams have none
                if abs(rec.pid[p]) == 15 and t is None:
                    t = p
                t = t if t is not None else tau_anc[p]
            hadron_anc[k], tau_anc[k] = h, t
            pending.discard(k)

    for i in range(n):
        if hadron_anc[i] is None:
            walk(i)
    return hadron_anc, tau_anc


def build(
    rec,
    R=0.4,
    jet_ptmin=10.0,
    jet_eta_max=4.9,
    dressing_dr=0.1,
    met_eta_max=4.9,
    invisible=(),
    jet_backend="auto",
    hf_ptmin=5.0,
    hf_dr=0.3,
    long_lived=(),
    nonprompt=False,
):
    """The truth-level objects (a TruthEvent) of one Record. The options are
    those of `events`; an ObjectsRecord was built already and ignores them."""
    if isinstance(rec, ObjectsRecord):
        return rec.event()
    ev = TruthEvent(rec.weight)
    hadron_anc, tau_anc = _ancestry(rec, frozenset(abs(int(x)) for x in long_lived))
    invisible = set(NEUTRINOS) | {abs(int(x)) for x in invisible}
    lhe = not any(is_hadron(x) for x in rec.pid) and not any(
        rec.final[i] and abs(rec.pid[i]) in (111, 211, 22)
        for i in range(len(rec))
    )
    finals = [i for i in range(len(rec)) if rec.final[i]]

    # taus: the last prompt copy
    taus = {}
    for i in range(len(rec)):
        if abs(rec.pid[i]) != 15 or hadron_anc[i]:
            continue
        if any(abs(rec.pid[c]) == 15 for c in rec.children[i]):
            continue
        t = rec.p4(i)
        t.index = i
        desc, stack = [], list(rec.children[i])
        while stack:
            k = stack.pop()
            if rec.final[k]:
                desc.append(k)
            stack.extend(rec.children[k])
        if not desc:
            t.decay, t.prongs, t.visible = None, None, None
        else:
            ids = [abs(rec.pid[k]) for k in desc]
            vis = [k for k in desc if abs(rec.pid[k]) not in invisible]
            t.decay = (
                "e"
                if 11 in ids and not any(is_hadron(x) for x in ids)
                else "mu"
                if 13 in ids and not any(is_hadron(x) for x in ids)
                else "had"
            )
            t.prongs = sum(1 for k in vis if charge(rec.pid[k]) != 0)
            t.visible = (
                total([rec.p4(k) for k in vis]) if vis else P4(0, 0, 0, 0)
            )
        taus[i] = t
    ev.taus = sorted(
        taus.values(),
        key=lambda o: -(o.visible.pt if o.visible is not None else o.pt),
    )

    # final state: visible, invisible, prompt leptons and photons
    leptons, photons, other_leptons = [], [], []
    for i in finals:
        a = abs(rec.pid[i])
        p = rec.p4(i)
        p.index = i
        p.prompt = not hadron_anc[i]
        p.displaced = nonprompt and not p.prompt and _displaced(rec, i)
        p.from_tau = p.prompt and tau_anc[i] is not None and tau_anc[i] in taus
        if a in invisible:
            ev.invisibles.append(p)
            continue
        ev.visible.append(p)
        if is_hadron(rec.pid[i]) and p.charge != 0:
            ev.hadrons.append(p)
        if a in CHARGED_LEPTONS:
            if p.prompt:
                leptons.append(p)
            elif nonprompt:
                other_leptons.append(p)
        elif a == 22:
            photons.append((p, p.prompt and not p.from_tau))

    # dressing: each photon to its nearest lepton within dressing_dr
    dressed = {id(lep): [lep] for lep in leptons}
    used = set()
    for g, prompt in photons:
        if not leptons:
            break
        if not prompt:
            continue
        best = min(leptons, key=lambda lep: delta_r(lep, g))
        if delta_r(best, g) < dressing_dr:
            dressed[id(best)].append(g)
            used.add(g.index)
    for lep in leptons:
        parts = dressed[id(lep)]
        d = total(parts)
        d.pid, d.charge, d.prompt, d.from_tau, d.index = (
            lep.pid,
            lep.charge,
            True,
            lep.from_tau,
            lep.index,
        )
        d.displaced = False
        d.constituents = tuple(q.index for q in parts)
        (ev.electrons if abs(lep.pid) == 11 else ev.muons).append(d)
    for lep in other_leptons:
        lep.from_tau, lep.constituents = False, (lep.index,)
        (ev.electrons if abs(lep.pid) == 11 else ev.muons).append(lep)
    ev.electrons.sort(key=lambda o: -o.pt)
    ev.muons.sort(key=lambda o: -o.pt)
    ev.hadrons.sort(key=lambda o: -o.pt)
    ev.photons = sorted(
        (g for g, prompt in photons if (prompt or nonprompt) and g.index not in used),
        key=lambda o: -o.pt,
    )
    if nonprompt:
        for g, prompt in photons:
            g.prompt = prompt

    # missing momentum
    inv = total(ev.invisibles)
    ev.met = P4(inv.px, inv.py, 0, inv.pt)
    vis = total([v for v in ev.visible if abs(v.eta) < met_eta_max])
    ev.met_visible = P4(-vis.px, -vis.py, 0, vis.pt)

    # jets
    excluded = set()
    for lep in ev.electrons + ev.muons:
        if lep.prompt:
            excluded.update(lep.constituents)
    excluded.update(g.index for g in ev.photons if g.prompt)
    if lhe:
        # Parton level: anti-kt with radius R on the final-state quarks and
        # gluons, as a fixed-order calculation defines its jets. Each parton
        # used to be its own jet, which split a boosted W -> qq' into two jets
        # whatever R the selection asked for.
        inputs = [
            v
            for v in ev.visible
            if abs(v.pid) in (1, 2, 3, 4, 5, 21) and abs(v.eta) < jet_eta_max
        ]
        jets = antikt(inputs, R=R, ptmin=jet_ptmin, backend=jet_backend)
        for j in jets:
            parts = [inputs[k] for k in j.constituents]
            ids = [abs(v.pid) for v in parts]
            j.constituents = tuple(v.index for v in parts)
            j.b, j.c = 5 in ids, 5 not in ids and 4 in ids
            if len(parts) == 1:  # a lone parton keeps its id and index
                j.pid, j.index = parts[0].pid, parts[0].index
        ev.jets = [j for j in jets if abs(j.eta) < jet_eta_max]
        return ev
    inputs = [
        v
        for v in ev.visible
        if v.index not in excluded and abs(v.eta) < jet_eta_max
    ]
    jets = antikt(inputs, R=R, ptmin=jet_ptmin, backend=jet_backend)
    for j in jets:
        j.constituents = tuple(inputs[k].index for k in j.constituents)
    ev.jets = [j for j in jets if abs(j.eta) < jet_eta_max]

    # heavy-flavour labels: weakly decaying hadrons (no child of the same
    # flavour), nearest jet within hf_dr
    for flav in (5, 4):
        for i in range(len(rec)):
            if heavy_flavour(rec.pid[i]) != flav:
                continue
            if any(heavy_flavour(rec.pid[c]) == flav for c in rec.children[i]):
                continue
            h = rec.p4(i)
            if h.pt < hf_ptmin or not ev.jets:
                continue
            j = min(ev.jets, key=lambda j: delta_r(j, h))
            if delta_r(j, h) < hf_dr:
                if flav == 5:
                    j.b = True
                elif not j.b:
                    j.c = True
    return ev


def events(path, fmt=None, response=None, **options):
    """The truth-level objects of every event of a file, as TruthEvent.

    options: R (0.4), jet_ptmin (10 GeV), jet_eta_max (4.9), dressing_dr (0.1),
    met_eta_max (4.9),
    invisible (extra PDG ids to count as invisible), jet_backend ('auto',
    'builtin' or 'fastjet'),
    hf_ptmin (5 GeV), hf_dr (0.3), long_lived (PDG ids whose descendants
    count as prompt) and nonprompt (False: also the electrons, muons and
    photons from hadron decays, with prompt = False). response: a Response, applied to every
    event.
    """
    for k, rec in enumerate(records(path, fmt)):
        ev = build(rec, **options)
        ev.index = k
        yield response.apply(ev) if response is not None else ev


# ------------------------------------------------------------------ response


class Response:
    """Parametric efficiencies and resolutions, applied to truth objects.

    Each table is a JSON file: {"object": "mu", "quantity": "efficiency",
    "axes": ["pt", "abs_eta"],
    "edges": [[...], [...]], "values": [[...], ...]}. Quantities: "efficiency"
    (the probability an object is
    reconstructed and identified; for "b-jet", the probability a b-labelled jet
    is tagged), "mistag_c" and
    "mistag_light" (the probability a c-labelled or unlabelled jet is tagged as
    a b-jet), "track_efficiency" (for e and mu, the probability the lepton is
    reconstructed as a track, identified or not: one that is a track but not
    identified goes to the event's tracks, an unidentified track) and
    "resolution"
    (the relative Gaussian width of the pT, which scales the four-momentum).
    Axes are "pt", "eta",
    "abs_eta", "p" (the momentum) and "e" (the energy); for a hadronic tau they
    refer to its visible momentum. Below the first edge of an axis an
    efficiency is zero; above the last, the last bin applies. Objects: e, mu,
    tau_h, gamma, jet, b-jet, h (charged hadrons).
    The random numbers are seeded by the event index and `seed`, so a rerun
    reproduces the yields.
    """

    def __init__(self, tables, seed=0):
        self.tables = {}
        for t in tables:
            if isinstance(t, (str, Path)):
                t = json.loads(Path(t).read_text())
            self.tables[(t["object"], t["quantity"])] = t
        self.seed = seed

    @classmethod
    def from_entry(cls, entry_dir, seed=0):
        """The parametric tables an entry's response names."""
        d = Path(entry_dir)
        e = json.loads((d / "entry.json").read_text())
        par = e["response"].get("parametric") or []
        par = par if isinstance(par, list) else [par]
        return cls([d / t["uri"] for t in par], seed)

    def value(self, obj_type, quantity, o):
        t = self.tables.get((obj_type, quantity))
        if t is None:
            return None
        v = t["values"]
        for axis, edges in zip(t["axes"], t["edges"]):
            x = {"pt": o.pt, "eta": o.eta, "abs_eta": abs(o.eta), "p": o.p, "e": o.e}[axis]
            if x < edges[0]:
                return (
                    0.0
                    if quantity != "resolution"
                    else v[0]
                    if not isinstance(v[0], list)
                    else None
                )
            k = len(edges) - 2
            for b in range(len(edges) - 1):
                if x < edges[b + 1]:
                    k = b
                    break
            v = v[k]
        return v

    def _keep(self, rng, obj_type, o, quantity="efficiency"):
        eff = self.value(obj_type, quantity, o)
        return True if eff is None else rng.random() < eff

    def _smear(self, rng, obj_type, o):
        r = self.value(obj_type, "resolution", o)
        if r:
            s = max(rng.gauss(1.0, r), 0.0)
            o.px, o.py, o.pz, o.e = o.px * s, o.py * s, o.pz * s, o.e * s
        return o

    def _leptons(self, rng, obj_type, objs, tracks):
        """The identified leptons; those reconstructed as a track but not
        identified are appended to tracks. One random number per lepton
        decides both, so a table of track_efficiency leaves the identified
        leptons as they were without it."""
        kept = []
        for o in objs:
            eff = self.value(obj_type, "efficiency", o)
            u = rng.random() if eff is not None else 0.0
            if eff is None or u < eff:
                kept.append(self._smear(rng, obj_type, o))
                continue
            trk = self.value(obj_type, "track_efficiency", o)
            if trk is not None and u < trk:
                tracks.append(self._smear(rng, obj_type, o))
        return kept

    def apply(self, ev):
        import random

        rng = random.Random((self.seed << 32) ^ (ev.index or 0))
        ev.tracks = list(getattr(ev, "tracks", []))
        ev.electrons = self._leptons(rng, "e", ev.electrons, ev.tracks)
        ev.muons = self._leptons(rng, "mu", ev.muons, ev.tracks)
        ev.photons = [
            self._smear(rng, "gamma", o)
            for o in ev.photons
            if self._keep(rng, "gamma", o)
        ]
        taus = []
        for t in ev.taus:
            if t.decay == "had" and t.visible is not None:
                if not self._keep(rng, "tau_h", t.visible):
                    continue
                self._smear(rng, "tau_h", t.visible)
            taus.append(t)
        ev.taus = taus
        jets = []
        for j in ev.jets:
            if not self._keep(rng, "jet", j):
                continue
            self._smear(rng, "jet", j)
            q = "efficiency" if j.b else "mistag_c" if j.c else "mistag_light"
            j.b = (
                self._keep(rng, "b-jet", j, q)
                if ("b-jet", q) in self.tables
                else j.b
            )
            jets.append(j)
        ev.jets = jets
        ev.hadrons = [
            self._smear(rng, "h", o)
            for o in getattr(ev, "hadrons", [])
            if self._keep(rng, "h", o)
        ]
        for name in ("electrons", "muons", "photons", "jets", "hadrons", "tracks"):
            getattr(ev, name).sort(key=lambda o: -o.pt)
        return ev


# ------------------------------------------------------------------ summary


def summary(path, n=None, **options):
    """Object multiplicities and tau decay modes over the first n events."""
    mult = {
        k: Counter()
        for k in ("electrons", "muons", "taus", "photons", "jets", "bjets")
    }
    modes, from_tau, n_ev, met = Counter(), 0, 0, []
    for ev in events(path, **options):
        n_ev += 1
        for k in mult:
            mult[k][len(getattr(ev, k))] += 1
        modes.update(t.decay for t in ev.taus)
        from_tau += sum(lep.from_tau for lep in ev.leptons)
        met.append(ev.met.pt)
        if n and n_ev >= n:
            break
    met.sort()
    return {
        "events": n_ev,
        "multiplicity": {k: dict(sorted(v.items())) for k, v in mult.items()},
        "tau_decays": dict(modes),
        "leptons_from_tau": from_tau,
        "median_met": met[len(met) // 2] if met else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m tools.truth.objects",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("summary")
    sp.add_argument("events")
    sp.add_argument("--n", type=int)
    sp.add_argument("--R", type=float, default=0.4)
    a = ap.parse_args(argv)
    print(json.dumps(summary(a.events, a.n, R=a.R), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
