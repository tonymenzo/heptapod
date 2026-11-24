"""
# events.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Reconstructed objects from a Delphes ROOT file, as the events a selection
reads (tools.selection), in the shape of tools.truth.objects.TruthEvent.

Each event carries its electrons, muons and photons (pT, eta, phi, charge
and the isolation variable Delphes records), its jets (with the b-tag bit
and the tau tag), the tau-tagged jets as hadronic taus, the missing
transverse momentum (MissingET) and the event weight (Event.Weight, 1 when
absent). The ROOT file is read with uproot, so no ROOT installation is
needed. The JSONL that DelphesROOTToJSONLTool writes drops the isolation
and the weight, so a selection reads the ROOT file itself.

Isolation. Delphes stores IsolationVar, the scalar pT sum in the card's
isolation cone over the object's pT (IsolationVarRhoCorr after the pile-up
correction). The cone is set by the detector card and is not in the file;
an event's isolation(o) returns IsolationVar times pT, so a selection's
iso_max cuts on IsolationVar itself.
"""

import math

from tools.truth import objects as truth

ISOLATION = ("IsolationVar", "IsolationVarRhoCorr")

_LEAVES = {
    "Electron": ("PT", "Eta", "Phi", "Charge") + ISOLATION,
    "Muon": ("PT", "Eta", "Phi", "Charge") + ISOLATION,
    "Photon": ("PT", "Eta", "Phi") + ISOLATION,
    "Jet": ("PT", "Eta", "Phi", "Mass", "BTag", "TauTag", "Charge"),
    "MissingET": ("MET", "Phi"),
    "Event": ("Weight",),
}


def is_delphes(path):
    """Whether path is a ROOT file holding a Delphes tree."""
    if not str(path).lower().endswith(".root"):
        return False
    import uproot

    with uproot.open(path) as f:
        return "Delphes" in {k.split(";")[0] for k in f.keys()}


class RecoEvent(truth.TruthEvent):
    """The reconstructed objects of one Delphes event."""

    def isolation(self, obj, cone=None, exclude=()):
        """The scalar pT sum Delphes records in the card's cone (its
        IsolationVar times pT); the cone cannot be chosen here."""
        iso = getattr(obj, "iso", None)
        if iso is None:
            raise ValueError("Delphes records no isolation for this object")
        return iso * obj.pt


class RecoP4(truth.P4):
    """A reconstructed object: a four-momentum with Delphes's isolation
    variable (None for jets and taus)."""

    __slots__ = ("iso",)


def _p4(pt, eta, phi, m=0.0, pid=0, q=0):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    e = math.sqrt(px * px + py * py + pz * pz + max(m, 0.0) ** 2)
    o = RecoP4(px, py, pz, e, pid, q)
    o.iso = None
    return o


def events(path, isolation="IsolationVar", btag_bit=0, step_size=2000):
    """The reconstructed objects of every event of a Delphes ROOT file, as
    RecoEvent. isolation: which variable iso_max reads (IsolationVar or
    IsolationVarRhoCorr); btag_bit: the bit of Jet.BTag that marks a b-jet
    (0, the cards' default working point)."""
    if isolation not in ISOLATION:
        raise ValueError(f"isolation: one of {', '.join(ISOLATION)}")
    import uproot

    with uproot.open(path) as f:
        tree = f["Delphes"]
        # A Delphes tree nests each leaf under its collection ("Muon/Muon.PT");
        # index by leaf name so the layout does not matter.
        by_leaf = {k.split("/")[-1]: k for k in tree.keys()}
        leaves = [
            f"{c}.{x}"
            for c, xs in _LEAVES.items()
            for x in xs
            if f"{c}.{x}" in by_leaf
        ]
        n = int(tree.num_entries)
        for start in range(0, n, step_size):
            stop = min(n, start + step_size)
            a = {
                leaf: tree[by_leaf[leaf]].array(
                    library="np", entry_start=start, entry_stop=stop
                )
                for leaf in leaves
            }
            for i in range(stop - start):
                yield _event(a, i, isolation, btag_bit)


def _event(a, i, isolation, btag_bit):
    def col(c, x):
        arr = a.get(f"{c}.{x}")
        return None if arr is None else arr[i]

    w = col("Event", "Weight")
    ev = RecoEvent(float(w[0]) if w is not None and len(w) else 1.0)
    for c, out, flav in (
        ("Electron", ev.electrons, 11),
        ("Muon", ev.muons, 13),
        ("Photon", ev.photons, 22),
    ):
        pt = col(c, "PT")
        if pt is None:
            continue
        eta, phi = col(c, "Eta"), col(c, "Phi")
        q = col(c, "Charge")
        iso = col(c, isolation)
        for j in range(len(pt)):
            qj = int(q[j]) if q is not None else 0
            pid = 22 if flav == 22 else -flav * qj
            o = _p4(float(pt[j]), float(eta[j]), float(phi[j]), 0.0, pid, qj)
            o.iso = float(iso[j]) if iso is not None else None
            out.append(o)
    pt = col("Jet", "PT")
    if pt is not None:
        eta, phi, m = col("Jet", "Eta"), col("Jet", "Phi"), col("Jet", "Mass")
        btag, tautag, q = col("Jet", "BTag"), col("Jet", "TauTag"), col(
            "Jet", "Charge"
        )
        for j in range(len(pt)):
            qj = int(q[j]) if q is not None else 0
            o = _p4(
                float(pt[j]),
                float(eta[j]),
                float(phi[j]),
                float(m[j]) if m is not None else 0.0,
                0,
                qj,
            )
            o.b = btag is not None and bool((int(btag[j]) >> btag_bit) & 1)
            ev.jets.append(o)
            if tautag is not None and int(tautag[j]):
                # a tau-tagged jet is a hadronic tau, its own visible momentum
                t = _p4(o.pt, o.eta, o.phi, o.m, -15 * qj, qj)
                t.decay, t.prompt, t.visible = "had", True, t
                ev.taus.append(t)
    met, mphi = col("MissingET", "MET"), col("MissingET", "Phi")
    if met is not None and len(met):
        mx = float(met[0]) * math.cos(float(mphi[0]))
        my = float(met[0]) * math.sin(float(mphi[0]))
        ev.met = ev.met_visible = truth.P4(mx, my, 0.0, float(met[0]))
    for lst in (ev.electrons, ev.muons, ev.photons, ev.jets, ev.taus):
        lst.sort(key=lambda o: -o.pt)
    return ev
