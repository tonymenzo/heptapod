"""
# test_truth.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Truth-level objects: the definitions on hand-built records, the readers, the
jets, the response and the tool.
"""

import json
import math
import random

import pytest

np = pytest.importorskip("numpy")

import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

from tools.truth import objects as truth
from tools.truth.objects import P4, Record, antikt, build


def _p(pt, eta, phi, m=0.0):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    return px, py, pz, math.sqrt(px * px + py * py + pz * pz + m * m)


def pythia_record():
    """A Pythia-style complete record: W+ -> tau+ nu, tau+ -> mu+ nu nu~;
    Z -> e+ e- with a collinear photon off the e-; tau- -> pi- pi0 nu with
    pi0 -> gamma gamma (a second W- -> tau- nu~); a B+ from a string decaying
    to a non-prompt mu+ and pions; and a light-quark spray."""
    rows = []  # (id, status, mother1, mother2, (px, py, pz, e))

    def add(pid, status, m1, m2, p4):
        rows.append((pid, status, m1, m2, p4))
        return len(rows) - 1

    add(90, -11, 0, 0, (0, 0, 0, 13000))
    b1 = add(2212, -12, 0, 0, (0, 0, 6500, 6500))
    b2 = add(2212, -12, 0, 0, (0, 0, -6500, 6500))
    q1 = add(2, -21, b1, 0, (0, 0, 300, 300))
    q2 = add(-1, -21, b2, 0, (0, 0, -300, 300))
    w = add(24, -22, q1, q2, _p(40, 0.3, 0.1, 80.4))
    tau = add(-15, -23, w, 0, _p(45, 0.2, 0.2, 1.777))
    add(16, 23, w, 0, _p(35, -0.5, 3.0))
    add(-13, 91, tau, 0, _p(30, 0.25, 0.25))  # mu+ from the tau
    add(14, 91, tau, 0, _p(8, 0.1, 0.1))
    add(-16, 91, tau, 0, _p(7, 0.2, 0.3))
    z = add(23, -22, q1, q2, _p(50, -1.0, 2.0, 91.2))
    add(11, 23, z, 0, _p(40, -1.0, 2.0))  # e-
    add(22, 51, z, 0, _p(5, -1.03, 2.02))  # FSR photon, dR = 0.036 from the e-
    add(-11, 23, z, 0, _p(35, -0.8, -1.5))  # e+
    wm = add(-24, -22, q1, q2, _p(60, 1.5, -2.0, 80.4))
    taum = add(15, -23, wm, 0, _p(55, 1.5, -2.0, 1.777))
    add(-16, 23, wm, 0, _p(30, 0.0, 1.0))
    add(-211, 91, taum, 0, _p(25, 1.5, -2.0, 0.1396))  # tau- -> pi- pi0 nu
    pi0 = add(111, -91, taum, 0, _p(20, 1.52, -2.02, 0.135))
    add(16, 91, taum, 0, _p(10, 1.48, -1.98))
    add(22, 91, pi0, 0, _p(11, 1.52, -2.03))
    add(22, 91, pi0, 0, _p(9, 1.53, -2.01))
    # a string from two partons, giving a B+ (decaying) and two pions
    g1 = add(5, -71, q1, q2, _p(60, 2.5, 0.8))
    g2 = add(21, -71, q1, q2, _p(5, 2.6, 0.9))
    bp = add(521, -83, g1, g2, _p(50, 2.5, 0.8, 5.28))
    add(211, 83, g1, g2, _p(4, 2.55, 0.85, 0.1396))
    add(-13, 91, bp, 0, _p(20, 2.5, 0.78))  # non-prompt mu+
    add(14, 91, bp, 0, _p(10, 2.48, 0.8))
    add(211, 91, bp, 0, _p(18, 2.52, 0.82, 0.1396))
    # a light spray
    for k in range(6):
        add(
            211 if k % 2 else -211,
            84,
            g1,
            g2,
            _p(8 + k, -2.0 + 0.02 * k, -0.5 + 0.03 * k, 0.1396),
        )
    status = [r[1] for r in rows]
    parents = truth._pythia_parents(
        status, [r[2] for r in rows], [r[3] for r in rows]
    )
    return Record(
        [r[0] for r in rows],
        status,
        [r[4][0] for r in rows],
        [r[4][1] for r in rows],
        [r[4][2] for r in rows],
        [r[4][3] for r in rows],
        parents,
        1.0,
        [s > 0 for s in status],
    )


@pytest.fixture(scope="module")
def ev():
    return build(pythia_record(), jet_backend="builtin", jet_ptmin=5.0)


def test_prompt_leptons_dressing_and_tau_flags(ev):
    assert [m.pid for m in ev.muons] == [-13]  # the B's muon is not prompt
    assert ev.muons[0].from_tau and ev.muons[0].prompt
    e_minus = next(e for e in ev.electrons if e.pid == 11)
    assert e_minus.pt == pytest.approx(
        45, rel=0.01
    )  # 40 GeV electron + 5 GeV photon
    assert len(e_minus.constituents) == 2
    assert not ev.photons  # the FSR photon dressed; the pi0's are not prompt
    assert all(not e.from_tau for e in ev.electrons)


def test_taus(ev):
    by_charge = {t.pid: t for t in ev.taus}
    assert by_charge[-15].decay == "mu" and by_charge[-15].prongs == 1
    had = by_charge[15]
    assert had.decay == "had" and had.prongs == 1
    assert had.visible.pt == pytest.approx(
        P4(*_p(25, 1.5, -2.0, 0.1396))
        .__add__(P4(*_p(11, 1.52, -2.03)))
        .__add__(P4(*_p(9, 1.53, -2.01)))
        .pt
    )


def test_met_is_the_neutrino_sum(ev):
    nus = [x for x in ev.invisibles]
    assert {abs(n.pid) for n in nus} == {12, 14, 16} - {12}
    s = truth.total(nus)
    assert ev.met.pt == pytest.approx(s.pt)
    assert [n.prompt for n in nus].count(False) == 1  # the B's neutrino


def test_jets_exclude_leptons_and_carry_b_label(ev):
    lep = {i for x in ev.electrons + ev.muons for i in x.constituents}
    for j in ev.jets:
        assert not lep & set(j.constituents)
    b = [j for j in ev.jets if j.b]
    assert len(b) == 1 and abs(b[0].eta - 2.5) < 0.1
    assert truth.delta_r(b[0], P4(*_p(1, 2.5, 0.8))) < 0.1


def test_objects_file_round_trip(tmp_path, ev):
    path = tmp_path / "ev.objects.jsonl.gz"
    assert truth.write_objects(path, [ev, ev]) == 2
    back = [truth.build(r) for r in truth.records(path)]
    assert len(back) == 2
    b = back[0]
    for name in ("electrons", "muons", "photons", "jets", "taus"):
        a, c = getattr(ev, name), getattr(b, name)
        assert len(a) == len(c), name
        for x, y in zip(a, c):
            assert y.pt == pytest.approx(x.pt, abs=0.01) and y.eta == pytest.approx(x.eta, abs=1e-3)
    assert [m.from_tau for m in b.muons] == [m.from_tau for m in ev.muons]
    assert [j.b for j in b.jets] == [j.b for j in ev.jets]
    assert [t.decay for t in b.taus] == [t.decay for t in ev.taus]
    assert b.taus[0].visible is not None or ev.taus[0].visible is None
    assert b.met.pt == pytest.approx(ev.met.pt, abs=0.01)
    e = b.electrons[0]
    assert b.isolation(e) == pytest.approx(ev.isolation(ev.electrons[0]), abs=0.01)
    with pytest.raises(ValueError):
        b.isolation(e, cone=0.4)


def test_nonprompt_leptons_and_photons_on_request():
    plain = build(pythia_record(), jet_backend="builtin", jet_ptmin=5.0)
    full = build(pythia_record(), jet_backend="builtin", jet_ptmin=5.0, nonprompt=True)
    assert all(o.prompt for o in plain.muons + plain.electrons + plain.photons)
    # the mu+ from the B+, and the two photons from the pi0 in the tau decay
    (mu,) = [o for o in full.muons if not o.prompt]
    assert mu.pt == pytest.approx(20.0) and mu.eta == pytest.approx(2.5) and not mu.from_tau
    other = sorted(o.pt for o in full.photons if not o.prompt)
    assert other == pytest.approx([9.0, 11.0])
    # the B+ decays weakly away from the collision; the pi0 decays at it
    assert mu.displaced and not any(o.displaced for o in full.photons)
    assert not any(o.displaced for o in full.muons + full.electrons + full.photons if o.prompt)
    # the prompt objects and the jets are those of the default
    for name in ("electrons", "muons", "photons"):
        a = [(round(o.pt, 6), round(o.eta, 6)) for o in getattr(plain, name)]
        b = [(round(o.pt, 6), round(o.eta, 6)) for o in getattr(full, name) if o.prompt]
        assert a == b, name
    assert [(round(j.pt, 6), j.constituents) for j in plain.jets] == [
        (round(j.pt, 6), j.constituents) for j in full.jets
    ]


def test_objects_file_keeps_nonprompt_flags_and_hadrons(tmp_path):
    full = build(pythia_record(), jet_backend="builtin", jet_ptmin=5.0, nonprompt=True)
    path = tmp_path / "np.objects.jsonl"
    truth.write_objects(path, [full], hadrons=True)
    (back,) = [truth.build(r) for r in truth.records(path)]
    for name in ("electrons", "muons", "photons", "hadrons"):
        a, b = getattr(full, name), getattr(back, name)
        assert [o.prompt for o in a] == [o.prompt for o in b], name
        assert [o.displaced for o in a if name != "hadrons"] == [o.displaced for o in b if name != "hadrons"], name
        assert [o.pt for o in b] == pytest.approx([o.pt for o in a], abs=0.01), name
    assert [o.pid for o in back.hadrons] == [o.pid for o in full.hadrons]
    assert len(back.hadrons) == len(full.hadrons) > 0
    # without the option: no flag column and no hadrons, read as before
    plain = tmp_path / "plain.objects.jsonl"
    truth.write_objects(plain, [build(pythia_record(), jet_backend="builtin", jet_ptmin=5.0)])
    row = json.loads(plain.read_text())
    assert "h" not in row and all(len(v) == 7 for v in row["mu"] + row["e"])
    (b,) = [truth.build(r) for r in truth.records(plain)]
    assert all(o.prompt for o in b.muons + b.electrons + b.photons) and b.hadrons == []


def test_pythia_mothers_range_only_for_hadronization():
    assert truth._pythia_parents([-22, 83, 23], [3, 5, 2], [4, 7, 0]) == [
        [3, 4],
        [5, 6, 7],
        [2],
    ]


def _brute_antikt(ps, R):
    """O(N^3) anti-kt straight from the definition, for the test only."""
    obj = [list(p) for p in ps]
    jets = []

    def kin(v):
        pt2 = v[0] ** 2 + v[1] ** 2
        return (
            pt2,
            0.5 * math.log((v[3] + v[2]) / (v[3] - v[2])),
            math.atan2(v[1], v[0]),
        )

    while obj:
        best, pair = None, None
        k = [kin(v) for v in obj]
        for i in range(len(obj)):
            diB = 1 / k[i][0]
            if best is None or diB < best:
                best, pair = diB, (i, None)
            for j in range(i + 1, len(obj)):
                dphi = abs(k[i][2] - k[j][2])
                dphi = 2 * math.pi - dphi if dphi > math.pi else dphi
                d = (
                    min(1 / k[i][0], 1 / k[j][0])
                    * ((k[i][1] - k[j][1]) ** 2 + dphi**2)
                    / R**2
                )
                if d < best:
                    best, pair = d, (i, j)
        i, j = pair
        if j is None:
            jets.append(obj.pop(i))
        else:
            obj[i] = [a + b for a, b in zip(obj[i], obj[j])]
            obj.pop(j)
    return sorted((math.hypot(v[0], v[1]) for v in jets), reverse=True)


def test_builtin_antikt_matches_the_definition():
    rng = random.Random(3)
    for _ in range(5):
        ps = []
        for c in range(3):
            phi0, y0, ptj = (
                rng.uniform(-3, 3),
                rng.uniform(-2, 2),
                rng.uniform(20, 200),
            )
            for _ in range(12):
                pt = ptj * rng.random() ** 2 + 0.1
                ps.append(
                    P4(
                        *_p(
                            pt,
                            y0 + rng.gauss(0, 0.2),
                            phi0 + rng.gauss(0, 0.2),
                        )
                    )
                )
        for _ in range(20):
            ps.append(
                P4(
                    *_p(
                        rng.expovariate(1) + 0.05,
                        rng.uniform(-4, 4),
                        rng.uniform(-3, 3),
                    )
                )
            )
        got = [j.pt for j in antikt(ps, 0.4, backend="builtin")]
        assert got == pytest.approx(
            _brute_antikt([(p.px, p.py, p.pz, p.e) for p in ps], 0.4), rel=1e-9
        )


def test_builtin_antikt_matches_fastjet():
    pytest.importorskip("fastjet")
    rng = random.Random(5)
    ps = [
        P4(
            *_p(
                rng.expovariate(0.2) + 0.1,
                rng.uniform(-4, 4),
                rng.uniform(-3, 3),
            )
        )
        for _ in range(300)
    ]
    a, b = antikt(ps, 0.4, 1.0, "builtin"), antikt(ps, 0.4, 1.0, "fastjet")
    assert [sorted(j.constituents) for j in a] == [
        sorted(j.constituents) for j in b
    ]


def test_hepmc_reader_gives_the_same_objects(tmp_path, ev):
    pyhepmc = pytest.importorskip("pyhepmc")
    rec = pythia_record()
    e = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
    parts = []
    for k in range(len(rec)):
        st = 1 if rec.final[k] else 4 if rec.status[k] == -12 else 2
        parts.append(
            pyhepmc.GenParticle(
                (rec.px[k], rec.py[k], rec.pz[k], rec.e[k]), rec.pid[k], st
            )
        )
    for k in range(
        1, len(rec)
    ):  # the system line (0) is Pythia's own; HepMC has none
        e.add_particle(parts[k])
    groups = {}
    for k in range(1, len(rec)):
        ps = tuple(p for p in rec.parents[k] if p > 0)
        if ps:
            groups.setdefault(ps, []).append(k)
    for ps, kids in groups.items():
        v = pyhepmc.GenVertex()
        for p in ps:
            v.add_particle_in(parts[p])
        for c in kids:
            v.add_particle_out(parts[c])
        e.add_vertex(v)
    path = tmp_path / "ev.hepmc"
    with pyhepmc.open(str(path), "w") as f:
        f.write(e)
    h = next(truth.events(path, jet_backend="builtin", jet_ptmin=5.0))
    assert [round(m.pt, 6) for m in h.muons] == [
        round(m.pt, 6) for m in ev.muons
    ]
    assert [round(x.pt, 6) for x in h.electrons] == [
        round(x.pt, 6) for x in ev.electrons
    ]
    assert sorted(t.decay for t in h.taus) == sorted(t.decay for t in ev.taus)
    assert h.met.pt == pytest.approx(ev.met.pt)
    assert [round(j.pt, 6) for j in h.jets] == [
        round(j.pt, 6) for j in ev.jets
    ]
    assert [j.b for j in h.jets] == [j.b for j in ev.jets]


LHE = """<LesHouchesEvents version="3.0">
<init>
2212 2212 6500 6500 0 0 247000 247000 -4 1
0.36 0.001 0.36 1
</init>
<event>
 6 1 +3.6e-01 9.1e+01 7.5e-03 1.1e-01
 2 -1 0 0 501 0 +0.0e+00 +0.0e+00 +3.0e+02 3.0e+02 0.0e+00 0.0e+00 -1.0e+00
 -1 -1 0 0 0 501 +0.0e+00 +0.0e+00 -3.0e+02 3.0e+02 0.0e+00 0.0e+00 1.0e+00
 24 2 1 2 0 0 +1.0e+01 +0.0e+00 +0.0e+00 8.1e+01 8.04e+01 0.0e+00 0.0e+00
 -15 1 3 3 0 0 +3.0e+01 +1.0e+01 +5.0e+00 3.2e+01 1.777e+00 0.0e+00 1.0e+00
 16 1 3 3 0 0 -2.0e+01 -1.0e+01 -5.0e+00 2.3e+01 0.0e+00 0.0e+00 -1.0e+00
 21 1 1 2 501 501 +4.0e+01 +0.0e+00 +1.0e+01 4.1e+01 0.0e+00 0.0e+00 1.0e+00
</event>
</LesHouchesEvents>
"""


def test_lhe_is_parton_level(tmp_path):
    path = tmp_path / "ev.lhe"
    path.write_text(LHE)
    e = next(truth.events(path))
    assert len(e.taus) == 1 and e.taus[0].decay is None
    assert [j.pid for j in e.jets] == [21]
    assert e.met.pt == pytest.approx(math.hypot(20, 10))


def _lhe_partons(partons):
    """An LHE event with the given final-state partons (pid, pt, eta, phi)."""
    lines = []
    for pid, pt, eta, phi in partons:
        px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
        e = math.sqrt(px * px + py * py + pz * pz)
        lines.append(f" {pid} 1 1 2 0 0 {px:+.8e} {py:+.8e} {pz:+.8e} {e:.8e} 0 0 1")
    return (
        '<LesHouchesEvents version="3.0">\n<init>\n'
        "2212 2212 4000 4000 0 0 247000 247000 -4 1\n1.0 0.001 1.0 1\n</init>\n"
        f"<event>\n {len(lines) + 2} 1 +1.0e+00 9.1e+01 7.5e-03 1.1e-01\n"
        " 2 -1 0 0 501 0 0 0 +3e2 3e2 0 0 -1\n"
        " -1 -1 0 0 0 501 0 0 -3e2 3e2 0 0 1\n"
        + "\n".join(lines)
        + "\n</event>\n</LesHouchesEvents>\n"
    )


@pytest.mark.parametrize("backend", ["builtin", "auto"])
def test_lhe_partons_are_clustered_with_R(tmp_path, backend):
    # a boosted W -> u dbar (dR = 0.3 between the quarks) and a recoiling b
    path = tmp_path / "ev.lhe"
    path.write_text(
        _lhe_partons(
            [(2, 200.0, 0.0, 0.0), (-1, 150.0, 0.3, 0.0), (5, 300.0, 0.2, 3.0)]
        )
    )
    wide = next(truth.events(path, R=0.5, jet_backend=backend))
    assert len(wide.jets) == 2
    w = [j for j in wide.jets if not j.b]
    assert len(w) == 1 and len(w[0].constituents) == 2
    assert w[0].pt == pytest.approx(200 + 150 * math.cos(0), rel=0.01)
    assert w[0].m > 40
    assert sum(j.b for j in wide.jets) == 1
    narrow = next(truth.events(path, R=0.2, jet_backend=backend))
    assert len(narrow.jets) == 3
    assert sorted(abs(j.pid) for j in narrow.jets) == [1, 2, 5]


def _table(path, obj, quantity, values, edges=((0, 1e9),), axes=("pt",)):
    path.write_text(
        json.dumps(
            {
                "object": obj,
                "quantity": quantity,
                "axes": list(axes),
                "edges": [list(e) for e in edges],
                "values": values,
            }
        )
    )
    return path


def test_response_efficiency_threshold_and_seeded_smearing(tmp_path):
    zero = _table(tmp_path / "mu.json", "mu", "efficiency", [0.0])
    e_thr = _table(
        tmp_path / "e.json", "e", "efficiency", [1.0], edges=((38, 1e9),)
    )
    res = _table(
        tmp_path / "eres.json", "e", "resolution", [0.1], edges=((0, 1e9),)
    )
    resp = truth.Response([zero, e_thr, res], seed=7)
    a = resp.apply(build(pythia_record(), jet_backend="builtin"))
    b = truth.Response([zero, e_thr, res], seed=7).apply(
        build(pythia_record(), jet_backend="builtin")
    )
    assert a.muons == []
    assert len(a.electrons) <= 2 and all(x.pt > 0 for x in a.electrons)
    assert [x.pt for x in a.electrons] == [x.pt for x in b.electrons]
    raw = build(pythia_record(), jet_backend="builtin")
    assert sum(1 for x in raw.electrons if x.pt >= 38) == len(a.electrons)


def test_tool_summarises_and_guards_its_sandbox(tmp_path):
    from tools.truth import TruthObjectsTool

    (tmp_path / "ev.lhe").write_text(LHE)
    tool = TruthObjectsTool(base_directory=str(tmp_path))
    out = json.loads(tool.execute(events_path="ev.lhe", n_events=10))
    assert (
        out["events"] == 1
        and out["multiplicity"]["taus"] == {1: 1}
        or out["multiplicity"]["taus"] == {"1": 1}
    )
    assert "escapes" in tool.execute(events_path="../outside.lhe")


def run_all_tests() -> bool:
    import pytest as _pytest

    return _pytest.main([__file__, "-q"]) == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
