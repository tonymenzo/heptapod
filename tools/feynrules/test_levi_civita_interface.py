"""
# test_levi_civita_interface.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The Levi-Civita tensor at the FeynRules -> UFO / FeynArts interface.

An Eps in a LagrangianToFeynRules spec has eps^{0123} = +1 (Tr[g^a g^b g^c
g^d g5] = -4 i eps^{abcd}, g5 = i g0 g1 g2 g3). FeynRules and the UFO have
eps^{0123} = -1, FeynCalc with $LeviCivitaSign = -1 has +1. The test model
is CP-odd both ways, a pseudoscalar Yukawa and S F Ftilde, with CP-even
counterparts:

    L = -yS S fbar f - i yP S fbar g5 f - (gE/4) S F.F
        - (gT/8) S eps^{mu nu rho sigma} F_{mu nu} F_{rho sigma},

and the observable is |M|^2 of S -> f fbar gamma at one phase-space point.
The yP x gT interference pairs the Lagrangian's eps with the one a g5 trace
makes, so its sign is physical; with three independent momenta no single
eps survives, and |M|^2 is a number in any convention. MadGraph (from the
UFO), FeynCalc (from the FeynArts model) and a hand calculation with
explicit Dirac matrices must agree on it. The hand calculation runs always;
the rest needs FeynRules and Mathematica (feynrules_path,
wolframscript_path), MadGraph (mg5_path) and gfortran, and skips without
them.
"""

import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.feynrules.lagrangian_to_feynrules import lagrangian_to_feynrules, site_eps_to_feynrules

EE = 0.30282212
COUPLINGS = {"yS": 0.7, "yP": 0.4, "gE": 0.001, "gT": 0.001}
MS, MF = 125.0, 20.0
SPEC = {"name": "EPSCP", "gauge": "qed",
        "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass": "MSz", "mass_value": MS},
                   {"name": "Fl", "spin": "1/2", "charge": -1, "mass": "MFl", "mass_value": MF}],
        "parameters": dict(COUPLINGS),
        "interactions": ["-yS Sz Flbar.Fl", "-I yP Sz Flbar.Ga[5].Fl",
                         "-gE/4 Sz FS[A, mu, nu] FS[A, mu, nu]",
                         "-gT/8 Sz Eps[mu, nu, rho, sig] FS[A, mu, nu] FS[A, rho, sig]"]}
#: The coupling sets |M|^2 is evaluated for; the other couplings are zero.
SETS = {"all": ("yS", "yP", "gE", "gT"), "yP_gT": ("yP", "gT"), "yP": ("yP",), "gT": ("gT",),
        "yS_gE": ("yS", "gE"), "yS": ("yS",), "gE": ("gE",)}


# ── the hand calculation ─────────────────────────────────────────────────

G_MET = np.diag([1.0, -1.0, -1.0, -1.0])
_I2, _Z2 = np.eye(2), np.zeros((2, 2))
_SIG = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
GAMMA = ([np.block([[_I2, _Z2], [_Z2, -_I2]]).astype(complex)]
         + [np.block([[_Z2, s], [-s, _Z2]]).astype(complex) for s in _SIG])
GAMMA5 = 1j * GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]
ONE = np.eye(4)


def eps_upper(eta):
    """eps^{mu nu rho sigma} with eps^{0123} = eta."""
    e = np.zeros((4,) * 4)
    for p in itertools.permutations(range(4)):
        e[p] = eta * np.linalg.det(np.eye(4)[list(p)])
    return e


def slash(p):
    pl = G_MET @ p
    return sum(GAMMA[m] * pl[m] for m in range(4))


def phase_space_point():
    """S at rest -> f(p1) fbar(p2) gamma(k), a fixed non-planar configuration."""
    k = 30.0 * np.array([1, np.sin(0.7) * np.cos(0.3), np.sin(0.7) * np.sin(0.3), np.cos(0.7)])
    r = np.array([MS, 0, 0, 0]) - k
    mr = np.sqrt(r @ G_MET @ r)
    pm = np.sqrt(mr ** 2 / 4 - MF ** 2)
    n = np.array([np.sin(1.1) * np.cos(2.0), np.sin(1.1) * np.sin(2.0), np.cos(1.1)])
    beta = r[1:] / r[0]
    b2 = beta @ beta
    gam = 1 / np.sqrt(1 - b2)

    def boost(p):
        bp = beta @ p[1:]
        return np.r_[gam * (p[0] + bp), p[1:] + ((gam - 1) * bp / b2 + gam * p[0]) * beta]
    return boost(np.r_[mr / 2, pm * n]), boost(np.r_[mr / 2, -pm * n]), k


def amplitude_matrix(pol, p1, p2, k, c, eta):
    """The Dirac matrix between ubar(p1) and v(p2) for photon polarisation
    pol (upper index, the conjugate of the outgoing photon's): the photon
    off each fermion leg (Yukawa vertex yS + i yP g5) and S -> gamma gamma*
    -> gamma f fbar (vertex gE[(k.q) e - (e.q) k] + gT eps(k, e, q, .)),
    with e Q = -e and FeynRules' D = d - i e Q A."""
    eq = -EE
    lo = lambda v: G_MET @ v  # noqa: E731
    d1 = (p1 + k) @ G_MET @ (p1 + k) - MF ** 2
    d2 = (p2 + k) @ G_MET @ (p2 + k) - MF ** 2
    yuk = c.get("yS", 0) * ONE + 1j * c.get("yP", 0) * GAMMA5
    m_a = eq * slash(pol) @ (slash(p1 + k) + MF * ONE) @ yuk / d1
    m_b = eq * yuk @ (-slash(p2 + k) + MF * ONE) @ slash(pol) / d2
    q = p1 + p2
    v = (c.get("gE", 0) * ((k @ G_MET @ q) * pol - (pol @ G_MET @ q) * k)
         + c.get("gT", 0) * np.einsum("mnrs,m,n,r->s", eps_upper(eta), lo(k), lo(pol), lo(q)))
    return m_a + m_b + eq / (q @ G_MET @ q) * slash(v)


def msq_hand(c, eta=1.0):
    """sum over spins and polarisations of |M|^2, by traces and -g."""
    p1, p2, k = phase_space_point()
    mats = [amplitude_matrix(np.eye(4)[mu].astype(complex), p1, p2, k, c, eta) for mu in range(4)]
    tot = 0.0
    for mu in range(4):
        a, b = mats[mu], mats[mu]
        bbar = GAMMA[0] @ b.conj().T @ GAMMA[0]
        tot += -G_MET[mu, mu] * np.trace((slash(p1) + MF * ONE) @ a @ (slash(p2) - MF * ONE) @ bbar)
    assert abs(tot.imag) < 1e-12 * abs(tot.real)
    return tot.real


def msq_helicities(c, eta=1.0):
    """The same, from explicit spinors and the two physical polarisations."""
    p1, p2, k = phase_space_point()

    def spinor(p, s, kind):
        chi = np.eye(2)[s]
        sp = sum(_SIG[i] * p[i + 1] for i in range(3)) @ chi / (p[0] + MF)
        return np.sqrt(p[0] + MF) * (np.r_[chi, sp] if kind == "u" else np.r_[sp, chi])
    kh = k[1:] / k[0]
    a = np.cross(kh, [0.0, 0.0, 1.0])
    a /= np.linalg.norm(a)
    pols = [np.r_[0.0, a], np.r_[0.0, np.cross(kh, a)]]
    tot = 0.0
    for pol in pols:
        x = amplitude_matrix(pol.astype(complex), p1, p2, k, c, eta)
        for s1, s2 in itertools.product(range(2), repeat=2):
            tot += abs(spinor(p1, s1, "u").conj() @ GAMMA[0] @ x @ spinor(p2, s2, "v")) ** 2
    return tot


def interference(values, a, b):
    """|M(a, b)|^2 - |M(a)|^2 - |M(b)|^2 from a SETS-keyed table."""
    return values[f"{a}_{b}"] - values[a] - values[b]


def hand_table(eta=1.0):
    return {name: msq_hand({c: COUPLINGS[c] for c in cs}, eta) for name, cs in SETS.items()}


# ── always run ───────────────────────────────────────────────────────────

def test_spec_eps_is_written_negated():
    """A spec's four-index Eps reaches the .fr as (-Eps[...]), with a note;
    a two-index Eps (SU(2)) and a longer name are left alone."""
    out = lagrangian_to_feynrules(SPEC)
    assert "(-gT/8 Sz (-Eps[mu, nu, rho, sig]) FS[A, mu, nu] FS[A, rho, sig])" in out["fr"]
    assert any("eps^{0123} = +1" in n for n in out["notes"])
    assert site_eps_to_feynrules("Eps[ii, jj] Phi[ii]") == ("Eps[ii, jj] Phi[ii]", 0)
    assert site_eps_to_feynrules("myEps[a, b, c, d]") == ("myEps[a, b, c, d]", 0)
    assert site_eps_to_feynrules("Eps[a, b, c, FV[p, d]]^2") == ("(-Eps[a, b, c, FV[p, d]])^2", 1)


def test_hand_calculation_is_consistent():
    """Gauge invariant diagram set by diagram set, traces equal to explicit
    helicity sums, and the eps-dependence where it belongs: only the
    yP x gT interference changes sign with eps^{0123}; the CP-even
    interference does not, and the CP-mixed ones vanish (three momenta)."""
    p1, p2, k = phase_space_point()
    for c in ({"yS": 0.7}, {"yP": 0.4}, {"gE": 1e-3}, {"gT": 1e-3}):
        ward = amplitude_matrix(k.astype(complex), p1, p2, k, c, 1.0)
        assert np.abs((slash(p1) + MF * ONE) @ ward @ (slash(p2) - MF * ONE)).max() < 1e-12
    full = dict(COUPLINGS)
    assert msq_hand(full) == pytest.approx(msq_helicities(full), rel=1e-12)
    plus, minus = hand_table(1.0), hand_table(-1.0)
    ipt = interference(plus, "yP", "gT")
    assert ipt > 0 and interference(minus, "yP", "gT") == pytest.approx(-ipt, rel=1e-12)
    assert interference(plus, "yS", "gE") == pytest.approx(interference(minus, "yS", "gE"), rel=1e-12)
    for a, b in (("yS", "gT"), ("yP", "gE")):
        c = {a: COUPLINGS[a], b: COUPLINGS[b]}
        mixed = msq_hand(c) - msq_hand({a: COUPLINGS[a]}) - msq_hand({b: COUPLINGS[b]})
        assert abs(mixed) < 1e-12 * plus["all"]


# ── the UFO and the FeynArts model of the spec ───────────────────────────

def _configured(*keys):
    from config_resolve import resolve_path
    vals = [resolve_path(k) for k in keys]
    if not all(vals):
        pytest.skip(f"{', '.join(keys)} not configured")
    return vals


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    fr, ws = _configured("feynrules_path", "wolframscript_path")
    if not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path has no FeynRules.m")
    from tools.feynrules import FeynRulesToUFOTool, WriteFeynArtsModel
    work = tmp_path_factory.mktemp("levi_civita")
    env = dict(base_directory=str(work), feynrules_path=fr, wolframscript_path=ws)
    fa = json.loads(WriteFeynArtsModel(lagrangian_spec=SPEC, name="EPSCP", **env)._run())
    ufo = json.loads(FeynRulesToUFOTool(lagrangian_spec=SPEC, output_dir="EPSCP_UFO", **env)._run())
    assert fa.get("status") == "ok", fa
    assert ufo.get("ok"), ufo
    return {"work": work, "fa": fa, "ufo_dir": ufo["output_dir"], "wolframscript": ws}


def test_feynarts_manifest_states_the_conversion(models):
    lc = models["fa"]["manifest"].get("levi_civita")
    assert lc and lc["lorentz_eps"] >= 1 and "-Eps" in lc["convention"]


_DRIVER = """      PROGRAM MSQPOINT
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      REAL*8 P(0:3,NEXTERNAL), ANS
      CHARACTER*512 CARD
      INTEGER I, J
      READ(*,'(A)') CARD
      CALL SETPARA(TRIM(CARD))
      READ(*,*) ((P(J,I), J=0,3), I=1,NEXTERNAL)
      CALL SMATRIX(P,ANS)
      WRITE(*,'(A,ES24.16)') 'MSQ ', ANS
      END
"""


def _madgraph_table(mg5, ufo_dir, work):
    out = work / "mg5_sa"
    script = work / "epscp.mg5"
    script.write_text("set automatic_html_opening False\n"
                      f"import model {ufo_dir}\n"
                      "generate Sz > Fl- Fl+ a\n"
                      f"output standalone {out} -f\n")
    subprocess.run([os.path.join(mg5, "bin", "mg5_aMC"), str(script)], cwd=work, check=True,
                   capture_output=True, text=True, timeout=900)
    sub = next(p for p in (out / "SubProcesses").iterdir() if p.name.startswith("P"))
    subprocess.run(["make", "check"], cwd=sub, check=True, capture_output=True, text=True, timeout=900)
    (sub / "msq_point.f").write_text(_DRIVER)
    subprocess.run(["gfortran", "-w", "-ffixed-line-length-132", "-c", "msq_point.f"], cwd=sub, check=True)
    subprocess.run(["gfortran", "-o", "msq_point", "matrix.o", "msq_point.o", "-L../../lib",
                    "-ldhelas", "-lmodel"], cwd=sub, check=True)
    base = (out / "Cards" / "param_card.dat").read_text()
    # The card's own values carry 7 digits; every parameter used is rewritten with
    # 13 (MadGraph's card reader keeps 20 characters of a value).
    values = {"ee": EE, "MSz": MS, "MFl": MF}
    p1, p2, k = phase_space_point()
    moms = " ".join(f"{x:.17e}" for x in np.r_[np.array([MS, 0, 0, 0]), p1, p2, k])
    table = {}
    for name, cs in SETS.items():
        card = base
        for par, val in {**values, **{c: (COUPLINGS[c] if c in cs else 0.0) for c in COUPLINGS}}.items():
            card, n = re.subn(rf"(?m)^(\s+\d+\s+)\S+(\s+#\s*{par}\s*$)", rf"\g<1>{val:.12e}\g<2>", card)
            assert n == 1, (par, n)
        path = sub / f"card_{name}.dat"
        path.write_text(card)
        res = subprocess.run([str(sub / "msq_point")], input=f"{path}\n{moms}\n", cwd=sub,
                             capture_output=True, text=True, check=True, timeout=60)
        table[name] = float(re.search(r"MSQ\s+(\S+)", res.stdout).group(1))
    return table


def test_madgraph_from_the_ufo_agrees_with_the_hand_calculation(models):
    """MadGraph on the UFO of the spec: |M|^2 of every coupling set at the
    point, so the yP x gT interference too, as the hand calculation at
    eps^{0123} = +1 gives it."""
    (mg5,) = _configured("mg5_path")
    if not shutil.which("gfortran") or not shutil.which("make"):
        pytest.skip("gfortran and make are needed for MadGraph's standalone output")
    mg = _madgraph_table(mg5, models["ufo_dir"], models["work"])
    hand = hand_table(1.0)
    for name in SETS:
        assert mg[name] == pytest.approx(hand[name], rel=1e-9), name
    assert interference(mg, "yP", "gT") == pytest.approx(interference(hand, "yP", "gT"), rel=1e-9)
    assert interference(mg, "yP", "gT") * interference(hand_table(-1.0), "yP", "gT") < 0


def _feyncalc_table(fa, wolframscript, work):
    by_name = {f["name"]: f["field"] for f in fa["manifest"]["fields"]}
    s, f, a = by_name["Sz"], by_name["Fl"], by_name["A"]
    p1, p2, k = phase_space_point()
    d = lambda x, y: float(x @ G_MET @ y)  # noqa: E731
    model = os.path.join(fa["model"]["feyncalc_dir"], fa["model"]["name"])
    rules = {n: "{" + ", ".join(f"{c} -> {COUPLINGS[c] if c in cs else 0}" for c in COUPLINGS) + "}"
             for n, cs in SETS.items()}
    prog = f'''$FeynCalcStartupMessages = False; $FAPatch = False; $LoadAddOns = {{"FeynArts"}};
Needs["FeynCalc`"]; FeynArts`$FAVerbose = 0;
$LeviCivitaSign = -1;
ins = InsertFields[CreateTopologies[0, 1 -> 3], {{{s}}} -> {{{f}, -{f}, {a}}},
  Model -> "{model}", GenericModel -> "{model}", InsertionLevel -> {{Classes}}];
amp = FCFAConvert[CreateFeynAmp[ins], IncomingMomenta -> {{P}}, OutgoingMomenta -> {{p1, p2, k}},
  LorentzIndexNames -> {{mu}}, ChangeDimension -> 4, List -> False, SMP -> True, DropSumOver -> True,
  UndoChiralSplittings -> True];
amp = FCReplaceMomenta[amp, {{P -> p1 + p2 + k}}];
FCClearScalarProducts[]; SP[p1, p1] = MFl^2; SP[p2, p2] = MFl^2; SP[k, k] = 0;
sq = (amp ComplexConjugate[amp]) // FermionSpinSum // DiracSimplify // DoPolarizationSums[#, k, 0] & //
  Contract // EpsEvaluate // ExpandScalarProduct // FeynAmpDenominatorExplicit // ExpandScalarProduct // FCE;
Print["EPSFREE|", FreeQ[sq, LC | Eps]];
pt = {{SP[p1, p2] -> {d(p1, p2)!r}, SP[k, p1] -> {d(k, p1)!r}, SP[k, p2] -> {d(k, p2)!r},
  MFl -> {MF!r}, ee -> {EE!r}, SMP["e"] -> {EE!r}}};
''' + "\n".join(f'Print["MSQ|{n}|", ToString[CForm[N[sq /. pt /. {r}, 20]]]];' for n, r in rules.items())
    path = work / "epscp_tree.wl"
    path.write_text(prog)
    res = subprocess.run([wolframscript, "-file", str(path)], capture_output=True, text=True, timeout=900)
    assert "EPSFREE|True" in res.stdout, res.stdout[-2000:]
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"MSQ\|(\w+)\|(\S+)", res.stdout)}


def test_feyncalc_from_the_feynarts_model_agrees_with_the_hand_calculation(models):
    """FeynCalc ($LeviCivitaSign = -1) on the FeynArts model of the same
    spec: the same |M|^2 for every coupling set, so the same sign of the
    yP x gT interference as MadGraph and the hand calculation."""
    fc = _feyncalc_table(models["fa"], models["wolframscript"], models["work"])
    hand = hand_table(1.0)
    assert set(fc) == set(SETS), fc
    for name in SETS:
        assert fc[name] == pytest.approx(hand[name], rel=1e-10), name
    assert interference(fc, "yP", "gT") == pytest.approx(interference(hand, "yP", "gT"), rel=1e-10)
