"""
# test_oneloop.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The oneloop bundle end to end -- FeynArts, FeynCalc, Package-X, LoopTools --
against textbook and literature results. Needs Mathematica with FeynCalc,
packagex_path and looptools_path (the toy-model test also FeynRules). Runs
serially; about two minutes.

References:
  [PS]      M.E. Peskin, D.V. Schroeder, An Introduction to QFT, eq. (7.90):
            the one-loop vacuum polarisation Pi_2(q^2).
  [Sch]     J. Schwinger, Phys. Rev. 73 (1948) 416: a = alpha/(2 pi).
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1, hep-ph/0503172 (H -> gamma gamma:
            A_1/2, A_1, f(tau)); Phys. Rept. 459 (2008) 1, hep-ph/0503173 (A_0).
"""

import json
import math
from pathlib import Path

import mpmath as mp
import pytest
import sympy as sp

from tools.oneloop.pvexpr import PVExpr, Delta, evaluate_closed_form, from_mathematica, substitute

FIXTURES = Path(__file__).parent / "fixtures"


def f_dj(tau):
    """Djouadi's f(tau), tau = M^2/(4 m^2)."""
    if tau <= 1:
        return complex(math.asin(math.sqrt(tau)) ** 2)
    b = math.sqrt(1 - 1 / tau)
    return -0.25 * (math.log((1 + b) / (1 - b)) - 1j * math.pi) ** 2


A_HALF = lambda t: 2 * (t + (t - 1) * f_dj(t)) / t ** 2               # noqa: E731
A_ONE = lambda t: -(2 * t * t + 3 * t + 3 * (2 * t - 1) * f_dj(t)) / t ** 2  # noqa: E731
A_ZERO = lambda t: -(t - f_dj(t)) / t ** 2                            # noqa: E731


@pytest.fixture(scope="module")
def env(packagex, looptools, looptools_prefix, tmp_path_factory):
    ws, px = packagex
    return {"base": str(tmp_path_factory.mktemp("oneloop")), "ws": ws, "px": px,
            "lt": looptools, "lt_prefix": looptools_prefix}


def call(tool, env, **kw):
    out = tool(base_directory=env["base"], wolframscript_path=env["ws"], **kw)._run()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        raise AssertionError(out) from None


def amplitude(env, **kw):
    from tools.oneloop import OneLoopAmplitude
    out = call(OneLoopAmplitude, env, **kw)
    assert out["status"] == "ok", out
    return out


def project(env, amp, preset, params, **kw):
    from tools.oneloop import ProjectFormFactors
    out = call(ProjectFormFactors, env, amplitude=amp["files"]["pvexpr"], preset=preset, params=params, **kw)
    assert out["status"] == "ok", out
    return out


# ── QED vacuum polarisation ──────────────────────────────────────────────

QED_ONLY = ["S[_]", "V[2|3]", "U[_]", "F[1]", "F[2, {2|3}]", "F[3|4]"]


@pytest.fixture(scope="module")
def vacuum_polarisation(env):
    amp = amplitude(env, model="SM", process="V[1] -> V[1]", incoming_momenta=["p"],
                    outgoing_momenta=["p"], invariants={"p.p": "pp"}, exclude_particles=QED_ONLY,
                    name="vp")
    return amp, project(env, amp, "vector_self_energy", {"p": "p", "mu": "mu", "nu": "nu"},
                        derivative="pp")


def test_vacuum_polarisation_pole(vacuum_polarisation):
    """[PS] Pi^{mu nu} = (q^2 g - q q) Pi_2, Pi_2's pole -(alpha/3 pi) Delta:
    Pi_T has the UV pole -e^2 q^2/(12 pi^2), Pi_L none (transversality)."""
    amp, ff = vacuum_polarisation
    e, pp = sp.symbols("e pp")
    assert sp.simplify(sp.sympify(ff["form_factors"]["piT"]["uv_pole"]) + e ** 2 * pp / (12 * sp.pi ** 2)) == 0
    assert ff["form_factors"]["piL"]["uv_pole"] == "0"
    assert amp["classes"] == {"bubble": 1}


@pytest.mark.parametrize("q2", [0.3, 5.0])
def test_vacuum_polarisation_finite_part(vacuum_polarisation, env, q2):
    """[PS] eq. (7.90) in MS-bar: Pi_T(q^2) = q^2 Pi_2 = (2 alpha q^2/pi) int x(1-x)
    log((m^2 - x(1-x) q^2 - i0)/mu^2), below and above the e+e- threshold
    (m = 0.5 in units of mu)."""
    _, ff = vacuum_polarisation
    pv = PVExpr.read(ff["form_factors"]["piT"]["file"])
    e, m = 0.3, 0.5
    val = env["lt"].evaluate(pv, {"e": e, "me": m, "pp": q2}).finite
    alpha = e * e / (4 * math.pi)

    def g(x):
        z = m * m - x * (1 - x) * q2
        return x * (1 - x) * (mp.log(abs(z)) - (1j * mp.pi if z < 0 else 0))
    pts = [0, 1] if q2 < 4 * m * m else sorted([0, 1, (1 - math.sqrt(1 - 4 * m * m / q2)) / 2,
                                                (1 + math.sqrt(1 - 4 * m * m / q2)) / 2])
    ref = 2 * alpha * q2 / math.pi * complex(mp.quad(g, pts))
    assert abs(val - ref) < 1e-10 * abs(ref)


def test_vacuum_polarisation_slope(vacuum_polarisation, env):
    """[PS] Pi_T'(0) = Pi_2(0) = (alpha/3 pi) log(m^2/mu^2) in MS-bar (DB0 at zero momentum)."""
    _, ff = vacuum_polarisation
    pv = PVExpr.read(ff["form_factors"]["piT_prime"]["file"])
    e, m = 0.3, 0.5
    val = env["lt"].evaluate(substitute(pv, {"pp": 0}), {"e": e, "me": m}).finite
    assert abs(val - e * e / (12 * math.pi ** 2) * math.log(m * m)) < 1e-12


# ── the Schwinger term ───────────────────────────────────────────────────

def test_schwinger_term(env):
    """[Sch] the electron's F2(0) = alpha/(2 pi), from FeynArts' SM restricted to QED,
    the dipole projector normalised by the tree vertex, in closed form
    (Package-X), exactly. (At q^2 = 0 the Gram determinant of the vertex
    vanishes and LoopTools cannot evaluate the tensor coefficients; with a
    massless photon in the loop the Feynman-parameter integral cannot stand
    in either (Delta vanishes at a corner), so the tool says so and points
    to the analytic mode, also checked here.)"""
    amp = amplitude(env, model="SM", process="F[2, {1}] -> F[2, {1}], V[1]", incoming_momenta=["p1"],
                    outgoing_momenta=["p2", "k"], indices=["mu"], exclude_particles=QED_ONLY,
                    invariants={"p1.p1": "me^2", "p2.p2": "me^2", "p1.p2": "me^2"}, name="schwinger")
    assert amp["tree_level"] and amp["classes"] == {"triangle": 1}
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "p2", "mu": "mu", "mass": "me"})
    from tools.oneloop import EvaluateOneLoop
    cf = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2"]["file"], packagex_path=env["px"])
    full = json.loads(Path(cf["file"]).read_text())
    assert sp.simplify(sp.sympify(full["closed_form"]["sympy"]) - sp.Symbol("e") ** 2 / (8 * sp.pi ** 2)) == 0
    g5 = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2g5"]["file"], packagex_path=env["px"])
    assert sp.simplify(sp.sympify(json.loads(Path(g5["file"]).read_text())["closed_form"]["sympy"])) == 0
    num = EvaluateOneLoop(base_directory=env["base"], pvexpr_file=ff["form_factors"]["F2"]["file"],
                          mode="numeric", points=[{"e": 0.3, "me": 0.5}], looptools_path=env["lt_prefix"])._run()
    assert "Gram determinant" in num and "analytic" in num


# ── h -> gamma gamma in the SM ───────────────────────────────────────────

HGG_INV = {"p.p": "mH^2", "p.k1": "mH^2/2", "k1.k1": "0"}
SM_POINT = {"e": 0.31345, "sinW": 0.48, "mW": 80.4, "mt": 172.5}


@pytest.fixture(scope="module")
def hgg(env):
    amp = amplitude(env, model="SM", process="S[1] -> V[1], V[1]", incoming_momenta=["p"],
                    outgoing_momenta=["k1", "k2"], invariants=HGG_INV, name="hgg",
                    exclude_particles=["F[1]", "F[2]", "F[3, {1|2}]", "F[4]"])
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "p - k1", "mu": "mu", "nu": "nu"})
    return amp, ff


@pytest.mark.parametrize("mH", [125.0, 400.0])
def test_h_to_gamma_gamma_against_djouadi(hgg, env, mH):
    """[Djouadi] A = (alpha/2 pi v) [Nc Qt^2 A_1/2(tau_t) + A_1(tau_W)], v = 2 mW sinW/e,
    full mt and mW dependence (top, W, Goldstones, ghosts in Feynman gauge),
    below and above the top threshold (mH = 400 > 2 mt). The sign is the
    amplitude's overall phase, which FeynArts' conventions fix to -1 here; the
    ratio of the W to the top loop, the physical sign, is checked by the
    agreement of the sum."""
    _, ff = hgg
    pv = PVExpr.read(ff["form_factors"]["A"]["file"])
    v = env["lt"].evaluate(pv, dict(SM_POINT, mH=mH)).finite
    e, sw, mW, mt = SM_POINT["e"], SM_POINT["sinW"], SM_POINT["mW"], SM_POINT["mt"]
    vev = 2 * mW * sw / e
    ref = e * e / (8 * math.pi ** 2 * vev) * (3 * (4 / 9) * A_HALF(mH ** 2 / (4 * mt ** 2)) + A_ONE(mH ** 2 / (4 * mW ** 2)))
    assert abs(v + ref) < 1e-12 * abs(ref)


def test_h_to_gamma_gamma_checks(hgg, env):
    """UV finite; the Ward identity k1_mu M^{mu nu} = 0 up to k2^nu terms, before
    projection; Package-X's closed form against LoopTools below and above
    threshold; mu independence of the projected amplitude."""
    from tools.oneloop import CheckOneLoop
    amp, ff = hgg
    pts = [dict(SM_POINT, mH=125.0), dict(SM_POINT, mH=400.0)]
    chk = call(CheckOneLoop, env, amplitude=amp["files"]["pvexpr"], checks=["uv_finite", "ward", "gauge_independence"],
               points=pts, looptools_path=env["lt_prefix"],
               ward={"index": "mu", "momentum": "k1", "replace": {"p": "k1 + k2"}, "drop": [["k2", "nu"]],
                     "invariants": {"k1.k2": "mH^2/2", "k2.k2": "0"}})["checks"]
    assert chk["uv_finite"]["verdict"] == "ok"
    assert chk["ward"]["verdict"] == "ok", chk["ward"]
    assert chk["gauge_independence"]["verdict"] == "not_applicable"
    chk = call(CheckOneLoop, env, amplitude=ff["form_factors"]["A"]["file"],
               checks=["analytic_vs_numeric", "mu_independence"], points=pts,
               packagex_path=env["px"], looptools_path=env["lt_prefix"])["checks"]
    assert chk["analytic_vs_numeric"]["verdict"] == "ok", chk
    assert chk["mu_independence"]["verdict"] == "ok", chk


def test_a_broken_ward_identity_is_caught(hgg, env):
    """Dropping the wrong gauge term (k1 on nu) leaves a non-vanishing remainder."""
    from tools.oneloop import CheckOneLoop
    amp, _ = hgg
    chk = call(CheckOneLoop, env, amplitude=amp["files"]["pvexpr"], checks=["ward"],
               points=[dict(SM_POINT, mH=125.0)], looptools_path=env["lt_prefix"],
               ward={"index": "mu", "momentum": "k1", "replace": {"p": "k1 + k2"}, "drop": [],
                     "invariants": {"k1.k2": "mH^2/2", "k2.k2": "0"}})["checks"]
    assert chk["ward"]["verdict"] == "failed"


def test_uv_pole_is_reported_for_a_divergent_result(vacuum_polarisation, env):
    from tools.oneloop import CheckOneLoop
    _, ff = vacuum_polarisation
    chk = call(CheckOneLoop, env, amplitude=ff["form_factors"]["piT"]["file"], checks=["uv_finite"])["checks"]
    assert chk["uv_finite"]["verdict"] == "failed" and "pp" in chk["uv_finite"]["uv_pole"]


# ── a charged scalar in a toy model ──────────────────────────────────────

def test_toy_model_charged_scalar_and_fermion(env, tmp_path):
    """S coupled to a coloured fermion (yF, charge 2/3) and a charged scalar (muS):
    WriteFeynArtsModel -> OneLoopAmplitude -> projection. [Djouadi] with generic
    couplings: A = (alpha/2 pi) [3 (4/9) (yF/MFF) A_1/2 + (muS/(2 Mphi^2)) A_0], the
    charged-scalar loop A_0 and its relative sign to the fermion loop checked
    separately, below and above the fermion threshold."""
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                          model_path=str(FIXTURES / "SgamgamToy.fr"), lagrangian="LToy",
                                          load_sm=False, name="Toy")._run())
    assert model["status"] == "ok", model["lint"]
    inv = {"p.p": "MSS^2", "p.k1": "MSS^2/2", "k1.k1": "0"}
    amp = amplitude(env, model=model["manifest_file"], process="S0 > a a", incoming_momenta=["p"],
                    outgoing_momenta=["k1", "k2"], invariants=inv, name="toy")
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "p - k1", "mu": "mu", "nu": "nu"})
    pv = PVExpr.read(ff["form_factors"]["A"]["file"])
    e, y, mu, mF, mphi = 0.30282212, 0.8, 300.0, 150.0, 200.0
    alpha = e * e / (4 * math.pi)
    for mS in (250.0, 350.0):
        pt = {"e": e, "yF": y, "muS": mu, "MFF": mF, "Mphi": mphi, "MSS": mS}
        a_f = env["lt"].evaluate(substitute(pv, {"muS": 0}), pt).finite
        a_s = env["lt"].evaluate(substitute(pv, {"yF": 0}), pt).finite
        ref_f = alpha / (2 * math.pi) * 3 * (4 / 9) * (y / mF) * A_HALF(mS ** 2 / (4 * mF ** 2))
        ref_s = alpha / (2 * math.pi) * (mu / (2 * mphi ** 2)) * A_ZERO(mS ** 2 / (4 * mphi ** 2))
        assert abs(a_s / a_f - ref_s / ref_f) < 1e-12 * abs(ref_s / ref_f)
        assert abs(abs(a_f) - abs(ref_f)) < 1e-12 * abs(ref_f)



def test_toy_model_template(env, tmp_path):
    """The oneloop skill's references/toy_model.fr, the template agents copy, goes
    through WriteFeynArtsModel with a clean lint and gives X -> gamma gamma as
    [Djouadi] with generic couplings: A = (alpha/2 pi) [(yE/ME) A_1/2 +
    3 (2/3)^2 (kap/(2 MSq^2)) A_0] (charge -1 uncoloured fermion, charge 2/3
    colour-triplet scalar). The pseudoscalar yP gives only A5, the eps-tensor
    form factor, |A5| = (alpha/2 pi)(yP/MLv) A^A_1/2 with A^A_1/2 = 2 f(tau)/tau
    [Djouadi II, hep-ph/0503173, eq. (2.31)]; widths add, |A|^2 + |A5|^2."""
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    template = Path(__file__).resolve().parents[3] / "skills" / "oneloop" / "references" / "toy_model.fr"
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                          model_path=str(template), lagrangian="LToy",
                                          load_sm=False, name="ToyTemplate")._run())
    assert model["status"] == "ok", model["lint"]
    assert model["lint"]["model"]["declared"] == ["A", "X", "Sq", "Lv", "lf"]
    inv = {"p.p": "MX^2", "p.k1": "MX^2/2", "k1.k1": "0"}
    amp = amplitude(env, model=model["manifest_file"], process="X0 > a a", incoming_momenta=["p"],
                    outgoing_momenta=["k1", "k2"], invariants=inv, name="toytemplate")
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "p - k1", "mu": "mu", "nu": "nu"})
    pv = PVExpr.read(ff["form_factors"]["A"]["file"])
    e, yE, kap, mE, mSq, mX = 0.30282212, 0.5, 100.0, 200.0, 400.0, 300.0
    alpha = e * e / (4 * math.pi)
    pt = {"e": e, "yE": yE, "yP": 0.0, "kap": kap, "MLv": mE, "MSq": mSq, "MX": mX}
    a_f = env["lt"].evaluate(substitute(pv, {"kap": 0}), pt).finite
    a_s = env["lt"].evaluate(substitute(pv, {"yE": 0}), pt).finite
    ref_f = alpha / (2 * math.pi) * (yE / mE) * A_HALF(mX ** 2 / (4 * mE ** 2))
    ref_s = alpha / (2 * math.pi) * 3 * (4 / 9) * (kap / (2 * mSq ** 2)) * A_ZERO(mX ** 2 / (4 * mSq ** 2))
    assert abs(a_s / a_f - ref_s / ref_f) < 1e-12 * abs(ref_s / ref_f)
    assert abs(abs(a_f) - abs(ref_f)) < 1e-12 * abs(ref_f)
    pv5 = PVExpr.read(ff["form_factors"]["A5"]["file"])
    tau = mX ** 2 / (4 * mE ** 2)
    a5 = env["lt"].evaluate(pv5, dict(pt, yP=0.2)).finite
    ref5 = alpha / (2 * math.pi) * (0.2 / mE) * 2 * f_dj(tau) / tau
    assert abs(abs(a5) - abs(ref5)) < 1e-10 * abs(ref5)
    assert abs(env["lt"].evaluate(pv5, dict(pt, yP=0.0)).finite) < 1e-14 * abs(ref5)
    assert abs(env["lt"].evaluate(pv, dict(pt, yP=0.2)).finite - a_f - a_s) < 1e-12 * abs(a_f)


TEMPLATES = ("toy_model.fr", "sm_addon_doublet.fr", "scalar_model.fr")


def test_model_templates_are_the_same_in_both_skills():
    root = Path(__file__).resolve().parents[3] / "skills"
    for name in TEMPLATES:
        assert (root / "oneloop" / "references" / name).read_text() == \
            (root / "martin" / "references" / name).read_text(), name


def _template_model(env, name, lagrangian, load_sm, label):
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    path = Path(__file__).resolve().parents[3] / "skills" / "oneloop" / "references" / name
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                          model_path=str(path), lagrangian=lagrangian, load_sm=load_sm,
                                          name=label)._run())
    assert model["status"] == "ok", model["lint"]
    return model


def test_scalar_template(env):
    """references/scalar_model.fr: no gauge group, a clean lint."""
    model = _template_model(env, "scalar_model.fr", "LScal", False, "ScalarTemplate")
    assert model["lint"]["model"]["declared"] == ["ph", "ch"]


def test_sm_addon_template(env):
    """references/sm_addon_doublet.fr, an inert doublet added to SM.fr: the
    Peskin-Takeuchi T from the W and Z self-energies at zero momentum,
    alpha T = Pi_WW(0)/MW^2 - Pi_ZZ(0)/MZ^2 (the tool's Pi: M^2 -> M^2 + Pi_T),
    equals [BHR] R. Barbieri, L.J. Hall, V.S. Rychkov, Phys. Rev. D 74 (2006)
    015007, hep-ph/0603188: T = [F(mHc,mH) + F(mHc,mA) - F(mH,mA)]/(16 pi^2 alpha v^2),
    F(x,y) = (x^2+y^2)/2 - x^2 y^2/(x^2-y^2) log(x^2/y^2). Zero momentum is set in
    the amplitude's invariants; substituting it afterwards is refused (1/p^2)."""
    from tools.oneloop import OneLoopAmplitude, ProjectFormFactors
    model = _template_model(env, "sm_addon_doublet.fr", "LSM + LPhi2", True, "InertTemplate")
    excl = ["S[1|2|3]", "F[_]", "V[_]", "U[_]"]
    pis = {}
    for proc, n in (("W+ > W+", "ww"), ("Z > Z", "zz")):
        amp = amplitude(env, model=model["manifest_file"], process=proc, invariants={"p1.p1": 0},
                        exclude_particles=excl, name="inert" + n)
        ff = project(env, amp, "vector_self_energy", {"p": "p1", "mu": "mu", "nu": "nu"})
        assert ff["form_factors"]["piT"]["uv_pole"] == "0"
        pis[n] = PVExpr.read(ff["form_factors"]["piT"]["file"])
    e, sw, mw = 0.31345, 0.4808, 80.379
    cw = math.sqrt(1 - sw ** 2)
    mz = mw / cw
    mhc, mh, ma = 300.0, 200.0, 250.0
    pt = {"e": e, "sw": sw, "cw": cw, "MHc": mhc, "MH0": mh, "MA0": ma}
    val = {n: env["lt"].evaluate(pv, {k: v for k, v in pt.items() if k in set(pv.free_symbols())}).finite
           for n, pv in pis.items()}
    alpha, v = e * e / (4 * math.pi), 2 * mw * sw / e
    t_tool = (val["ww"] / mw ** 2 - val["zz"] / mz ** 2) / alpha
    f = lambda x, y: (x * x + y * y) / 2 - x * x * y * y / (x * x - y * y) * math.log(x * x / (y * y))  # noqa: E731
    t_bhr = (f(mhc, mh) + f(mhc, ma) - f(mh, ma)) / (16 * math.pi ** 2 * alpha * v ** 2)
    assert abs(t_tool - t_bhr) < 1e-10 * abs(t_bhr)
    # the same at p^2 = pp, then pp -> 0 afterwards: refused, with the fix
    amp = amplitude(env, model=model["manifest_file"], process="W+ > W+", invariants={"p1.p1": "pp"},
                    exclude_particles=excl, name="inertwwpp")
    from tools.oneloop import ProjectFormFactors as P
    out = P(base_directory=env["base"], wolframscript_path=env["ws"], amplitude=amp["files"]["pvexpr"],
            preset="vector_self_energy", params={"p": "p1", "mu": "mu", "nu": "nu"}, substitute={"pp": 0})._run()
    assert "singular" in out and "invariants" in out, out

def test_misread_fr_is_refused_with_the_fix(env, tmp_path):
    """Two hand-written .fr files that FeynRules misreads silently (it
    falls back to SM.fr's fields). WriteFeynArtsModel refuses them before running
    Mathematica and says what to write instead."""
    from tools.feynrules import WriteFeynArtsModel
    bare = tmp_path / "bare.fr"
    bare.write_text('M$ModelName = "B";\nM$ClassesDescription = {\n  S == {ClassName -> S, SelfConjugate -> True, '
                    'Mass -> mS},\n  F == {ClassName -> F, SelfConjugate -> False, Mass -> mF}\n};\n'
                    'LInt = -y S (Phibar[F] . F);\n')
    declare = tmp_path / "declare.fr"
    declare.write_text('$ModelName = "D";\nDeclare[Particle] = {S[Type -> Scalar]};\n')
    for f, words in ((bare, "S[1] == {...}"), (declare, "not FeynRules syntax")):
        out = WriteFeynArtsModel(base_directory=str(tmp_path), model_path=str(f), lagrangian="LInt",
                                 wolframscript_path=env["ws"])._run()
        assert "Invalid FeynRules Model" in out and words in out and "toy_models.md" in out, out


# ── export ───────────────────────────────────────────────────────────────

def test_exports(hgg, env):
    from tools.oneloop import EvaluateOneLoop, ExportExpression
    _, ff = hgg
    cf = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["A"]["file"], packagex_path=env["px"])
    py = call(ExportExpression, env, source=cf["file"], target="python", function_name="amp_hgg",
              output="hgg_export.py")
    ns: dict = {}
    exec(Path(py["file"]).read_text(), ns)
    pt = dict(SM_POINT, mH=400.0)
    v = ns["amp_hgg"](**{k: pt[k] for k in ("e", "mH", "mW", "mt", "sinW")})
    ref = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["A"]["file"]), pt).finite
    assert abs(v - ref) < 1e-10 * abs(ref)
    fortran = call(ExportExpression, env, source=ff["form_factors"]["A"]["file"], target="fortran")
    assert "C0i(cc00" in fortran["code"]["text"] and "B0(" in fortran["code"]["text"]
    tex = call(ExportExpression, env, source=ff["form_factors"]["A"]["file"], target="latex")
    assert "C_{0}" in tex["code"]["text"] or "C0" in tex["code"]["text"]
    mma = call(ExportExpression, env, source=ff["form_factors"]["A"]["file"], target="mathematica")
    assert "PaVe[0, 0, {" in mma["code"]["text"]


def test_bad_process_is_explained(env):
    from tools.oneloop import OneLoopAmplitude
    out = OneLoopAmplitude(base_directory=env["base"], wolframscript_path=env["ws"], model="SM",
                           process="h > a a")._run()
    assert "unknown particle" in out and "FeynArts fields" in out


# ── a Delta F = 2 box at zero momentum ───────────────────────────────────

def test_box_matching_four_fermion(env):
    """Heavy Dirac F (colour triplet) and complex S (singlet) coupled to dq, sq:
    the zero-momentum boxes, projected onto the two pairings of
    (sbar gamma^mu P_L d)(sbar gamma_mu P_L d), give C = -c_A/2 with
    C = (lamd lams)^2/(128 pi^2 mS^2) G(mF^2/mS^2),
    G(x) = (1 + x)/(1 - x)^2 + 2 x log x/(1 - x)^3 -- G = 1 for a massless fermion
    is the scalar-leptoquark box (I. Dorsner et al., Phys. Rept. 641 (2016) 1,
    arXiv:1603.04993); the factor 1/2 is the two contractions of the operator's
    identical brackets. The projection is complete and the pairings come with
    the relative Fermi sign."""
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                          model_path=str(FIXTURES / "DF2Toy.fr"), lagrangian="LDF2",
                                          load_sm=False, name="DF2")._run())
    assert model["status"] == "ok", model["lint"]
    amp = amplitude(env, model=model["manifest_file"], process="dq sq~ > sq dq~", zero_momenta=True, name="df2")
    assert amp["classes"] == {"box": 2} and not amp["tree_level"]
    chains = ("Spinor[Momentum[k1], 0, 1] . GA[mu] . GA[7] . Spinor[Momentum[p1], 0, 1] "
              "Spinor[-Momentum[p2], 0, 1] . GA[mu] . GA[7] . Spinor[-Momentum[k2], 0, 1] SDF[Col1, Col3] SDF[Col2, Col4]",
              "Spinor[Momentum[k1], 0, 1] . GA[mu] . GA[7] . Spinor[-Momentum[k2], 0, 1] "
              "Spinor[-Momentum[p2], 0, 1] . GA[mu] . GA[7] . Spinor[Momentum[p1], 0, 1] SDF[Col1, Col2] SDF[Col3, Col4]")
    ff = project(env, amp, "four_fermion", {"structures": list(chains)})
    assert ff["complete"] is True
    # GA[7] is P_L = (1 - gamma5)/2, not 1 - gamma5, and the overall sign depends on
    # L_eff vs H_eff. The structures come in P_L/P_R notation, with the Wick factor
    # and the L vs H sign
    assert ff["structures"]["C1"]["readable"] == ("[ubar(k1) gamma^mu P_L u(p1)] [vbar(p2) gamma^mu P_L v(k2)] "
                                                  "delta(c1,c3) delta(c2,c4)")
    assert "(1 - gamma5)/2" in ff["notation"] and "not 1 -+ gamma5" in ff["notation"]
    assert "C_direct/2" in ff["matching"]["lagrangian"] and "C_H = -c_O" in ff["matching"]["hamiltonian"]
    assert amp["structures_readable"]["notation"] == ff["notation"]
    pt = {"lamd": 0.4, "lams": 0.3, "MFF": 800.0, "MSS": 1200.0}
    cA = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["C1"]["file"]), pt).finite
    cB = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["C2"]["file"]), pt).finite
    x = (800.0 / 1200.0) ** 2
    G = (1 + x) / (1 - x) ** 2 + 2 * x * math.log(x) / (1 - x) ** 3
    C = (0.4 * 0.3) ** 2 / (128 * math.pi ** 2 * 1200.0 ** 2) * G
    assert abs(-cA / 2 - C) < 1e-12 * C
    assert abs(cA + cB) < 1e-12 * abs(cA)
    # the amplitude's own structures, as displayed (with its dummy indices i1, ...)
    # or by name: the same decomposition (the displayed form, dummy names and
    # all, is accepted)
    shown = amp["structures"]
    for given in ([shown[k] for k in sorted(shown)], sorted(shown)):
        ff2 = project(env, amp, "four_fermion", {"structures": given}, name="df2_struct_" + str(len(given[0])))
        assert ff2["complete"] is True, ff2
        vals = sorted(env["lt"].evaluate(PVExpr.read(ff2["form_factors"][c]["file"]), pt).finite.real
                      for c in ("C1", "C2"))
        assert all(abs(a - b) < 1e-12 * abs(cA) for a, b in zip(vals, sorted([cA.real, cB.real])))


def test_box_operators_delta_f2(env):
    """The same zero-momentum boxes with colourless external fermions and
    chiral couplings on both sides (a LagrangianToFeynRules model), projected
    onto the Delta F = 2 operators by Fierz: Fierz consistent (nothing
    outside the operators), and with right-handed couplings off,
    c_VLL = -(lamd lams)^2/(128 pi^2 mS^2) G(mF^2/mS^2) [Dorsner et al.,
    as above], and VRR is its mirror."""
    from tools.feynrules import WriteFeynArtsModel
    from tools.oneloop import ProjectFormFactors
    spec = {"name": "DFOp", "gauge": "none",
            "fields": [{"name": "fa", "spin": "1/2", "mass": "ma"}, {"name": "fb", "spin": "1/2", "mass": "mb"},
                       {"name": "FH", "spin": "1/2", "mass": "MFH"}, {"name": "Sc", "spin": 0, "mass": "MSc"}],
            "parameters": {"laL": 0.4, "laR": 0.25, "lbL": 0.3, "lbR": -0.15},
            "interactions": ["Sc FHbar.(laL PL + laR PR).fa + h.c.", "Sc FHbar.(lbL PL + lbR PR).fb + h.c."]}
    from config_resolve import resolve_path
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], wolframscript_path=env["ws"],
                                          feynrules_path=fr, lagrangian_spec=spec, name="DFOp")._run())
    assert model["status"] == "ok", model
    amp = amplitude(env, model=model["manifest_file"], process="fa fb~ > fb fa~", zero_momenta=True, name="dfop")
    v = amp["versions"]
    assert v["mathematica"] and v["feyncalc"] and v["feynarts"], v
    assert PVExpr.read(amp["files"]["pvexpr"]).meta["versions"] == v
    ff = json.loads(ProjectFormFactors(base_directory=env["base"], wolframscript_path=env["ws"],
                                       amplitude=amp["files"]["pvexpr"], preset="four_fermion",
                                       params={"operators": "delta_f2"})._run())
    assert ff["status"] == "ok" and ff["complete"] is True, ff
    assert set(ff["form_factors"]) == {"VLL", "VRR", "SLL", "SRR", "SLR"}
    assert ff["fierz"]["residual"] < 1e-10
    mF, mS = 800.0, 1200.0
    x = (mF / mS) ** 2
    G = (1 + x) / (1 - x) ** 2 + 2 * x * math.log(x) / (1 - x) ** 3
    pt = {"laL": 0.4, "lbL": 0.3, "laR": 0.0, "lbR": 0.0, "MFH": mF, "MSc": mS}
    val = {k: env["lt"].evaluate(PVExpr.read(ff["form_factors"][k]["file"]), pt).finite for k in ("VLL", "VRR", "SLL")}
    ref = -(0.4 * 0.3) ** 2 / (128 * math.pi ** 2 * mS ** 2) * G
    assert abs(val["VLL"] - ref) < 1e-12 * abs(ref)
    assert abs(val["VRR"]) < 1e-12 * abs(ref) and abs(val["SLL"]) < 1e-12 * abs(ref)
    mirror = {"laL": 0.0, "lbL": 0.0, "laR": 0.4, "lbR": 0.3, "MFH": mF, "MSc": mS}
    assert abs(env["lt"].evaluate(PVExpr.read(ff["form_factors"]["VRR"]["file"]), mirror).finite - ref) < 1e-12 * abs(ref)


def test_no_diagrams_lists_the_external_fields_couplings(env):
    """With the loop particles excluded there is no diagram; the error lists what
    each external field couples to (a scalar without photon couplings gives
    'No Diagrams', and the bare message does not say why)."""
    from tools.oneloop import OneLoopAmplitude
    model = _template_model(env, "toy_model.fr", "LToy", False, "ToyNoDiagrams")
    out = OneLoopAmplitude(base_directory=env["base"], wolframscript_path=env["ws"], model=model["manifest_file"],
                           process="X0 > a a", exclude_particles=["S[2]", "F[1]"], name="nodiag",
                           invariants={"p1.p1": "MX^2", "p1.k1": "MX^2/2", "k1.k1": 0})._run()
    assert "No Diagrams" in out and "X0 (S[1]) is in" in out and "coupling(s)" in out, out


def test_sm_class_names_are_refused_with_load_sm():
    from tools.feynrules.feynarts_model import fr_syntax_problems
    fr = 'M$ClassesDescription = { S[6] == {ClassName -> Phi, Mass -> {MP, 1.}} };'
    assert "SM.fr's own" in fr_syntax_problems(fr, load_sm=True)[0]
    assert fr_syntax_problems(fr, load_sm=False) == []


def test_toy_model_template_dipole(env):
    """The template's off-diagonal chiral Yukawa X Lvbar (cL P_L + cR P_R) lf + h.c.:
    the light fermion's F2(0) from the dipole preset (normalised by the tree photon
    vertex, closed form via Package-X) against the one-loop formula for a neutral
    scalar and an internal fermion of the same charge [Lev] J.P. Leveille, Nucl.
    Phys. B137 (1978) 63; [Lav] L. Lavoura, Eur. Phys. J. C29 (2003) 191,
    hep-ph/0302221:
      a = m/(8 pi^2) Int_0^1 dx [(cL^2+cR^2)/2 m x^2 (1-x) + cL cR M_F x^2]
                                / [m^2 x^2 + (M_F^2 - m^2) x + M_X^2 (1-x)],
    exact in m, which reduces to the Higgs-like x^2(2-x) for F = f."""
    import mpmath as mp
    from tools.oneloop import EvaluateOneLoop
    model = _template_model(env, "toy_model.fr", "LToy", False, "ToyDipole")
    amp = amplitude(env, model=model["manifest_file"], process="lf- > lf- a", incoming_momenta=["p1"],
                    outgoing_momenta=["p2", "k"], indices=["mu"], exclude_particles=["S[2]", "V[1]"],
                    invariants={"p1.p1": "Mlf^2", "p2.p2": "Mlf^2", "p1.p2": "Mlf^2"}, name="toydipole")
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "p2", "mu": "mu", "mass": "Mlf"})
    assert ff["form_factors"]["F2"]["uv_pole"] == "0"
    # the tree coefficient given explicitly (a neutral fermion's route) gives the same F2
    ff2 = project(env, amp, "dipole", {"p1": "p1", "p2": "p2", "mu": "mu", "mass": "Mlf",
                                       "tree_coupling": ff["tree"].replace("**", "^")}, name="toydipole_T")
    assert sp.simplify(PVExpr.read(ff2["form_factors"]["F2"]["file"]).to_sympy()
                       - PVExpr.read(ff["form_factors"]["F2"]["file"]).to_sympy()) == 0
    # the self-energy is not the vertex: refused with what to compute
    from tools.oneloop import ProjectFormFactors
    se = amplitude(env, model=model["manifest_file"], process="lf- > lf-", invariants={"p1.p1": "Mlf^2"},
                   amputate_spinors=True, name="toyse")
    bad = ProjectFormFactors(base_directory=env["base"], wolframscript_path=env["ws"], amplitude=se["files"]["pvexpr"],
                             preset="dipole", params={"p1": "p1", "p2": "p1", "mu": "mu", "mass": "Mlf"})._run()
    assert "fermion-photon vertex" in bad, bad
    cf = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2"]["file"], packagex_path=env["px"])
    closed = sp.sympify(json.loads(Path(cf["file"]).read_text())["closed_form"]["sympy"])
    # m/M_F = 1/800: the closed form's terms cancel by ~10 orders of magnitude,
    # which 15-digit arithmetic does not survive
    m, mF, mX, cL, cR = 0.25, 200.0, 300.0, 0.3, 0.2
    point = {"Mlf": m, "MLv": mF, "MX": mX, "cL": cL, "cR": cR}
    tool = evaluate_closed_form(closed, dict(point, mu2=1.0))
    mp.mp.dps = 30
    ref = m / (8 * mp.pi ** 2) * mp.quad(
        lambda x: ((cL ** 2 + cR ** 2) / 2 * m * x ** 2 * (1 - x) + cL * cR * mF * x ** 2)
        / (m ** 2 * x ** 2 + (mF ** 2 - m ** 2) * x + mX ** 2 * (1 - x)), [0, 1])
    assert abs(tool.imag) < 1e-12 * abs(ref)
    assert abs(tool.real - float(ref)) < 1e-12 * abs(float(ref)), (tool, ref)
    # ExportExpression's Python, likewise in mpmath
    from tools.oneloop.export import export
    ns = {}
    exec(export(cf["file"], "python", "f2", True), ns)
    assert abs(ns["f2"](**point).real - float(ref)) < 1e-12 * abs(float(ref))


def test_ckm_entries_become_symbols(env):
    """FeynCalc writes SM.fr's CKM entries as SMP["V_cb", I] and SMP["V_cb", -I]; a
    W self-energy with SMP(...) in it cannot be evaluated. They become Vcb and
    conjugate(Vcb), and the result evaluates. With every mass equal the
    quark loops cancel exactly at p^2 = 0, which the precision check flags
    unreliable."""
    from tools.oneloop import EvaluateOneLoopNumeric
    model = _template_model(env, "sm_addon_doublet.fr", "LSM + LPhi2", True, "InertCKM")
    amp = amplitude(env, model=model["manifest_file"], process="W+ > W+", invariants={"p1.p1": 0},
                    exclude_particles=["S[_]", "V[_]", "U[_]", "F[1]", "F[2]"], name="wquarks")
    text = Path(amp["files"]["pvexpr"]).read_text()
    assert "SMP" not in text and "Vcb" in amp["symbols"], amp["symbols"]
    base = {"e": 0.31, "sw": 0.48, "cw": 0.877}

    def run(pt):
        return json.loads(EvaluateOneLoopNumeric(base_directory=env["base"], pvexpr_file=amp["files"]["pvexpr"],
                                                 points=[{**pt, **base}], looptools_path=env["lt_prefix"])._run())
    out = run({s: 1.0 + 0.37 * i for i, s in enumerate(sorted(amp["symbols"]))})
    assert out["status"] == "ok", out
    out = run({s: 1.0 for s in amp["symbols"]})
    assert out["status"] == "unreliable" and "cancel" in out["points"][0]["unreliable"][0], out


# ── LagrangianToFeynRules: the same physics from a compact spec ──────────────────

TOY_SPEC = {"name": "ToyGen", "gauge": "qed",
            "fields": [{"name": "X", "spin": 0, "self_conjugate": True, "mass": "MX", "mass_value": 300},
                       {"name": "Lv", "spin": "1/2", "charge": -1, "mass": "MLv", "mass_value": 200},
                       {"name": "lf", "spin": "1/2", "charge": -1, "mass": "Mlf", "mass_value": 0.25},
                       {"name": "Sq", "spin": 0, "charge": "2/3", "colour": 3, "mass": "MSq",
                        "mass_value": 400}],
            "parameters": {"yE": 0.5, "yP": 0.2, "kap": 100, "cL": 0.3, "cR": 0.2},
            "interactions": ["-yE X Lvbar.Lv", "-I yP X Lvbar.g5.Lv", "-kap X Sq^dag Sq",
                             "X Lvbar.(cL PL + cR PR).lf + h.c."]}


def _toy_from_spec(env, spec):
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel, LagrangianToFeynRules
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    toy = json.loads(LagrangianToFeynRules(base_directory=env["base"], spec=spec)._run())
    assert toy["status"] == "ok", toy
    model = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                          name=spec["name"], **{k: v for k, v in toy["next"]["WriteFeynArtsModel"].items()
                                                                if k != "name"})._run())
    assert model["status"] == "ok", model["lint"]
    return toy, model


def test_lagrangian_to_feynrules_reproduces_the_template_physics(env):
    """LagrangianToFeynRules's .fr for the template's theory: X -> gamma gamma against
    [Djouadi] (A_1/2, A_0 with N_c = 3, and A^A_1/2 for the pseudoscalar), and the
    light fermion's F2(0) against [Lev]/[Lav] -- the checks the hand-written
    template passes."""
    import mpmath as mp
    from tools.oneloop import EvaluateOneLoop
    toy, model = _toy_from_spec(env, TOY_SPEC)
    assert toy["particle_names"]["lf"] == ["lf-", "lf+"]
    amp = amplitude(env, model=model["manifest_file"], process="X > a a", incoming_momenta=["p"],
                    outgoing_momenta=["k1", "k2"], invariants={"p.p": "MX^2", "p.k1": "MX^2/2", "k1.k1": 0},
                    name="gen_xaa")
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "k2", "mu": "mu", "nu": "nu"})
    pv, pv5 = (PVExpr.read(ff["form_factors"][k]["file"]) for k in ("A", "A5"))
    e, yE, yP, kap, mE, mSq, mX = 0.30282212, 0.5, 0.2, 100.0, 200.0, 400.0, 300.0
    alpha = e * e / (4 * math.pi)
    pt = {"e": e, "yE": yE, "yP": yP, "kap": kap, "MLv": mE, "MSq": mSq, "MX": mX}
    a_f = env["lt"].evaluate(substitute(pv, {"kap": 0}), pt).finite
    a_s = env["lt"].evaluate(substitute(pv, {"yE": 0}), pt).finite
    ref_f = alpha / (2 * math.pi) * (yE / mE) * A_HALF(mX ** 2 / (4 * mE ** 2))
    ref_s = alpha / (2 * math.pi) * 3 * (4 / 9) * (kap / (2 * mSq ** 2)) * A_ZERO(mX ** 2 / (4 * mSq ** 2))
    assert abs(a_s / a_f - ref_s / ref_f) < 1e-12 * abs(ref_s / ref_f)
    assert abs(abs(a_f) - abs(ref_f)) < 1e-12 * abs(ref_f)
    tau = mX ** 2 / (4 * mE ** 2)
    a5 = env["lt"].evaluate(pv5, pt).finite
    assert abs(abs(a5) - alpha / (2 * math.pi) * (yP / mE) * 2 * f_dj(tau) / tau) < 1e-10 * abs(a5)

    amp = amplitude(env, model=model["manifest_file"], process="lf- > lf- a", incoming_momenta=["p1"],
                    outgoing_momenta=["p2", "k"], indices=["mu"], exclude_particles=["S[2]", "V[1]"],
                    invariants={"p1.p1": "Mlf^2", "p2.p2": "Mlf^2", "p1.p2": "Mlf^2"}, name="gen_dipole")
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "p2", "mu": "mu", "mass": "Mlf"})
    cf = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2"]["file"], packagex_path=env["px"])
    closed = sp.sympify(json.loads(Path(cf["file"]).read_text())["closed_form"]["sympy"])
    m, mF, cL, cR = 0.25, 200.0, 0.3, 0.2
    tool = evaluate_closed_form(closed, {"Mlf": m, "MLv": mF, "MX": mX, "cL": cL, "cR": cR, "mu2": 1.0})
    mp.mp.dps = 30
    ref = m / (8 * mp.pi ** 2) * mp.quad(
        lambda x: ((cL ** 2 + cR ** 2) / 2 * m * x ** 2 * (1 - x) + cL * cR * mF * x ** 2)
        / (m ** 2 * x ** 2 + (mF ** 2 - m ** 2) * x + mX ** 2 * (1 - x)), [0, 1])
    assert abs(tool.real - float(ref)) < 1e-12 * abs(float(ref))


def test_lagrangian_to_feynrules_sm_doublet(env):
    """gauge 'sm': an inert doublet added to SM.fr from the spec; T against [BHR]."""
    spec = {"name": "InertGen", "gauge": "sm",
            "fields": [{"name": "H0", "spin": 0, "self_conjugate": True, "mass": "MH0", "mass_value": 200},
                       {"name": "A0", "spin": 0, "self_conjugate": True, "mass": "MA0", "mass_value": 250},
                       {"name": "Hc", "spin": 0, "charge": 1, "mass": "MHc", "mass_value": 300},
                       {"name": "Phi2", "doublet": ["Hc", "(H0 + I A0)/Sqrt[2]"], "hypercharge": "1/2"}],
            "parameters": {}, "interactions": []}
    toy, model = _toy_from_spec(env, spec)
    assert toy["load_sm"] and toy["lagrangian"] == "LSM + LToy"
    pis = {}
    for proc, n in (("W+ > W+", "ww"), ("Z > Z", "zz")):
        amp = amplitude(env, model=model["manifest_file"], process=proc, invariants={"p1.p1": 0},
                        loop_particles="new", name="geninert" + n)
        assert {s for s in amp["symbols"] if not s.startswith("struct")} <= {"e", "sw", "cw", "MHc", "MH0", "MA0"}
        pis[n] = PVExpr.read(project(env, amp, "vector_self_energy", {"p": "p1", "mu": "mu", "nu": "nu"})
                             ["form_factors"]["piT"]["file"])
    e, sw, mw = 0.31345, 0.4808, 80.379
    cw = math.sqrt(1 - sw ** 2)
    mhc, mh, ma = 300.0, 200.0, 250.0
    pt = {"e": e, "sw": sw, "cw": cw, "MHc": mhc, "MH0": mh, "MA0": ma}
    val = {n: env["lt"].evaluate(pv, {k: v for k, v in pt.items() if k in set(pv.free_symbols())}).finite
           for n, pv in pis.items()}
    alpha, v = e * e / (4 * math.pi), 2 * mw * sw / e
    t_tool = (val["ww"] / mw ** 2 - val["zz"] / (mw / cw) ** 2) / alpha
    f = lambda x, y: (x * x + y * y) / 2 - x * x * y * y / (x * x - y * y) * math.log(x * x / (y * y))  # noqa: E731
    t_bhr = (f(mhc, mh) + f(mhc, ma) - f(mh, ma)) / (16 * math.pi ** 2 * alpha * v ** 2)
    assert abs(t_tool - t_bhr) < 1e-10 * abs(t_bhr)


def test_oblique_parameters_inert_doublet(env):
    """ObliqueParameters on the inert doublet (LagrangianToFeynRules gauge 'sm'): T and S in
    closed form against [BHR] R. Barbieri, L.J. Hall, V.S. Rychkov, PRD 74 (2006)
    015007, hep-ph/0603188, eqs. for the inert doublet:
      T = [F(mHc,mH) + F(mHc,mA) - F(mH,mA)] / (16 pi^2 alpha v^2),
      S = 1/(2 pi) [ 1/6 log(mH^2/mHc^2) - 5/36 + mH^2 mA^2/(3 (mA^2-mH^2)^2)
                    + mA^4 (mA^2 - 3 mH^2)/(6 (mA^2-mH^2)^3) log(mA^2/mH^2) ],
    both UV finite."""
    from tools.oneloop.oblique import ObliqueParameters
    spec = {"name": "InertObl", "gauge": "sm",
            "fields": [{"name": "H0", "spin": 0, "self_conjugate": True, "mass": "MH0", "mass_value": 200},
                       {"name": "A0", "spin": 0, "self_conjugate": True, "mass": "MA0", "mass_value": 250},
                       {"name": "Hc", "spin": 0, "charge": 1, "mass": "MHc", "mass_value": 300},
                       {"name": "Phi2", "doublet": ["Hc", "(H0 + I A0)/Sqrt[2]"], "hypercharge": "1/2"}]}
    _, model = _toy_from_spec(env, spec)
    out = json.loads(ObliqueParameters(base_directory=env["base"], wolframscript_path=env["ws"],
                                       model=model["manifest_file"], packagex_path=env["px"])._run())
    assert out["status"] == "ok", out
    assert out["S"]["uv_pole"] == "0" and out["T"]["uv_pole"] == "0"
    e, sw, mw = 0.31345, 0.4808, 80.379
    mhc, mh, ma = 300.0, 200.0, 250.0
    pt = {"e": e, "sw": sw, "cw": math.sqrt(1 - sw ** 2), "MW": mw, "MHc": mhc, "MH0": mh, "MA0": ma, "mu2": 1e4}
    alpha, v = e * e / (4 * math.pi), 2 * mw * sw / e
    f = lambda x, y: (x * x + y * y) / 2 - x * x * y * y / (x * x - y * y) * math.log(x * x / (y * y))  # noqa: E731
    t_bhr = (f(mhc, mh) + f(mhc, ma) - f(mh, ma)) / (16 * math.pi ** 2 * alpha * v ** 2)
    s_bhr = (math.log(mh ** 2 / mhc ** 2) / 6 - 5 / 36 + mh ** 2 * ma ** 2 / (3 * (ma ** 2 - mh ** 2) ** 2)
             + ma ** 4 * (ma ** 2 - 3 * mh ** 2) / (6 * (ma ** 2 - mh ** 2) ** 3) * math.log(ma ** 2 / mh ** 2)) / (2 * math.pi)
    t_tool = evaluate_closed_form(sp.sympify(out["T"]["sympy"]), pt).real
    s_tool = evaluate_closed_form(sp.sympify(out["S"]["sympy"]), pt).real
    assert abs(t_tool - t_bhr) < 1e-10 * abs(t_bhr), (t_tool, t_bhr)
    assert abs(s_tool - s_bhr) < 1e-10 * abs(s_bhr), (s_tool, s_bhr)


def test_two_to_two_with_reducible_diagrams(env):
    """phi phi -> phi phi in L = -(g3/2) ch ph^2 (references/scalar_model.fr), all
    one-loop 1PI and reducible diagrams with Mandelstam s, t, u in the invariants.
    Two ways to get 'reduction incomplete' here: the tree-level ch propagators of
    the reducible diagrams carry no loop momentum and must not be taken for
    unreduced integrals; and the Mandelstam t must not clash with the script's
    own loop variable.
    Boxes and triangles are UV finite in this theory, so the pole is the ch
    self-energy's on the three tree propagators, Pi = g3^2 B0/(32 pi^2) [Srednicki,
    QFT, ch. 14 (phi^3 self-energy)]: M_pole = sum_x g3^4 Delta/(32 pi^2 (x - Mch^2)^2).
    The amplitude is symmetric under t <-> u (identical particles)."""
    model = _template_model(env, "scalar_model.fr", "LScal", False, "Scalar22")
    inv = {"p1.p1": "Mph^2", "p2.p2": "Mph^2", "k1.k1": "Mph^2", "p1.p2": "(s - 2*Mph^2)/2",
           "p1.k1": "(2*Mph^2 - t)/2", "p2.k1": "(2*Mph^2 - u)/2"}
    amp = amplitude(env, model=model["manifest_file"], process="ph ph > ph ph", invariants=inv, name="s22",
                    exclude_topologies=["Tadpoles", "WFCorrections"])
    assert amp["classes"].get("box") == 6, amp["classes"]
    g3, mch, s, t, u = sp.symbols("g3 Mch s t u")
    pole = sp.sympify(amp["uv_pole"]["text"] if isinstance(amp["uv_pole"], dict) else amp["uv_pole"])
    ref = sum(g3 ** 4 / (32 * sp.pi ** 2 * (x - mch ** 2) ** 2) for x in (s, t, u))
    loc = {n: sp.Symbol(n) for n in ("g3", "Mch", "s", "t", "u", "Mph")}
    assert sp.simplify(sp.sympify(str(pole), locals=loc) - ref.subs({k: loc[k.name] for k in (g3, mch, s, t, u)})) == 0
    pv = PVExpr.read(amp["files"]["pvexpr"])
    pt = {"g3": 200.0, "Mph": 100.0, "Mch": 250.0, "s": 90000.0, "t": -17500.0, "u": 40000.0 - 90000.0 + 17500.0}
    a = env["lt"].evaluate(pv, pt).finite
    b = env["lt"].evaluate(pv, dict(pt, t=pt["u"], u=pt["t"])).finite
    assert abs(a - b) < 1e-9 * abs(a)


# ── fail closed: end to end ─────────────────────────────────────────────

def _toy(env, spec, name):
    """WriteFeynArtsModel from a LagrangianToFeynRules spec; its lint must be clean."""
    from config_resolve import resolve_path
    from tools.feynrules import WriteFeynArtsModel
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    out = json.loads(WriteFeynArtsModel(base_directory=env["base"], feynrules_path=fr, wolframscript_path=env["ws"],
                                        lagrangian_spec=spec, name=name)._run())
    assert out["status"] == "ok", out.get("lint")
    return out["manifest_file"]


#: S -> Z gamma: S couples to a charge -1 vector-like lepton
#: (scalar and pseudoscalar Yukawas) and a charged scalar, on the SM.
#: No hypercharges given: under gauge "sm" they default to Y = Q.
SZA_SPEC = {"name": "SZA", "gauge": "sm",
            "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass_value": 750},
                       {"name": "Lx", "spin": "1/2", "charge": -1, "mass_value": 400},
                       {"name": "ph", "spin": 0, "charge": 1, "mass_value": 300}],
            "parameters": {"yS": 1.0, "yP": 0.5, "kap": 0.5, "vS": 246.0},
            "interactions": ["-yS Sz Lxbar.Lx", "-I yP Sz Lxbar.Ga[5].Lx", "-kap vS Sz phbar ph"]}
SZA_POINT = {"MSz": 750.0, "MLx": 400.0, "Mph": 300.0, "MZ": 91.1876, "sw": math.sqrt(0.2312),
             "cw": math.sqrt(1 - 0.2312), "e": math.sqrt(4 * math.pi / 128), "kap": 0.5, "vS": 246.0,
             "yS": 1.0, "yP": 0.5}


def test_s_to_z_gamma(env):
    """S -> Z gamma end to end, against an independent calculation
    (explicit Dirac matrices, Feynman parameters, mpmath):
    A = 3.18714233910285e-6 + 4.19594619513686e-7 i, |A5| = 2.88223772348484e-6,
    Gamma = (|A|^2 + |A5|^2) mS^3 (1 - mZ^2/mS^2)^3/(32 pi) = 7.48091654024685e-5 GeV.
    Also covered: the singlets' hypercharge (without it the lepton has no
    photon or Z vertex); the Ward check on the photon's index (unsimplified
    gamma5 traces fail it for a gauge-invariant amplitude, and a failed check
    must not leave the top-level status ok); the preset's warning that its width is
    gamma gamma's."""
    from tools.oneloop import CheckOneLoop
    model = _toy(env, SZA_SPEC, "SZA")
    saz = amplitude(env, model=model, process="Sz > a Z", loop_particles="new", name="saz",
                    invariants={"p1.p1": "MSz^2", "k1.k1": "0", "p1.k1": "(MSz^2 - MZ^2)/2"})
    chk = call(CheckOneLoop, env, amplitude=saz["files"]["pvexpr"], checks=["uv_finite", "ward"],
               points=[SZA_POINT], looptools_path=env["lt_prefix"],
               ward={"index": "mu", "momentum": "k1", "replace": {"p1": "k1 + k2"}, "drop": [["k2", "nu"]],
                     "invariants": {"k1.k1": "0", "k2.k2": "MZ^2", "k1.k2": "(MSz^2 - MZ^2)/2"}})
    assert chk["status"] == "ok" and chk["checks"]["ward"]["verdict"] == "ok", chk
    sza = amplitude(env, model=model, process="Sz > Z a", loop_particles="new", name="sza",
                    invariants={"p1.p1": "MSz^2", "k1.k1": "MZ^2", "p1.k1": "(MSz^2 + MZ^2)/2"})
    ff = project(env, sza, "scalar_to_two_photons", {"k1": "k1", "k2": "k2", "mu": "mu", "nu": "nu"})
    assert "Z gamma" in ff["warnings"][0] and "32 pi" in ff["warnings"][0]
    a = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["A"]["file"]), SZA_POINT).finite
    a5 = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["A5"]["file"]), SZA_POINT).finite
    assert abs(a - (3.18714233910285e-6 + 4.19594619513686e-7j)) < 1e-12 * abs(a)
    assert abs(abs(a5) - 2.88223772348484e-6) < 1e-12 * abs(a5)
    mS, mZ = SZA_POINT["MSz"], SZA_POINT["MZ"]
    width = (abs(a) ** 2 + abs(a5) ** 2) * mS ** 3 * (1 - mZ ** 2 / mS ** 2) ** 3 / (32 * math.pi)
    assert width == pytest.approx(7.48091654024685e-5, rel=1e-11)


def test_gamma5_traces_counted_only_when_ambiguous(env):
    """Traces with two gamma5 (two pseudoscalar vertices) are not ambiguous,
    in NDR or under BMHV. Only an odd number of gamma5 with four or more other
    gammas counts, and only in NDR."""
    two = _toy(env, {"name": "TwoS", "gauge": "none",
                     "fields": [{"name": "phia", "spin": 0, "self_conjugate": True, "mass_value": 100},
                                {"name": "phib", "spin": 0, "self_conjugate": True, "mass_value": 120},
                                {"name": "psi", "spin": "1/2", "mass_value": 50}],
                     "parameters": {"y1": 0.5, "y2": 0.4, "lam12": 0.1},
                     "interactions": ["-y1 phia psibar.psi", "-I y2 phib psibar.Ga[5].psi",
                                      "-lam12 phia^2 phib^2/4"]}, "TwoS")
    for g5 in ("NDR", "BMHV"):
        amp = amplitude(env, model=two, process="phia phia > phib phib", zero_momenta=True, gamma5=g5,
                        name=f"twos{g5}")
        assert amp["gamma5"]["ambiguous_traces"] == 0 and "warnings" not in amp, amp.get("warnings")
    odd = _toy(env, {"name": "SAA5", "gauge": "qed",
                     "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass_value": 250},
                                {"name": "Fq", "spin": "1/2", "charge": 1, "mass_value": 150}],
                     "parameters": {"yP": 0.5}, "interactions": ["-I yP Sz Fqbar.Ga[5].Fq"]}, "SAA5")
    inv = {"p1.p1": "MSz^2", "p1.k1": "MSz^2/2", "k1.k1": "0"}
    ndr = amplitude(env, model=odd, process="Sz > a a", invariants=inv, name="saa5")
    assert ndr["gamma5"]["ambiguous_traces"] > 0 and "odd number of gamma5" in ndr["warnings"][0]
    bmhv = amplitude(env, model=odd, process="Sz > a a", invariants=inv, gamma5="BMHV", name="saa5b")
    assert bmhv["gamma5"]["ambiguous_traces"] == 0


def test_cp_odd_sign_follows_the_levi_civita_convention(env):
    """L = -i yP S Fbar gamma5 F (charge 1), M = A5 eps^{mu nu rho sigma} k1_rho k2_sigma
    eps1*_mu eps2*_nu. With Tr[g^a g^b g^c g^d g5] = -4 i eps^{abcd} (eps^{0123} = +1,
    the pvexpr's levi_civita) the two triangles give, by hand,
    A5 = yP e^2 m C0(0, 0, M^2, m, m, m)/(2 pi^2) = -yP e^2 m f(tau)/(pi^2 M^2),
    tau = M^2/(4 m^2): the sign, not only |A5|."""
    model = _toy(env, {"name": "SAA5s", "gauge": "qed",
                       "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass": "MSz", "mass_value": 250},
                                  {"name": "Fq", "spin": "1/2", "charge": 1, "mass": "MFq", "mass_value": 150}],
                       "parameters": {"yP": 0.5}, "interactions": ["-I yP Sz Fqbar.Ga[5].Fq"]}, "SAA5s")
    inv = {"p.p": "MSz^2", "p.k1": "MSz^2/2", "k1.k1": "0"}
    amp = amplitude(env, model=model, process="Sz > a a", incoming_momenta=["p"], outgoing_momenta=["k1", "k2"],
                    invariants=inv, name="saa5s")
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "p - k1", "mu": "mu", "nu": "nu"})
    e, yP, mF, mS = 0.30282212, 0.5, 150.0, 250.0
    a5 = env["lt"].evaluate(PVExpr.read(ff["form_factors"]["A5"]["file"]),
                            {"e": e, "yP": yP, "MFq": mF, "MSz": mS}).finite
    ref = -yP * e * e * mF * f_dj(mS ** 2 / (4 * mF ** 2)) / (math.pi ** 2 * mS ** 2)
    assert ref.real < 0 and abs(a5 - ref) < 1e-10 * abs(ref), (a5, ref)


#: A muon, a colour-triplet fermion T (Q = 2/3) and a
#: scalar leptoquark S (Q = 5/3), L = -S Tbar (lL P_L + lR P_R) mu + h.c.
LQ_SPEC = {"name": "LQmu", "gauge": "qed",
           "fields": [{"name": "Lm", "spin": "1/2", "charge": "-1", "mass": "mmu", "mass_value": 0.1056583755},
                      {"name": "Tq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass": "mT", "mass_value": 173},
                      {"name": "Slq", "spin": 0, "charge": "5/3", "colour": 3, "mass": "mS", "mass_value": 1500}],
           "parameters": {"lL": 0.3, "lRr": 0.16180339887498948, "lRi": 0.11755705045849463},
           "interactions": ["-Slq[cc] Tqbar[s1,cc] (lL ProjM[s1,s2] + (lRr + I lRi) ProjP[s1,s2]) Lm[s2] + h.c."]}
LQ_POINT = {"mmu": 0.1056583755, "mT": 173.0, "mS": 1500.0, "lL": 0.3, "lRr": 0.16180339887498948,
            "lRi": 0.11755705045849463, "e": 1.0}


def test_leptoquark_muon_dipoles(env):
    """g-2 and the EDM of the muon in a leptoquark model, against an
    independent calculation (explicit Dirac matrices, Feynman parameters,
    exact in mmu): F2 = -4.1105128697e-8, F2g5 = -2.986044e-8 i.
    The EDM's closed form, evaluated in float64, flips sign and comes out 4x
    too large; with points the analytic mode evaluates it at raised precision
    and says how many digits cancel. At q^2 = 0 the Gram determinant is zero
    and LoopTools has no number; numeric mode falls back to the
    Feynman-parameter integrals."""
    from tools.oneloop import EvaluateOneLoop
    model = _toy(env, LQ_SPEC, "LQmu")
    amp = amplitude(env, model=model, process="Lm- > Lm- a", exclude_particles=["V[1]"], name="mmuA",
                    invariants={"p1.p1": "mmu^2", "k1.k1": "mmu^2", "p1.k1": "mmu^2"})
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "k1", "mu": "mu", "mass": "mmu"})
    num = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2"]["file"], mode="numeric",
               points=[LQ_POINT], looptools_path=env["lt_prefix"])
    assert num["status"] == "ok" and num["points"][0]["engine_fallback"]
    assert complex(*num["points"][0]["value"]["finite"]).real == pytest.approx(-4.1105128697e-8, rel=1e-8)
    cf = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["F2g5"]["file"], packagex_path=env["px"],
              points=[LQ_POINT])
    v = cf["values"][0]
    assert complex(*v["finite"]).imag == pytest.approx(-2.986044e-8, rel=1e-5)
    assert v["digits_cancelled"] > 15 and "float64" in cf["warnings"][0]


# ── coloured dipoles, transitions, complex couplings, VerifyResult ──
#
# Oracle: L. Lavoura, Eur. Phys. J. C29 (2003) 191, hep-ph/0302221, for
# L = B Fbar (L gamma_L + R gamma_R) f + h.c., eqs. (32)-(39) with the loop
# integrals exact in the external masses (tests/lavoura.py). In the toolkit's
# M (FeynRules' D = d - i e Q A) sigma = i e sigma_Lavoura, with the colour sums
# in Q_F, Q_B: a photon on a colour loop times N_c (or C_F with an octet), a
# gluon on the octet F times N/2 and on the anti-triplet B times +1/6.
# Parameter points are this file's own.

#: A leptoquark-like toy written as a dot chain with a coloured fermion, the
#: colour tied for LagrangianToFeynRules to do; a complex yR.
LQ_DOT_SPEC = {"name": "LQdot", "gauge": "qed",
               "fields": [{"name": "lep", "spin": "1/2", "charge": "-1", "mass": "mmu", "mass_value": 0.1056583755},
                          {"name": "Tq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass": "mT", "mass_value": 900},
                          {"name": "Slq", "spin": 0, "charge": "5/3", "colour": 3, "mass": "mS", "mass_value": 1100}],
               "parameters": {"yL": 0.4, "yR": [0.15, -0.2]},
               "interactions": ["-Slq Tqbar.(yL PL + yR PR).lep + h.c."]}
LQ_DOT_POINT = {"mmu": 0.1056583755, "mT": 900.0, "mS": 1100.0, "yL": 0.4, "yR": [0.15, -0.2], "e": 0.30282212}


def test_leptoquark_dipole_from_a_dot_chain_matches_lavoura(env):
    """FeynRules drops the vertex of a dot-chain Yukawa with a coloured fermion,
    with every lint but the vertex count ok. LagrangianToFeynRules writes the
    dot chain with explicit spinor indices, the model has the vertex, and F2 (= a), the EDM and
    sigma_L,R at a complex coupling match Lavoura: B = Slq (Q_B = 5/3), F = Tq
    (Q_F = 2/3), L = -yL, R = -yR, N_c = 3."""
    from tools.oneloop import EvaluateOneLoop
    from tools.oneloop.tests import lavoura as lv
    model = _toy(env, LQ_DOT_SPEC, "LQdot")
    lint = json.loads(Path(model).read_text())["lint"]
    assert lint["interactions"]["verdict"] == "ok" and lint["generic"]["verdict"] == "ok"
    amp = amplitude(env, model=model, process="lep- > lep- a", exclude_particles=["V[1]"], name="lqdot",
                    invariants={"p1.p1": "mmu^2", "k1.k1": "mmu^2", "p1.k1": "mmu^2"})
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "k1", "mu": "mu", "mass": "mmu"})
    assert set(ff["form_factors"]) == {"sigmaL", "sigmaR", "F2", "F2g5", "edm"}
    assert all(ff["form_factors"][k]["uv_pole"] == "0" for k in ff["form_factors"])
    vals = {}
    for k in ff["form_factors"]:
        num = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"][k]["file"], mode="numeric",
                   points=[LQ_DOT_POINT], looptools_path=env["lt_prefix"])
        assert num["status"] == "ok", num
        vals[k] = complex(*num["points"][0]["value"]["finite"])
    e, m, yR = 0.30282212, 0.1056583755, complex(0.15, -0.2)
    sL, sR = lv.sigmas(m, m, 900.0, 1100.0, 3 * 2 / 3, 3 * 5 / 3, -0.4, -yR, -0.4, -yR)
    for got, ref in ((vals["sigmaL"], 1j * e * sL), (vals["sigmaR"], 1j * e * sR)):
        assert abs(got - ref) < 1e-8 * abs(ref), (got, ref)
    # the tree vertex is e Q = -e: F2 = -m (sigma_L + sigma_R)/T, the EDM i (sigma_R - sigma_L)/2
    assert abs(vals["F2"] - m * (vals["sigmaL"] + vals["sigmaR"]) / e) < 1e-10 * abs(vals["F2"])
    assert abs(vals["F2"].imag) < 1e-10 * abs(vals["F2"])
    assert abs(vals["edm"] - 1j * (vals["sigmaR"] - vals["sigmaL"]) / 2) < 1e-10 * abs(vals["edm"])
    assert abs(vals["edm"].imag) < 1e-10 * abs(vals["edm"]) and vals["edm"].real != 0
    # with the coupling real there is no EDM
    num = call(EvaluateOneLoop, env, pvexpr_file=ff["form_factors"]["edm"]["file"], mode="numeric",
               points=[dict(LQ_DOT_POINT, yR=0.25)], looptools_path=env["lt_prefix"])
    assert abs(complex(*num["points"][0]["value"]["finite"])) < 1e-12 * abs(vals["edm"])


#: An octet fermion Chi (Q = -1), a triplet scalar Phi (Q = 2/3), two quarks;
#: complex couplings, both chiralities on both quarks.
OCT_SPEC = {"name": "OctFC", "gauge": "qed+qcd",
            "fields": [{"name": "Chi", "spin": "1/2", "charge": -1, "colour": 8, "mass": "mchi", "mass_value": 650},
                       {"name": "Phi", "spin": 0, "charge": "2/3", "colour": 3, "mass": "mphi", "mass_value": 950},
                       {"name": "bq", "spin": "1/2", "charge": "-1/3", "colour": 3, "mass": "mb", "mass_value": 4.8},
                       {"name": "sq", "spin": "1/2", "charge": "-1/3", "colour": 3, "mass": "ms", "mass_value": 0.5}],
            "parameters": {"abL": 0.4, "abR": [0.02, 0.01], "asL": 0.25, "asR": 0.1},
            "interactions": ["-Phibar Chibar.(abL PL + abR PR).bq + h.c.",
                             "-Phibar Chibar.(asL PL + asR PR).sq + h.c."]}
OCT_POINT = {"mb": 4.8, "ms": 0.5, "mchi": 650.0, "mphi": 950.0, "abL": 0.4, "abR": [0.02, 0.01], "asL": 0.25,
             "asR": 0.1, "e": 0.30282212, "gs": 1.2177157847767195}


def _oct_lavoura(boson):
    """Lavoura's sigmas for OCT_SPEC: B = Phi* (Q_B = -2/3), F = Chi (Q_F = -1),
    L_i = -a_iL, R_i = -a_iR; a photon times C_F, a gluon N/2 on Chi and +1/6 on Phi*."""
    from tools.oneloop.tests import lavoura as lv
    qF, qB = (4 / 3 * -1, 4 / 3 * -2 / 3) if boson == "a" else (3 / 2, 1 / 6)
    return lv.sigmas(4.8, 0.5, 650.0, 950.0, qF, qB, -0.4, -complex(0.02, 0.01), -0.25, -0.1)


def test_octet_transition_dipoles_match_lavoura(env):
    """b -> s gamma and b -> s g through a colour-octet fermion and a triplet
    scalar (gauge qed+qcd, T^a tied by LagrangianToFeynRules): sigma_L and sigma_R of
    the transition, exact in both external masses, against Lavoura. A
    transition has no tree vertex: tree_coupling is refused (forcing it to 1
    gives a normalisation 2x off)."""
    from tools.oneloop import ProjectFormFactors
    model = _toy(env, OCT_SPEC, "OctFC")
    inv = {"p1.p1": "mb^2", "k1.k1": "ms^2", "p1.k1": "(mb^2 + ms^2)/2"}
    for boson, coupling, colour in (("a", "e", "delta_(out,in)"), ("g", "gs", "T^a_(out,in)")):
        amp = amplitude(env, model=model, process=f"bq- > sq- {boson}", invariants=inv, name=f"oct{boson}")
        assert not amp["tree_level"]
        ff = project(env, amp, "dipole", {"p1": "p1", "p2": "k1", "mu": "mu"})
        assert ff["colour"] == colour and set(ff["form_factors"]) == {"sigmaL", "sigmaR"}
        assert "C_R = sigmaR/(2N)" in ff["dipole_conventions"]["wilson"]
        sL, sR = _oct_lavoura(boson)
        for k, ref in (("sigmaL", sL), ("sigmaR", sR)):
            assert ff["form_factors"][k]["uv_pole"] == "0"
            got = env["lt"].evaluate(PVExpr.read(ff["form_factors"][k]["file"]),
                                     {**OCT_POINT, "abR": complex(0.02, 0.01)}).finite
            ref = 1j * OCT_POINT[coupling] * ref
            assert abs(got - ref) < 1e-8 * abs(ref), (boson, k, got, ref)
    bad = ProjectFormFactors(base_directory=env["base"], wolframscript_path=env["ws"], amplitude=amp["files"]["pvexpr"],
                             preset="dipole", params={"p1": "p1", "p2": "k1", "mu": "mu", "tree_coupling": "1"})._run()
    assert "Invalid Input" in bad and "transition" in bad and "no tree vertex" in bad


#: f_in -> f_out gamma through F-S with symbolic charges: Q_F, Q_S and
#: Q_f = Q_F + Q_S stay symbols through FeynRules, FeynArts and FeynCalc.
SYM_Q_SPEC = {"name": "SymQ", "gauge": "qed",
              "fields": [{"name": "Fi", "spin": "1/2", "charge": "QF + QS", "mass": "mi", "mass_value": 1.777},
                         {"name": "Fo", "spin": "1/2", "charge": "QF + QS", "mass": "mo", "mass_value": 0.1057},
                         {"name": "FL", "spin": "1/2", "charge": "QF", "mass": "MFL", "mass_value": 700},
                         {"name": "Sx", "spin": 0, "charge": "QS", "mass": "MSx", "mass_value": 900}],
              "parameters": {"aL": [0.4, 0.1], "aR": [0.25, -0.3], "bL": [0.3, 0.2], "bR": [-0.15, 0.05]},
              "interactions": ["Sx^dag FLbar.(aL PL + aR PR).Fi + h.c.", "Sx^dag FLbar.(bL PL + bR PR).Fo + h.c."]}


def test_symbolic_charges_carry_through_to_the_dipole(env):
    """sigma_L,R with the charges left as symbols, at two charge assignments,
    against Lavoura: B = Sx^* (Q_B = -Q_S), F = FL (Q_F), L_1, R_1 = a_L, a_R,
    L_2, R_2 = b_L, b_R; sigma = i e sigma_Lavoura."""
    from tools.oneloop.tests import lavoura as lv
    model = _toy(env, SYM_Q_SPEC, "SymQ")
    amp = amplitude(env, model=model, process="Fi > Fo a", exclude_particles=["V[1]"], name="symq",
                    invariants={"p1.p1": "mi^2", "k1.k1": "mo^2", "p1.k1": "(mi^2 + mo^2)/2"})
    assert {"QF", "QS"} <= set(amp["symbols"])
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "k1", "mu": "mu"})
    c = {k: complex(*v) for k, v in SYM_Q_SPEC["parameters"].items()}
    e = 0.30282212
    for qf, qs in ((-0.37, 0.81), (2 / 3, -1 / 3)):
        sL, sR = lv.sigmas(1.777, 0.1057, 700.0, 900.0, qf, -qs, c["aL"], c["aR"], c["bL"], c["bR"])
        pt = {"mi": 1.777, "mo": 0.1057, "MFL": 700.0, "MSx": 900.0, "QF": qf, "QS": qs, "e": e, **c}
        for k, ref in (("sigmaL", sL), ("sigmaR", sR)):
            got = env["lt"].evaluate(PVExpr.read(ff["form_factors"][k]["file"]), pt).finite
            assert abs(got - 1j * e * ref) < 1e-8 * abs(ref), (qf, qs, k, got, 1j * e * ref)


#: f1, f2 coupled to a heavy fermion FH through a charged massive vector Wc
#: with its would-be Goldstone (generated, with its Yukawas, by
#: LagrangianToFeynRules); charges Q(FH) = QF, Q(Wc) = QB, Q(f_i) = QF - QB.
W_SPEC = {"name": "GWc", "gauge": "qed",
          "fields": [{"name": "f1", "spin": "1/2", "mass": "m1", "mass_value": 50, "charge": "QF - QB"},
                     {"name": "f2", "spin": "1/2", "mass": "m2", "mass_value": 20, "charge": "QF - QB"},
                     {"name": "FH", "spin": "1/2", "mass": "MF", "mass_value": 700, "charge": "QF"},
                     {"name": "Wc", "spin": 1, "charge": "QB", "mass": "MWc", "mass_value": 900,
                      "goldstone": "phc"}],
          "parameters": {"QF": -0.37, "QB": 0.81, "gL1": [0.4, 0.1], "gR1": [0.25, -0.3],
                         "gL2": [0.3, 0.2], "gR2": [-0.15, 0.05]},
          "interactions": ["Wc[mu] FHbar.Ga[mu].(gL1 PL + gR1 PR).f1 + h.c.",
                           "Wc[mu] FHbar.Ga[mu].(gL2 PL + gR2 PR).f2 + h.c."]}


def test_charged_vector_dipoles_match_lavoura(env):
    """A charged massive vector with its Goldstone, in the 't Hooft-Feynman
    gauge: the f1 -> f2 gamma dipoles, with the photon on FH (Q_F) and on the
    W and Goldstone lines (Q_W), at two charge assignments, against
    [Lavoura] eqs. (51)-(60); sigma = i e sigma_Lavoura."""
    from tools.oneloop.tests import lavoura as lv
    model = _toy(env, W_SPEC, "GWc")
    amp = amplitude(env, model=model, process="f1 > f2 a", exclude_particles=["V[1]"], name="gwc",
                    invariants={"p1.p1": "m1^2", "k1.k1": "m2^2", "p1.k1": "(m1^2 + m2^2)/2"})
    assert {"QF", "QB"} <= set(amp["symbols"])
    ff = project(env, amp, "dipole", {"p1": "p1", "p2": "k1", "mu": "mu"})
    c = {k: complex(*v) for k, v in W_SPEC["parameters"].items() if isinstance(v, list)}
    e = 0.30282212
    for qf, qb in ((-0.37, 0.81), (0.0, 1.0)):
        sL, sR = lv.gauge_sigmas(50.0, 20.0, 700.0, 900.0, qf, qb, c["gL1"], c["gR1"], c["gL2"], c["gR2"])
        pt = {"m1": 50.0, "m2": 20.0, "MF": 700.0, "MWc": 900.0, "QF": qf, "QB": qb, "e": e, "ee": e, **c}
        for k, ref in (("sigmaL", sL), ("sigmaR", sR)):
            got = env["lt"].evaluate(PVExpr.read(ff["form_factors"][k]["file"]), pt).finite
            assert abs(got - 1j * e * ref) < 1e-8 * abs(ref), (qf, qb, k, got, 1j * e * ref)


def test_gluon_fusion_through_coloured_loops(env):
    """S -> g g through a colour-triplet fermion and scalar: the closed quark
    loop's colour matrices sit inside the Dirac trace. A is the coefficient
    of delta^{ab}: [Djouadi] with e^2 Q^2 -> g_s^2 T_F, T_F = 1/2,
    A_F = -(g_s^2/8 pi^2) T_F (y/m) A^H_1/2(tau), A_C = -(g_s^2/8 pi^2) T_F (mu/(2 m^2)) A^H_0(tau)."""
    spec = {"name": "GGq", "gauge": "qcd",
            "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass": "MSz", "mass_value": 125},
                       {"name": "Fq", "spin": "1/2", "colour": 3, "mass": "MFq", "mass_value": 173},
                       {"name": "Cq", "spin": 0, "colour": 3, "mass": "MCq", "mass_value": 300}],
            "parameters": {"yq": 0.7, "mq": 150.0},
            "interactions": ["-yq Sz Fqbar.Fq", "-mq Sz Cqbar Cq"]}
    model = _toy(env, spec, "GGq")
    amp = amplitude(env, model=model, process="Sz > g g", exclude_particles=["V[_]"], name="ggq",
                    invariants={"p1.p1": "MSz^2", "k1.k1": "0", "p1.k1": "MSz^2/2"})
    ff = project(env, amp, "scalar_to_two_photons", {"k1": "k1", "k2": "k2", "mu": "mu", "nu": "nu"})
    pv = PVExpr.read(ff["form_factors"]["A"]["file"])
    gs, y, mu, mF, mC = 1.2, 0.7, 150.0, 173.0, 300.0
    for mS in (125.0, 500.0):
        pt = {"gs": gs, "yq": y, "mq": mu, "MFq": mF, "MCq": mC, "MSz": mS, "struct1": 1}
        a_f = env["lt"].evaluate(substitute(pv, {"mq": 0}), pt).finite
        a_c = env["lt"].evaluate(substitute(pv, {"yq": 0}), pt).finite
        ref_f = -(gs ** 2 / (8 * math.pi ** 2)) * 0.5 * (y / mF) * A_HALF(mS ** 2 / (4 * mF ** 2))
        ref_c = -(gs ** 2 / (8 * math.pi ** 2)) * 0.5 * (mu / (2 * mC ** 2)) * A_ZERO(mS ** 2 / (4 * mC ** 2))
        assert abs(a_f - ref_f) < 1e-10 * abs(ref_f), (mS, a_f, ref_f)
        assert abs(a_c - ref_c) < 1e-10 * abs(ref_c), (mS, a_c, ref_c)


def test_fermion_vector_vertex_basis_and_ward_identity(env):
    """The full f_in -> f_out gamma vertex at q^2 != 0 (fermion_vector_vertex,
    one-particle irreducible): its sigma_L,R are the dipole preset's at q^2 = 0,
    and with the off-diagonal self-energy Sigma(p) of the same loop the
    photon's Ward identity q_mu Gamma^mu = e Q_f ubar_out [Sigma(p1) - Sigma(p2)] u_in
    holds in both chiralities:
      P_L: m1 FR - m2 FL + q^2 SL = e Q_f [m1 SigmaR(m1^2) + SigmaSL(m1^2) - m2 SigmaL(m2^2) - SigmaSL(m2^2)],
      P_R: m1 FL - m2 FR + q^2 SR = e Q_f [m1 SigmaL(m1^2) + SigmaSR(m1^2) - m2 SigmaR(m2^2) - SigmaSR(m2^2)]."""
    model = _toy(env, SYM_Q_SPEC, "SymQv")
    inv = {"p1.p1": "mi^2", "k1.k1": "mo^2", "p1.k1": "(mi^2 + mo^2 - qq)/2"}
    amp = amplitude(env, model=model, process="Fi > Fo a", exclude_particles=["V[1]"],
                    exclude_topologies=["WFCorrections"], invariants=inv, name="symqv")
    ff = project(env, amp, "fermion_vector_vertex", {"p1": "p1", "p2": "k1", "mu": "mu", "m1": "mi", "m2": "mo"})
    assert set(ff["form_factors"]) == {"FL", "FR", "sigmaL", "sigmaR", "SL", "SR"} and ff["colour"] == "none"
    se = amplitude(env, model=model, process="Fi > Fo", exclude_particles=["V[1]"], amputate_spinors=True,
                   invariants={"p1.p1": "pp"}, name="symqse")
    sf = project(env, se, "fermion_self_energy", {"p": "p1"})
    c = {k: complex(*v) for k, v in SYM_Q_SPEC["parameters"].items()}
    m1, m2, qf, qs, e = 1.777, 0.1057, -0.37, 0.81, 0.30282212
    base = {"mi": m1, "mo": m2, "MFL": 700.0, "MSx": 900.0, "QF": qf, "QS": qs, "e": e, **c}

    def val(d, k, **pt):
        return env["lt"].evaluate(PVExpr.read(d["form_factors"][k]["file"]), {**base, **pt}).finite

    dip = project(env, amplitude(env, model=model, process="Fi > Fo a", exclude_particles=["V[1]"], name="symqd",
                                 invariants={"p1.p1": "mi^2", "k1.k1": "mo^2", "p1.k1": "(mi^2 + mo^2)/2"}),
                  "dipole", {"p1": "p1", "p2": "k1", "mu": "mu"})
    for k in ("sigmaL", "sigmaR"):
        assert abs(val(ff, k, qq=0.0) - val(dip, k)) < 1e-9 * abs(val(dip, k))
    S = {k: {p: val(sf, k, pp=p) for p in (m1 ** 2, m2 ** 2)} for k in ("SigmaL", "SigmaR", "SigmaSL", "SigmaSR")}
    a, b = m1 ** 2, m2 ** 2
    for qq in (-50.0, 3.0e4):
        F = {k: val(ff, k, qq=qq) for k in ("FL", "FR", "SL", "SR")}
        lhs_l, lhs_r = m1 * F["FR"] - m2 * F["FL"] + qq * F["SL"], m1 * F["FL"] - m2 * F["FR"] + qq * F["SR"]
        rhs_l = e * (qf + qs) * (m1 * S["SigmaR"][a] + S["SigmaSL"][a] - m2 * S["SigmaL"][b] - S["SigmaSL"][b])
        rhs_r = e * (qf + qs) * (m1 * S["SigmaL"][a] + S["SigmaSR"][a] - m2 * S["SigmaR"][b] - S["SigmaSR"][b])
        for lhs, rhs in ((lhs_l, rhs_l), (lhs_r, rhs_r)):
            assert abs(lhs - rhs) < 1e-8 * max(abs(rhs), abs(qq * F["SL"])), (qq, lhs, rhs)


#: A charged scalar Ph (Q_H) with a chiral Yukawa to fermions Fa (Q_B + Q_H)
#: and Fb (Q_B), and a trilinear to scalars Ca (Q_C + Q_H) and Cb (Q_C).
SSV_SPEC = {"name": "SSVq", "gauge": "qed",
            "fields": [{"name": "Ph", "spin": 0, "charge": "QH", "mass": "MPh", "mass_value": 300},
                       {"name": "Fa", "spin": "1/2", "charge": "QB + QH", "mass": "MFa", "mass_value": 500},
                       {"name": "Fb", "spin": "1/2", "charge": "QB", "mass": "MFb", "mass_value": 200},
                       {"name": "Ca", "spin": 0, "charge": "QC + QH", "mass": "MCa", "mass_value": 400},
                       {"name": "Cb", "spin": 0, "charge": "QC", "mass": "MCb", "mass_value": 250}],
            "parameters": {"cL": [0.4, 0.1], "cR": [0.25, -0.3], "kap": [120.0, 30.0]},
            "interactions": ["Ph Fabar.(cL PL + cR PR).Fb + h.c.", "-kap Ph Cabar Cb + h.c."]}


def test_scalar_scalar_vector_vertex_ward_identity(env):
    """The off-shell Ph(p1) -> Ph(k1) gamma vertex through the fermion and the
    scalar loops (scalar_scalar_vector_vertex, one-particle irreducible) and
    the Ph self-energy of the same loops (per diagram: the two bubbles add up
    to the whole): the photon's Ward identity
    (p1^2 - p2^2) F + q^2 Fq = F_tree [Sigma(p1^2) - Sigma(p2^2)] at
    off-shell points, F_tree = e Q_H."""
    import sympy as sp
    model = _toy(env, SSV_SPEC, "SSVq")
    inv = {"p1.p1": "s1", "k1.k1": "s2", "p1.k1": "(s1 + s2 - qq)/2"}
    amp = amplitude(env, model=model, process="Ph > Ph a", exclude_particles=["V[1]"],
                    exclude_topologies=["WFCorrections"], invariants=inv, name="ssvq")
    ff = project(env, amp, "scalar_scalar_vector_vertex", {"p1": "p1", "p2": "k1", "mu": "mu"})
    assert set(ff["form_factors"]) == {"F", "Fq"}
    se = amplitude(env, model=model, process="Ph > Ph", exclude_particles=["V[1]"], invariants={"p1.p1": "pp"},
                   name="ssvqse")
    sf = project(env, se, "scalar_self_energy", {}, per_diagram=True)
    assert len(sf["diagrams"]) == 2 and all(set(d["form_factors"]) == {"Sigma"} for d in sf["diagrams"])
    e, qp, qb, qc = 0.30282212, 0.83, -0.41, 0.27
    base = {"MFa": 500.0, "MFb": 200.0, "MCa": 400.0, "MCb": 250.0, "cL": complex(0.4, 0.1),
            "cR": complex(0.25, -0.3), "kap": complex(120.0, 30.0), "QH": qp, "QB": qb, "QC": qc, "e": e}
    tree = complex(sp.sympify(ff["tree"].replace("^", "**")).subs({"e": e, "QH": qp}))
    assert abs(abs(tree) - e * qp) < 1e-12, ff["tree"]

    def val(d, k, **pt):
        return env["lt"].evaluate(PVExpr.read(d["form_factors"][k]["file"]), {**base, **pt}).finite

    parts = sum(env["lt"].evaluate(PVExpr.read(d["form_factors"]["Sigma"]), {**base, "pp": 4.0e4}).finite
                for d in sf["diagrams"])
    assert abs(parts - val(sf, "Sigma", pp=4.0e4)) < 1e-12 * abs(parts)
    for s1, s2, qq in ((4.0e4, 9.0e4, -2.0e4), (1.5e5, 2.0e4, 3.0e4)):
        lhs = (s1 - s2) * val(ff, "F", s1=s1, s2=s2, qq=qq) + qq * val(ff, "Fq", s1=s1, s2=s2, qq=qq)
        rhs = tree * (val(sf, "Sigma", pp=s1) - val(sf, "Sigma", pp=s2))
        assert abs(lhs - rhs) < 1e-8 * abs(rhs), (s1, s2, qq, lhs, rhs)


#: f1, f2 with chiral Yukawas through a complex scalar Sx to the fermions Fa
#: and Fb, a real scalar Hs between Fb and Fa, and Hs's tree coupling to f2 f1.
FFS_SPEC = {"name": "FFSv", "gauge": "none",
            "fields": [{"name": "f1", "spin": "1/2", "mass": "m1", "mass_value": 50},
                       {"name": "f2", "spin": "1/2", "mass": "m2", "mass_value": 20},
                       {"name": "Hs", "spin": 0, "mass": "MHs", "mass_value": 125, "self_conjugate": True},
                       {"name": "Fa", "spin": "1/2", "mass": "MFa", "mass_value": 600},
                       {"name": "Fb", "spin": "1/2", "mass": "MFb", "mass_value": 400},
                       {"name": "Sx", "spin": 0, "mass": "MSx", "mass_value": 700}],
            "parameters": {"aL": [0.4, 0.1], "aR": [0.25, -0.3], "bL": [0.3, 0.2], "bR": [-0.15, 0.05],
                           "cL": [0.5, -0.2], "cR": [0.15, 0.35], "yL": 0.1, "yR": 0.2},
            "interactions": ["Sx Fabar.(aL PL + aR PR).f1 + h.c.", "Sx Fbbar.(bL PL + bR PR).f2 + h.c.",
                             "Hs Fbbar.(cL PL + cR PR).Fa + h.c.", "Hs f2bar.(yL PL + yR PR).f1 + h.c."]}
#: The off-diagonal self-energy f1 -> f2 through one fermion FH and Sx.
FFS_SE_SPEC = {"name": "FFSse", "gauge": "none",
               "fields": [FFS_SPEC["fields"][0], FFS_SPEC["fields"][1],
                          {"name": "FH", "spin": "1/2", "mass": "MF", "mass_value": 500},
                          {"name": "Sx", "spin": 0, "mass": "MSx", "mass_value": 700}],
               "parameters": {k: FFS_SPEC["parameters"][k] for k in ("aL", "aR", "bL", "bR")},
               "interactions": ["Sx FHbar.(aL PL + aR PR).f1 + h.c.", "Sx FHbar.(bL PL + bR PR).f2 + h.c."]}


def test_fermion_scalar_vertex_uv_pole_and_zero_momentum_insertion(env):
    """f1(p1) -> f2(k1) Hs (fermion_scalar_vertex, one-particle irreducible),
    M = ubar(k1) (GL P_L + GR P_R) u(p1):
      - the tree of Hs f2bar (yL P_L + yR P_R) f1 + h.c. is {yL, yR};
      - the UV pole of the Fa-Fb-Sx triangle (y = 0) is the C00 term,
        gamma^a (cL P_L + cR P_R) gamma_a = D (cL P_R + cR P_L): GL = -aL cR conj(bR)/(16 pi^2),
        GR = -aR cL conj(bL)/(16 pi^2) times Delta;
      - at q = 0 (m1 = m2 = m, p1 = p2) an insertion i c (cL = cR = c) on the fermion line is a
        divided difference, (kslash - Mb)^-1 (kslash - Ma)^-1 = [(kslash - Mb)^-1 - (kslash - Ma)^-1]/(Mb - Ma),
        so with the f1 -> f2 self-energy Sigma(p; MF) of one fermion FH and Sx,
        GL + GR = -c [X(MFb) - X(MFa)]/(MFb - MFa), X = m (SigmaL + SigmaR) + SigmaSL + SigmaSR at p^2 = m^2
        (ubar gamma5 u = 0 at p1 = p2: only GL + GR is fixed there)."""
    import sympy as sp
    from tools.oneloop.pvexpr import evaluate, pv_mpmath
    model = _toy(env, FFS_SPEC, "FFSv")
    inv = {"p1.p1": "m1^2", "k1.k1": "m2^2", "p1.k1": "(m1^2 + m2^2 - qq)/2"}
    amp = amplitude(env, model=model, process="f1 > f2 Hs", exclude_topologies=["WFCorrections"], invariants=inv,
                    name="ffsv")
    ff = project(env, amp, "fermion_scalar_vertex", {"p1": "p1", "p2": "k1"})
    assert set(ff["form_factors"]) == {"GL", "GR"} and ff["colour"] == "none"
    assert sp.sympify(ff["tree"].replace("{", "[").replace("}", "]")) == list(sp.symbols("yL yR")), ff["tree"]
    aL, aR, bL, bR, cL, cR = sp.symbols("aL aR bL bR cL cR")
    pole = {"GL": -aL * cR * sp.conjugate(bR) / (16 * sp.pi ** 2), "GR": -aR * cL * sp.conjugate(bL) / (16 * sp.pi ** 2)}
    for k, ref in pole.items():
        got = PVExpr.read(ff["form_factors"][k]["file"]).uv_pole().subs({"yL": 0, "yR": 0})
        assert sp.simplify(got - ref) == 0, (k, got)
    se = amplitude(env, model=_toy(env, FFS_SE_SPEC, "FFSse"), process="f1 > f2", amputate_spinors=True,
                   invariants={"p1.p1": "pp"}, name="ffsse")
    sf = project(env, se, "fermion_self_energy", {"p": "p1"})
    c = {k: complex(*v) for k, v in FFS_SPEC["parameters"].items() if isinstance(v, list)}
    cc, m = complex(0.3, 0.2), 60.0

    def mp(d, k, pt):
        return complex(evaluate(PVExpr.read(d["form_factors"][k]["file"]), pt, lambda n, a: pv_mpmath(n, a)).finite)

    pt = {**c, "cL": cc, "cR": cc, "yL": 0.0, "yR": 0.0, "MHs": 125.0, "MFa": 600.0, "MFb": 400.0, "MSx": 700.0, "m1": m, "m2": m,
          "qq": 0.0}
    lhs = mp(ff, "GL", pt) + mp(ff, "GR", pt)

    def X(MF):
        p = {**c, "MF": MF, "MSx": 700.0, "pp": m * m}
        return m * (mp(sf, "SigmaL", p) + mp(sf, "SigmaR", p)) + mp(sf, "SigmaSL", p) + mp(sf, "SigmaSR", p)

    rhs = -cc * (X(400.0) - X(600.0)) / (400.0 - 600.0)
    assert abs(lhs - rhs) < 1e-10 * abs(rhs), (lhs, rhs)


#: A charged vector Wc between the fermions F1 and F2 (charges QF, QF - QW).
VVV_SPEC = {"name": "VVVt", "gauge": "qed",
            "fields": [{"name": "F1", "spin": "1/2", "mass": "MF1", "mass_value": 170, "charge": "QF"},
                       {"name": "F2", "spin": "1/2", "mass": "MF2", "mass_value": 40, "charge": "QF - QW"},
                       {"name": "Wc", "spin": 1, "mass": "MWc", "mass_value": 80, "charge": "QW"}],
            "parameters": {"QF": 0.67, "QW": 1.0, "gL": [0.45, 0.1], "gR": [0.12, -0.2]},
            "interactions": ["Wc[mu] F1bar.Ga[mu].(gL PL + gR PR).F2 + h.c."]}


def test_vector_vector_vector_vertex_tree_uv_and_ward_identity(env):
    """W(p1) -> W(k1) gamma through the F1-F2 loop (vector_vector_vector_vertex, one-particle
    irreducible): the tree is Yang-Mills, F1 = -e QW, F3 = 2 F1; the loop's UV poles keep that
    ratio (F3 - 2 F1, the magnetic combination, is finite); and the photon's Ward identity
    with both W on shell, q_mu M^{alpha beta mu} = 0, gives F1q = 0, F4 = q^2 F2q/2 and
    F5 = -q^2 F7q at any q^2."""
    import sympy as sp
    model = _toy(env, VVV_SPEC, "VVVt")
    inv = {"p1.p1": "MWc^2", "k1.k1": "MWc^2", "p1.k1": "MWc^2 - qq/2"}
    amp = amplitude(env, model=model, process="Wc > Wc a", exclude_particles=["V[_]"],
                    exclude_topologies=["WFCorrections"], invariants=inv, name="vvvt")
    ff = project(env, amp, "vector_vector_vector_vertex",
                 {"p1": "p1", "p2": "k1", "alpha": "mu", "beta": "nu", "mu": "rho", "M1": "MWc", "M2": "MWc"})
    assert set(ff["form_factors"]) == {"F1", "F1q", "F2", "F2q", "F3", "F4", "F5", "F6", "F7", "F7q"}
    e, qw = sp.symbols("e QW")
    t1, t3 = sp.sympify(ff["tree"].replace("{", "[").replace("}", "]"))
    assert sp.simplify(t1 + e * qw) == 0 and sp.simplify(t3 - 2 * t1) == 0, ff["tree"]
    assert ff.get("odd_left") in (None, "0")
    uv = {k: PVExpr.read(v["file"]).uv_pole() for k, v in ff["form_factors"].items()}
    assert uv["F1"] != 0 and sp.simplify(uv["F3"] - 2 * uv["F1"]) == 0
    base = {"e": 0.30282212, "QF": 0.67, "QW": 1.0, "gL": complex(0.45, 0.1), "gR": complex(0.12, -0.2),
            "MF1": 170.0, "MF2": 40.0, "MWc": 80.0}

    def val(k, **pt):
        return env["lt"].evaluate(PVExpr.read(ff["form_factors"][k]["file"]), {**base, **pt}).finite

    for qq in (-3000.0, 3.0e5):
        F = {k: val(k, qq=qq) for k in ff["form_factors"]}
        scale = max(abs(x) for x in F.values())
        assert abs(F["F1q"]) < 1e-12 * scale
        assert abs(F["F4"] - qq * F["F2q"] / 2) < 1e-12 * scale
        assert abs(F["F5"] + qq * F["F7q"]) < 1e-10 * abs(F["F5"])


#: A light fermion fl with an F-S loop (complex chiral couplings), and a
#: real scalar Sz with a Yukawa to the heavy fermion.
SE_SPEC = {"name": "SEgen", "gauge": "none",
           "fields": [{"name": "fl", "spin": "1/2", "mass": "ml", "mass_value": 5},
                      {"name": "FH", "spin": "1/2", "mass": "MFL", "mass_value": 300},
                      {"name": "Sx", "spin": 0, "mass": "MSx", "mass_value": 450},
                      {"name": "Sz", "spin": 0, "self_conjugate": True, "mass": "MSz", "mass_value": 125}],
           "parameters": {"cL": [0.4, 0.1], "cR": [0.25, -0.3], "y": 0.7},
           "interactions": ["Sx FHbar.(cL PL + cR PR).fl + h.c.", "-y Sz FHbar.FH"]}


def test_fermion_and_scalar_self_energy_presets(env):
    """[Denner] eq. (3.6) normalisation, Gamma = i(pslash - m) + i Sigma and
    i(p^2 - M^2) + i Sigma: for L = S Fbar (cL P_L + cR P_R) f + h.c.,
    Sigma_L = -|cL|^2 B1(p^2; MFL^2, MSx^2)/(16 pi^2), Sigma^S_L = MFL cL
    conj(cR) B0/(16 pi^2) (L <-> R for the others); for L = -y S Fbar F,
    Sigma = -2 y^2 [2 A0(MFL^2) + (4 MFL^2 - p^2) B0(p^2; MFL^2, MFL^2)]/(16 pi^2)
    ((B.2), the fermion loop of the Higgs self-energy, y = e m_f/(2 s_W M_W))."""
    toy, model = _toy_from_spec(env, SE_SPEC)
    amp = amplitude(env, model=model["manifest_file"], process="fl > fl", invariants={"p1.p1": "pp"},
                    amputate_spinors=True, name="sef")
    ff = project(env, amp, "fermion_self_energy", {"p": "p1"})
    assert set(ff["form_factors"]) == {"SigmaL", "SigmaR", "SigmaSL", "SigmaSR"}
    cL, cR = complex(0.4, 0.1), complex(0.25, -0.3)
    k = 1 / (16 * math.pi ** 2)
    for pp in (3.0e4, 9.0e5, -2.0e4):
        pt = {"pp": pp, "MFL": 300.0, "MSx": 450.0, "cL": cL, "cR": cR}
        b0, b1 = (one_integral(env, f, [pp, 300.0 ** 2, 450.0 ** 2]) for f in ("B0", "B1"))
        ref = {"SigmaL": -abs(cL) ** 2 * b1 * k, "SigmaR": -abs(cR) ** 2 * b1 * k,
               "SigmaSL": 300.0 * cL * cR.conjugate() * b0 * k, "SigmaSR": 300.0 * cR * cL.conjugate() * b0 * k}
        for name, r in ref.items():
            got = env["lt"].evaluate(PVExpr.read(ff["form_factors"][name]["file"]), pt).finite
            assert abs(got - r) < 1e-12 * abs(r), (name, pp, got, r)
    amp = amplitude(env, model=model["manifest_file"], process="Sz > Sz", invariants={"p1.p1": "pp"},
                    name="ses", exclude_topologies=["Tadpoles"])
    ff = project(env, amp, "scalar_self_energy", {})
    pv = PVExpr.read(ff["form_factors"]["Sigma"]["file"])
    for pp in (1.0e4, 5.0e5):
        a0 = one_integral(env, "A0", [300.0 ** 2])
        b0 = one_integral(env, "B0", [pp, 300.0 ** 2, 300.0 ** 2])
        ref = -2 * 0.7 ** 2 * (2 * a0 + (4 * 300.0 ** 2 - pp) * b0) * k
        got = env["lt"].evaluate(pv, {"pp": pp, "MFL": 300.0, "y": 0.7}).finite
        assert abs(got - ref) < 1e-12 * abs(ref), (pp, got, ref)
    from tools.oneloop import ProjectFormFactors
    bad = ProjectFormFactors(base_directory=env["base"], wolframscript_path=env["ws"], amplitude=amp["files"]["pvexpr"],
                             preset="fermion_self_energy", params={"p": "p1"})._run()
    assert "Invalid Input" in bad and "fermion two-point" in bad


def one_integral(env, function, args):
    return env["lt"].integrals([{"function": function, "args": args}])[0].finite


def test_verify_result_dipole(env):
    """VerifyResult on b -> s gamma: the right C7 agrees; a flipped sign, a
    factor 2, the photon-on-Phi diagram left out, and sigma_L for sigma_R are
    each caught and named. C7 for H_eff = -L_eff = C7 (e mb/16 pi^2) sbar
    sigma^{mu nu} P_R b F_{mu nu} is sigma_R/(2N) = 8 pi^2 i sigma_R^Lavoura/mb."""
    import math
    from tools.oneloop import VerifyResult
    from tools.oneloop.tests import lavoura as lv
    sL, sR = _oct_lavoura("a")
    c7 = 8 * math.pi ** 2 * 1j * sR / 4.8
    # the photon on Chi only (Q_B = 0): the diagram with the photon on Phi* missing
    _, sR_chi = lv.sigmas(4.8, 0.5, 650.0, 950.0, -4 / 3, 0.0, -0.4, -complex(0.02, 0.01), -0.25, -0.1)
    claims = {"C7": [c7.real, c7.imag], "C7:sign": [-c7.real, -c7.imag], "C7:factor2": [2 * c7.real, 2 * c7.imag],
              "C7:missing": "8*pi**2*I*sRchi/mb", "sigma_L": [(1j * 0.30282212 * sR).real, (1j * 0.30282212 * sR).imag]}
    out = call(VerifyResult, env, model=OCT_SPEC, quantity="dipole", process="bq- > sq- a", claims=claims,
               point={**OCT_POINT, "sRchi": [sR_chi.real, sR_chi.imag]}, name="vfc",
               feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    c = out["claims"]
    assert out["verdict"] == "disagree" and c["C7"]["verdict"] == "agree", out
    assert c["C7"]["rel_diff"] < 1e-8
    assert "overall sign" in c["C7:sign"]["diagnosis"][0]
    assert "factor 2" in c["C7:factor2"]["diagnosis"][0]
    assert any("Phi, Phi" in t and "missing" in t for t in c["C7:missing"]["diagnosis"]), c["C7:missing"]
    assert "L and R swapped" in c["sigma_L"]["diagnosis"][0]
    assert len(out["per_diagram"]) == 2 and "engines" in out["validated"] and out["validated"]["model_lint"] == "ok"
    # a convention stated as D = d + i e Q A flips the toolkit's C7
    flipped = call(VerifyResult, env, model=OCT_SPEC, quantity="dipole", process="bq- > sq- a",
                   claims={"C7": [-c7.real, -c7.imag]}, point=OCT_POINT, conventions={"gauge_sign": "plus"},
                   name="vfc2", feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    assert flipped["verdict"] == "agree", flipped
    # fail closed: a symbol without a value is no verdict
    blind = call(VerifyResult, env, model=OCT_SPEC, quantity="dipole", process="bq- > sq- a",
                 claims={"C7": [c7.real, c7.imag]}, point={k: v for k, v in OCT_POINT.items() if k != "e"},
                 name="vfc3", feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    assert blind["verdict"] == "cannot_verify" and "'e'" in blind["reason"]


def test_verify_result_four_fermion(env):
    """VerifyResult on the Delta F = 2 box (own point): H_eff = C (sbar g^mu P_L d)(sbar g_mu
    P_L d), C = (lamd lams)^2/(128 pi^2 mS^2) G(mF^2/mS^2) [Dorsner et al.]; the
    sign of L_eff and the identical-bilinear 1/2 are caught."""
    import math
    from tools.oneloop import VerifyResult
    spec = {"name": "DF2v", "gauge": "none",
            "fields": [{"name": "dq", "spin": "1/2", "colour": 3, "mass": "Md", "mass_value": 0},
                       {"name": "sq", "spin": "1/2", "colour": 3, "mass": "Ms", "mass_value": 0},
                       {"name": "FF", "spin": "1/2", "colour": 3, "mass": "MF", "mass_value": 500},
                       {"name": "SS", "spin": 0, "mass": "MSc", "mass_value": 900}],
            "parameters": {"lamd": 0.7, "lams": 0.25},
            "interactions": ["-lamd FFbar.PL.dq SSbar + h.c.", "-lams FFbar.PL.sq SSbar + h.c."]}
    x = (500 / 900) ** 2
    C = (0.7 * 0.25) ** 2 / (128 * math.pi ** 2 * 900 ** 2) * ((1 + x) / (1 - x) ** 2 + 2 * x * math.log(x) / (1 - x) ** 3)
    out = call(VerifyResult, env, model=spec, quantity="four_fermion", process="dq sq~ > sq dq~",
               claims={"C": C, "C:lagrangian": -C, "C:no_half": 2 * C}, conventions={"dirac": "VLL"},
               point={"Md": 0, "Ms": 0, "MF": 500, "MSc": 900, "lamd": 0.7, "lams": 0.25}, name="vdf2",
               feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    c = out["claims"]
    assert c["C"]["verdict"] == "agree" and c["C"]["rel_diff"] < 1e-10, out
    assert "overall sign" in c["C:lagrangian"]["diagnosis"][0]
    assert any("identical-bilinear" in t or "factor 2" in t for t in c["C:no_half"]["diagnosis"])
    assert out["validated"]["fermi"].startswith("crossed = -direct")
    assert out["conventions"]["used"]["structure"].startswith("[ubar(k1) gamma^mu P_L u(p1)] [vbar(p2) gamma^mu P_L")


def test_verify_result_scalar_to_two_photons(env):
    """VerifyResult on S -> gamma gamma (own point) against [Djouadi]: |A| from
    A_1/2 and A_0 (N_c = 3, Q = 2/3; Q = 1), |A5| from A^A_1/2; the photon's
    Ward identity is among what it checks."""
    from tools.oneloop import VerifyResult
    spec = {"name": "SAAv", "gauge": "qed",
            "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True, "mass": "MSz", "mass_value": 300},
                       {"name": "Fq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass": "MFq", "mass_value": 180},
                       {"name": "ph", "spin": 0, "charge": 1, "mass": "Mph", "mass_value": 220}],
            "parameters": {"y": 0.6, "yP": 0.3, "kap": 150},
            "interactions": ["-y Sz Fqbar.Fq", "-I yP Sz Fqbar.g5.Fq", "-kap Sz phbar ph"]}
    e, mS, mF, mph, y, yP, kap = 0.30282212, 300.0, 180.0, 220.0, 0.6, 0.3, 150.0
    alpha = e * e / (4 * math.pi)
    tf, ts = mS ** 2 / (4 * mF ** 2), mS ** 2 / (4 * mph ** 2)
    a_f = alpha / (2 * math.pi) * 3 * (4 / 9) * (y / mF) * A_HALF(tf)
    a_s = alpha / (2 * math.pi) * (kap / (2 * mph ** 2)) * A_ZERO(ts)
    a5 = alpha / (2 * math.pi) * 3 * (4 / 9) * (yP / mF) * 2 * f_dj(tf) / tf
    out = call(VerifyResult, env, model=spec, quantity="scalar_to_vv", process="Sz > a a",
               claims={"abs_A": abs(a_f + a_s), "abs_A5": abs(a5), "abs_A:no_scalar": abs(a_f)},
               point={"MSz": mS, "MFq": mF, "Mph": mph, "y": y, "yP": yP, "kap": kap, "e": e}, name="vsaa",
               feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    c = out["claims"]
    assert c["abs_A"]["verdict"] == "agree" and c["abs_A5"]["verdict"] == "agree", out
    assert c["abs_A:no_scalar"]["verdict"] == "disagree"
    assert out["validated"]["ward"].startswith("the photon's Ward identity holds")


def test_verify_result_s_to_z_gamma(env):
    """VerifyResult on S -> Z gamma (SZA_SPEC and the independent calculation's
    numbers, above the charged-scalar threshold): the Ward identity holds, the
    width and |A5| agree; the gamma gamma width formula used for Z gamma is
    named as such."""
    from tools.oneloop import VerifyResult
    width = 7.48091654024685e-5
    mS, mZ = SZA_POINT["MSz"], SZA_POINT["MZ"]
    gg_form = width * 0.5 / (1 - mZ ** 2 / mS ** 2) ** 3
    out = call(VerifyResult, env, model=SZA_SPEC, quantity="scalar_to_vv", process="Sz > Z a",
               claims={"width": width, "abs_A5": 2.88223772348484e-6, "width:gg_formula": gg_form},
               point=SZA_POINT, name="vsza", feynrules_path=_fr(), looptools_path=env["lt_prefix"])
    c = out["claims"]
    assert c["width"]["verdict"] == "agree" and c["abs_A5"]["verdict"] == "agree", out
    assert "other final state" in c["width:gg_formula"]["diagnosis"][0]
    assert out["validated"]["ward"].startswith("the photon's Ward identity holds")
    assert "LoopTools alone" in out["validated"]["engines"]


def _fr():
    from config_resolve import resolve_path
    fr = resolve_path("feynrules_path")
    if not fr or not Path(fr, "FeynRules.m").is_file():
        pytest.skip("feynrules_path not configured")
    return fr
