"""
# test_looptools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

LoopTools through the driver, against textbook results, and the two tools.
Skips without looptools_path.

References:
  [Denner]  A. Denner, Fortschr. Phys. 41 (1993) 307 [arXiv:0709.1075],
            sect. 4: A0, B0, B0 at p^2 = 0, B0' and its IR-divergent limit.
  [BD]      W. Beenakker, A. Denner, Nucl. Phys. B338 (1990) 349: the soft
            (photon-mass regularised) C0.
  [LT]      T. Hahn, LoopTools 2.16 manual (feynarts.de/looptools), sect. 4:
            Delta, mu, lambda and the eps coefficients.
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1 [hep-ph/0503172], eq. (2.18).
"""

import json
import math

import pytest
import sympy as sp

from tools.oneloop.looptools import Settings, stability
from tools.oneloop.pvexpr import FUNCTIONS, PVExpr, pv_mpmath
from tools.oneloop.tests.test_pvexpr import b0_feynman, f_tau


def one(lt, function, args, **settings):
    return lt.integrals([{"function": function, "args": args}], Settings(**settings))[0]


# ── textbook values ──────────────────────────────────────────────────────

def test_a0(looptools):
    """[Denner] A0(m^2) = m^2 (Delta + 1 - log(m^2/mu^2)); the UV pole is m^2."""
    v = one(looptools, "A0", [2.3], mudim=1.7)
    assert abs(v.finite - 2.3 * (1 - math.log(2.3 / 1.7))) < 1e-13
    assert abs(v.eps1 - 2.3) < 1e-15


@pytest.mark.parametrize("p2", [1.1, 4.0, 7.9])
def test_b0_three_regions(looptools, p2):
    """B0(p^2; 9/4, 1/4) below, at and above the threshold p^2 = 4 against the
    Feynman-parameter integral [Denner]; above it B0 has Im B0 = pi beta."""
    v = one(looptools, "B0", [p2, 2.25, 0.25])
    if p2 == 4.0:
        exact = 2 - math.log(0.75) + 0.5 * math.log(1 / 3)
    else:
        exact = b0_feynman(p2, 2.25, 0.25)
    assert abs(v.finite - exact) < 1e-13
    if p2 > 4:
        lam = (p2 - 4.0) * (p2 - 1.0)            # Kallen(p2, 9/4, 1/4)
        assert abs(v.finite.imag - math.pi * math.sqrt(lam) / p2) < 1e-13


def test_b0_uv_coefficient_is_one(looptools):
    """[LT] with uvdiv = 1 the eps^-1 coefficient of B0 is the UV pole, 1;
    setting Delta shifts the finite part by exactly Delta."""
    v = one(looptools, "B0", [3.0, 1.0, 2.0])
    assert v.eps1 == 1 and v.eps2 == 0
    w = one(looptools, "B0", [3.0, 1.0, 2.0], delta=0.37)
    assert abs((w.finite - v.finite) - 0.37) < 1e-14


def test_b0_at_zero_momentum(looptools):
    """[Denner] B0(0; m0^2, m1^2) = Delta + 1 - (m0^2 log m0^2 - m1^2 log m1^2)/(m0^2 - m1^2)
    at mu = 1, and B0(0; m^2, m^2) = Delta - log m^2."""
    a, b = 2.7, 0.6
    v = one(looptools, "B0", [0, a, b])
    assert abs(v.finite - (1 - (a * math.log(a) - b * math.log(b)) / (a - b))) < 1e-13
    assert abs(one(looptools, "B0", [0, a, a]).finite + math.log(a)) < 1e-13


def test_db0_against_finite_differences(looptools):
    """DB0 = dB0/dp^2, by a central difference of B0 (below threshold)."""
    p2, a, b, h = 1.3, 2.0, 1.5, 1e-4
    d = one(looptools, "DB0", [p2, a, b]).finite
    fd = (one(looptools, "B0", [p2 + h, a, b]).finite - one(looptools, "B0", [p2 - h, a, b]).finite) / (2 * h)
    assert abs(d - fd) < 1e-8


def test_d0_at_zero_momenta_by_partial_fractions(looptools):
    """At zero external momenta 1/prod(q^2 - m_i^2) splits into partial
    fractions, so D0 is the third divided difference of A0:
    D0 = -sum_i m_i^2 log m_i^2 / prod_{j != i} (m_i^2 - m_j^2), mu independent."""
    ms = [1.1, 2.3, 3.7, 0.6]
    exact = -sum(a * math.log(a) / math.prod(a - b for b in ms if b != a) for a in ms)
    for mu2 in (1.0, 40.0):
        assert abs(one(looptools, "D0", [0] * 6 + ms, mudim=mu2).finite - exact) < 1e-14


def test_c0_h_to_gamma_gamma(looptools):
    """C0(0, 0, mh^2; mt^2, mt^2, mt^2) = -(2/mh^2) f(tau) [Djouadi], below and
    above the top threshold (complex)."""
    for mh in (1.5, 3.1):
        v = one(looptools, "C0", [0, 0, mh ** 2, 1, 1, 1]).finite
        assert abs(v - (-2 / mh ** 2) * f_tau(4 / mh ** 2)) < 1e-14


def test_soft_c0_lambda_dependence(looptools):
    """[BD] The photon exchanged between two on-shell legs (p1^2 = (p1+p2)^2 = m^2,
    s = p2^2 < 0): C0(m^2, s, m^2; lambda^2, m^2, m^2) depends on lambda only
    through -x log(x)/(m^2 (1 - x^2)) log(lambda^2), x = (beta - 1)/(beta + 1),
    beta = sqrt(1 - 4 m^2/s). The sign is also fixed independently here: the
    Feynman-parameter integral at small finite lambda agrees. In dimensional
    regularisation the same coefficient is the eps^-1 pole."""
    m2, s = 1.3, -2.7
    beta = math.sqrt(1 - 4 * m2 / s)
    x = (beta - 1) / (beta + 1)
    coeff = -x * math.log(x) / (m2 * (1 - x * x))
    hi = one(looptools, "C0", [m2, s, m2, 0, m2, m2], lam=1e-3).finite
    lo = one(looptools, "C0", [m2, s, m2, 0, m2, m2], lam=1e-7).finite
    assert abs((hi - lo) / math.log(1e4) - coeff) < 1e-12
    mp_hi = pv_mpmath("C0", [m2, s, m2, 1e-3, m2, m2]).finite
    mp_lo = pv_mpmath("C0", [m2, s, m2, 1e-5, m2, m2]).finite
    assert abs((mp_hi - mp_lo) / math.log(100) - coeff) < 0.01 * abs(coeff)
    dr = one(looptools, "C0", [m2, s, m2, 0, m2, m2], lam=0.0)
    assert abs(dr.eps1 - coeff) < 1e-12 and dr.eps2 == 0


def test_db0_ir_limit(looptools):
    """[Denner] dB0/dp^2 (m^2; lambda^2, m^2) = -(1/m^2)(1 + log(lambda^2/m^2)/2), the
    derivative entering the on-shell fermion field renormalisation."""
    m2, lam = 1.7, 1e-6
    v = one(looptools, "DB0", [m2, 0, m2], lam=lam).finite
    assert abs(v - (-(1 / m2) * (1 + 0.5 * math.log(lam / m2)))) < 1e-12


# ── every function against the Feynman-parameter integrals ───────────────

POINTS = {"A": [2.3], "B": [1.1, 2.25, 0.25], "C": [0.3, 0.7, 2.5, 2.0, 1.5, 3.0],
          "D": [0.1, 0.1, 0.1, 0.1, 2.0, -0.5, 3.0, 2.5, 4.0, 3.5]}


def test_tensor_coefficients_against_feynman_parameters(looptools):
    """Every A, B, B', C (to rank 4) and D (to rank 2) coefficient from LoopTools
    against the general Feynman-parameter formula in pvexpr, at physical
    kinematics below thresholds and mu^2 = 1.7. This pins the tensor basis
    (k_i), the signs and the UV coefficients."""
    names = [n for n, f in FUNCTIONS.items()
             if f.family != "D" or (f.rank <= 2 and f.indices in ("0", "1", "00", "12"))]
    calls = [{"function": n, "args": POINTS[FUNCTIONS[n].family]} for n in names]
    values = looptools.integrals(calls, Settings(mudim=1.7))
    for name, v in zip(names, values):
        ref = pv_mpmath(name, POINTS[FUNCTIONS[name].family], mu2_value=1.7, dps=15)
        assert abs(v.finite - ref.finite) <= 1e-9 * abs(ref.finite), name
        assert abs(v.eps1 - ref.eps1) < 1e-10, name
        assert not v.fallback, name      # LoopTools' own values, not the fallback


def test_unphysical_kinematics_are_flagged(looptools):
    """(p1+p2)^2 = 1.9 with p1^2 = 0.3, p2^2 = 0.7 has no real momenta; LoopTools'
    two C0 implementations disagree there, so the Feynman-parameter integral
    is taken instead and reported."""
    v = one(looptools, "C0", [0.3, 0.7, 1.9, 2.0, 1.5, 3.0])
    assert v.fallback and "no real momenta" in v.fallback[0]
    assert abs(v.finite - pv_mpmath("C0", [0.3, 0.7, 1.9, 2.0, 1.5, 3.0]).finite) < 1e-12 * abs(v.finite)
    ok = one(looptools, "C0", [0.3, 0.7, 2.5, 2.0, 1.5, 3.0])
    assert not ok.warnings and not ok.fallback


# ── stability checks ─────────────────────────────────────────────────────

def test_stability_of_a_uv_divergent_and_a_finite_combination(looptools):
    B0 = sp.Function("B0")
    div = PVExpr.from_sympy(B0(sp.Symbol("s"), 1, 1))
    out = stability(looptools, div, {"s": 1.1})
    assert out["mu"]["verdict"] == "ok" and out["uv"]["verdict"] == "ok"
    assert abs(out["mu"]["finite_difference"][0] - math.log(1e4)) < 1e-10
    fin = PVExpr.from_sympy(B0(sp.Symbol("s"), 1, 1) - B0(0, 1, 1))
    out = stability(looptools, fin, {"s": 1.1})
    assert out["mu"]["verdict"] == "ok" and abs(out["mu"]["finite_difference"][0]) < 1e-12


def test_stability_detects_ir_divergence(looptools):
    e = PVExpr.from_sympy(sp.Function("C0")(1.3, -2.7, 1.3, 0, 1.3, 1.3))
    out = stability(looptools, e, {}, Settings(lam=1e-4))
    assert out["lambda"]["verdict"] == "ir_divergent"
    assert out["lambda"]["log_lambda2_coefficient"][0] > 0


# ── the tools ────────────────────────────────────────────────────────────

def test_evaluate_loop_integrals_tool(looptools, looptools_prefix, tmp_path):
    from tools.oneloop import EvaluateLoopIntegrals
    tool = EvaluateLoopIntegrals(base_directory=str(tmp_path), looptools_path=looptools_prefix,
                                 integrals=[{"function": "B0", "args": [7.9, 2.25, 0.25]},
                                            {"function": "C0", "args": [0, 0, 9.61, 1, 1, 1]}])
    out = json.loads(tool._run())
    assert out["status"] == "ok"
    b0 = complex(*out["results"][0]["finite"])
    assert abs(b0 - b0_feynman(7.9, 2.25, 0.25)) < 1e-13
    assert out["results"][0]["eps^-1"] == [1.0, 0.0]
    bad = EvaluateLoopIntegrals(base_directory=str(tmp_path), looptools_path=looptools_prefix,
                                integrals=[{"function": "C3", "args": [1]}])
    assert "unknown function" in bad._run()


def test_evaluate_one_loop_numeric_tool(looptools, looptools_prefix, tmp_path):
    """The h -> gamma gamma top triangle written as a pvexpr: value, checks,
    and the mpmath engine agreeing below threshold."""
    from tools.oneloop import EvaluateOneLoopNumeric
    mh, mt = sp.symbols("mh mt", positive=True)
    e = PVExpr.from_sympy(mt ** 2 * sp.Function("C0")(0, 0, mh ** 2, mt ** 2, mt ** 2, mt ** 2)
                          + sp.Function("B0")(mh ** 2, mt ** 2, mt ** 2))
    e.write(tmp_path / "amp.json")
    kw = dict(base_directory=str(tmp_path), looptools_path=looptools_prefix,
              pvexpr_file="amp.json", points=[{"mh": 1.5, "mt": 1.0}])
    out = json.loads(EvaluateOneLoopNumeric(**kw)._run())
    assert out["status"] == "ok" and out["uv_pole"] == "1"
    pt = out["points"][0]
    assert pt["checks"]["mu"]["verdict"] == "ok" and pt["checks"]["uv"]["verdict"] == "ok"
    lt = complex(*pt["value"]["finite"])
    mpv = json.loads(EvaluateOneLoopNumeric(**kw, engine="mpmath")._run())["points"][0]
    assert abs(lt - complex(*mpv["value"]["finite"])) < 1e-12
    missing = EvaluateOneLoopNumeric(**{**kw, "points": [{"mh": 1.5}]})._run()
    assert "no value for mt" in missing


def test_integral_arguments_as_expressions_or_refused():
    """Numbers given as strings ("400^2") evaluate; symbols ("MF^2") are
    refused with the tools that take them."""
    from tools.oneloop.looptools_tools import _number
    assert _number("400^2", 0) == 160000.0 and _number(2, 0) == 2.0
    with pytest.raises(ValueError, match="ComputeLoopIntegral"):
        _number("MF^2", 0)


# ── ill-conditioned Gram determinants (b -> s gamma) ─────────────────────

#: b -> s gamma through a chi-Phi loop, F2 after ProjectFormFactors (dipole,
#: tree_coupling 1, Ms = 0): three tensor coefficients at q^2 = 0 with a
#: light external b, Gram ratio |det G|/scale^2 = mb^4/(4 MPhi^4).
BSG_F2 = PVExpr.from_sympy(sp.sympify(
    "Mb**2*ab*asc*e*struct1/(48*pi**2) * (C1(0, Mb**2, 0, MPhi**2, MPhi**2, MChi**2)"
    " + C11(0, Mb**2, 0, MPhi**2, MPhi**2, MChi**2) + C12(Mb**2, 0, 0, MChi**2, MPhi**2, MPhi**2))",
    locals={n: sp.Function(n) for n in ("C1", "C11", "C12")}))
BSG_POINT = {"MChi": 800.0, "MPhi": 1200.0, "ab": 0.5, "asc": 0.3, "e": 1.0, "struct1": 1.0}


def bsg_f2_truth(mb):
    """Leading order in mb (Hisano's F2(x)):
    C7 = ab as J(x)/(12 MPhi^2), J(x) = (1 - 6x + 3x^2 + 2x^3 - 6x^2 log x)/(6 (1-x)^4),
    and F2 = 2 mb^2 C7/(16 pi^2) in the tool's normalisation (e = 1)."""
    x = (800.0 / 1200.0) ** 2
    j = (1 - 6 * x + 3 * x * x + 2 * x ** 3 - 6 * x * x * math.log(x)) / (6 * (1 - x) ** 4)
    return 2 * mb * mb * 0.5 * 0.3 * j / (12 * 1200.0 ** 2) / (16 * math.pi ** 2)


def test_gram_conditioning():
    from tools.oneloop.pvexpr import gram_conditioning
    r = gram_conditioning("C11", [0, 4.18 ** 2, 0, 1200.0 ** 2, 1200.0 ** 2, 800.0 ** 2])
    assert r == pytest.approx(4.18 ** 4 / 4 / 1200.0 ** 4, rel=1e-12)
    assert gram_conditioning("C0", [0, 17.5, 0, 1, 1, 1]) is None           # no reduction
    assert gram_conditioning("B1", [0.3, 1, 1]) is None
    assert gram_conditioning("C12", [125.0 ** 2, 0, 0, 172.5 ** 2] * 1 + [172.5 ** 2] * 2) > 1e-2
    assert gram_conditioning("D11", [1, 1, 1, 1, 0.5, 0.7, 2, 2, 2, 2]) > 1e-3


@pytest.mark.parametrize("mb", [40.0, 4.18, 0.5])
def test_small_gram_tensor_coefficients_fall_back_to_feynman_parameters(looptools, looptools_prefix,
                                                                       tmp_path, mb):
    """LoopTools' F2 for b -> s gamma is 64% off at mb = 4.18 and 3e5 times off
    at mb = 0.5, with no message. The ill-conditioned coefficients are
    integrated with mpmath and reported; F2 agrees with the leading-order
    truth to O(mb^2/MPhi^2)."""
    from tools.oneloop import EvaluateOneLoop
    f = BSG_F2.write(tmp_path / "bsg_F2.pvexpr.json")
    out = json.loads(EvaluateOneLoop(base_directory=str(tmp_path), pvexpr_file=f, mode="numeric",
                                     points=[dict(BSG_POINT, Mb=mb)], looptools_path=looptools_prefix)._run())
    assert out["status"] == "ok", out
    pt = out["points"][0]
    assert len(pt["engine_fallback"]) == 3 and "Gram" in out["warnings"][0]
    f2 = complex(*pt["value"]["finite"])
    assert abs(f2.imag) < 1e-12 * abs(f2.real)
    assert f2.real == pytest.approx(bsg_f2_truth(mb), rel=5 * (mb / 1200.0) ** 2 + 1e-9)


def test_small_gram_single_integral(looptools, looptools_prefix, tmp_path):
    """The minimal case: C11(0, mb^2, 0; MPhi^2, MPhi^2, MChi^2) is
    ~ -6.59e-8 for any small mb; LoopTools gives -4.17e-8 at mb^2 = 17.47 and
    +1.06e-2 at mb^2 = 0.25."""
    from tools.oneloop import EvaluateLoopIntegrals
    ints = [{"function": "C11", "args": [0, mb2, 0, 1200.0 ** 2, 1200.0 ** 2, 800.0 ** 2]}
            for mb2 in (1600.0, 17.4724, 0.25)]
    out = json.loads(EvaluateLoopIntegrals(base_directory=str(tmp_path), integrals=ints,
                                           looptools_path=looptools_prefix)._run())
    assert out["status"] == "ok"
    vals = [r["finite"][0] for r in out["results"]]
    assert all(v == pytest.approx(-6.59e-8, rel=2e-3) for v in vals), vals
    assert all("engine_fallback" in r for r in out["results"])


def test_vanishing_gram_is_evaluated_not_refused(looptools):
    """At q^2 = 0 exactly (a dipole) LoopTools returns no number; the
    Feynman-parameter integral stands in, not an error."""
    v = one(looptools, "C1", [0.25, 0, 0.25, 1.0, 1.0, 4.0])
    ref = pv_mpmath("C1", [0.25, 0, 0.25, 1.0, 1.0, 4.0])
    assert v.fallback and abs(v.finite - ref.finite) < 1e-12 * abs(ref.finite)


def test_unrealisable_momenta_fall_back_to_feynman_parameters(looptools):
    """f1 -> f2 V with m1 = 400, m2 = 150 and q^2 = 1e5, between (m1 - m2)^2 and
    (m1 + m2)^2: no real momenta have these invariants. LoopTools' C0 there
    has a spurious imaginary part and is 99% off; the Feynman-parameter
    integral (real: no threshold) stands in, and a realisable point is left
    to LoopTools."""
    from tools.oneloop.pvexpr import unrealisable_momenta
    args = [1.6e5, 2.25e4, 1.0e5, 4.9e5, 8.1e5, 4.9e5]
    assert unrealisable_momenta("C0", args) and unrealisable_momenta("C12", args)
    assert not unrealisable_momenta("C0", [1.6e5, 2.25e4, 4.0e5, 4.9e5, 8.1e5, 4.9e5])
    assert not unrealisable_momenta("C0", [-1.0, -2.0, -2.5, 1, 1, 1])      # a spacelike plane
    assert not unrealisable_momenta("B0", [1.0, 1, 1])
    v = one(looptools, "C0", args)
    ref = pv_mpmath("C0", args, dps=30)
    assert v.fallback and "no real momenta" in v.fallback[0] and abs(ref.finite.imag) == 0
    assert abs(v.finite - ref.finite) < 1e-13 * abs(ref.finite)
    raw = looptools.run([{"family": "C", "index": 0, "args": args, **Settings().request()}])[0]
    assert abs(complex(*raw["eps"][0]) - ref.finite) > 0.5 * abs(ref.finite)
    ok = one(looptools, "C0", [1.6e5, 2.25e4, 4.0e5, 4.9e5, 8.1e5, 4.9e5])
    assert not ok.fallback


# ── light external masses against heavy loop masses ──────────────────────

def test_mass_hierarchy():
    from tools.oneloop.pvexpr import mass_hierarchy
    assert mass_hierarchy("C0", [0, 0.0025, 0.0001, 6.4e5, 6.4e5, 2.5e5]) == pytest.approx(0.0025 / 6.4e5)
    assert mass_hierarchy("C0", [0, 0, 0, 1, 2, 3]) is None
    assert mass_hierarchy("B0", [1e-9, 1, 1]) is None
    assert mass_hierarchy("D0", [1, 1, 1, 1, 2, 3, 0, 0, 0, 0]) is None


#: The scalar integrals of f_in -> f_out gamma through an F-S loop at q^2 = 0
#: (Lavoura's abar and a, eqs. 11 and 17, times 16 pi^2/i): the photon on
#: the scalar line, then on the fermion line.
LIGHT_DIPOLE = PVExpr.from_sympy(sp.sympify(
    "C0(0, mi**2, mo**2, MS**2, MS**2, MF**2) + 2*C0(mi**2, 0, mo**2, MS**2, MF**2, MF**2)",
    locals={"C0": sp.Function("C0")}))


def test_light_external_masses_fall_back_to_feynman_parameters(looptools):
    """C0 at m_in = 0.05, m_out = 0.01 against M_S = 800, M_F = 500 (GeV):
    LoopTools alone is 2e-7 off."""
    args = [0, 0.05 ** 2, 0.01 ** 2, 800.0 ** 2, 800.0 ** 2, 500.0 ** 2]
    v = one(looptools, "C0", args)
    ref = pv_mpmath("C0", args, dps=40)
    assert v.fallback and "external invariants" in v.fallback[0]
    assert abs(v.finite - ref.finite) < 1e-13 * abs(ref.finite)
    raw = looptools.run([{"family": "C", "index": 0, "args": args, **Settings().request()}])[0]
    assert abs(complex(*raw["eps"][0]) - ref.finite) > 1e-8 * abs(ref.finite)


@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_light_dipole_integrals_match_lavoura(looptools_prefix, tmp_path, scale):
    """The dipole's scalar integrals at m_in = 5 s, m_out = s GeV against
    Lavoura's Feynman-parameter integrals, exact in the masses: 1e-11 at
    s = 1 and at s = 0.01, where LoopTools' own value is 2.5e-7 off and the
    Feynman-parameter integral stands in for it."""
    import mpmath as mp
    from tools.oneloop import EvaluateOneLoop
    from tools.oneloop.tests import lavoura as lv
    mi, mo, MF, MS = 5.0 * scale, 1.0 * scale, 500.0, 800.0
    out = json.loads(EvaluateOneLoop(
        base_directory=str(tmp_path), pvexpr_file=LIGHT_DIPOLE.write(tmp_path / "light.pvexpr.json"),
        mode="numeric", points=[{"mi": mi, "mo": mo, "MF": MF, "MS": MS}],
        looptools_path=looptools_prefix)._run())
    assert out["status"] == "ok", out
    pt = out["points"][0]
    assert pt["precision"]["digits_cancelled"] < 1 and pt["precision"]["digits_left"] > 14
    with mp.workdps(30):
        (a, *_), (ab, *_) = lv.integrals(mi, mo, MF, MS)
        ref = complex((ab + 2 * a) * 16 * mp.pi ** 2 / 1j)
    got = complex(*pt["value"]["finite"])
    assert abs(got - ref) < 1e-11 * abs(ref)


def test_precision_flags_cancellation():
    from tools.oneloop.looptools import precision
    from tools.oneloop.pvexpr import Value
    v = Value(1.0) + Value(-1.0 + 1e-9)
    assert precision(v)["digits_cancelled"] == pytest.approx(9.3, abs=0.1) and v.unreliable
    w = Value(1.0) + Value(-1.0 + 1e-5)
    assert precision(w)["digits_cancelled"] == pytest.approx(5.3, abs=0.1)
    assert not w.unreliable and w.warnings
    z = Value(1.0) + Value(-1.0)
    assert precision(z)["digits_cancelled"] is None and z.unreliable
    assert precision(Value(2.0) + Value(1.0))["digits_cancelled"] == 0.0


def test_mu_independence_of_a_result_with_a_uv_pole(looptools_prefix, tmp_path):
    """An unrenormalised result would fail mu_independence by construction, so
    its finite part must run as d/d ln mu^2 = + the UV pole (B0 = Delta - log(m^2/mu^2)
    + ...): ok when it does; a UV-finite result must still not run."""
    from tools.oneloop import CheckOneLoop
    div = PVExpr.from_sympy(sp.sympify("g**2*B0(p2, m**2, m**2) + g*A0(m**2)", locals={"B0": sp.Function("B0"), "A0": sp.Function("A0")}))
    fin = PVExpr.from_sympy(sp.sympify("g**2*(B0(p2, m**2, m**2) - B0(0, m**2, m**2))", locals={"B0": sp.Function("B0")}))
    pts = [{"g": 0.7, "m": 1.3, "p2": 0.4}, {"g": 0.7, "m": 1.3, "p2": 9.0}]

    def run(pv, name):
        out = json.loads(CheckOneLoop(base_directory=str(tmp_path), amplitude=pv.write(tmp_path / name),
                                      checks=["mu_independence"], points=pts,
                                      looptools_path=looptools_prefix)._run())
        return out, out["checks"]["mu_independence"]
    out, chk = run(div, "div.pvexpr.json")
    assert out["status"] == "ok" and chk["verdict"] == "ok" and "runs" in chk["note"], chk
    for row in chk["points"]:
        assert complex(*row["d_finite_d_log_mu2"]) == pytest.approx(complex(*row["uv_pole_at_point"]), rel=1e-9)
    out, chk = run(fin, "fin.pvexpr.json")
    assert out["status"] == "ok" and chk["verdict"] == "ok" and "note" not in chk


def test_a_cancelling_uv_pole_is_ok(looptools_prefix, tmp_path):
    """A pole that cancels between terms (B0 - B0 at other masses) comes out
    at rounding size numerically; the uv check compares it on the scale of
    the result, not against 0 to 1e-19."""
    from tools.oneloop import EvaluateOneLoopNumeric
    pv = PVExpr.from_sympy(sp.sympify("3.7e3*(B0(pp, a, b) - B0(pp, c, d))", locals={"B0": sp.Function("B0")}))
    f = pv.write(tmp_path / "cancel.pvexpr.json")
    out = json.loads(EvaluateOneLoopNumeric(base_directory=str(tmp_path), pvexpr_file=f, looptools_path=looptools_prefix,
                                            points=[{"pp": 1.0e4, "a": 6.76e4, "b": 1.96e4, "c": 3.0e4, "d": 5.0e4}])._run())
    assert out["points"][0]["checks"]["uv"]["verdict"] == "ok", out
