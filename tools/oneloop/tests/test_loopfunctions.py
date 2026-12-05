"""
# test_loopfunctions.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The named loop functions: each against an independent evaluation, each
stated limit, and the LaTeX forms.

References:
  [Denner]  A. Denner, Fortschr. Phys. 41 (1993) 307 [arXiv:0709.1075], sect. 4.
  [Lav]     L. Lavoura, Eur. Phys. J. C29 (2003) 191 [hep-ph/0302221], eqs. (20)-(25), (40)-(43).
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1 [hep-ph/0503172], eqs. (2.46)-(2.47);
            Phys. Rept. 459 (2008) 1 [hep-ph/0503173], eqs. (2.25)-(2.26).
"""

import random

import mpmath as mp
import pytest
import sympy as sp

from tools.oneloop import loopfunctions as L
from tools.oneloop.looptools import Settings
from tools.oneloop.pvexpr import mp_special
from tools.oneloop.tests import lavoura as lv


def _points(seed, n=10):
    random.seed(seed)
    out = []
    for k in range(n):
        a, b = random.uniform(10, 500) ** 2, random.uniform(10, 500) ** 2
        p2 = (random.uniform(-2, 0.9) if k % 2 else random.uniform(1.1, 3)) * (a ** 0.5 + b ** 0.5) ** 2
        out.append((p2, a, b))
    return out + [(0.0, 3.0e4, 7.0e4), (2.0e4, 0.0, 9.0e4), (5.0e4, 4.0e4, 4.0e4)]


@pytest.mark.parametrize("name", ["B0", "B1", "B00", "B11", "DB0"])
def test_two_point_functions_against_looptools(looptools, name):
    """[Denner] (4.18), (4.23): below and above threshold, spacelike, p^2 = 0,
    a massless line, equal masses; mu^2 = 7."""
    pts = [p for p in _points(3) if not (name == "B11" and p[0] == 0)]
    vals = looptools.integrals([{"function": name, "args": list(p)} for p in pts], Settings(mudim=7.0))
    with mp.workdps(30):
        for p, v in zip(pts, vals):
            ours = complex(L.PV_NAMES[name].mp_eval(*p, mu2=7.0))
            assert abs(ours - v.finite) < 1e-12 * abs(v.finite), (name, p, ours, v.finite)


@pytest.mark.parametrize("name", ["C0", "C1", "C2", "C00", "C11", "C12", "C22", "D0", "D13"])
def test_three_and_four_point_functions_against_looptools(looptools, name):
    """[Denner] (4.2)-(4.7): the library's C and D functions (Feynman
    parameters) against LoopTools, below thresholds and spacelike; mu^2 = 3.
    D functions are three-dimensional quadratures: fewer digits, one point."""
    pts = ([[2.5e5, -4.0e5, 9.0e4, 8.1e5, 4.9e5, 4.9e5], [-1.0e4, 3.0e4, 2.0e4, 1.0e5, 2.0e5, 3.0e5]]
           if name[0] == "C" else
           [[1.0e3, 2.0e3, 3.0e3, 4.0e3, -5.0e4, -2.0e4, 4.0e5, 5.0e5, 6.0e5, 7.0e5]])
    vals = looptools.integrals([{"function": name, "args": p} for p in pts], Settings(mudim=3.0))
    dps, tol = (30, 1e-11) if name[0] == "C" else (15, 1e-8)
    with mp.workdps(dps):
        for p, v in zip(pts, vals):
            ours = complex(L.PV_NAMES[name].mp_eval(*p, mu2=3.0))
            assert abs(ours - v.finite) < tol * abs(v.finite), (name, p, ours, v.finite)
    tau = 3.0e4 / (4 * 2.0e4)
    c0 = complex(L.PV_NAMES["C0"].mp_eval(0, 0, 3.0e4, 2.0e4, 2.0e4, 2.0e4))
    assert abs(c0 + 2 / 3.0e4 * mp.asin(mp.sqrt(tau)) ** 2) < 1e-14 * abs(c0)


def test_a0_and_delta():
    """A0 = m^2 (Delta + 1 - log(m^2/mu^2)); Delta enters every function as the UV pole does."""
    assert abs(L.LFA0.mp_eval(2.3, mu2=1.7) - 2.3 * (1 - mp.log(2.3 / 1.7))) < 1e-14
    d = L.LFB0.mp_eval(1.0e4, 2.0e4, 3.0e4, delta=1) - L.LFB0.mp_eval(1.0e4, 2.0e4, 3.0e4)
    assert abs(d - 1) < 1e-14
    d = L.LFB1.mp_eval(1.0e4, 2.0e4, 3.0e4, delta=1) - L.LFB1.mp_eval(1.0e4, 2.0e4, 3.0e4)
    assert abs(d + 0.5) < 1e-14


def test_definitions_match_their_evaluators():
    """explicit_of (sympy) == mp_eval for B0, B1, B00, B11, B0'."""
    p2, a, b = sp.symbols("p2 a b", positive=True)
    for name in ("B0", "B1", "B00", "B11", "DB0"):
        e = L.deep_explicit(L.PV_NAMES[name](p2, a, b)).subs({L.Delta: 0, L.mu: 1})
        with mp.workdps(30):
            f = sp.lambdify((p2, a, b), e, modules=[L.mp_modules(), "mpmath"])
            for p in _points(5, 4):
                if p[0] == 0 or 0 in p[1:]:
                    continue
                v1, v2 = f(*map(mp.mpf, p)), L.PV_NAMES[name].mp_eval(*p)
                assert abs(v1 - v2) < 1e-15 * abs(v2), (name, p)


def test_lambda_is_package_x_discb():
    ms = mp_special(40)
    random.seed(7)
    with mp.workdps(40):
        for _ in range(20):
            m0, m1 = random.uniform(1, 500), random.uniform(1, 500)
            s = random.choice([-1, 1]) * random.uniform(0, 4) * (m0 + m1) ** 2
            a, b = L.LFLam.mp_eval(mp.mpf(s), mp.mpf(m0), mp.mpf(m1)), ms["DiscB"](mp.mpf(s), mp.mpf(m0), mp.mpf(m1))
            assert abs(a - b) < 1e-25 * abs(b)


def test_dipole_functions_are_lavouras_combinations():
    """[Lav] (40)-(43) from (20)-(25) symbolically; against tests/lavoura.py's
    massless integrals and its exact Feynman-parameter integrals at tiny
    external masses."""
    t = sp.Symbol("t", positive=True)
    a, c, d, ab, cb, db = L.lavoura_integrals(t)
    combos = {"LFfF": c + sp.Rational(3, 2) * d, "LFgF": 2 * c, "LFfB": -cb + sp.Rational(3, 2) * db,
              "LFgB": -ab + 2 * cb}
    for name, comb in combos.items():
        assert sp.simplify(L.BY_NAME[name].explicit_of(t) - comb) == 0, name
    random.seed(2)
    with mp.workdps(30):
        for _ in range(3):
            mF, mB = random.uniform(100, 2000), random.uniform(100, 2000)
            tv = mp.mpf(mF) ** 2 / mp.mpf(mB) ** 2
            unit = 1j / (16 * mp.pi ** 2 * mp.mpf(mB) ** 2)
            (a_, c_, _, d_, _, f_), (ab_, cb_, _, db_, _, fb_) = lv.integrals_massless(mF, mB)
            ref = {"LFfF": (c_ + d_ + f_) / unit, "LFgF": 2 * c_ / unit, "LFfB": (-cb_ + db_ + fb_) / unit,
                   "LFgB": (-ab_ + 2 * cb_) / unit}
            (_, c1, c2, d1, _, ff), (ab2, cb1, cb2, db1, _, fb2) = lv.integrals(1e-4, 1e-4, mF, mB)
            exact = {"LFfF": (c1 + d1 + ff) / unit, "LFgF": (c1 + c2) / unit, "LFfB": (-cb1 + db1 + fb2) / unit,
                     "LFgB": (-ab2 + cb1 + cb2) / unit}
            for name in ref:
                v = L.BY_NAME[name].mp_eval(tv)
                assert abs(v - ref[name]) < 1e-20 * abs(v)
                assert abs(v - exact[name]) < 1e-8 * abs(v)


def test_f_tau_is_the_scalar_triangle(looptools):
    """[Djouadi] C0(0, 0, s; m^2, m^2, m^2) = -(2/s) f(s/(4 m^2)), both sides of threshold."""
    taus = (0.05, 0.4, 0.93, 1.3, 4.0, 37.0)
    m2 = 150.0 ** 2
    vals = looptools.integrals([{"function": "C0", "args": [0, 0, 4 * m2 * t, m2, m2, m2]} for t in taus])
    for t, v in zip(taus, vals):
        ours = complex(-2 / (4 * m2 * t) * L.LFf.mp_eval(t))
        assert abs(ours - v.finite) < 1e-10 * abs(v.finite), (t, ours, v.finite)


def test_g_tau_is_the_bubble(looptools):
    """B0(M^2; m^2, m^2) = Delta - log(m^2/mu^2) + 2 - 2 g(M^2/(4 m^2)), both sides of threshold."""
    taus = (0.05, 0.4, 0.93, 1.3, 4.0, 37.0)
    m2 = 150.0 ** 2
    vals = looptools.integrals([{"function": "B0", "args": [4 * m2 * t, m2, m2]} for t in taus])
    for t, v in zip(taus, vals):
        ours = complex(-mp.log(m2) + 2 - 2 * L.LFg.mp_eval(t))
        assert abs(ours - v.finite) < 1e-10 * abs(v.finite), (t, ours, v.finite)


def test_i1_i2_against_c0_and_b0(looptools):
    """[Djouadi] I_2(tau, lambda) = -m^2 C0(0, M_Z^2, M_S^2; m^2, m^2, m^2) and
    I_1 from f and g, i.e. from C0 and B0: below, between and above the two
    thresholds; and the heavy-loop values I_1 -> 1/6, I_2 -> 1/2 (tau, lambda -> oo
    at fixed tau/lambda)."""
    m2 = 150.0 ** 2
    for ms2, mz2 in ((125.0 ** 2, 91.1876 ** 2), (500.0 ** 2, 91.1876 ** 2), (800.0 ** 2, 400.0 ** 2)):
        tau, lam = 4 * m2 / ms2, 4 * m2 / mz2
        c0, bs, bz = (v.finite for v in looptools.integrals([
            {"function": "C0", "args": [0, mz2, ms2, m2, m2, m2]}, {"function": "B0", "args": [ms2, m2, m2]},
            {"function": "B0", "args": [mz2, m2, m2]}]))
        i2 = complex(L.LFItwo.mp_eval(tau, lam))
        assert abs(i2 + m2 * c0) < 1e-10 * abs(i2), (ms2, mz2, i2, -m2 * c0)
        d = tau - lam
        f_diff = -c0 * (ms2 - mz2) / 2
        g_diff = -(bs - bz) / 2
        i1 = tau * lam / (2 * d) + tau ** 2 * lam ** 2 / (2 * d ** 2) * f_diff + tau ** 2 * lam / d ** 2 * g_diff
        assert abs(complex(L.LFIone.mp_eval(tau, lam)) - i1) < 1e-10 * abs(i1), (ms2, mz2)
    for k in (1e3, 1e4):
        assert abs(complex(L.LFIone.mp_eval(k * 3, k)) - 1 / 6) < 10 / k
        assert abs(complex(L.LFItwo.mp_eval(k * 3, k)) - 1 / 2) < 10 / k


@pytest.mark.parametrize("name", sorted(L.LIMITS))
def test_limits(name):
    """Every LIMITS entry: for the two-point functions the evaluator at
    p^2 = 1e-12 of the masses against the form; a series or limit in sympy
    for the finite points; the residual's fall-off for tau -> oo."""
    cls = L.BY_NAME[name]
    for regime, form in L.LIMITS[name]:
        if name in ("LFB0", "LFB1", "LFDB0"):
            with mp.workdps(40):
                a, b = (mp.mpf(4.0e4), mp.mpf(4.0e4)) if "a = b" in regime else (mp.mpf(3.0e4), mp.mpf(7.0e4))
                got = cls.mp_eval(mp.mpf(10) ** -12 * a, a, b, mu2=5)
                ref = form.subs({L.a_: a, L.b_: b, L.m2_: a, L.mu: sp.sqrt(5), L.Delta: 0})
                assert abs(got - complex(sp.N(ref, 30))) < 1e-9 * abs(got), (name, regime, got, ref)
        elif regime.startswith("tau"):
            pass
        elif regime.startswith("t"):
            e = cls.explicit_of(L.t_)
            pt = {"t -> 0": 0, "t -> 1": 1, "t -> oo": sp.oo}[regime]
            if pt == 1:
                assert sp.limit(e, L.t_, 1) == form
            else:
                assert sp.limit(sp.simplify(e / form), L.t_, pt) == 1, (name, regime)
        if regime == "tau -> 0":
            e = cls.explicit_of(L.tau_).replace(L.LFf, lambda z: sp.asin(sp.sqrt(z)) ** 2)
            if name == "LFf":
                e = sp.asin(sp.sqrt(L.tau_)) ** 2
            if name == "LFg":
                e = sp.sqrt(1 / L.tau_ - 1) * sp.asin(sp.sqrt(L.tau_))
            order = sp.Poly(form, L.tau_).degree() + 1
            assert sp.simplify(sp.series(e, L.tau_, 0, order).removeO() - form) == 0, (name, regime)
        elif regime == "tau -> oo":
            fn = sp.lambdify(L.tau_, form, modules="mpmath")
            res = [abs(cls.mp_eval(mp.mpf(v)) - fn(mp.mpf(v))) / abs(cls.mp_eval(mp.mpf(v))) for v in (1e3, 1e4, 1e5)]
            assert res[1] < res[0] / 3 and res[2] < res[1] / 3, (name, res)


def test_latex_modes_and_preamble():
    p2, a, b = sp.symbols("pp MFL MSx")
    e = L.LFB1(p2, a ** 2, b ** 2)
    assert L.latex(e) == "B_1\\!\\left(pp;\\,MFL^{2},MSx^{2}\\right)"
    assert L.latex(e, symbol_names={"pp": "p^2", "MFL": "M_F", "MSx": "M_S"}) == \
        "B_1\\!\\left(p^2;\\,M_F^{2},M_S^{2}\\right)"
    assert L.latex(e, mode="macro") == "\\lfBone{\\mathit{pp}}{\\mathit{MFL}^{2}}{\\mathit{MSx}^{2}}"
    assert L.latex(sp.Symbol("mS0") * sp.Symbol("x"), mode="macro") == "\\mathit{mS}_{0} x"
    assert L.latex(e, mode="parse").startswith("B_{1}\\left(")
    pre = L.preamble()
    assert pre.count("\\newcommand") == len(L.LIBRARY) and "\\newcommand{\\lfBone}[3]" in pre
    defs = L.definitions_tex(["LFgF"])
    assert "Lavoura" in defs[0] and "\\log" in defs[0]
    x = sp.symbols("m1 m2 qq MS MF MG")
    c = L.PV_NAMES["C12"](x[0] ** 2, x[2], x[1] ** 2, x[3] ** 2, x[4] ** 2, x[5] ** 2)
    assert L.latex(c, symbol_names={"qq": "q^2"}).startswith("C_{12}\\!\\left(m_{1}^{2}, q^2, m_{2}^{2};\\,")
    assert L.latex(c, mode="macro").startswith("\\lfCot{") and L.latex(L.PV_NAMES["C00"](*x), mode="parse") \
        .startswith("C_{99}\\left(")
    assert "Denner" in L.definitions_tex(["LFC12"])[0]


def test_evaluate():
    v = L.evaluate(L.LFB0(sp.Symbol("s"), sp.Symbol("a"), sp.Symbol("a")) * sp.Symbol("c"),
                   {"s": 2.0e4, "a": 3.0e4, "c": 2.0}, mu2=4.0)
    assert abs(v - 2 * complex(L.LFB0.mp_eval(2.0e4, 3.0e4, 3.0e4, mu2=4.0))) < 1e-13


@pytest.mark.parametrize("masses", [(4.0e5, 9.0e5, 1.6e6, 2.5e6), (6.4e5, 6.4e5, 1.44e6, 1.44e6),
                                    (2.89e4, 2.25, 6.4e3, 6.4e3), (0.0, 2.89e4, 6.4e3, 6.4e3),
                                    (9.0e4, 9.0e4, 9.0e4, 9.0e4)])
def test_zero_momentum_boxes_against_looptools(looptools, masses):
    """D_0 and D_00 at zero external momenta (the library's divided
    differences) against LoopTools' D0 and D00: distinct masses, pairwise
    equal ones (the F F S S box), a light and a massless line, all equal."""
    pts = [[0.0] * 6 + list(masses)]
    with mp.workdps(30):
        for name, cls in (("D0", L.LFDzm), ("D00", L.LFDzzm)):
            ref = looptools.integrals([{"function": name, "args": p} for p in pts], Settings(mudim=1.0))[0].finite
            ours = complex(cls.mp_eval(*masses))
            assert abs(ours - ref) < 1e-10 * abs(ref), (name, masses, ours, ref)


def test_zero_momentum_box_limits_and_forms():
    """Equal masses: D_0 = 1/(6 m^4), D_00 = -1/(12 m^2); the explicit forms
    (sympy, confluent divided differences) equal the evaluators at pairwise
    equal masses; D_00 = [C_0(0; b, c, d) + a D_0]/4 with C_0(0; b, c, d) =
    -g[b, c, d] (g = x log x)."""
    for name, args, form in L.BOX_LIMITS:
        e = sp.simplify(L.BY_NAME[name].explicit_of(*args))
        if form is not None:
            assert sp.simplify(e - form) == 0, (name, e)
            continue
        f = sp.lambdify((L.a_, L.b_), e, modules="mpmath")
        with mp.workdps(30):
            for a, b in ((4.0e5, 1.1e6), (2.0e4, 3.0e2)):
                ref = L.BY_NAME[name].mp_eval(a, a, b, b)
                assert abs(f(mp.mpf(a), mp.mpf(b)) - ref) < 1e-20 * abs(ref), (name, a, b)
    a, b, c, d = 4.0e5, 9.0e5, 1.6e6, 2.5e6
    with mp.workdps(40):
        c0 = -L._dd_mp(L._XLOGX[0], L._XLOGX, (b, c, d))
        assert abs(L.LFDzzm.mp_eval(a, b, c, d) - (c0 + a * L.LFDzm.mp_eval(a, b, c, d)) / 4) < 1e-30


def test_inami_lim_s0():
    """S_0(x) [Inami-Lim; Buchalla-Buras-Lautenbacher (XII.4)]: x -> 0 is x,
    x -> 1 is 3/4, x -> oo grows as x/4; the evaluator against the form."""
    x = L.x_
    e = L.LFSzero.explicit_of(x)
    assert sp.limit(e / x, x, 0) == 1 and sp.limit(e, x, 1) == sp.Rational(3, 4)
    assert sp.limit(e / x, x, sp.oo) == sp.Rational(1, 4)
    with mp.workdps(30):
        for v in (0.01, 0.5, 1.0, 4.7, 30.0):
            ref = sp.limit(e, x, 1) if v == 1.0 else sp.N(e.subs(x, v), 30)
            assert abs(L.LFSzero.mp_eval(v) - complex(ref)) < 1e-15 * abs(complex(ref))
