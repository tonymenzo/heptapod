"""
# test_pvexpr.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The pvexpr format and its pure-Python numerics, pinned against textbook
closed forms. No external program is needed.

References:
  [Denner]  A. Denner, Fortschr. Phys. 41 (1993) 307 [arXiv:0709.1075],
            sect. 4: the PV decomposition and the scalar integrals A0, B0.
  [PaX]     H. Patel, Comput. Phys. Commun. 197 (2015) 276 [arXiv:1503.01469]:
            Package-X's DiscB and its B0.
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1 [hep-ph/0503172], eq. (2.18):
            f(tau) of the h -> gamma gamma triangle.
"""

import json
import math

import mpmath as mp
import pytest
import sympy as sp

from tools.oneloop.pvexpr import (CONVENTIONS, FORMAT, FUNCTIONS, Delta, PVEvalError, PVExpr,
                                  PVExprError, PVTerm, evaluate, evaluate_closed_form,
                                  evaluate_closed_form_checked, from_mathematica, parse, pv_mpmath,
                                  to_feyncalc, uv_coefficient)


# ── textbook closed forms, written out here independently ───────────────

def b0_feynman(p2, m0sq, m1sq, mu2=1.0):
    """[Denner] B0 = Delta - int_0^1 dx log((x m1^2 + (1-x) m0^2 - x(1-x) p^2 - i0)/mu^2),
    at Delta = 0, by quadrature split at the zeros of the argument."""
    mp.mp.dps = 30
    a, b, c = p2, m1sq - m0sq - p2, m0sq      # p2 x^2 + (m1^2 - m0^2 - p^2) x + m0^2
    pts = [0, 1]
    disc = b * b - 4 * a * c
    if a != 0:
        # split at the zeros, and at the minimum, where just below threshold
        # the argument nearly vanishes
        cand = [-b / (2 * a)]
        if disc > 0:
            cand += [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
        pts = sorted([0, 1] + [r for r in cand if 0 < r < 1])

    def g(x):
        z = a * x * x + b * x + c
        if z == 0:
            return 0
        return mp.log(abs(z) / mu2) - (1j * mp.pi if z < 0 else 0)
    return complex(-mp.quad(g, pts))


def f_tau(tau):
    """[Djouadi] f(tau) = arcsin^2(1/sqrt(tau)) for tau >= 1, else
    -1/4 [log((1+sqrt(1-tau))/(1-sqrt(1-tau))) - i pi]^2."""
    if tau >= 1:
        return complex(math.asin(1 / math.sqrt(tau)) ** 2)
    b = math.sqrt(1 - tau)
    return -0.25 * (math.log((1 + b) / (1 - b)) - 1j * math.pi) ** 2


# ── the format ───────────────────────────────────────────────────────────

def _example():
    mt, mh, yt = sp.symbols("mt mh yt", positive=True)
    expr = (-2 * yt * mt ** 2 * sp.Function("C0")(0, 0, mh ** 2, mt ** 2, mt ** 2, mt ** 2)
            + yt * sp.Function("B0")(mh ** 2, mt ** 2, mt ** 2) + yt / 3)
    return PVExpr.from_sympy(expr)


def test_round_trip_through_json(tmp_path):
    e = _example()
    path = e.write(tmp_path / "x.json")
    data = json.loads(open(path).read())
    assert data["format"] == FORMAT and data["conventions"] == CONVENTIONS
    back = PVExpr.read(path)
    assert sp.simplify(back.to_sympy() - e.to_sympy()) == 0
    assert back.functions_present() == ["B0", "C0"]
    assert back.symbols["mt"] == {"positive": True}


def test_other_conventions_are_refused():
    data = _example().to_json()
    data["conventions"] = dict(CONVENTIONS, masses="unsquared")
    with pytest.raises(PVExprError, match="masses"):
        PVExpr.from_json(data)
    data["conventions"] = dict(CONVENTIONS, levi_civita="eps^{0123} = -1")
    with pytest.raises(PVExprError, match="levi_civita"):
        PVExpr.from_json(data)
    unstated = {k: v for k, v in CONVENTIONS.items() if k != "levi_civita"}
    data["conventions"] = unstated
    assert PVExpr.from_json(data).to_json()["conventions"] == CONVENTIONS
    data["format"] = "pvexpr-0.9"
    with pytest.raises(PVExprError, match="format"):
        PVExpr.from_json(data)


def test_unknown_function_and_arity_are_refused():
    with pytest.raises(PVExprError, match="unknown PV function"):
        PVTerm("C3", (0,) * 6, sp.Integer(1))
    with pytest.raises(PVExprError, match="takes 6 arguments"):
        PVTerm("C0", (0, 0, 0), sp.Integer(1))


def test_declared_symbols_shadow_sympy_names():
    """A coupling named E or beta must stay a symbol, not Euler's number."""
    data = PVExpr.from_sympy(sp.Symbol("E") * sp.Function("B0")(0, 1, 1)).to_json()
    back = PVExpr.from_json(data)
    assert back.terms[0].coefficient == sp.Symbol("E")


def test_registry_offsets_follow_clooptools():
    # clooptools.h 2.16: cc12 = 15, dd123 = 54, dbb00 = 24, aa00 = 3, dd33333 = 237
    assert FUNCTIONS["C12"].offset == 15
    assert FUNCTIONS["D123"].offset == 54
    assert FUNCTIONS["DB00"].offset == 24
    assert FUNCTIONS["A00"].offset == 3
    assert FUNCTIONS["D33333"].offset == 237


# ── exact UV poles ───────────────────────────────────────────────────────

def test_uv_coefficients_match_denner():
    """[Denner] sect. 4: the UV-divergent parts, Delta times
    A0: m^2;  B0: 1;  B1: -1/2;  B00: (m0^2 + m1^2)/4 - p^2/12;  B11: 1/3;
    C00: 1/4;  C001 = C002: -1/12;  D0000: 1/24 (and every finite one 0)."""
    p, a, b, c, d = sp.symbols("p a b c d")
    assert uv_coefficient("A0", [a]) == a
    assert uv_coefficient("B0", [p, a, b]) == 1
    assert uv_coefficient("B1", [p, a, b]) == sp.Rational(-1, 2)
    assert sp.expand(uv_coefficient("B00", [p, a, b]) - ((a + b) / 4 - p / 12)) == 0
    assert uv_coefficient("B11", [p, a, b]) == sp.Rational(1, 3)
    assert uv_coefficient("C00", [p, p, p, a, b, c]) == sp.Rational(1, 4)
    assert uv_coefficient("C001", [p, p, p, a, b, c]) == sp.Rational(-1, 12)
    assert uv_coefficient("D0000", [p] * 6 + [a, b, c, d]) == sp.Rational(1, 24)
    for name in ("C0", "C12", "D0", "D00", "DB0", "DB1"):
        f = FUNCTIONS[name]
        assert uv_coefficient(name, [p] * f.nargs) == 0


def test_uv_pole_of_a_combination():
    e = _example()
    yt = sp.Symbol("yt", positive=True)
    assert sp.simplify(e.uv_pole() - yt) == 0


# ── pure-Python numerics against the closed forms ────────────────────────

@pytest.mark.parametrize("p2", [1.1, 4.0, 7.9])
def test_b0_feynman_parameters_against_closed_form(p2):
    """B0(p^2; 9/4, 1/4) below, at and above threshold (p^2 = 4)."""
    v = pv_mpmath("B0", [p2, 2.25, 0.25]).finite
    if p2 == 4.0:
        # at threshold: 2 - log(m0 m1) + (m0^2 - m1^2)/p^2 log(m1/m0)  [Denner]
        exact = 2 - math.log(1.5 * 0.5) + (2.25 - 0.25) / 4 * math.log(0.5 / 1.5)
    else:
        exact = b0_feynman(p2, 2.25, 0.25)
    # at threshold the argument has a double zero, located to sqrt(precision)
    assert abs(v - exact) < (1e-10 if p2 == 4.0 else 1e-12)


def test_a0_closed_form():
    """[Denner] A0(m^2) = m^2 (Delta + 1 - log(m^2/mu^2))."""
    v = pv_mpmath("A0", [2.3], mu2_value=1.7)
    assert abs(v.finite - 2.3 * (1 - math.log(2.3 / 1.7))) < 1e-14
    assert v.eps1 == 2.3


def test_c0_h_to_gamma_gamma_below_threshold():
    """C0(0, 0, mh^2; mt^2, mt^2, mt^2) = -(2/mh^2) f(tau), tau = 4 mt^2/mh^2 [Djouadi]."""
    mh, mt = 1.5, 1.0
    v = pv_mpmath("C0", [0, 0, mh ** 2, mt ** 2, mt ** 2, mt ** 2]).finite
    assert abs(v - (-2 / mh ** 2) * f_tau(4 * mt ** 2 / mh ** 2)) < 1e-12


def test_c0_above_threshold_is_refused():
    with pytest.raises(PVEvalError, match="LoopTools"):
        pv_mpmath("C0", [0, 0, 9.61, 1, 1, 1])


@pytest.mark.parametrize("s", [1.1, 4.0 - 1e-9, 7.9, -3.0])
def test_discb_reproduces_b0(s):
    """[PaX] B0(s; m0, m1) = 1/Eps + 2 + log(mu^2/m1^2) - (m0^2 - m1^2 + s)/(2s) log(m0^2/m1^2)
    + DiscB(s, m0, m1): the form LoopRefine returns (Phase-0 smoke test,
    PROVENANCE.md), checked against the Feynman-parameter B0 in all three regions."""
    m0, m1 = 1.5, 0.5
    expr = from_mathematica(
        "2 + X`Eps^(-1) + X`DiscB[pp, m0, m1] - ((m0^2 - m1^2 + pp)*Log[m0^2/m1^2])/(2*pp)"
        " + Log[X`Mu^2/m1^2]")
    assert sp.expand(expr).coeff(Delta) == 1          # Package-X's 1/Eps is Delta
    v = evaluate_closed_form(expr.subs(Delta, 0), {"pp": s, "m0": m0, "m1": m1, "mu2": 1.0})
    assert abs(v - b0_feynman(s, m0 ** 2, m1 ** 2)) < 1e-9


# ── translators ──────────────────────────────────────────────────────────

def test_package_x_triangle_output_parses():
    """LoopRefine's C0(0, 0, mh^2; m, m, m) (Phase-0 smoke test) equals -(2/mh^2) f(tau)."""
    e = from_mathematica("Log[(2*m^2 - mh^2 + Sqrt[-(mh^2*(4*m^2 - mh^2))])/(2*m^2)]^2/(2*mh^2)")
    v = evaluate_closed_form(e, {"m": 1.0, "mh": 1.5})
    assert abs(v - (-2 / 1.5 ** 2) * f_tau(4 / 1.5 ** 2)) < 1e-12


def test_feyncalc_paves_parse_and_print():
    e = from_mathematica("2*B0[pp, m1^2, m2^2] + x*PaVe[1, 2, {p1, p12, p2}, {m0^2, m1^2, m2^2}] "
                         "- A0[m^2]/3 + PaVe[0, 0, {}, {m^2}]")
    pv = PVExpr.from_sympy(e)
    assert set(pv.functions_present()) == {"A0", "A00", "B0", "C12"}
    text = to_feyncalc(pv)
    assert "PaVe[1, 2, {p1, p12, p2}, {m0^2, m1^2, m2^2}]" in text
    assert "PaVe[0, 0, {}, {m^2}]" in text


def test_mathematica_exponents_and_precision_marks():
    e = from_mathematica("1.5*^-7 + 2.25`20.*x")
    assert abs(complex(e.subs(sp.Symbol("x"), 2)) - (1.5e-7 + 4.5)) < 1e-15


# ── evaluation of a whole expression ─────────────────────────────────────

def test_coefficients_with_eps_keep_their_rational_term():
    """(D - 4) B0 = -2 eps (1/eps + ...) = -2: the rational term a
    D-dimensional coefficient leaves behind."""
    e = PVExpr.from_sympy((sp.Symbol("D") - 4) * sp.Function("B0")(1.1, 2.25, 0.25))
    v = evaluate(e, {}, lambda n, a: pv_mpmath(n, a))
    assert abs(v.finite - (-2)) < 1e-12 and abs(v.eps1) < 1e-15


def test_uv_finite_combination():
    """B0(p^2; m^2, m^2) - B0(0; m^2, m^2) is UV finite and mu independent."""
    m2 = sp.Symbol("m2", positive=True)
    B0 = sp.Function("B0")
    e = PVExpr.from_sympy(B0(1.1, m2, m2) - B0(0, m2, m2))
    assert e.uv_pole() == 0
    v1 = evaluate(e, {"m2": 2.0}, lambda n, a: pv_mpmath(n, a, mu2_value=1.0))
    v2 = evaluate(e, {"m2": 2.0}, lambda n, a: pv_mpmath(n, a, mu2_value=50.0))
    assert abs(v1.finite - v2.finite) < 1e-13 and abs(v1.eps1) < 1e-15


def test_invariants_must_name_the_amplitudes_momenta():
    """Invariants {"p.p": ..., "p.k1": ...} for an amplitude whose incoming
    momentum is the default p1 would be ignored, and scalar products would stay
    symbolic. Such keys, and keys with the eliminated momentum, are refused
    with the names to use."""
    from tools.oneloop.amplitude import AmplitudeError, AmplitudeSpec, check_invariants, eliminated_momentum
    spec = AmplitudeSpec(None, ["S[1]"], ["V[1]", "V[1]"], ["p1"], ["k1", "k2"], ["mu", "nu"],
                         {"p.p": "MS^2", "p.k1": "MS^2/2", "k1.k1": "0"})
    with pytest.raises(AmplitudeError, match="incoming_momenta"):
        check_invariants(spec)
    spec.invariants = {"p1.p1": "MS^2", "k2.k2": "0"}
    with pytest.raises(AmplitudeError, match="k2 = p1 - k1"):
        check_invariants(spec)
    spec.invariants = {"p1.p1": "MS^2", "p1.k1": "MS^2/2", "k1.k1": 0}
    check_invariants(spec)
    assert eliminated_momentum(spec) == ("k2", "p1 - k1")


def test_substitute_refuses_a_singular_value():
    """pp -> 0 in a coefficient with 1/pp from the PV reduction is refused, with the fix."""
    from tools.oneloop.pvexpr import PVExpr, PVExprError, substitute, parse
    pv = PVExpr.from_sympy(parse("(A0(m2) - A0(M2))/pp + B0(pp, m2, M2)"))
    with pytest.raises(PVExprError, match="invariants"):
        substitute(pv, {"pp": 0})


def test_python_syntax_in_values_becomes_wolfram():
    """Invariants written as {"p1.p1": "MS**2"} become MS^2: in Mathematica ** is
    NonCommutativeMultiply and the amplitude would come back unreadable."""
    from tools.oneloop.amplitude import _wl_value
    assert _wl_value("MS**2/2") == "MS^2/2"
    assert _wl_value(1e-05) == "1*^-05"
    assert _wl_value(0) == "0"


def test_a_coupling_named_like_a_lorentz_index_is_refused(tmp_path):
    """A trilinear coupling is often named mu; as a symbol of the model it would be
    read as the amplitude's Lorentz index mu."""
    from types import SimpleNamespace
    from tools.oneloop.amplitude import AmplitudeError, AmplitudeSpec
    from tools.oneloop.oneloop_tools import _check_index_names
    (tmp_path / "M.mod").write_text("M$CouplingMatrices = {\n\nC[ S[1] , S[2] , -S[2] ] == {{(-I)*mu, 0}}\n\n}\n")
    model = SimpleNamespace(model=str(tmp_path / "M"), manifest=None)
    spec = AmplitudeSpec(model, ["S[1]"], ["V[1]", "V[1]"], ["p1"], ["k1", "k2"], ["mu", "nu"], {})
    with pytest.raises(AmplitudeError, match="indices="):
        _check_index_names(spec)
    spec.indices = ["al", "be"]
    _check_index_names(spec)


# ── closed forms at high precision (a leptoquark muon EDM) ─────────────

#: Package-X's closed form of F2g5 (the EDM form factor) for a muon, a
#: coloured fermion T and a scalar leptoquark S (EvaluateOneLoop analytic):
#: terms of order mT/mmu^3 cancel to order mmu mT/mS^4.
LQ_F2G5 = ("-I*lL*lRi*mT*(-3*mS**4 + 6*mS**2*mT**2 + 5*mS**2*mmu**2 - 3*mT**4 + mT**2*mmu**2 + 2*mmu**4)"
           "*DiscB(mmu**2, mS, mT)/(8*pi**2*mmu*KallenLambda(mmu**2, mS**2, mT**2)) + 3*I*lL*lRi*mT/(8*pi**2*mmu)"
           " + I*lL*lRi*mT*(-3*mS**2 + 3*mT**2 + 2*mmu**2)*log(mS**2/mT**2)/(16*pi**2*mmu**3)")
LQ_POINT = {"mmu": 0.1056583755, "mT": 173.0, "mS": 1500.0, "lL": 0.3, "lRi": 0.11755705045849463}


def test_closed_form_cancellation_is_measured_and_survived():
    """In float64 this closed form gives +1.19e-7 i against the true
    -2.986e-8 i (wrong sign, 4x), with nothing to say so. The checked evaluation
    raises the precision until the value is stable, reports the 17 digits
    the terms cancel, and warns. Truth: an independent
    Feynman-parameter calculation and MaRTIn, F3 = -2.9860441792e-8 i at
    leading order in mmu (the O(mmu^2/mT^2) remainder is ~ 1e-9)."""
    from tools.oneloop.pvexpr import evaluate_closed_form, evaluate_closed_form_checked
    expr = parse(LQ_F2G5)
    cv = evaluate_closed_form_checked(expr, LQ_POINT)
    assert cv.value.imag == pytest.approx(-2.9860441792e-8, rel=1e-7)
    assert abs(cv.value.real) < 1e-20
    assert cv.digits_cancelled > 15 and cv.dps > 50
    assert cv.warnings and "float64" in cv.warnings[0]
    # at double precision the same expression is garbage -- what the check is for
    naive = evaluate_closed_form(expr, LQ_POINT, dps=15)
    assert abs(naive - cv.value) > 0.5 * abs(cv.value)


def test_a_benign_closed_form_has_no_warning():
    cv = evaluate_closed_form_checked(parse("log(m**2/mu2) + DiscB(s, m, m)"), {"m": 1.3, "s": 0.7, "mu2": 1.0})
    assert cv.digits_cancelled < 2 and not cv.warnings and cv.dps == 50


# ── CheckOneLoop's status sums its verdicts ─────────────────────────────

def test_check_status_reflects_the_verdicts(tmp_path):
    """The top-level status is never "ok" while a check has failed or errored.
    status: failed > error > ok."""
    from tools.oneloop import CheckOneLoop
    div = PVExpr.from_sympy(parse("g**2*B0(p2, m**2, m**2)"))
    fin = PVExpr.from_sympy(parse("g**2*(B0(p2, m**2, m**2) - B0(0, m**2, m**2))"))
    fd, ff = div.write(tmp_path / "div.pvexpr.json"), fin.write(tmp_path / "fin.pvexpr.json")

    def run(path, checks):
        return json.loads(CheckOneLoop(base_directory=str(tmp_path), amplitude=path, checks=checks)._run())
    assert run(ff, ["uv_finite", "gauge_independence"])["status"] == "ok"
    out = run(fd, ["uv_finite"])
    assert out["status"] == "failed" and out["not_ok"] == {"uv_finite": "failed"}
    out = run(ff, ["uv_finite", "mu_independence"])           # no points: cannot run
    assert out["status"] == "error" and out["not_ok"] == {"mu_independence": "error"}
    assert run(fd, ["uv_finite", "mu_independence"])["status"] == "failed"


def test_coefficient_series_takes_the_point_before_the_eps_series():
    """A D-dependent coefficient with complex couplings: the point's values
    go in before the series in eps, with the same c0, c1, c2."""
    from tools.oneloop.pvexpr import coefficient_series, eps
    g, m = sp.symbols("g m")
    coef = (sp.Symbol("D") - 2) ** 2 * g * sp.conjugate(g) * m ** 2 / (sp.Symbol("D") - 3)
    point = {"g": complex(0.3, -0.2), "m": 2.5}
    got = coefficient_series(coef, point)
    ser = sp.series(coef.subs(sp.Symbol("D"), 4 - 2 * eps), eps, 0, 3).removeO()
    val = {g: point["g"], sp.conjugate(g): point["g"].conjugate(), m: point["m"]}
    for n, c in enumerate(got):
        assert abs(c - complex(ser.coeff(eps, n).xreplace(val))) < 1e-12
