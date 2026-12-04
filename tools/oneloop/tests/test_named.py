"""
# test_named.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Results in the named loop functions (named.py) and ExportExpression's
named_functions, without Mathematica: a fermion self-energy's pvexpr and the
S -> gamma gamma closed form Package-X gives for a fermion loop.

  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1 [hep-ph/0503172], eq. (2.46).
  [Denner]  A. Denner, Fortschr. Phys. 41 (1993) 307 [arXiv:0709.1075], eq. (4.18).
"""

import json

import pytest
import sympy as sp

from tools.oneloop import loopfunctions as L
from tools.oneloop import named as N
from tools.oneloop.pvexpr import CONVENTIONS, PVExpr, parse

#: Sigma_L of an F-S loop as FeynCalc reduces it: B1 written as A0 and B0.
SIGMA_L = PVExpr.from_sympy(sp.sympify(
    "cL*conjugate(cL)/(32*pi**2) * ((1 + MF**2/pp - MS**2/pp) * B0(pp, MF**2, MS**2)"
    " - A0(MF**2)/pp + A0(MS**2)/pp)", locals={n: sp.Function(n) for n in ("A0", "B0")}))

#: A of S -> gamma gamma through a fermion of mass MFL (Package-X's finite part).
A_FERMION = ("-MFL**3*QF**2*e**2*yS*log(1 - mS0**2/(2*MFL**2) + sqrt(-4*MFL**2*mS0**2 + mS0**4)/(2*MFL**2))**2"
             "/(pi**2*mS0**4) + MFL*QF**2*e**2*yS*log(1 - mS0**2/(2*MFL**2) + sqrt(-4*MFL**2*mS0**2 + mS0**4)"
             "/(2*MFL**2))**2/(4*pi**2*mS0**2) - MFL*QF**2*e**2*yS/(pi**2*mS0**2)")


def _parse_latex_available():
    try:
        from sympy.parsing.latex import parse_latex
        parse_latex("x")
        return True
    except Exception:
        return False


def test_pvexpr_gets_b1():
    """[Denner] (4.18) read backwards: the A0 terms combine into B1."""
    out = N.named_form(SIGMA_L.to_sympy(), pvexpr=SIGMA_L)
    e = out["expr"]
    assert e.atoms(L.LFB1) and not e.atoms(L.LFA0) and not e.atoms(L.LFB0)
    cL, pi = sp.Symbol("cL"), sp.pi
    assert sp.simplify(e + cL * sp.conjugate(cL) * L.LFB1(*list(e.atoms(L.LFB1))[0].args) / (16 * pi ** 2)) == 0
    assert out["rewrites"][-1]["kept"] and out["rewrites"][-1]["max_rel"] < 1e-12


def test_closed_form_gets_a_half():
    """[Djouadi] (2.46): A = -Q^2 e^2 y_S A^H_{1/2}(tau)/(8 pi^2 M_F), tau = m_S^2/(4 M_F^2)."""
    out = N.named_form(parse(A_FERMION))
    MFL, QF, e, yS, mS0 = sp.symbols("MFL QF e yS mS0")
    ref = -QF ** 2 * e ** 2 * yS * L.LFAhalf(mS0 ** 2 / (4 * MFL ** 2)) / (8 * sp.pi ** 2 * MFL)
    assert sp.simplify(out["expr"] - ref) == 0, out["expr"]
    assert all(r["kept"] and r["max_rel"] < 1e-12 for r in out["rewrites"])


def test_a_wrong_rewrite_is_not_kept(monkeypatch):
    """A rule that changes the value fails its spot check and is dropped."""
    monkeypatch.setattr(N, "r1_discb", lambda e: e * 1.001)
    from tools.oneloop.pvexpr import DiscB
    s, m0, m1 = sp.symbols("s m0 m1")
    out = N.named_form(DiscB(s, m0, m1) + 1)
    assert out["rewrites"][0]["kept"] is False and out["expr"].has(DiscB)


@pytest.mark.skipif(not _parse_latex_available(), reason="sympy parse_latex needs antlr4-python3-runtime 4.11")
def test_round_trip():
    out = N.named_form(parse(A_FERMION))
    for names in (None, {"MFL": "M_F", "mS0": "m_S", "QF": "Q_F", "yS": "y_S"}):
        em = N.emit(out["expr"], names)
        assert "\\lfAhalf{" in em["latex_macro"]
        rt = N.round_trip(out["expr"], em["latex_macro"], names)
        assert rt["verdict"] == "ok", rt
    bad = N.round_trip(out["expr"], em["latex_macro"].replace("8 \\pi", "4 \\pi"), names)
    assert bad["verdict"] == "failed"


@pytest.mark.skipif(not _parse_latex_available(), reason="sympy parse_latex needs antlr4-python3-runtime 4.11")
def test_vertex_in_c_functions_round_trips():
    """A vertex form factor in C functions: named (the pvexpr's own functions,
    checked by Feynman parameters below threshold), emitted, read back."""
    pv = PVExpr.from_json({"format": "pvexpr-1.0", "conventions": CONVENTIONS, "symbols": {}, "rational": "0",
                           "coefficients": [
                               {"function": "C1", "args": ["m1**2", "qq", "m2**2", "MS**2", "MF**2", "MF**2"],
                                "coefficient": "-aL*MF*vL/(16*pi**2)"},
                               {"function": "C12", "args": ["m1**2", "qq", "m2**2", "MS**2", "MF**2", "MF**2"],
                                "coefficient": "-aR*m1*vL/(16*pi**2)"},
                               {"function": "C00", "args": ["m1**2", "m2**2", "qq", "MF**2", "MS**2", "MF**2"],
                                "coefficient": "aL*vR/(8*pi**2)"}]})
    out = N.named_form(pv.to_sympy(), pvexpr=pv)
    assert out["rewrites"][0]["kept"] and out["rewrites"][0]["max_rel"] < 1e-12, out["rewrites"]
    names = {"qq": "q^2", "MF": "M_F", "MS": "M_S"}
    em = N.emit(out["expr"], names)
    assert "C_{12}\\!\\left(" in em["latex"] and em["functions"] == ["LFC00", "LFC1", "LFC12"]
    rt = N.round_trip(out["expr"], em["latex_macro"], names)
    assert rt["verdict"] == "ok", rt
    # a one-letter symbol LaTeX (e) is read back as itself, not inside \left or a conjugate
    e = sp.Symbol("ee") * sp.conjugate(sp.Symbol("aL")) * L.PV_NAMES["C1"](*sp.symbols("m1 qq m2 MS MF MF"))
    names = {"ee": "e", "aL": "a_L"}
    rt = N.round_trip(e, N.emit(e, names)["latex_macro"], names)
    assert rt["verdict"] == "ok", rt


def test_conjugates_print_as_stars():
    """A conjugate is x^{*} (the bar is the Dirac adjoint): a symbol with its own
    superscript and a compound argument in parentheses, a power of a conjugate
    around it."""
    bR, cL, gL, x = sp.symbols("bR cL gL x")
    names = {"bR": "b_R", "cL": "c_L", "gL": "g^{L}"}
    cases = [(sp.conjugate(bR), "b_R^{*}"),
             (sp.conjugate(bR) ** 2, "\\left(b_R^{*}\\right)^{2}"),
             (1 / sp.conjugate(bR), "\\frac{1}{b_R^{*}}"),
             (sp.conjugate(gL), "\\left(g^{L}\\right)^{*}"),
             (sp.conjugate(L.LFB0(x, bR, cL)), "\\left(B_0\\!\\left(x;\\,b_R,c_L\\right)\\right)^{*}"),
             (x * cL * sp.conjugate(bR), "c_L x b_R^{*}")]
    for e, tex in cases:
        assert L.latex(e, symbol_names=names) == tex
        assert "overline" not in L.latex(e, mode="macro", symbol_names=names)


@pytest.mark.skipif(not _parse_latex_available(), reason="sympy parse_latex needs antlr4-python3-runtime 4.11")
def test_stars_read_back_as_conjugates():
    """parse_tex reads x^{*} as conjugate(x), whatever the base: a symbol with a
    subscript, a named token, a power of a conjugate, a compound argument, a
    library function; sympy's parse_latex alone would drop the star."""
    assert N.stars_to_overlines("b_{R}^{*} c") == "\\overline{b_{R}} c"
    assert N.stars_to_overlines("\\left(\\mathit{gSV}^{*}\\right)^{2}") == "\\left(\\overline{\\mathit{gSV}}\\right)^{2}"
    assert N.stars_to_overlines("\\lambda_{bL}^*") == "\\overline{\\lambda_{bL}}"
    assert N.stars_to_overlines("M_{F_a}^{2} \\left(a + b\\right)^{*}") == "M_{F_a}^{2} \\overline{\\left(a + b\\right)}"
    bR, bL, cL, gL, kap, x, MF = sp.symbols("bR bL cL gL kap x MF")
    names = {"bR": "b_R", "bL": "b_L", "cL": "c_L", "gL": "g^{L}", "kap": "\\kappa", "MF": "M_{F_a}"}
    exprs = [x * sp.conjugate(bR) * cL + sp.conjugate(bL) ** 2 / MF ** 2,
             sp.conjugate(gL) * sp.conjugate(kap) ** 3 - bR / sp.conjugate(cL),
             sp.conjugate(L.LFB0(x, MF ** 2, MF ** 2)) * kap + sp.conjugate(bL) * L.LFB0(x, MF ** 2, MF ** 2)]
    for e in exprs:
        tex = L.latex(e, mode="macro", symbol_names=names)
        assert "^{*}" in tex and "overline" not in tex
        assert sp.simplify(N.parse_tex(tex, L.latex_names(e, names)) - e) == 0, tex
        assert N.round_trip(e, tex, names)["verdict"] == "ok"
    # a dropped star reads back as a different expression
    tex = L.latex(exprs[0], mode="macro", symbol_names=names)
    assert sp.simplify(N.parse_tex(tex.replace("^{*}", "", 1), L.latex_names(exprs[0], names)) - exprs[0]) != 0


def test_export_expression_named_functions(tmp_path):
    from tools.oneloop import ExportExpression
    f = SIGMA_L.write(tmp_path / "sigL.pvexpr.json")
    out = json.loads(ExportExpression(base_directory=str(tmp_path), source=f, target="latex", named_functions=True,
                                      symbols_tex={"MF": "M_F", "MS": "M_S", "pp": "p^2", "cL": "c_L"})._run())
    assert "B_1\\!\\left(p^2;\\,M_F^{2},M_S^{2}\\right)" in out["code"]["text"]
    assert out["functions"] == ["LFB1"] and "Denner" in out["definitions"][0]
    assert "\\newcommand{\\lfBone}[3]" in out["preamble"]
    if _parse_latex_available():
        assert out["round_trip"]["verdict"] == "ok" and out["status"] == "ok"
    py = json.loads(ExportExpression(base_directory=str(tmp_path), source=f, target="python",
                                     named_functions=True, function_name="sigma_l")._run())
    ns = {}
    exec(py["code"]["text"], ns)
    v = ns["sigma_l"](MF=300.0, MS=450.0, cL=0.4, pp=3.0e4)
    ref = -0.16 * complex(L.LFB1.mp_eval(3.0e4, 300.0 ** 2, 450.0 ** 2)) / (16 * 3.141592653589793 ** 2)
    assert abs(v - ref) < 1e-13 * abs(ref)


def test_d_dependent_coefficients_are_expanded():
    """(D - 2) B0 in D = 4 - 2 eps is 2 B0 - 2 (B0's UV coefficient, 1):
    the eps x 1/eps remainder kept, no D left."""
    pv = PVExpr.from_sympy(sp.sympify("(D - 2)*B0(pp, m**2, m**2) + D*A0(m**2)",
                                      locals={"B0": sp.Function("B0"), "A0": sp.Function("A0")}))
    out = N.named_form(pv.to_sympy(), pvexpr=pv)
    e = out["expr"]
    assert sp.Symbol("D") not in e.free_symbols
    pp, m = sp.symbols("pp m")
    assert sp.simplify(e - (2 * L.LFB0(pp, m ** 2, m ** 2) - 2 + 4 * L.LFA0(m ** 2) - 2 * m ** 2)) == 0
    assert out["rewrites"][0]["kept"] and out["rewrites"][0]["max_rel"] < 1e-12


def test_round_trip_of_an_identical_read_back_needs_no_numbers():
    """A D function read back exactly is a pass without evaluating it (its
    Feynman-parameter value at 40 digits takes minutes); the zero-momentum box
    functions and S_0 read back too."""
    pytest.importorskip("antlr4")
    s, t, m = sp.symbols("ss tt MCh", positive=True)
    e = sp.Symbol("kap") ** 4 * L.PV_NAMES["D0"](0, 0, 0, 0, s, t, m ** 2, m ** 2, m ** 2, m ** 2)
    e += L.LFDzm(m ** 2, m ** 2, s, s) + L.LFDzzm(m ** 2, s, t, t) + L.LFSzero(t)
    r = N.round_trip(e, L.latex(e, mode="macro"))
    assert r["verdict"] == "ok" and r["method"] == "identical expression", r
