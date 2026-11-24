"""
# loopfunctions.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Named one-loop functions: what closed forms are written in.

Each function is a sympy Function subclass with
  - its definition (explicit_of), in elementary functions and Lambda (the
    discontinuity of B0, Package-X's DiscB) or f(tau);
  - a LaTeX form in three modes: "display" (B_0(p^2; m_0^2, m_1^2)),
    "macro" (\\lfBzero{..}{..}{..}, with preamble() the \\newcommand's) and
    "parse" (the form sympy's parse_latex reads back);
  - an mpmath evaluator (mp_eval), the +i0 prescriptions stated;
  - the literature equation it is taken from (SOURCE), and its limits
    (LIMITS), each checked by tests/test_loopfunctions.py.

Conventions: LoopTools / Denner (0709.1075) normalisation, D = 4 - 2 eps,
Delta = 1/eps - gamma_E + log 4 pi (MS-bar: Delta = 0), mu the MS-bar scale.
Two-point arguments are (p^2, m0^2, m1^2), squared momentum then squared
masses, as LoopTools; denominators (q^2 - m0^2)((q + p)^2 - m1^2),
B^mu = p^mu B1, B^{mu nu} = g^{mu nu} B00 + p^mu p^nu B11.
"""

import re
from typing import Callable, Dict, List, Tuple

import mpmath as mp
import sympy as sp
from sympy.printing.latex import LatexPrinter

Delta = sp.Symbol("Delta")
mu = sp.Symbol("mu", positive=True)


class LoopFunction(sp.Function):
    """A named loop function. Subclasses set MACRO, DISPLAY, ALIAS,
    ARGNAMES and SOURCE, and implement explicit_of and mp_eval."""
    MACRO = ""          # LaTeX macro name, without the backslash
    DISPLAY = ""        # display template, {0}, {1}, ... for the arguments' TeX
    ALIAS = ""          # the head parse_latex reads, e.g. "B_{0}"
    ARGNAMES: Tuple[str, ...] = ()
    SOURCE = ""

    @classmethod
    def explicit_of(cls, *args):
        raise NotImplementedError

    def explicit(self):
        return self.explicit_of(*self.args)

    @classmethod
    def mp_eval(cls, *args, mu2=1, delta=0):
        raise NotImplementedError

    def _latex(self, printer):
        mode = printer._settings.get("lf_mode", "display")
        targs = [printer._print(a) for a in self.args]
        if mode == "macro":
            return "\\" + self.MACRO + "".join("{" + t + "}" for t in targs)
        if mode == "parse":
            return self.ALIAS + "\\left(" + ", ".join(targs) + "\\right)"
        return self.DISPLAY.format(*targs)

    @classmethod
    def newcommand(cls, mode: str = "display") -> str:
        args = [f"#{k + 1}" for k in range(len(cls.ARGNAMES))]
        body = (cls.DISPLAY.format(*args) if mode == "display"
                else cls.ALIAS + "\\left(" + ", ".join(args) + "\\right)")
        return f"\\newcommand{{\\{cls.MACRO}}}[{len(args)}]{{{body}}}"


class _Printer(LatexPrinter):
    _default_settings = dict(LatexPrinter._default_settings, lf_mode="display")

    def _print_Pow(self, expr):
        # log(x)^2 as (log x)^2: sympy's \log{(x)}^{2} reads back as log(x^2)
        if isinstance(expr.base, sp.log) and expr.exp.is_Integer and expr.exp > 1:
            return r"\left(%s\right)^{%s}" % (self._print(expr.base), self._print(expr.exp))
        return super()._print_Pow(expr)

    def _print_conjugate(self, expr, exp=None):
        # x^{*}, not sympy's \overline{x}: the bar is the Dirac adjoint. A symbol
        # with its own superscript, or a compound argument, is parenthesised.
        arg = expr.args[0]
        tex = self._print(arg)
        if not (arg.is_Symbol and "^" not in tex):
            tex = r"\left(%s\right)" % tex
        tex += "^{*}"
        return r"\left(%s\right)^{%s}" % (tex, exp) if exp is not None else tex


def _readable_name(name: str) -> str:
    """A symbol's LaTeX that parse_latex reads back as one symbol:
    \\mathit{MFL}, \\mathit{mS}_{0} (mathit takes letters only)."""
    letters, digits = re.fullmatch(r"([A-Za-z]*)(\w*)", name).groups()
    if not letters or not re.fullmatch(r"[A-Za-z]+\d*", name):
        return name
    head = f"\\mathit{{{letters}}}" if len(letters) > 1 else letters
    return head + (f"_{{{digits}}}" if digits else "")


def latex_names(expr, symbol_names: Dict[str, str] = None, mode: str = "macro") -> Dict[str, str]:
    """The symbol LaTeX latex() uses: symbol_names, and in the macro and
    parse modes a readable name for every other symbol of several characters."""
    names = dict(symbol_names or {})
    if mode != "display":
        for s in sp.sympify(expr).free_symbols:
            if s.name not in names and len(s.name) > 1:
                names[s.name] = _readable_name(s.name)
    return names


def latex(expr, mode: str = "display", symbol_names: Dict[str, str] = None, **settings) -> str:
    """LaTeX of an expression with library functions; mode "display",
    "macro" or "parse"; symbol_names maps a symbol to its LaTeX (MFL -> M_F).
    In the macro and parse modes a symbol of several letters without a
    name given is \\mathit{MFL}, which reads back as one symbol. A complex
    conjugate is x^{*}, (x^{L})^{*} for a symbol with a superscript and
    (...)^{*} for a compound argument."""
    expr = sp.sympify(expr)
    names = latex_names(expr, symbol_names, mode)
    if names:
        settings["symbol_names"] = {s: names[s.name] for s in expr.free_symbols if s.name in names}
    return _Printer(dict(lf_mode=mode, **settings)).doprint(expr)


def _tiny(scale):
    return mp.mpf(10) ** (-(mp.mp.dps + 10)) * max(mp.mpf(1), abs(scale))


def _plus_i0(s):
    return mp.mpc(s, _tiny(s))


# ── one- and two-point functions ─────────────────────────────────────────

class LFLam(LoopFunction):
    """Lambda(s; m0, m1) = sqrt(lambda(s, m0^2, m1^2))/s
    log((m0^2 + m1^2 - s + sqrt(lambda))/(2 m0 m1)), s + i0: the
    discontinuity of B0. Masses unsquared, as Package-X's DiscB."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfLam", "\\Lambda", ("s", "m_0", "m_1")
    DISPLAY = "\\Lambda\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Package-X DiscB; Denner 0709.1075 eq. (4.23), its r-term"

    @classmethod
    def explicit_of(cls, s, m0, m1):
        lam = s ** 2 + m0 ** 4 + m1 ** 4 - 2 * s * m0 ** 2 - 2 * s * m1 ** 2 - 2 * m0 ** 2 * m1 ** 2
        return sp.sqrt(lam) / s * sp.log((m0 ** 2 + m1 ** 2 - s + sp.sqrt(lam)) / (2 * m0 * m1))

    @classmethod
    def mp_eval(cls, s, m0, m1, mu2=1, delta=0):
        sc = _plus_i0(s)
        r = mp.sqrt(sc ** 2 + m0 ** 4 + m1 ** 4 - 2 * sc * m0 ** 2 - 2 * sc * m1 ** 2 - 2 * m0 ** 2 * m1 ** 2)
        return r / sc * mp.log((m0 ** 2 + m1 ** 2 - sc + r) / (2 * m0 * m1))


class LFA0(LoopFunction):
    """A0(m^2) = m^2 (Delta + 1 - log(m^2/mu^2))."""
    nargs = 1
    MACRO, ALIAS, ARGNAMES = "lfAzero", "A_{0}", ("m^2",)
    DISPLAY = "A_0\\!\\left({0}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.21)"

    @classmethod
    def explicit_of(cls, m2):
        return m2 * (Delta + 1 - sp.log(m2 / mu ** 2))

    @classmethod
    def mp_eval(cls, m2, mu2=1, delta=0):
        return 0 if m2 == 0 else m2 * (delta + 1 - mp.log(m2 / mu2))


def B0_zero(a, b):
    """B0(0; a, b) = Delta + 1 - (a log(a/mu^2) - b log(b/mu^2))/(a - b)."""
    return Delta + 1 - (a * sp.log(a / mu ** 2) - b * sp.log(b / mu ** 2)) / (a - b)


def _b0_zero_mp(a, b, mu2, delta):
    if a == b:
        return delta - mp.log(a / mu2)
    if a == 0 or b == 0:
        m = a or b
        return delta + 1 - mp.log(m / mu2)
    return delta + 1 - (a * mp.log(a / mu2) - b * mp.log(b / mu2)) / (a - b)


class LFB0(LoopFunction):
    """B0(p^2; m0^2, m1^2) = Delta + 2 - log(m0 m1/mu^2)
    + (m0^2 - m1^2)/p^2 log(m1/m0) + Lambda(p^2; m0, m1), p^2 + i0 (masses
    nonzero; mp_eval also takes zero masses and p^2 = 0)."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfBzero", "B_{0}", ("p^2", "m_0^2", "m_1^2")
    DISPLAY = "B_0\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.23)"

    @classmethod
    def explicit_of(cls, p2, a, b):
        m0, m1 = sp.sqrt(a), sp.sqrt(b)
        return Delta + 2 - sp.log(m0 * m1 / mu ** 2) + (a - b) / p2 * sp.log(m1 / m0) + LFLam(p2, m0, m1)

    @classmethod
    def mp_eval(cls, p2, a, b, mu2=1, delta=0):
        if p2 == 0:
            return _b0_zero_mp(a, b, mu2, delta)
        if a == 0 and b == 0:
            return delta + 2 - mp.log(-_plus_i0(p2) / mu2)
        if a == 0 or b == 0:
            m = a or b
            s = _plus_i0(p2)
            return delta + 2 - mp.log(m / mu2) + (m - s) / s * mp.log((m - s) / m)
        m0, m1 = mp.sqrt(a), mp.sqrt(b)
        return delta + 2 - mp.log(m0 * m1 / mu2) + (a - b) / p2 * mp.log(m1 / m0) + LFLam.mp_eval(p2, m0, m1)


class LFB1(LoopFunction):
    """B1(p^2; m0^2, m1^2) = [A0(m0^2) - A0(m1^2) - (p^2 - m1^2 + m0^2) B0]/(2 p^2);
    at p^2 = 0, -Delta/2 + int_0^1 x log((x m1^2 + (1-x) m0^2)/mu^2)."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfBone", "B_{1}", ("p^2", "m_0^2", "m_1^2")
    DISPLAY = "B_1\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.18)"

    @classmethod
    def explicit_of(cls, p2, a, b):
        return (LFA0(a) - LFA0(b) - (p2 - b + a) * LFB0(p2, a, b)) / (2 * p2)

    @classmethod
    def mp_eval(cls, p2, a, b, mu2=1, delta=0):
        if p2 == 0:
            if a == b:
                return -(delta - mp.log(a / mu2)) / 2
            return -mp.mpf(delta) / 2 + mp.quad(lambda x: x * mp.log((x * b + (1 - x) * a) / mu2), [0, 1])
        return (LFA0.mp_eval(a, mu2, delta) - LFA0.mp_eval(b, mu2, delta)
                - (p2 - b + a) * LFB0.mp_eval(p2, a, b, mu2, delta)) / (2 * p2)


class LFB00(LoopFunction):
    """B00(p^2; m0^2, m1^2) = [A0(m1^2) + 2 m0^2 B0 + (p^2 + m0^2 - m1^2) B1
    + m0^2 + m1^2 - p^2/3]/6."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfBzz", "B_{00}", ("p^2", "m_0^2", "m_1^2")
    DISPLAY = "B_{{00}}\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.18)"

    @classmethod
    def explicit_of(cls, p2, a, b):
        return (LFA0(b) + 2 * a * LFB0(p2, a, b) + (p2 + a - b) * LFB1(p2, a, b) + a + b - p2 / 3) / 6

    @classmethod
    def mp_eval(cls, p2, a, b, mu2=1, delta=0):
        return (LFA0.mp_eval(b, mu2, delta) + 2 * a * LFB0.mp_eval(p2, a, b, mu2, delta)
                + (p2 + a - b) * LFB1.mp_eval(p2, a, b, mu2, delta) + a + b - mp.mpf(p2) / 3) / 6


class LFB11(LoopFunction):
    """B11(p^2; m0^2, m1^2) = [A0(m1^2) - 2 (p^2 - m1^2 + m0^2) B1 - m0^2 B0
    - (m0^2 + m1^2 - p^2/3)/2]/(3 p^2)."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfBoo", "B_{11}", ("p^2", "m_0^2", "m_1^2")
    DISPLAY = "B_{{11}}\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.18)"

    @classmethod
    def explicit_of(cls, p2, a, b):
        return (LFA0(b) - 2 * (p2 - b + a) * LFB1(p2, a, b) - a * LFB0(p2, a, b)
                - (a + b - p2 / 3) / 2) / (3 * p2)

    @classmethod
    def mp_eval(cls, p2, a, b, mu2=1, delta=0):
        return (LFA0.mp_eval(b, mu2, delta) - 2 * (p2 - b + a) * LFB1.mp_eval(p2, a, b, mu2, delta)
                - a * LFB0.mp_eval(p2, a, b, mu2, delta) - (a + b - mp.mpf(p2) / 3) / 2) / (3 * p2)


class LFDB0(LoopFunction):
    """B0'(p^2; m0^2, m1^2) = d B0/d p^2 (UV finite); B0'(0; a, b) =
    [(a^2 - b^2)/2 - a b log(a/b)]/(a - b)^3, and 1/(6 m^2) at a = b = m^2."""
    nargs = 3
    MACRO, ALIAS, ARGNAMES = "lfDBzero", "B_{d}", ("p^2", "m_0^2", "m_1^2")
    DISPLAY = "B_0'\\!\\left({0};\\,{1},{2}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.24) and below"

    @classmethod
    def explicit_of(cls, p2, a, b):
        s = sp.Dummy("s")
        return sp.diff(LFB0.explicit_of(s, a, b).replace(LFLam, lambda *x: LFLam.explicit_of(*x)), s).subs(s, p2)

    @classmethod
    def mp_eval(cls, p2, a, b, mu2=1, delta=0):
        if p2 == 0:
            if a == b:
                return 1 / (6 * mp.mpf(a))
            return ((mp.mpf(a) ** 2 - mp.mpf(b) ** 2) / 2 - a * b * mp.log(mp.mpf(a) / b)) / (mp.mpf(a) - b) ** 3
        return mp.diff(lambda s: LFB0.mp_eval(s, a, b, mu2, delta), mp.mpf(p2))


# ── q^2 = 0 dipole functions (Lavoura, m_f -> 0) ─────────────────────────
#
# Lavoura, Eur. Phys. J. C29 (2003) 191 [hep-ph/0302221], t = mF^2/mB^2,
# eqs. (40)-(43): with his integrals (20)-(25) at m1 = m2 = 0, q^2 = 0 in
# units of i/(16 pi^2 mB^2),
#   f_F = c + 3d/2      photon on F, chirality flip on an external leg
#   g_F = 2c            photon on F, flip on the internal fermion (mF)
#   f_B = -cb + 3db/2   photon on B, external flip
#   g_B = -ab + 2cb     photon on B, internal flip

def lavoura_integrals(t):
    """Lavoura eqs. (20)-(25) in units of i/(16 pi^2 mB^2): a, c, d, ab, cb, db."""
    L = sp.log(t)
    a = -1 / (t - 1) + L / (t - 1) ** 2
    c = (t - 3) / (4 * (t - 1) ** 2) + L / (2 * (t - 1) ** 3)
    d = (-2 * t ** 2 + 7 * t - 11) / (18 * (t - 1) ** 3) + L / (3 * (t - 1) ** 4)
    ab = 1 / (t - 1) - t * L / (t - 1) ** 2
    cb = (3 * t - 1) / (4 * (t - 1) ** 2) - t ** 2 * L / (2 * (t - 1) ** 3)
    db = (11 * t ** 2 - 7 * t + 2) / (18 * (t - 1) ** 3) - t ** 3 * L / (3 * (t - 1) ** 4)
    return a, c, d, ab, cb, db


class _Dipole(LoopFunction):
    nargs = 1
    ARGNAMES = ("t",)
    SOURCE = "Lavoura hep-ph/0302221 eqs. (40)-(43)"
    _compiled: Dict[str, Callable] = {}

    @classmethod
    def mp_eval(cls, t, mu2=1, delta=0):
        t = mp.mpmathify(t)
        x = sp.Symbol("x")
        if abs(t - 1) < mp.mpf(10) ** (-(mp.mp.dps // 5)):
            # removable singularity at t = 1: the Taylor polynomial, error O((t-1)^6)
            key = cls.__name__ + "_taylor"
            if key not in cls._compiled:
                ser = sp.series(cls.explicit_of(1 + x), x, 0, 6).removeO()
                cls._compiled[key] = sp.lambdify(x, ser, modules="mpmath")
            return cls._compiled[key](t - 1)
        if cls.__name__ not in cls._compiled:
            cls._compiled[cls.__name__] = sp.lambdify(x, cls.explicit_of(x), modules="mpmath")
        return cls._compiled[cls.__name__](t)


class LFfF(_Dipole):
    """f_F(t) = (t^2 - 5t - 2)/(12 (t-1)^3) + t log t/(2 (t-1)^4)."""
    MACRO, ALIAS, DISPLAY = "lffF", "f_{F}", "f_F\\!\\left({0}\\right)"
    SOURCE = "Lavoura hep-ph/0302221 eq. (40)"

    @classmethod
    def explicit_of(cls, t):
        return (t ** 2 - 5 * t - 2) / (12 * (t - 1) ** 3) + t * sp.log(t) / (2 * (t - 1) ** 4)


class LFfB(_Dipole):
    """f_B(t) = (2t^2 + 5t - 1)/(12 (t-1)^3) - t^2 log t/(2 (t-1)^4)."""
    MACRO, ALIAS, DISPLAY = "lffB", "f_{B}", "f_B\\!\\left({0}\\right)"
    SOURCE = "Lavoura hep-ph/0302221 eq. (41)"

    @classmethod
    def explicit_of(cls, t):
        return (2 * t ** 2 + 5 * t - 1) / (12 * (t - 1) ** 3) - t ** 2 * sp.log(t) / (2 * (t - 1) ** 4)


class LFgF(_Dipole):
    """g_F(t) = (t - 3)/(2 (t-1)^2) + log t/(t-1)^3."""
    MACRO, ALIAS, DISPLAY = "lfgF", "g_{F}", "g_F\\!\\left({0}\\right)"
    SOURCE = "Lavoura hep-ph/0302221 eq. (42)"

    @classmethod
    def explicit_of(cls, t):
        return (t - 3) / (2 * (t - 1) ** 2) + sp.log(t) / (t - 1) ** 3


class LFgB(_Dipole):
    """g_B(t) = (t + 1)/(2 (t-1)^2) - t log t/(t-1)^3."""
    MACRO, ALIAS, DISPLAY = "lfgB", "g_{B}", "g_B\\!\\left({0}\\right)"
    SOURCE = "Lavoura hep-ph/0302221 eq. (43)"

    @classmethod
    def explicit_of(cls, t):
        return (t + 1) / (2 * (t - 1) ** 2) - t * sp.log(t) / (t - 1) ** 3


# ── S -> gamma gamma (Djouadi) ───────────────────────────────────────────

class LFf(LoopFunction):
    """f(tau), tau = M_S^2/(4 m^2), tau + i0: arcsin^2 sqrt(tau) for tau <= 1,
    -1/4 [log((1 + sqrt(1 - 1/tau))/(1 - sqrt(1 - 1/tau))) - i pi]^2 above."""
    nargs = 1
    MACRO, ALIAS, ARGNAMES = "lff", "f", ("\\tau",)
    DISPLAY = "f\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503172 eq. (2.47)"

    @classmethod
    def explicit_of(cls, tau):
        b = sp.sqrt(1 - 1 / tau)
        return sp.Piecewise((sp.asin(sp.sqrt(tau)) ** 2, tau <= 1),
                            (-sp.Rational(1, 4) * (sp.log((1 + b) / (1 - b)) - sp.I * sp.pi) ** 2, True))

    @classmethod
    def mp_eval(cls, tau, mu2=1, delta=0):
        tau = mp.re(mp.mpmathify(tau))
        if tau <= 1:
            return mp.asin(mp.sqrt(tau)) ** 2
        b = mp.sqrt(1 - 1 / tau)
        return -(mp.log((1 + b) / (1 - b)) - mp.j * mp.pi) ** 2 / 4


class LFg(LoopFunction):
    """g(tau), tau = M^2/(4 m^2), tau + i0: sqrt(1/tau - 1) arcsin sqrt(tau) for
    tau <= 1, sqrt(1 - 1/tau)/2 [log((1 + sqrt(1 - 1/tau))/(1 - sqrt(1 - 1/tau))) - i pi]
    above; B0(M^2; m^2, m^2) = Delta - log(m^2/mu^2) + 2 - 2 g(tau)."""
    nargs = 1
    MACRO, ALIAS, ARGNAMES = "lfg", "g", ("\\tau",)
    DISPLAY = "g\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503172 eq. (2.58), in tau = M^2/(4 m^2)"

    @classmethod
    def explicit_of(cls, tau):
        b = sp.sqrt(1 - 1 / tau)
        return sp.Piecewise((sp.sqrt(1 / tau - 1) * sp.asin(sp.sqrt(tau)), tau <= 1),
                            (b / 2 * (sp.log((1 + b) / (1 - b)) - sp.I * sp.pi), True))

    @classmethod
    def mp_eval(cls, tau, mu2=1, delta=0):
        tau = mp.re(mp.mpmathify(tau))
        if tau <= 1:
            return mp.sqrt(1 / tau - 1) * mp.asin(mp.sqrt(tau))
        b = mp.sqrt(1 - 1 / tau)
        return b / 2 * (mp.log((1 + b) / (1 - b)) - mp.j * mp.pi)


class _TauLambda(LoopFunction):
    """Djouadi's S -> Z gamma functions of tau = 4 m^2/M_S^2 and
    lambda = 4 m^2/M_Z^2 (the inverse of f's and g's argument)."""
    nargs = 2
    ARGNAMES = ("\\tau", "\\lambda")
    SOURCE = "Djouadi hep-ph/0503172 eq. (2.58)"

    @staticmethod
    def _fg(x):
        return LFf(1 / x), LFg(1 / x)

    @classmethod
    def mp_eval(cls, tau, lam, mu2=1, delta=0):
        return cls._eval(mp.mpmathify(tau), mp.mpmathify(lam),
                         lambda x: LFf.mp_eval(1 / x), lambda x: LFg.mp_eval(1 / x))


class LFIone(_TauLambda):
    """I_1(tau, lambda) = tau lambda/(2(tau - lambda)) + tau^2 lambda^2/(2(tau - lambda)^2)
    [f(1/tau) - f(1/lambda)] + tau^2 lambda/(tau - lambda)^2 [g(1/tau) - g(1/lambda)]."""
    MACRO, ALIAS = "lfIone", "I_{a}"
    DISPLAY = "I_1\\!\\left({0}, {1}\\right)"

    @classmethod
    def explicit_of(cls, tau, lam):
        return cls._eval(tau, lam, lambda x: LFf(1 / x), lambda x: LFg(1 / x))

    @staticmethod
    def _eval(tau, lam, f, g):
        d = tau - lam
        return (tau * lam / (2 * d) + tau ** 2 * lam ** 2 / (2 * d ** 2) * (f(tau) - f(lam))
                + tau ** 2 * lam / d ** 2 * (g(tau) - g(lam)))


class LFItwo(_TauLambda):
    """I_2(tau, lambda) = -tau lambda/(2(tau - lambda)) [f(1/tau) - f(1/lambda)]
    = -m^2 C0(0, M_Z^2, M_S^2; m^2, m^2, m^2)."""
    MACRO, ALIAS = "lfItwo", "I_{b}"
    DISPLAY = "I_2\\!\\left({0}, {1}\\right)"

    @classmethod
    def explicit_of(cls, tau, lam):
        return cls._eval(tau, lam, lambda x: LFf(1 / x), lambda x: LFg(1 / x))

    @staticmethod
    def _eval(tau, lam, f, g):
        return -tau * lam / (2 * (tau - lam)) * (f(tau) - f(lam))


class _Tau(LoopFunction):
    nargs = 1
    ARGNAMES = ("\\tau",)

    @classmethod
    def mp_eval(cls, tau, mu2=1, delta=0):
        return cls._eval(mp.mpmathify(tau))


class LFAhalf(_Tau):
    """A^H_{1/2}(tau) = 2 [tau + (tau - 1) f(tau)]/tau^2 (4/3 for a heavy loop)."""
    MACRO, ALIAS = "lfAhalf", "A_{h}"
    DISPLAY = "\\mathcal{{A}}^{{H}}_{{1/2}}\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503172 eq. (2.46)"

    @classmethod
    def explicit_of(cls, tau):
        return 2 * (tau + (tau - 1) * LFf(tau)) / tau ** 2

    @classmethod
    def _eval(cls, tau):
        return 2 * (tau + (tau - 1) * LFf.mp_eval(tau)) / tau ** 2


class LFAone(_Tau):
    """A^H_1(tau) = -[2 tau^2 + 3 tau + 3 (2 tau - 1) f(tau)]/tau^2 (-7 for a
    heavy loop)."""
    MACRO, ALIAS = "lfAone", "A_{v}"
    DISPLAY = "\\mathcal{{A}}^{{H}}_{{1}}\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503172 eq. (2.46)"

    @classmethod
    def explicit_of(cls, tau):
        return -(2 * tau ** 2 + 3 * tau + 3 * (2 * tau - 1) * LFf(tau)) / tau ** 2

    @classmethod
    def _eval(cls, tau):
        return -(2 * tau ** 2 + 3 * tau + 3 * (2 * tau - 1) * LFf.mp_eval(tau)) / tau ** 2


class LFAzeroH(_Tau):
    """A^H_0(tau) = -[tau - f(tau)]/tau^2 (1/3 for a heavy loop)."""
    MACRO, ALIAS = "lfAzeroH", "A_{s}"
    DISPLAY = "\\mathcal{{A}}^{{H}}_{{0}}\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503173 eq. (2.25)"

    @classmethod
    def explicit_of(cls, tau):
        return -(tau - LFf(tau)) / tau ** 2

    @classmethod
    def _eval(cls, tau):
        return -(tau - LFf.mp_eval(tau)) / tau ** 2


class LFAhalfA(_Tau):
    """A^A_{1/2}(tau) = 2 f(tau)/tau (2 for a heavy loop)."""
    MACRO, ALIAS = "lfAhalfA", "A_{p}"
    DISPLAY = "\\mathcal{{A}}^{{A}}_{{1/2}}\\!\\left({0}\\right)"
    SOURCE = "Djouadi hep-ph/0503173 eq. (2.26)"

    @classmethod
    def explicit_of(cls, tau):
        return 2 * LFf(tau) / tau

    @classmethod
    def _eval(cls, tau):
        return 2 * LFf.mp_eval(tau) / tau


# ── three- and four-point functions ──────────────────────────────────────

_DIGIT = {"0": "z", "1": "o", "2": "t", "3": "h"}


class _PVIntegral(LoopFunction):
    """A C or D function (scalar or tensor coefficient) under its own name:
    no elementary closed form in general; numbers by its Feynman-parameter
    representation (pvexpr.pv_mpmath), which holds where the integrand has
    no zero in the simplex -- below thresholds -- and LoopTools elsewhere.
    Arguments in LoopTools' order, squared momenta then squared masses."""
    PV = ""
    DEFINITION = ""

    @classmethod
    def explicit_of(cls, *args):
        return cls(*args)

    @classmethod
    def mp_eval(cls, *args, mu2=1, delta=0):
        from .pvexpr import pv_mpmath
        v = pv_mpmath(cls.PV, [mp.mpmathify(a) for a in args], mu2_value=float(mu2), dps=mp.mp.dps)
        return mp.mpc(v.finite) + delta * mp.mpc(v.eps1)

    @classmethod
    def definition_tex(cls) -> str:
        return cls.DEFINITION


_C_DEF = (r"C^{\{\mu\nu\ldots\}} = \frac{(2\pi\mu)^{4-D}}{i\pi^2}\int d^Dq\, "
          r"\frac{\{q^\mu q^\nu \ldots\}}{D_0 D_1 D_2},\ D_0 = q^2 - m_0^2,\ D_i = (q + k_i)^2 - m_i^2,\ "
          r"C^\mu = k_1^\mu C_1 + k_2^\mu C_2,\ C^{\mu\nu} = g^{\mu\nu} C_{00} + k_i^\mu k_j^\nu C_{ij}; "
          r"C(k_1^2, (k_2 - k_1)^2, k_2^2; m_0^2, m_1^2, m_2^2)")
_D_DEF = (r"D^{\{\mu\nu\ldots\}} = \frac{(2\pi\mu)^{4-D}}{i\pi^2}\int d^Dq\, "
          r"\frac{\{q^\mu q^\nu \ldots\}}{D_0 D_1 D_2 D_3}; "
          r"D(k_1^2, (k_2-k_1)^2, (k_3-k_2)^2, k_3^2, k_2^2, (k_3-k_1)^2; m_0^2, \ldots, m_3^2)")


def _pv_integral(name: str) -> type:
    head, idx = name[0], name[1:]
    n = 6 if head == "C" else 10
    code = "zero" if idx == "0" else "".join(_DIGIT[d] for d in idx)
    macro = "lf" + head + code
    targs = ", ".join("{%d}" % k for k in range(n - (3 if head == "C" else 4)))
    margs = ", ".join("{%d}" % k for k in range(n - (3 if head == "C" else 4), n))
    return type("LF" + name, (_PVIntegral,), {
        # the parse alias: parse_latex reads a subscript 00 as 0, and letters
        # as a product, so the index 0 is written 9 there (no PV index has a 9)
        "nargs": n, "PV": name, "MACRO": macro, "ALIAS": f"{head}_{{{idx.replace('0', '9')}}}",
        "ARGNAMES": tuple(f"x_{k}" for k in range(n)),
        "DISPLAY": f"{head}_{{{{{idx}}}}}\\!\\left({targs};\\,{margs}\\right)",
        "SOURCE": "Denner 0709.1075 eqs. (4.2)-(4.7); LoopTools 2.16 manual",
        "DEFINITION": _C_DEF if head == "C" else _D_DEF,
        "__doc__": f"{name}: the PV function of LoopTools' name, numbers by Feynman parameters."})


# ── boxes at zero external momenta ───────────────────────────────────────

def divided_difference(f, xs):
    """f[x_0, ..., x_n] for sympy arguments, confluent where arguments are
    the same expression: f^(n)(x)/n! for n + 1 equal points."""
    xs = list(xs)
    if len(xs) == 1:
        return f(xs[0])
    if all(x == xs[0] for x in xs):
        z = sp.Dummy("z")
        return sp.diff(f(z), z, len(xs) - 1).subs(z, xs[0]) / sp.factorial(len(xs) - 1)
    i = next(k for k in range(len(xs)) if xs[k] != xs[0])
    rest_i = xs[:i] + xs[i + 1:]
    rest_0 = xs[1:]
    return sp.simplify((divided_difference(f, rest_i) - divided_difference(f, rest_0)) / (xs[0] - xs[i]))


def _dd_mp(f, derivs, xs):
    """f[x_0, ..., x_n] in mpmath: equal points (to 1e-30 relative) use
    derivs[n] = f^(n); otherwise the recursion on the farthest pair."""
    xs = [mp.mpf(x) for x in xs]
    n = len(xs) - 1
    if n == 0:
        return f(xs[0])
    scale = max(abs(x) for x in xs)
    if max(xs) - min(xs) <= mp.mpf(10) ** -30 * scale:
        return derivs[n](xs[0]) / mp.factorial(n)
    i, j = max(((a, b) for a in range(n + 1) for b in range(n + 1)), key=lambda ab: abs(xs[ab[0]] - xs[ab[1]]))
    without_j = xs[:j] + xs[j + 1:]
    without_i = xs[:i] + xs[i + 1:]
    return (_dd_mp(f, derivs, without_j) - _dd_mp(f, derivs, without_i)) / (xs[i] - xs[j])


def _xlogx(x):
    return x * sp.log(x)


def _x2logx(x):
    return x ** 2 * sp.log(x)


def _zero_safe(f):
    """f at a massless line: x log x and x^2 log x (and the first
    derivative of the latter) vanish at x = 0."""
    return lambda x: mp.mpf(0) if x == 0 else f(x)


_XLOGX = (_zero_safe(lambda x: x * mp.log(x)), lambda x: mp.log(x) + 1, lambda x: 1 / x, lambda x: -1 / x ** 2)
_X2LOGX = (_zero_safe(lambda x: x ** 2 * mp.log(x)), _zero_safe(lambda x: 2 * x * mp.log(x) + x),
           lambda x: 2 * mp.log(x) + 3, lambda x: 2 / x)


class LFDzm(LoopFunction):
    """D_0 at zero external momenta, D_0(0, ..., 0; a, b, c, d) with
    a, ..., d the squared masses: -g[a, b, c, d], the third divided
    difference of g(x) = x log x (partial fractions of the four propagators);
    D_0(0; m^2, m^2, m^2, m^2) = 1/(6 m^4). UV and IR finite for massive lines."""
    nargs = 4
    MACRO, ALIAS, ARGNAMES = "lfDzm", "D_{z}", ("a", "b", "c", "d")
    DISPLAY = "D_0\\!\\left(0;\\,{0}, {1}, {2}, {3}\\right)"
    SOURCE = "Denner 0709.1075 eq. (4.2) at zero momenta (partial fractions)"

    @classmethod
    def explicit_of(cls, a, b, c, d):
        return -divided_difference(_xlogx, (a, b, c, d))

    @classmethod
    def definition_tex(cls) -> str:
        return (r"D_0(0;\,a_1, a_2, a_3, a_4) = -\sum_{i=1}^{4} \frac{a_i \log a_i}{\prod_{j \ne i}(a_i - a_j)}"
                r"\ \text{(confluent where masses coincide)},\ D_0(0;\,m^2, m^2, m^2, m^2) = \frac{1}{6 m^4}")

    @classmethod
    def mp_eval(cls, a, b, c, d, mu2=1, delta=0):
        with mp.workdps(mp.mp.dps + 60):
            return -_dd_mp(_XLOGX[0], _XLOGX, (a, b, c, d))


class LFDzzm(LoopFunction):
    """D_00 at zero external momenta, the coefficient of g^{mu nu} in
    D^{mu nu}: (1/4)[C_0(0; b, c, d) + a D_0(0; a, b, c, d)] = -(1/4) h[a, b, c, d],
    the third divided difference of h(x) = x^2 log x; D_00(0; m^2, ...) =
    -1/(12 m^2). UV finite."""
    nargs = 4
    MACRO, ALIAS, ARGNAMES = "lfDzzm", "D_{y}", ("a", "b", "c", "d")
    DISPLAY = "D_{{00}}\\!\\left(0;\\,{0}, {1}, {2}, {3}\\right)"
    SOURCE = "Denner 0709.1075 eqs. (4.2)-(4.6) at zero momenta (partial fractions)"

    @classmethod
    def explicit_of(cls, a, b, c, d):
        return -divided_difference(_x2logx, (a, b, c, d)) / 4

    @classmethod
    def definition_tex(cls) -> str:
        return (r"D_{00}(0;\,a_1, a_2, a_3, a_4) = -\frac{1}{4}\sum_{i=1}^{4} \frac{a_i^2 \log a_i}"
                r"{\prod_{j \ne i}(a_i - a_j)}\ \text{(confluent where masses coincide)},\ "
                r"D_{00}(0;\,m^2, m^2, m^2, m^2) = -\frac{1}{12 m^2}")

    @classmethod
    def mp_eval(cls, a, b, c, d, mu2=1, delta=0):
        with mp.workdps(mp.mp.dps + 60):
            return -_dd_mp(_X2LOGX[0], _X2LOGX, (a, b, c, d)) / 4


class LFSzero(LoopFunction):
    """The Inami-Lim function S_0(x) = (4x - 11x^2 + x^3)/(4(1 - x)^2) -
    3 x^3 log x/(2 (1 - x)^3): the W box of Delta F = 2 mixing with one heavy
    quark of x = m^2/M_W^2, the up-quark GIM partner massless."""
    nargs = 1
    MACRO, ALIAS, ARGNAMES = "lfSzero", "S_{0}", ("x",)
    DISPLAY = "S_0\\!\\left({0}\\right)"
    SOURCE = "Inami, Lim, Prog. Theor. Phys. 65 (1981) 297; Buchalla, Buras, Lautenbacher hep-ph/9512380 eq. (XII.4)"

    @classmethod
    def explicit_of(cls, x):
        return (4 * x - 11 * x ** 2 + x ** 3) / (4 * (1 - x) ** 2) - 3 * x ** 3 * sp.log(x) / (2 * (1 - x) ** 3)

    @classmethod
    def mp_eval(cls, x, mu2=1, delta=0):
        x = mp.mpf(mp.re(mp.mpmathify(x)))
        if abs(x - 1) < mp.mpf(10) ** -8:
            return mp.mpf(3) / 4
        return (4 * x - 11 * x ** 2 + x ** 3) / (4 * (1 - x) ** 2) - 3 * x ** 3 * mp.log(x) / (2 * (1 - x) ** 3)


#: The C functions to rank 2 and D functions to rank 3 that one-loop vertices
#: and boxes produce.
PV_INTEGRALS: List[type] = [_pv_integral(n) for n in
                            ("C0", "C1", "C2", "C00", "C11", "C12", "C22", "C001", "C002", "C111", "C112",
                             "C122", "C222", "D0", "D1", "D2", "D3", "D00", "D11", "D12", "D13", "D22", "D23",
                             "D33")]

LIBRARY: List[type] = [LFLam, LFA0, LFB0, LFB1, LFB00, LFB11, LFDB0, LFfF, LFgF, LFfB, LFgB,
                       LFf, LFg, LFAhalf, LFAone, LFAzeroH, LFAhalfA, LFIone, LFItwo, LFDzm, LFDzzm,
                       LFSzero] + PV_INTEGRALS
BY_NAME = {c.__name__: c for c in LIBRARY}
BY_ALIAS = {c.ALIAS.replace("\\", "").replace("{", "").replace("}", ""): c for c in LIBRARY}
BY_MACRO = {c.MACRO: c for c in LIBRARY}

#: The PV functions the library names, as pvexpr writes them.
PV_NAMES = {"A0": LFA0, "B0": LFB0, "B1": LFB1, "B00": LFB00, "B11": LFB11, "DB0": LFDB0,
            **{c.PV: c for c in PV_INTEGRALS}}

t_, tau_, a_, b_, m2_, x_ = sp.symbols("t tau a b m2 x", positive=True)
_L4 = sp.log(4 * tau_) - sp.I * sp.pi

#: Known limits, each checked in tests/test_loopfunctions.py: (regime, form).
LIMITS: Dict[str, List[Tuple[str, sp.Expr]]] = {
    "LFB0": [("p^2 -> 0", B0_zero(a_, b_)), ("p^2 -> 0, a = b = m^2", Delta - sp.log(m2_ / mu ** 2))],
    "LFB1": [("p^2 -> 0, a = b = m^2", -(Delta - sp.log(m2_ / mu ** 2)) / 2)],
    "LFDB0": [("p^2 -> 0, a = b = m^2", 1 / (6 * m2_))],
    "LFfF": [("t -> 0", sp.Rational(1, 6)), ("t -> 1", sp.Rational(1, 24)), ("t -> oo", 1 / (12 * t_))],
    "LFgF": [("t -> 0", -sp.Rational(3, 2) - sp.log(t_)), ("t -> 1", sp.Rational(1, 3)),
             ("t -> oo", 1 / (2 * t_))],
    "LFfB": [("t -> 0", sp.Rational(1, 12)), ("t -> 1", sp.Rational(1, 24)), ("t -> oo", 1 / (6 * t_))],
    "LFgB": [("t -> 0", sp.Rational(1, 2)), ("t -> 1", sp.Rational(1, 6)), ("t -> oo", 1 / (2 * t_))],
    "LFf": [("tau -> 0", tau_ + tau_ ** 2 / 3), ("tau -> oo", -_L4 ** 2 / 4)],
    "LFg": [("tau -> 0", 1 - tau_ / 3), ("tau -> oo", _L4 / 2)],
    "LFAhalf": [("tau -> 0", sp.Rational(4, 3) + 14 * tau_ / 45), ("tau -> oo", 2 / tau_ * (1 - _L4 ** 2 / 4))],
    "LFAone": [("tau -> 0", -7 - 22 * tau_ / 15), ("tau -> oo", -2 + 3 * _L4 ** 2 / (2 * tau_))],
    "LFAzeroH": [("tau -> 0", sp.Rational(1, 3) + 8 * tau_ / 45),
                 ("tau -> oo", -1 / tau_ - _L4 ** 2 / (4 * tau_ ** 2))],
    "LFAhalfA": [("tau -> 0", 2 + 2 * tau_ / 3), ("tau -> oo", -_L4 ** 2 / (2 * tau_))],
    "LFSzero": [("x -> 0", x_), ("x -> 1", sp.Rational(3, 4)), ("x -> oo", x_ / 4)],
}

#: Limits of the zero-momentum box functions at equal masses, checked in
#: tests/test_loopfunctions.py: (name, args, form).
BOX_LIMITS = [("LFDzm", (m2_, m2_, m2_, m2_), 1 / (6 * m2_ ** 2)),
              ("LFDzzm", (m2_, m2_, m2_, m2_), -1 / (12 * m2_)),
              ("LFDzm", (a_, a_, b_, b_), None),
              ("LFDzzm", (a_, a_, b_, b_), None)]


def preamble(mode: str = "display") -> str:
    """The \\newcommand for every library function."""
    return "\n".join(c.newcommand(mode) for c in LIBRARY)


def definitions_tex(names) -> List[str]:
    """Each named function's definition as LaTeX, with its source."""
    out = []
    for n in names:
        c = BY_NAME[n]
        if hasattr(c, "definition_tex"):
            out.append(f"{c.definition_tex()} \\quad \\text{{[{c.SOURCE}]}}")
            continue
        args = sp.symbols(" ".join(f"x{k}" for k in range(len(c.ARGNAMES))))
        args = args if isinstance(args, tuple) else (args,)
        disp = {a: sp.Symbol(t) for a, t in zip(args, c.ARGNAMES)}
        lhs = latex(c(*args).xreplace(disp))
        rhs = latex(c.explicit_of(*args).xreplace(disp))
        out.append(f"{lhs} = {rhs} \\quad \\text{{[{c.SOURCE}]}}")
    return out


def mp_modules(mu2=1, delta=0) -> Dict[str, Callable]:
    """lambdify modules: every library function by its class name, at mu^2
    and Delta."""
    def wrap(c):
        def f(*a):
            return c.mp_eval(*[mp.mpmathify(x) for x in a], mu2=mu2, delta=delta)
        return f
    return {c.__name__: wrap(c) for c in LIBRARY}


def deep_explicit(expr, keep=(LFLam, LFf, LFg)):
    """Insert definitions until only the keep functions are left."""
    while True:
        new = expr.replace(lambda z: isinstance(z, LoopFunction) and not isinstance(z, keep),
                           lambda z: z.explicit())
        if new == expr:
            return new
        expr = new


def evaluate(expr, point: Dict[str, object], dps: int = 40, mu2=1, delta=0) -> complex:
    """An expression in library functions (and Package-X's, as pvexpr reads
    them) at a point, by symbol name, in mpmath at dps digits."""
    expr = sp.sympify(expr)
    syms = sorted(expr.free_symbols - {mu, Delta}, key=lambda s: s.name)
    missing = [s.name for s in syms if s.name not in point]
    if missing:
        raise KeyError(f"no value for {', '.join(missing)}")
    expr = expr.subs({mu: sp.sqrt(sp.Float(mu2)) if mu2 != 1 else 1, Delta: delta})
    from .pvexpr import mp_special
    with mp.workdps(dps):
        f = sp.lambdify(syms, expr, modules=[mp_modules(mu2, delta), mp_special(dps), "mpmath"])
        return complex(f(*[mp.mpmathify(point[s.name]) for s in syms]))
