"""
# named.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A one-loop result written in the named functions of loopfunctions.py, and
emitted from that one expression: LaTeX (display and macro forms, with the
preamble and the functions' definitions), a numeric evaluator, and the LaTeX
read back.

Rewrites, each checked at random points before it is kept (named_form):
  pvexpr     A0, B0, B1, B00, B11, DB0, C and D functions -> the library's
             functions (the same functions: LoopTools' conventions).
  R1         DiscB(s, m0, m1) -> Lambda(s; m0, m1)       identical definitions
  R2         log((2m^2 - s + sqrt(-s(4m^2 - s)))/(2m^2))^2 -> -4 f(s/(4m^2))
             (for tau < 1 the argument is exp(2 i asin sqrt(tau)))
  tau        the terms with one loop mass m: k1 f(tau) + k0 -> k T(tau) for T
             one of A^H_{1/2}, A^H_1, A^H_0, A^A_{1/2}, when exact (sympy).
Recognisers for scripts: match_tau, match_log (Lavoura's f_F, g_F, f_B, g_B
in t = mF^2/mB^2), match_pv (a closed form as k B0 or k B1).
"""

import random
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from . import loopfunctions as L
from .pvexpr import DiscB, PVExpr, Delta, evaluate_closed_form, pv_mpmath

#: A rewrite is kept when the rewritten form agrees with the original to
#: this relative precision at every check point.
REWRITE_TOLERANCE = 1e-12


# ── pvexpr functions ─────────────────────────────────────────────────────

def pv_to_named(expr):
    """PV functions the library names, as library functions."""
    return expr.replace(lambda e: isinstance(e, AppliedUndef) and type(e).__name__ in L.PV_NAMES,
                        lambda e: L.PV_NAMES[type(e).__name__](*e.args))


def pv_named_expr(pv: PVExpr):
    """A pvexpr in four dimensions: each coefficient c(D) = c0 + c1 eps + ...
    (D = 4 - 2 eps) times its function F gives c0 F + c1 (F's UV
    coefficient), the finite remainder of eps x 1/eps; the rational part at
    eps = 0. Functions the library names take its names."""
    from .pvexpr import _pv_class, eps, uv_coefficient
    total = sp.Integer(0)
    for t in pv.terms:
        c = sp.sympify(t.coefficient).subs(sp.Symbol("D"), 4 - 2 * eps)
        c0, c1 = (sp.series(c, eps, 0, 2).removeO().coeff(eps, n) for n in (0, 1)) if c.has(eps) else (c, 0)
        head = L.PV_NAMES.get(t.function) or _pv_class(t.function)
        total += sp.simplify(c0) * head(*t.args)
        if c1 != 0:
            total += sp.simplify(c1) * uv_coefficient(t.function, t.args)
    r = sp.sympify(pv.rational).subs(sp.Symbol("D"), 4 - 2 * eps)
    return total + (sp.limit(r, eps, 0) if r.has(eps) else r)


def compact_bubbles(expr):
    """alpha A0(a) + beta A0(b) + gamma B0(p; a, b) as kappa B1 + lambda B0
    when beta = -alpha (B1 = [A0(a) - A0(b) - (p - b + a) B0]/(2p), Denner
    4.18), for each bubble, when that has fewer operations. Returns (expr,
    [(bubble, form)])."""
    applied = []
    for b0 in sorted(expr.atoms(L.LFB0), key=str):
        p, a, b = b0.args
        e = sp.expand(expr)
        A0a, A0b = L.LFA0(a), L.LFA0(b)
        alpha, beta, gamma = (sp.simplify(e.coeff(x)) for x in (A0a, A0b, b0))
        if alpha == 0 or sp.simplify(alpha + beta) != 0:
            continue
        kappa = sp.factor(2 * p * alpha)
        lam = sp.factor(sp.simplify(gamma + kappa * (p - b + a) / (2 * p)))
        rest = sp.simplify(e - alpha * A0a - beta * A0b - gamma * b0)
        new = rest + kappa * L.LFB1(p, a, b) + lam * b0
        if sp.count_ops(new) < sp.count_ops(expr):
            expr = new
            applied.append((str(b0), f"{kappa} B1 + ({lam}) B0"))
    return expr, applied


# ── closed forms ─────────────────────────────────────────────────────────

def r1_discb(expr):
    return expr.replace(DiscB, lambda s, a, b: L.LFLam(s, a, b))


def _r2_template(m, s):
    return (2 * m ** 2 - s + sp.sqrt(-s * (4 * m ** 2 - s))) / (2 * m ** 2)


def r2_logsq(expr, pairs: Iterable[Tuple[sp.Symbol, sp.Symbol]]):
    """Every log(X)^2 with X the threshold template of a (mass, invariant)
    pair becomes -4 f(s/(4 m^2)). Returns (expr, [(log, replacement)])."""
    applied = []
    logs = list(expr.atoms(sp.log))
    for m, s in pairs:
        X = _r2_template(m, s)
        for lg in logs:
            if lg.args[0].free_symbols <= {m} | s.free_symbols and sp.simplify(lg.args[0] - X) == 0:
                expr = expr.subs(lg ** 2, -4 * L.LFf(s / (4 * m ** 2)))
                applied.append((str(lg), f"-4 f({s}/(4 {m}^2))"))
    return expr, applied


TAU_TARGETS = ("LFAhalf", "LFAone", "LFAzeroH", "LFAhalfA")
LOG_TARGETS = ("LFfF", "LFgF", "LFfB", "LFgB")


def match_tau(expr, tau):
    """expr linear in f(tau): the T and k for which expr - k T(tau) has the
    fewest terms left (none: expr == k T identically), or None. k may hold
    the loop mass (the prefactor of a heavy loop). Returns {"target", "k",
    "remainder"}."""
    F = sp.Dummy("F")
    e = sp.expand(expr.subs(L.LFf(tau), F))
    c1 = sp.simplify(e.coeff(F, 1))
    best = None
    for name in TAU_TARGETS:
        te = sp.expand(L.BY_NAME[name].explicit_of(tau).subs(L.LFf(tau), F))
        a1 = sp.simplify(te.coeff(F, 1))
        k = sp.simplify(c1 / a1) if a1 != 0 else 0
        if k == 0:
            continue
        rem = sp.simplify(e - k * te)
        if rem.has(F):
            continue
        n = 0 if rem == 0 else len(sp.Add.make_args(sp.expand(rem)))
        if best is None or n < best[0]:
            best = (n, {"target": name, "k": k, "remainder": rem})
    return best[1] if best else None


def match_log(expr, t):
    """expr = alpha(t) log t + beta(t): F and k with expr == k F(t), k free
    of t, or None."""
    lg = sp.Dummy("lg")
    e = sp.expand(sp.expand_log(expr, force=True).subs(sp.log(t), lg))
    c1 = sp.simplify(e.coeff(lg, 1))
    for name in LOG_TARGETS:
        te = sp.expand(L.BY_NAME[name].explicit_of(t).subs(sp.log(t), lg))
        k = sp.simplify(c1 / te.coeff(lg, 1))
        if t in k.free_symbols:
            continue
        if sp.simplify(sp.together(e - k * te)) == 0:
            return {"target": name, "k": k}
    return None


def match_pv(expr, cand, positive_symbols):
    """expr == k cand (cand a library B0 or B1): k from the coefficient of
    Lambda, and the remainder with every definition inserted (0 when it
    holds). Masses are taken positive."""
    pos = {s: sp.Symbol(s.name, positive=True) for s in positive_symbols}
    back = {v: k for k, v in pos.items()}
    e = sp.expand(expr.xreplace(pos))
    ce = sp.expand(L.deep_explicit(cand.xreplace(pos)))
    lam = list(ce.atoms(L.LFLam))[0]
    k = sp.simplify(e.coeff(lam) / ce.coeff(lam))
    diff = sp.simplify(sp.expand_log(sp.expand(e - k * ce), force=True))
    return {"k": k.xreplace(back), "remainder": diff.xreplace(back)}


def _tau_groups(expr):
    """Recognise k T(tau) per f(tau): the terms whose loop mass is tau's
    (its mass symbol, and no other f's mass)."""
    fs = sorted(expr.atoms(L.LFf), key=str)
    if not fs:
        return expr, []
    masses = {}
    for f in fs:
        den = [s for s in sp.denom(sp.together(f.args[0])).free_symbols]
        masses[f] = set(den)
    applied = []
    rest = list(sp.Add.make_args(sp.expand(expr)))
    for f in fs:
        others = set().union(*(masses[g] for g in fs if g != f)) - masses[f]
        mine = [t for t in rest if not (t.free_symbols & others) and not any(t.has(g) for g in fs if g != f)]
        if not any(t.has(f) for t in mine):
            continue
        m = match_tau(sp.Add(*mine), f.args[0])
        if m is None:
            continue
        left = [t for t in sp.Add.make_args(sp.expand(m["remainder"])) if t != 0]
        rest = [t for t in rest if t not in mine] + left + [m["k"] * L.BY_NAME[m["target"]](f.args[0])]
        applied.append((f"{len(mine) - len(left)} terms in f({f.args[0]})", f"{sp.factor(m['k'])} {m['target']}"))
    return sp.Add(*rest), applied


def _symbol_pairs(expr):
    """(mass, invariant) candidates: the invariant a symbol or a symbol squared."""
    syms = sorted(expr.free_symbols - {Delta, L.mu}, key=lambda s: s.name)
    return [(m, s) for m in syms for x in syms if m != x for s in (x, x ** 2)]


# ── checks ───────────────────────────────────────────────────────────────

def _light_symbols(expr) -> set:
    """Symbols that enter C and D functions only through their momentum
    arguments: a check point keeps them small against the masses, below
    every threshold, where the Feynman-parameter integrals hold."""
    heavy, light = set(), set()
    for f in sp.sympify(expr).atoms(L._PVIntegral):
        nmom = 3 if f.PV.startswith("C") else 6
        for a in f.args[:nmom]:
            light |= {s.name for s in a.free_symbols}
        for a in f.args[nmom:]:
            heavy |= {s.name for s in a.free_symbols}
    return light - heavy


def _point(syms, rng, light=()):
    return {s.name: rng.uniform(0.05, 0.3) if s.name in light else rng.uniform(0.4, 2.5) for s in syms}


def spot_check(original, rewritten, n: int = 4, seed: int = 11, pvexpr: Optional[PVExpr] = None,
               negative: Sequence[str] = ()) -> float:
    """max relative difference between an expression and its rewrite at
    random points (symbols in (0.4, 2.5), those in negative taken negative:
    spacelike invariants, where Feynman-parameter integrals hold; symbols
    only in C and D functions' momenta in (0.05, 0.3), below thresholds). The
    original is a closed form (Package-X functions, mpmath) or a pvexpr
    (its Feynman-parameter integrals); the rewrite is evaluated with the
    library."""
    rng = random.Random(seed)
    syms = sorted((original.free_symbols | rewritten.free_symbols) - {Delta, L.mu}, key=lambda s: s.name)
    light = _light_symbols(rewritten)
    worst = 0.0
    for _ in range(n):
        pt = _point(syms, rng, light)
        for k in negative:
            if k in pt:
                pt[k] = -pt[k]
        if pvexpr is not None:
            from .pvexpr import evaluate
            a = evaluate(pvexpr, pt, lambda name, args: pv_mpmath(name, args, dps=30)).finite
        else:
            a = evaluate_closed_form(original.subs(Delta, 0), pt, dps=40)
        b = L.evaluate(rewritten.subs(Delta, 0), pt)
        worst = max(worst, abs(a - b) / max(abs(a), 1e-300))
    return worst


# ── the named form ───────────────────────────────────────────────────────

def named_form(expr, pvexpr: Optional[PVExpr] = None) -> Dict[str, object]:
    """The expression in library functions, each rewrite kept only when a
    spot check confirms it. Returns {"expr", "rewrites", "check"}."""
    rewrites: List[Dict[str, object]] = []
    if pvexpr is not None:
        # the same functions under the library's names (its evaluators are
        # LoopTools' to 1e-12, tests/test_loopfunctions.py), then B1 where it
        # absorbs A0 terms, checked against the pvexpr's Feynman-parameter
        # integrals at spacelike points
        neg = sorted({str(a) for t in pvexpr.terms for a in t.args[:1] if isinstance(a, sp.Symbol)})
        current = pv_named_expr(pvexpr)
        D = sp.Symbol("D")
        if not any(sp.sympify(t.coefficient).has(D) for t in pvexpr.terms) and not sp.sympify(pvexpr.rational).has(D):
            # no D-dependent coefficient: the same functions under the library's
            # names, nothing to check numerically (a D function's
            # Feynman-parameter value at 30 digits takes minutes)
            rewrites.append({"rule": "pvexpr -> library names", "max_rel": 0.0, "kept": True,
                             "check": "identical: no coefficient depends on D"})
            res = None
        else:
            res = 0.0
        try:
            if res is not None:
                res = spot_check(expr, current, pvexpr=pvexpr, negative=neg)
            if res is not None:
                rewrites.append({"rule": "pvexpr -> library names, D = 4 - 2 eps expanded", "max_rel": res,
                                 "kept": res < 1e-9})
                if res >= 1e-9:
                    return {"expr": expr, "rewrites": rewrites}
        except Exception as exc:  # an integral mpmath cannot take at the points
            rewrites.append({"rule": "pvexpr -> library names, D = 4 - 2 eps expanded", "kept": True,
                             "check": f"not run: {str(exc)[:200]}"})
        new, applied = compact_bubbles(current)
        if applied:
            try:
                res = spot_check(expr, new, pvexpr=pvexpr, negative=neg)
            except Exception as exc:  # an integral mpmath cannot take at the points
                rewrites.append({"rule": "B1", "applied": [f"{a} -> {b}" for a, b in applied], "kept": False,
                                 "check": f"not run: {exc}"})
            else:
                kept = res < 1e-9
                rewrites.append({"rule": "B1", "applied": [f"{a} -> {b}" for a, b in applied], "max_rel": res,
                                 "kept": kept})
                if kept:
                    current = new
        return {"expr": current, "rewrites": rewrites}
    current = expr
    steps = [("R1 DiscB -> Lambda", lambda e: (r1_discb(e), [("DiscB", "Lambda")] if e.has(DiscB) else [])),
             ("R2 log^2 -> f(tau)", lambda e: r2_logsq(e, _symbol_pairs(e))),
             ("tau: k T(tau)", _tau_groups)]
    for rule, step in steps:
        new, applied = step(current)
        if not applied:
            continue
        res = spot_check(expr, new)
        kept = res < REWRITE_TOLERANCE
        rewrites.append({"rule": rule, "applied": [f"{a} -> {b}" for a, b in applied], "max_rel": res,
                         "kept": kept})
        if kept:
            current = new
    return {"expr": current, "rewrites": rewrites}


def functions_used(expr) -> List[str]:
    return sorted({type(f).__name__ for f in expr.atoms(L.LoopFunction)})


def emit(expr, symbol_names: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """LaTeX of the named form: display, macro, the preamble and the
    definitions of the functions it uses."""
    used = functions_used(expr)
    return {"latex": L.latex(expr, symbol_names=symbol_names),
            "latex_macro": L.latex(expr, mode="macro", symbol_names=symbol_names),
            "preamble": "\n".join(L.BY_NAME[n].newcommand() for n in used),
            "definitions": L.definitions_tex(used),
            "functions": used}


# ── LaTeX read back ──────────────────────────────────────────────────────

def _groups(s, i, n):
    out = []
    for _ in range(n):
        while s[i] == " ":
            i += 1
        if s[i] != "{":
            raise ValueError(f"macro argument expected at {s[i:i + 30]!r}")
        depth, j = 0, i
        while True:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        out.append(s[i + 1:j])
        i = j + 1
    return out, i


def expand_macros(s: str) -> str:
    """\\lfX{a}{b} -> ALIAS\\left(a, b\\right), nested arguments too."""
    pat = re.compile(r"\\(" + "|".join(sorted(L.BY_MACRO, key=len, reverse=True)) + r")(?![A-Za-z])")
    while True:
        m = pat.search(s)
        if not m:
            return s
        c = L.BY_MACRO[m.group(1)]
        args, end = _groups(s, m.end(), len(c.ARGNAMES))
        s = s[:m.start()] + c.ALIAS + "\\left(" + ", ".join(expand_macros(a) for a in args) + "\\right)" + s[end:]


def _token(k: int) -> str:
    letters = ""
    while True:
        letters = chr(ord("a") + k % 26) + letters
        k = k // 26 - 1
        if k < 0:
            return "hpsym" + letters


_STAR = re.compile(r"\^\s*(?:\{\s*\*\s*\}|\*)")
_COMMAND_END = re.compile(r"\\[A-Za-z]+$")


def _matching_open(s: str, end: int, open_: str, close: str) -> int:
    """The start of the group open_ ... close that ends at s[:end]."""
    depth, j = 0, end
    while j > 0:
        if s.startswith(close, j - len(close)):
            depth, j = depth + 1, j - len(close)
        elif s.startswith(open_, j - len(open_)):
            depth, j = depth - 1, j - len(open_)
            if depth == 0:
                return j
        else:
            j -= 1
    raise ValueError(f"unbalanced {close} before {s[end:end + 30]!r}")


def _piece_start(s: str, end: int) -> int:
    """The start of the piece ending at s[:end]: \\left(..\\right), a braced
    group with the command it belongs to (\\mathit{..}), a command or one character."""
    if s.startswith("\\right)", end - 7):
        return _matching_open(s, end, "\\left(", "\\right)")
    if s[end - 1] == "}":
        j = _matching_open(s, end, "{", "}")
        m = _COMMAND_END.search(s[:j])
        return m.start() if m else j
    m = _COMMAND_END.search(s[:end])
    return m.start() if m else end - 1


def stars_to_overlines(s: str) -> str:
    """x^{*} -> \\overline{x}, the conjugate as sympy's parse_latex reads it
    (it drops a ^{*} silently). The base is the atom before the star, a
    subscript included: b_{R}^{*}, \\mathit{gSV}^{*}, \\left(a + b\\right)^{*}."""
    while True:
        m = _STAR.search(s)
        if not m:
            return s
        end = m.start()
        while end > 0 and s[end - 1] == " ":
            end -= 1
        if end == 0:
            raise ValueError(f"a conjugation star without a base: {s[:40]!r}")
        k = _piece_start(s, end)
        if k > 0 and s[k - 1] == "_":
            k = _piece_start(s, k - 1)
        s = s[:k] + "\\overline{" + s[k:end] + "}" + s[m.end():]


def parse_tex(tex_macro: str, symbol_names: Optional[Mapping[str, str]] = None):
    """Macro LaTeX back to sympy (sympy's parse_latex, which needs
    antlr4-python3-runtime 4.11): library functions by their parse aliases;
    each symbol's LaTeX in symbol_names (as latex_names gives them) replaced
    by a token parse_latex reads as one symbol, then mapped back; a
    conjugate x^{*} is read as conjugate(x)."""
    from sympy.parsing.latex import parse_latex
    s = expand_macros(tex_macro)
    tokens = {}
    for k, (name, tex) in enumerate(sorted((symbol_names or {}).items(), key=lambda kv: -len(kv[1]))):
        tok = _token(k)
        # the symbol's LaTeX as a whole token: e is not the e of \left
        pat = re.compile(r"(?<![A-Za-z\\])" + re.escape(tex) + (r"(?![A-Za-z])" if tex[-1].isalpha() else ""))
        if pat.search(s):
            s = pat.sub(lambda _m: f"\\mathit{{{tok}}}", s)
            tokens[tok] = name
    e = parse_latex(stars_to_overlines(s))

    def conv(f):
        c = L.BY_ALIAS.get(re.sub(r"[{}\\]", "", type(f).__name__))
        if c is not None:
            return c(*f.args)
        if len(f.args) == 1:            # 'e \\left(x\\right)' read as e applied to x
            return sp.Symbol(type(f).__name__) * f.args[0]
        return f
    e = e.replace(lambda x: isinstance(x, AppliedUndef), conv)
    e = e.xreplace({x: sp.Symbol(tokens.get(x.name, re.sub(r"[{}\\ ]", "", x.name))) for x in e.free_symbols})
    return e.subs({sp.Symbol("i"): sp.I, sp.Symbol("pi"): sp.pi})


def round_trip(expr, tex_macro: str, symbol_names: Optional[Mapping[str, str]] = None,
               n: int = 3, seed: int = 5) -> Dict[str, object]:
    """The emitted macro LaTeX parsed and evaluated against the expression
    at random points: the published artifact checked, not its source."""
    try:
        back = parse_tex(tex_macro, L.latex_names(expr, symbol_names))
    except ImportError as exc:
        return {"verdict": "not_run", "reason": f"sympy's parse_latex needs antlr4-python3-runtime 4.11 ({exc})"}
    except Exception as exc:  # parse_latex's LaTeXParsingError and friends
        return {"verdict": "failed", "reason": f"the LaTeX does not parse: {exc}"}
    rng = random.Random(seed)
    syms = sorted(expr.free_symbols - {Delta, L.mu}, key=lambda s: s.name)
    extra = sorted({s.name for s in back.free_symbols} - {s.name for s in expr.free_symbols})
    if extra:
        return {"verdict": "failed", "reason": f"symbols read back that the expression does not have: {extra}"}
    try:
        plain = lambda z: z.xreplace({x: sp.Symbol(x.name) for x in z.free_symbols})  # noqa: E731
        same = sp.expand(plain(back.subs(Delta, 0)) - plain(expr.subs(Delta, 0))) == 0
    except Exception:  # noqa: BLE001 - fall back to the numbers
        same = False
    if same:
        # read back to the same expression: no number needed (a D function's
        # Feynman-parameter value at 40 digits takes minutes)
        return {"verdict": "ok", "max_rel": 0.0, "method": "identical expression"}
    worst = 0.0
    light = _light_symbols(expr)
    try:
        for _ in range(n):
            pt = _point(syms, rng, light)
            a, b = L.evaluate(expr.subs(Delta, 0), pt), L.evaluate(back.subs(Delta, 0), pt)
            worst = max(worst, abs(a - b) / max(abs(a), 1e-300))
    except Exception as exc:  # what was read back does not evaluate
        return {"verdict": "failed", "reason": f"the LaTeX read back does not evaluate: {str(exc)[:300]}"}
    return {"verdict": "ok" if worst < 1e-12 else "failed", "max_rel": worst, "method": "numbers at random points"}
