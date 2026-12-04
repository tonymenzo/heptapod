"""
# project.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A MaRTIn result decomposed onto a basis of structures, in four dimensions.

A one-loop amplitude with external fermions comes out of MaRTIn with Dirac
strings the tree level never had -- the gluon exchange between two quark
currents gives gamma^mu gamma^nu gamma^rho PL x gamma_mu gamma_nu
gamma_rho PL -- and counterterms are read off only once it is written in
the basis of tree-level structures. This module does that by projection.

THE INNER PRODUCT

An amplitude is a sum of terms: a scalar coefficient times external
wavefunctions, Dirac strings and colour objects. Between two terms with
the same fermion lines (a line is identified by the momenta of its two
spinors), the inner product <A, B> is

  - Dirac: every external spinor index of A contracted with the same
    leg's index of B, through C on B's side. B's strings then enter as
    C Gamma^T C^-1 -- reversed, with gamma^mu -> -gamma^mu -- and the
    lines of A and B close into cycles, each a trace in four dimensions:
    Tr[Gamma_A Gamma~_B] for the same pairing of legs into lines, a
    single trace through all four for a crossed pairing. The pairing is
    non-degenerate on the whole space of spinor tensors, so a structure
    in one pairing is seen in another -- as Fierz identities require for
    identical fermions, where an octet in one pairing is a singlet in the
    other;
  - for each external vector, its polarisation indices contracted;
  - for colour, A's external indices contracted with those of B's
    conjugate (generators transposed), reduced with SU(N) identities;
  - B's coefficient conjugated (i -> -i);

The coefficients c of
R = sum_i c_i T_i solve G c = r, G_ij = <T_j, T_i>, r_i = <R, T_i>.

Four dimensions is the point: an evanescent structure, one that vanishes
in four dimensions, projects to zero. A one-loop pole's counterterm, and
a one-loop anomalous dimension, do not depend on how evanescent
operators are defined; finite parts, and two loops, do.

COMPLETENESS

A basis that misses a structure of R still gives coefficients. So
D = R - sum_i c_i T_i is projected, line by line, onto a complete basis
of the Dirac algebra in four dimensions -- 1, gamma^a, gamma^a gamma^b,
gamma^a gamma5, gamma5, with open indices -- with every external colour
and polarisation index left open. D is zero in four dimensions exactly
when every projection is; FORM decides, exactly.

Read from MaRTIn's output: UbarSp/VbarSp DIRAC(n, ...) USp/VSp sandwiches,
ee and eestar polarisations, pol (scalars, dropped), Tcol, Fcol, Cold and
d_ for colour, d_, vector components and dot products for Lorentz.
Anything else non-scalar is refused.
"""

import itertools
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

_BAR = ("UbarSp", "VbarSp")
_KET = ("USp", "VSp")
_FUNC = re.compile(r"^([A-Za-z]\w*)\((.*)\)$")
_FUND = re.compile(r"^[ijIJ]\d+$")
_ADJ = re.compile(r"^[ab]\d+$")


class ProjectionError(ValueError):
    """A result this projection cannot read, or FORM failing on it."""


# -- reading FORM's printed expression -------------------------------------------

def _split(text: str, sep: str) -> List[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def _terms(text: str) -> List[str]:
    """Top-level terms with their signs; a sign after ^ * / ( , is not a
    term boundary."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and ch in "+-" and cur and cur[-1] not in "^*/(,":
            out.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


@dataclass
class Term:
    """One term, sorted into what the projection treats apart."""
    scalar: List[str] = field(default_factory=list)
    lines: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)   # (bar momentum, momentum) -> DIRAC args
    leg_colour: Dict[str, str] = field(default_factory=dict)    # leg -> colour index name
    pols: List[Tuple[str, str, Optional[str]]] = field(default_factory=list)   # (leg, Lorentz slot, colour)
    colour: List[Tuple[str, List[str]]] = field(default_factory=list)
    lorentz: List[Tuple[str, List[str]]] = field(default_factory=list)       # d_ and vector components

    def sector(self) -> Tuple:
        return tuple(sorted(self.lines))


def parse_expression(text: str) -> List[Term]:
    """The terms of a FORM-printed expression without brackets."""
    text = re.sub(r"\s+", "", text).rstrip(";")
    if text in ("", "0"):
        return []
    out = []
    for raw in _terms(text):
        t = Term()
        if raw.startswith("-"):
            t.scalar.append("-1")
        bar, pending = None, None
        for f in _split(raw.lstrip("+-"), "*"):
            m = _FUNC.match(f)
            if not m:
                t.scalar.append(f)
                continue
            name, args = m.group(1), _split(m.group(2), ",")
            if name in _BAR or name in _KET:
                mom = args[args.index("mom") + 1]
                if "su3col" in args:
                    # a leg is its momentum and its role: the two legs of
                    # a self-energy share a momentum
                    leg = mom + ("b" if name in _BAR else "k")
                    t.leg_colour[leg] = args[args.index("su3col") + 1]
                if name in _BAR:
                    bar = mom
                else:
                    if pending is None:
                        raise ProjectionError(f"a spinor without its Dirac string in {raw[:160]}")
                    t.lines[(pending[0], mom)] = pending[1]
                    pending = None
            elif name == "DIRAC":
                if bar is None:
                    raise ProjectionError(f"a Dirac string without a barred spinor in {raw[:160]}")
                pending, bar = (bar, args[1:]), None
            elif name in ("ee", "eestar"):
                leg = args[args.index("mom") + 1] + ("e" if name == "ee" else "s")
                colour = args[args.index("su3col") + 1] if "su3col" in args else None
                t.pols.append((leg, args[args.index("lorentz") + 1], colour))
            elif name == "pol":
                continue
            elif name in ("Tcol", "Fcol", "Cold"):
                t.colour.append((name, args))
            elif name == "d_":
                kind = "colour" if all(_FUND.match(a) or _ADJ.match(a) for a in args) else "lorentz"
                (t.colour if kind == "colour" else t.lorentz).append((name, args))
            elif re.match(r"^q\d+$", name):
                t.lorentz.append((name, args))
            else:
                raise ProjectionError(f"cannot project an expression containing {name}(...)")
        if pending is not None or bar is not None:
            raise ProjectionError(f"an unterminated fermion line in {raw[:160]}")
        out.append(t)
    return out


# -- FORM ---------------------------------------------------------------------------

def _run_form(form: str, program: str, timeout: int = 600) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "project.frm")
        with open(path, "w") as fh:
            fh.write(program)
        proc = subprocess.run([form, "-q", path], cwd=tmp, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
    if "Program terminating" in proc.stdout or proc.returncode != 0:
        raise ProjectionError("FORM failed:\n" + proc.stdout[-3000:])
    return proc.stdout


def _printed(out: str, name: str) -> str:
    if re.search(rf"^\s+{name} = 0\s*;", out, re.M):
        return "0"
    m = re.search(rf"^\s+{name} =\s*\n(.*?);\s*$", out, re.M | re.S)
    if not m:
        raise ProjectionError(f"FORM did not print {name}:\n" + out[-2000:])
    return re.sub(r"\s+", "", m.group(1))


def read_saved(form: str, sav: str, expression: str = "diasum", ep_power: Optional[int] = None,
               statements: str = "") -> List[Term]:
    """The terms of a saved expression; with ep_power, only the
    coefficient of ep^ep_power. statements run first (FORM, may declare)."""
    select = ""
    if ep_power is not None:
        select = f"if (count(ep,1) != {ep_power}) discard;\nmultiply ep^({-ep_power});\n"
    program = (f"Off statistics;\nLoad {sav} {expression};\nS ep;\nG R = {expression};\n.sort\n"
               f"Delete storage;\n.sort\n{statements}\n.sort\n{select}.sort\nFormat 255;\n"
               f"Print R;\n.end\n")
    return parse_expression(_printed(_run_form(form, program), "R"))


# -- canonical FORM for a term ----------------------------------------------------------

class _Canon:
    """Terms as FORM with declared names: one trace line per fermion line,
    leg indices for external colour and polarisations, dummy names
    distinct per side so that two expressions can be multiplied."""

    def __init__(self, lines: Dict[Tuple[str, str], int]):
        self.lines = lines
        self.symbols, self.vectors = set(), set()
        self.lorentz_idx, self.fund_idx, self.adj_idx = set(), set(), set()
        self.legs = set()

    def term(self, t: Term, side: str, conj: bool) -> str:
        names: Dict[Tuple[str, str], str] = {}

        def fresh(kind: str, old: str, pool: set) -> str:
            key = (kind, old)
            if key not in names:
                names[key] = f"{kind}{side}{sum(1 for k in names if k[0] == kind) + 1}"
                pool.add(names[key])
            return names[key]

        legs_of: Dict[str, List[str]] = {}
        for leg, name in t.leg_colour.items():
            legs_of.setdefault(name, []).append(leg)
            self.legs.add(leg)
        pol_legs: Dict[str, List[str]] = {}
        for leg, idx, _ in t.pols:
            self.legs.add(leg)
            if not re.match(r"^q\d+$", idx):
                pol_legs.setdefault(idx, []).append(leg)
        pol_index = {idx: legs[0] for idx, legs in pol_legs.items() if len(legs) == 1}
        adj_of: Dict[str, List[str]] = {}
        for leg, _, c in t.pols:
            if c:
                adj_of.setdefault(c, []).append(leg)

        def lor(a: str) -> str:
            if re.match(r"^q\d+$", a):
                self.vectors.add(a)
                return a
            if a == "one":
                return ""
            if a == "G5":
                return "5_"
            if a in pol_index:
                return f"eL{pol_index[a]}"
            return fresh("l", a, self.lorentz_idx)

        def fund(a: str) -> str:
            legs = legs_of.get(a, [])
            if len(legs) == 1:
                return f"cF{legs[0]}"
            return fresh("f", a, self.fund_idx)

        def adj(a: str) -> str:
            legs = adj_of.get(a, [])
            if len(legs) == 1:
                return f"cA{legs[0]}"
            return fresh("a", a, self.adj_idx)

        parts = []
        for s in t.scalar:
            parts.append(s.replace("i_", "(-i_)") if conj else s)
            for v in re.findall(r"\b(q\d+)\.(q\d+)\b", s):
                self.vectors |= set(v)
            self.symbols |= {n for n in re.findall(r"\b[A-Za-z]\w*\b", re.sub(r"q\d+\.q\d+", "", s))
                             if n != "i_"}
        for key, args in t.lines.items():
            conv = [x for x in (lor(a) for a in args) if x]
            sign = 1
            if conj:
                # C Gamma^T C^-1: the string reversed, -1 for each gamma
                conv = conv[::-1]
                sign *= (-1) ** sum(1 for x in conv if x != "5_")
            # gamma5 moved to the right end (FORM allows 5_ only in g_)
            gammas, flag = [], 0
            for x in conv:
                if x == "5_":
                    flag ^= 1
                else:
                    if flag:
                        sign = -sign
                    gammas.append(x)
            if sign < 0:
                parts.append("-1")
            parts.append(f"L{side}({','.join([str(self.lines[key]), str(flag)] + gammas)})")
        for leg, idx, _ in t.pols:
            if re.match(r"^q\d+$", idx):
                self.vectors.add(idx)
                parts.append(f"{idx}(eL{leg})")
        for idx, legs in pol_legs.items():
            if len(legs) == 2:          # two polarisations contracted with each other
                parts.append(f"d_(eL{legs[0]},eL{legs[1]})")
        for name, legs in legs_of.items():
            if len(legs) == 2:
                parts.append(f"d_(cF{legs[0]},cF{legs[1]})")
        for name, legs in adj_of.items():
            if len(legs) == 2:
                parts.append(f"d_(cA{legs[0]},cA{legs[1]})")
        for name, args in t.colour:
            if name == "Tcol":
                i, j, a = fund(args[0]), fund(args[1]), adj(args[2])
                parts.append(f"T({j},{i},{a})" if conj else f"T({i},{j},{a})")
            elif name == "Fcol":
                parts.append(f"ff({','.join(adj(a) for a in args)})")
            elif name == "Cold":
                parts.append(f"dd({','.join(adj(a) for a in args)})")
            elif name == "d_":
                conv = [fund(a) if _FUND.match(a) else adj(a) for a in args]
                parts.append(f"d_({conv[0]},{conv[1]})")
        for name, args in t.lorentz:
            if name == "d_":
                parts.append(f"d_({lor(args[0])},{lor(args[1])})")
            else:
                self.vectors.add(name)
                parts.append(f"{name}({lor(args[0])})")
        return "*".join(p for p in parts if p) or "1"

    def declarations(self) -> str:
        legs = sorted(self.legs)
        syms = sorted((self.symbols - self.vectors) | {"nc", "NA"})
        out = ["Dimension 4;", f"S {','.join(syms)};"]
        if self.vectors:
            out.append(f"V {','.join(sorted(self.vectors))};")
        lor = sorted(self.lorentz_idx | {f"eL{m}" for m in legs})
        if lor:
            out.append(f"I {','.join(lor)};")
        # cx: dummies of the colour identities; i1-i4, a1-a4 their wildcards
        fund = sorted(self.fund_idx | {f"cF{m}" for m in legs} | {"cx1", "cx2", "cx3"}
                      | {f"i{k}" for k in range(1, 5)})
        out.append("I " + ",".join(f"{x}=nc" for x in fund) + ";")
        adj = sorted(self.adj_idx | {f"cA{m}" for m in legs} | {f"a{k}" for k in range(1, 5)})
        out.append("I " + ",".join(f"{x}=NA" for x in adj) + ";")
        out.append("CF T,ff,dd;")
        return "\n".join(out)


_COLOUR = """
* SU(N): generators T(i,j,a), structure constants ff, symmetric dd
repeat;
  id T(i1?,i1?,a1?) = 0;
  id T(i1?,i2?,a1?)*T(i2?,i1?,a2?) = 1/2*d_(a1,a2);
  id T(i1?,i2?,a1?)*T(i3?,i4?,a1?) = 1/2*(d_(i1,i4)*d_(i3,i2) - d_(i1,i2)*d_(i3,i4)/nc);
  id T(i1?,i2?,a1?)*T(i2?,i3?,a2?)*T(i3?,i1?,a3?) = 1/4*(dd(a1,a2,a3) + i_*ff(a1,a2,a3));
* [T^a,T^b] = i f T^c and {T^a,T^b} = d_ab/N + d T^c, for a summed c
  id once ff(a1?,a2?,a3?)*T(i1?,i2?,a3?) = -i_*(T(i1,cx1,a1)*T(cx1,i2,a2) - T(i1,cx1,a2)*T(cx1,i2,a1));
  sum cx1;
  id once ff(a3?,a1?,a2?)*T(i1?,i2?,a3?) = -i_*(T(i1,cx1,a1)*T(cx1,i2,a2) - T(i1,cx1,a2)*T(cx1,i2,a1));
  sum cx1;
  id once ff(a2?,a3?,a1?)*T(i1?,i2?,a3?) = -i_*(T(i1,cx1,a1)*T(cx1,i2,a2) - T(i1,cx1,a2)*T(cx1,i2,a1));
  sum cx1;
  id once dd(a1?,a2?,a3?)*T(i1?,i2?,a3?) = T(i1,cx1,a1)*T(cx1,i2,a2) + T(i1,cx1,a2)*T(cx1,i2,a1)
                                          - d_(a1,a2)*d_(i1,i2)/nc;
  sum cx1;
* contractions of two structure-constant tensors
  id ff(a1?,a2?,a3?)*ff(a1?,a2?,a4?) = nc*d_(a3,a4);
  id ff(a1?,a2?,a3?)*ff(a2?,a1?,a4?) = -nc*d_(a3,a4);
  id ff(a1?,a2?,a3?)*ff(a1?,a4?,a2?) = -nc*d_(a3,a4);
  id ff(a1?,a2?,a3?)*ff(a4?,a1?,a2?) = nc*d_(a3,a4);
  id ff(a1?,a2?,a3?)*ff(a3?,a2?,a4?) = -nc*d_(a1,a4);
  id ff(a1?,a2?,a3?)*ff(a2?,a3?,a4?) = nc*d_(a1,a4);
  id dd(a1?,a2?,a3?)*dd(a1?,a2?,a4?) = (nc^2-4)/nc*d_(a3,a4);
  id ff(a1?,a2?,a3?)*dd(a1?,a2?,a4?) = 0;
  id ff(a1?,a1?,a2?) = 0;
  id dd(a1?,a1?,a2?) = 0;
endrepeat;
"""


def _cycles(sa: Tuple, sb: Tuple, ids: Dict) -> Optional[List[List[Tuple[str, int]]]]:
    """The traces of a product of A's lines (sa) and B's lines (sb): A's
    line runs bar -> ket, B's (transposed) ket -> bar."""
    a_by_bar = {bar: (bar, ket) for bar, ket in sa}
    b_by_ket = {ket: (bar, ket) for bar, ket in sb}
    used, cycles = set(), []
    for start in sa:
        if start in used:
            continue
        cycle, line = [], start
        while True:
            used.add(line)
            cycle.append(("A", ids[line]))
            b = b_by_ket.get(line[1])
            if b is None:
                return None
            cycle.append(("B", ids[b]))
            line = a_by_bar.get(b[0])
            if line is None:
                return None
            if line == start:
                break
        cycles.append(cycle)
    return cycles


def _inner(form: str, left: Dict[str, List[Term]], right: Dict[str, List[Term]],
           timeout: int = 600) -> Dict[Tuple[str, str], str]:
    """<L, R> for every pair, printed by FORM."""
    keys = sorted({k for g in (left, right) for ts in g.values() for t in ts for k in t.lines})
    ids = {k: n for n, k in enumerate(keys, 1)}
    canon = _Canon(ids)
    exprs: Dict[Tuple[str, str, Tuple], List[str]] = {}
    for side, group, conj in (("A", left, False), ("B", right, True)):
        for name, terms in group.items():
            for t in terms:
                exprs.setdefault((side, name, t.sector()), []).append(canon.term(t, side, conj))
    sectors = {s: k for k, s in enumerate(sorted({key[2] for key in exprs}), 1)}
    tag = {}
    for side, group in (("A", left), ("B", right)):
        for k, name in enumerate(group, 1):
            tag[(side, name)] = f"{side}{k}"
    program = ["Off statistics;", canon.declarations(), "CF LA,LB;", ""]
    for (side, name, sector), parts in exprs.items():
        body = "\n  +".join(f"({p})" for p in parts)
        program.append(f"L {tag[(side, name)]}s{sectors[sector]} =\n  {body};")
    program.append(".sort")
    labels, joins, ntrace = {}, [], 0
    for ln in left:
        for rn in right:
            prods = []
            for sa in sectors:
                for sb in sectors:
                    if ("A", ln, sa) in exprs and ("B", rn, sb) in exprs:
                        prods.append(f"{tag[('A', ln)]}s{sectors[sa]}*{tag[('B', rn)]}s{sectors[sb]}")
                        joins.append((sa, sb))
            label = f"P{tag[('A', ln)]}{tag[('B', rn)]}"
            labels[(ln, rn)] = label
            program.append(f"G {label} = {' + '.join(prods) or '0'};")
    program += [".sort", "Drop " + ",".join(f"{tag[(s, n)]}s{sectors[sec]}" for s, n, sec in exprs) + ";",
                ".sort"]
    for sa, sb in sorted(set(joins)):
        cycles = _cycles(sa, sb, ids)
        if cycles is None:
            pat = "*".join([f"LA({ids[l]},?x{n})" for n, l in enumerate(sa, 1)]
                           + [f"LB({ids[l]},?y{n})" for n, l in enumerate(sb, 1)])
            program.append(f"id {pat} = 0;")
            continue
        flat = [(c, side, line) for c, cycle in enumerate(cycles, 1) for side, line in cycle]
        if not flat:                      # no fermion lines: nothing to trace
            continue
        ntrace = max(ntrace, len(cycles))
        # one statement per choice of gamma5 at the end of each line
        for flags in itertools.product((0, 1), repeat=len(flat)):
            lhs = "*".join(f"L{side}({line},{f},?w{n})"
                           for n, ((c, side, line), f) in enumerate(zip(flat, flags), 1))
            rhs = "*".join(f"g_({c},?w{n})" + (f"*g5_({c})" if f else "")
                           for n, ((c, side, line), f) in enumerate(zip(flat, flags), 1))
            program.append(f"id {lhs} = {rhs};")
    program.append("if (match(LA(?a)) || match(LB(?a))) exit \"fermion lines left unpaired\";")
    program.append(".sort")
    for n in range(1, ntrace + 1):
        program.append(f"trace4,{n};")
    program += ["contract;", ".sort", "Dimension nc;", _COLOUR, ".sort",
                "id NA = nc^2-1;", ".sort", "Format 255;", "Print +s;", ".end"]
    out = _run_form(form, "\n".join(program), timeout)
    return {key: _printed(out, label) for key, label in labels.items()}


# -- the decomposition -------------------------------------------------------------------

@dataclass
class Decomposition:
    coefficients: Dict[str, str]          # basis name -> coefficient
    residual: Dict[str, str]              # probe -> nonzero projection of the rest
    complete: bool


def _sym(text: str, syms: Dict):
    import sympy as sp
    t = re.sub(r"\b(q\d+)\.(q\d+)\b", r"\1_dot_\2", text).replace("^", "**").replace("i_", "I")
    for name in set(re.findall(r"\b[A-Za-z_]\w*\b", t)) - {"I"}:
        syms.setdefault(name, sp.Symbol(name))
    return sp.sympify(t or "0", locals={**syms, "I": sp.I})


def _unsym(expr) -> str:
    import sympy as sp
    t = sp.sstr(expr).replace("**", "^")
    t = re.sub(r"\bI\b", "i_", t)
    return re.sub(r"\b(q\d+)_dot_(q\d+)\b", r"\1.\2", t)


_PROBES = {"1": [], "g": ["pA"], "gg": ["pA", "pB"], "g5": ["G5"], "gg5": ["pA", "G5"]}


def _probes(terms: List[Term]) -> Dict[str, List[Term]]:
    """A complete four-dimensional basis: every product of Dirac
    structures over the lines of one pairing of the legs -- which spans
    every spinor tensor of those legs, so one pairing is enough -- with
    every external index open."""
    out = {}
    seen = {}
    for t in terms:
        seen.setdefault(t.sector(), t)
    for k, (sector, ex) in enumerate(list(seen.items())[:1]):
        # colour: each coloured leg its own open index
        leg_colour = {leg: f"pc{leg}" for leg in ex.leg_colour}
        pols = [(leg, f"pp{leg}", (f"pg{leg}" if c else None)) for leg, _, c in ex.pols]
        for combo in itertools.product(_PROBES.items(), repeat=len(sector)):
            lines = {}
            for n, (key, (_, args)) in enumerate(zip(sector, combo)):
                lines[key] = [a if a == "G5" else f"{a}{n}" for a in args] or ["one"]
            name = f"s{k}_" + "_".join(p for p, _ in combo)
            out[name] = [Term(lines=lines, leg_colour=dict(leg_colour), pols=list(pols))]
    return out


def decompose(form: str, result: List[Term], basis: Dict[str, List[Term]],
              timeout: int = 600) -> Decomposition:
    """result = sum_i c_i basis_i in four dimensions: c by projection, and
    what is left of result projected onto complete probes."""
    import sympy as sp

    names = list(basis)
    g = _inner(form, basis, basis, timeout)
    r = _inner(form, {"R": result}, basis, timeout)
    syms: Dict = {}
    G = sp.Matrix(len(names), len(names), lambda i, j: _sym(g[(names[j], names[i])], syms))
    rv = sp.Matrix(len(names), 1, lambda i, _: _sym(r[("R", names[i])], syms))
    if sp.simplify(G.det()) == 0:
        raise ProjectionError("the basis structures are linearly dependent in four dimensions")
    c = G.LUsolve(rv)
    coeffs = {n: sp.factor(sp.simplify(c[i])) for i, n in enumerate(names)}

    diff = list(result)
    for name, terms in basis.items():
        if coeffs[name] == 0:
            continue
        text = _unsym(coeffs[name])
        for t in terms:
            diff.append(Term(scalar=[f"-1*({text})"] + t.scalar, lines=dict(t.lines),
                             leg_colour=dict(t.leg_colour), pols=list(t.pols),
                             colour=list(t.colour), lorentz=list(t.lorentz)))
    residual = {}
    probes = _probes(diff)
    if probes:
        for (_, pname), text in _inner(form, {"D": diff}, probes, timeout).items():
            if text != "0":
                residual[pname] = text[:400]
    return Decomposition({n: _unsym(v) for n, v in coeffs.items()}, residual, not residual)
