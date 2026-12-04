"""
# color.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
SU(N) color algebra: parse a color structure, emit the FORM program that
reduces it.

A color structure is a sum of products of

    T(a,i,j)          generator (T^a)_ij      a adjoint; i, j fundamental
    f(a,b,c)          structure constant f^abc
    d(a,b,c)          symmetric invariant d^abc
    delta(i,j)        fundamental Kronecker delta
    delta_adj(a,b)    adjoint Kronecker delta

times integer, rational, I or NC coefficients. Within one term an index that
appears twice is summed, and one that appears once is free. Every term must
have the same free indices, or the sum is not a single color tensor.

THE REDUCTION. f and d are rewritten as traces of generators,

    f^abc = -(i/TF) Tr([T^a,T^b] T^c)      d^abc = (1/TF) Tr({T^a,T^b} T^c)

which is exact for any normalisation Tr(T^a T^b) = TF delta^ab, and every
summed adjoint index is then removed with the Fierz identity

    (T^a)_ij (T^a)_kl = TF (delta_il delta_kj - delta_ij delta_kl / NC).

Fundamental deltas contract to NC and adjoint ones to NA = NC^2 - 1. Nothing
is tabulated, so there is no table to be incomplete: any fully contracted
structure reduces to a Laurent polynomial in NC. A structure with free
indices reduces to deltas, open generator strings, and -- for a closed loop
with free adjoint indices -- TF delta^ab for two generators and
TF/2 (d^abc + i f^abc) for three.

One FORM detail decides correctness. The trace rewrite introduces scratch
indices that `sum` turns into dummies, and a dummy takes the DEFAULT
dimension, which is 4 unless set. The program therefore declares
`Dimension NC;` -- without it f^abc f^abc evaluates to 64 - 16/NC instead of
24, a wrong number with no error.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

FUND, ADJ = "fundamental", "adjoint"

#: Each color function and the representation of each argument.
SIGNATURES: Dict[str, Tuple[str, ...]] = {
    "T": (ADJ, FUND, FUND),
    "f": (ADJ, ADJ, ADJ),
    "d": (ADJ, ADJ, ADJ),
    "delta": (FUND, FUND),
    "delta_adj": (ADJ, ADJ),
}

#: Bare names allowed as coefficients, and their FORM spelling.
SCALARS = {"I": "i_", "NC": "NC"}

_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z][A-Za-z0-9_]*)|(.))")


class ColorSyntaxError(ValueError):
    """The structure could not be read, or is not a well-formed tensor."""


@dataclass
class Call:
    name: str
    args: Tuple[str, ...]


@dataclass
class Term:
    """One product: a FORM coefficient string and the color calls."""
    coeff: List[str] = field(default_factory=list)   # FORM factors, "*x" or "/x"
    calls: List[Call] = field(default_factory=list)

    def times(self, other: "Term") -> "Term":
        return Term(self.coeff + other.coeff, self.calls + other.calls)


# ---------------------------------------------------------------------------
# Parsing: recursive descent into an expanded sum of products
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    tokens = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            break
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok.strip():
            tokens.append(tok)
        pos = m.end()
    for tok in tokens:
        if len(tok) == 1 and not tok.isalnum() and tok not in "+-*/(),":
            raise ColorSyntaxError(
                f"Unexpected character {tok!r}. A color structure uses + - * /, "
                f"parentheses, integers, I, NC and the functions "
                f"{', '.join(SIGNATURES)}."
            )
    return tokens


class _Parser:
    def __init__(self, text: str):
        self.tokens = _tokenize(text)
        self.pos = 0

    def peek(self) -> Optional[str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: Optional[str] = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ColorSyntaxError(
                f"Unexpected end of input" + (f", expected {expected!r}" if expected else "")
            )
        if expected is not None and tok != expected:
            raise ColorSyntaxError(f"Expected {expected!r}, found {tok!r}")
        self.pos += 1
        return tok

    def parse(self) -> List[Term]:
        if not self.tokens:
            raise ColorSyntaxError("The color structure is empty")
        terms = self.expr()
        if self.peek() is not None:
            raise ColorSyntaxError(f"Unexpected {self.peek()!r} after a complete expression")
        return terms

    def expr(self) -> List[Term]:
        terms = self.product()
        while self.peek() in ("+", "-"):
            sign = self.take()
            rhs = self.product()
            if sign == "-":
                rhs = [Term(["*(-1)"] + t.coeff, t.calls) for t in rhs]
            terms = terms + rhs
        return terms

    def product(self) -> List[Term]:
        terms = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            rhs = self.unary()
            if op == "*":
                terms = [a.times(b) for a in terms for b in rhs]
            else:
                if len(rhs) != 1 or rhs[0].calls:
                    raise ColorSyntaxError(
                        "Division is only by a coefficient (an integer, NC, or a "
                        "product of them), not by a color tensor or a sum"
                    )
                divisor = "".join(rhs[0].coeff).lstrip("*") or "1"
                terms = [Term(t.coeff + [f"/({divisor})"], t.calls) for t in terms]
        return terms

    def unary(self) -> List[Term]:
        if self.peek() == "-":
            self.take()
            return [Term(["*(-1)"] + t.coeff, t.calls) for t in self.unary()]
        if self.peek() == "+":
            self.take()
        return self.atom()

    def atom(self) -> List[Term]:
        tok = self.take()
        if tok == "(":
            inner = self.expr()
            self.take(")")
            return inner
        if tok.isdigit():
            return [Term([f"*{tok}"])]
        if tok in SCALARS:
            return [Term([f"*{SCALARS[tok]}"])]
        if tok in SIGNATURES:
            self.take("(")
            args = [self.take()]
            while self.peek() == ",":
                self.take(",")
                args.append(self.take())
            self.take(")")
            for a in args:
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", a):
                    raise ColorSyntaxError(
                        f"{tok}(...) takes index names, not {a!r}"
                    )
            if len(args) != len(SIGNATURES[tok]):
                raise ColorSyntaxError(
                    f"{tok} takes {len(SIGNATURES[tok])} indices "
                    f"({', '.join(SIGNATURES[tok])}), got {len(args)}: "
                    f"{tok}({', '.join(args)})"
                )
            return [Term([], [Call(tok, tuple(args))])]
        raise ColorSyntaxError(
            f"Unknown name {tok!r}. Color functions are {', '.join(SIGNATURES)}; "
            f"coefficients may use integers, I and NC."
        )


# ---------------------------------------------------------------------------
# Validation: index representations and free indices
# ---------------------------------------------------------------------------

@dataclass
class Structure:
    """A parsed, validated color structure."""
    text: str
    terms: List[Term]
    kinds: Dict[str, str]           # index name -> FUND / ADJ
    free: Dict[str, str]            # free index name -> FUND / ADJ


def _term_counts(term: Term) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for call in term.calls:
        for a in call.args:
            counts[a] = counts.get(a, 0) + 1
    return counts


def parse_structure(text: str) -> Structure:
    """Parse and validate a color structure.

    Raises ColorSyntaxError naming the problem: an index used in both
    representations, an index three times in a term, or terms whose free
    indices differ.
    """
    terms = _Parser(text).parse()

    kinds: Dict[str, str] = {}
    for term in terms:
        for call in term.calls:
            for a, kind in zip(call.args, SIGNATURES[call.name]):
                if kinds.setdefault(a, kind) != kind:
                    raise ColorSyntaxError(
                        f"Index {a!r} is used as both {kinds[a]} and {kind}. "
                        f"Positions fix the representation: T(adjoint, "
                        f"fundamental, fundamental), f and d all adjoint, "
                        f"delta fundamental, delta_adj adjoint."
                    )

    free_sets = []
    for n, term in enumerate(terms, 1):
        counts = _term_counts(term)
        over = sorted(a for a, c in counts.items() if c > 2)
        if over:
            raise ColorSyntaxError(
                f"Term {n} uses {', '.join(repr(a) for a in over)} more than twice. "
                f"An index appears once (free) or twice (summed) per term; "
                f"rename the extra pair."
            )
        free_sets.append(frozenset(a for a, c in counts.items() if c == 1))

    if len(set(free_sets)) > 1:
        detail = "; ".join(
            f"term {n}: {{{', '.join(sorted(s)) or 'none'}}}"
            for n, s in enumerate(free_sets, 1)
        )
        raise ColorSyntaxError(
            f"The terms have different free indices ({detail}). Each term "
            f"must carry the same external color indices."
        )

    free = {a: kinds[a] for a in sorted(free_sets[0])} if free_sets else {}
    return Structure(text=text, terms=terms, kinds=kinds, free=free)


# ---------------------------------------------------------------------------
# FORM program generation
# ---------------------------------------------------------------------------

def _conjugate(term: Term) -> Term:
    """Complex conjugate of one term: (T^a)_ij* = (T^a)_ji, I -> -I."""
    coeff = [c.replace("i_", "(-i_)") for c in term.coeff]
    calls = [
        Call("T", (c.args[0], c.args[2], c.args[1])) if c.name == "T" else c
        for c in term.calls
    ]
    return Term(coeff, calls)


_FORM_FUNC = {"T": "T", "f": "ff", "d": "dd", "delta": "d_", "delta_adj": "d_"}


class _Namer:
    """Maps user index names to FORM names that cannot collide with
    anything the program declares: free indices are shared between the
    amplitude and its conjugate, summed ones are private to a term."""

    def __init__(self):
        self.declared: Dict[str, str] = {}      # FORM name -> FUND / ADJ
        self.back: Dict[str, str] = {}          # FORM name -> user name

    def name(self, prefix: str, n: int, kind: str, user: str) -> str:
        form = f"{'f' if kind == FUND else 'g'}{prefix}{n}"
        self.declared[form] = kind
        self.back[form] = user
        return form


def _term_to_form(term: Term, mapping: Dict[str, str]) -> str:
    factors = [f"{_FORM_FUNC[c.name]}({','.join(mapping[a] for a in c.args)})"
               for c in term.calls]
    coeff = "".join(term.coeff)
    body = "*".join(factors) if factors else "1"
    return f"{body}{coeff}" if coeff else body


def _structure_to_form(s: Structure, namer: _Namer, tag: str,
                       free_map: Dict[str, str], conjugate: bool) -> str:
    pieces = []
    for n, term in enumerate(s.terms):
        if conjugate:
            term = _conjugate(term)
        mapping = dict(free_map)
        counter = 0
        for call in term.calls:
            for a in call.args:
                if a not in mapping:
                    counter += 1
                    mapping[a] = namer.name(f"{tag}{n}x", counter, s.kinds[a], a)
        pieces.append(f"({_term_to_form(term, mapping)})")
    return " + ".join(pieces) if pieces else "0"


REDUCTION = """\
repeat;
  id once ff(wa?,wb?,wc?) = -i_/TF*(T(wa,jx1,jx2)*T(wb,jx2,jx3)*T(wc,jx3,jx1)
                                   - T(wb,jx1,jx2)*T(wa,jx2,jx3)*T(wc,jx3,jx1));
  sum jx1,jx2,jx3;
endrepeat;
repeat;
  id once dd(wa?,wb?,wc?) = 1/TF*(T(wa,jx1,jx2)*T(wb,jx2,jx3)*T(wc,jx3,jx1)
                                 + T(wb,jx1,jx2)*T(wa,jx2,jx3)*T(wc,jx3,jx1));
  sum jx1,jx2,jx3;
endrepeat;
repeat;
  id T(wa?,wi?,wi?) = 0;
  id once T(wa?,wi?,wj?)*T(wa?,wk?,wl?) =
      TF*(d_(wi,wl)*d_(wk,wj) - d_(wi,wj)*d_(wk,wl)/NC);
  id T(wa?,wi?,wj?)*T(wb?,wj?,wi?) = TF*d_(wa,wb);
endrepeat;
* What survives has free adjoint indices. A closed loop of three generators
* is rewritten in the invariants, Tr(T^a T^b T^c) = TF/2 (d^abc + i f^abc);
* longer loops are left as traces, which is already a basis.
id T(wa?,wi?,wj?)*T(wb?,wj?,wk?)*T(wc?,wk?,wi?) =
    TF/2*(dd(wa,wb,wc) + i_*ff(wa,wb,wc));
"""


@dataclass
class ColorProgram:
    code: str
    back: Dict[str, str]            # FORM index name -> user name
    kinds: Dict[str, str]           # FORM index name -> FUND / ADJ
    free: Dict[str, str]            # user free index -> FUND / ADJ
    numeric: bool                   # whether a numeric value is written


def build_program(
    amplitude: Structure,
    interfere_with: Optional[Structure] = None,
    square: bool = True,
    tf: str = "1/2",
    nc: Optional[int] = 3,
) -> ColorProgram:
    """The FORM program for a color structure, or a color sum.

    With ``square`` the program computes sum over all colors of
    C1 * conj(C2), where C2 is ``interfere_with`` or C1 itself, and the free
    indices of the two must match. Without it, C1 is reduced as it stands
    and its free indices stay open.

    ``tf`` is the generator normalisation Tr(T^a T^b) = TF delta^ab: a
    rational such as "1/2" or "1", or "TF" to keep it symbolic. A numeric
    value at NC = ``nc`` is written when the result is fully contracted and
    TF is numeric.
    """
    namer = _Namer()

    if square:
        other = interfere_with or amplitude
        if amplitude.free != other.free:
            raise ColorSyntaxError(
                f"The two structures have different free indices "
                f"({_describe(amplitude.free)} vs {_describe(other.free)}). "
                f"A color sum pairs the same external indices in both."
            )
    free_map = {
        user: namer.name("E", n, kind, user)
        for n, (user, kind) in enumerate(amplitude.free.items(), 1)
    }

    body = f"({_structure_to_form(amplitude, namer, 'A', free_map, False)})"
    if square:
        other = interfere_with or amplitude
        body += f"\n  *({_structure_to_form(other, namer, 'B', free_map, True)})"

    fund = sorted(n for n, k in namer.declared.items() if k == FUND)
    adj = sorted(n for n, k in namer.declared.items() if k == ADJ)
    is_open = bool(amplitude.free) and not square
    numeric = (not is_open) and nc is not None and tf != "TF"

    lines = [
        "Off statistics;",
        "Symbols NC, NA, TF, I, n;",
        # Scratch dummies from `sum` take the default dimension. See the
        # module docstring: without this f^abc f^abc is wrong.
        "Dimension NC;",
        "Index jx1=NC, jx2=NC, jx3=NC;",
        # Wildcard names for the reduction's patterns.
        "Index wa=NA, wb=NA, wc=NA, wi=NC, wj=NC, wk=NC, wl=NC;",
    ]
    if fund:
        lines.append("Index " + ", ".join(f"{n}=NC" for n in fund) + ";")
    if adj:
        lines.append("Index " + ", ".join(f"{n}=NA" for n in adj) + ";")
    lines += [
        "CFunctions T, ff, dd;",
        "",
        f"Local C = {body};",
        "",
        REDUCTION.rstrip(),
        ".sort",
        "id NA = NC^2-1;",
    ]
    if tf != "TF":
        lines.append(f"id TF = {tf};")
    lines += [
        "id i_ = I;",
        ".sort",
        "Format Mathematica;",
        "Format 255;",
        '#write "SYMBOLIC_RESULT[color_factor]: %E", C',
    ]
    if numeric:
        lines += [
            f"id NC^n? = {int(nc)}^n;",
            ".sort",
            '#write "SYMBOLIC_RESULT[color_factor_numeric]: %E", C',
        ]
    lines += ['#write "STATUS: complete"', ".end", ""]

    return ColorProgram(
        code="\n".join(lines),
        back=namer.back,
        kinds=namer.declared,
        free=amplitude.free if not square else {},
        numeric=numeric,
    )


def _describe(free: Dict[str, str]) -> str:
    return "{" + ", ".join(free) + "}" if free else "none"


# ---------------------------------------------------------------------------
# Reading the result back
# ---------------------------------------------------------------------------

# Format Mathematica brackets a function's arguments but prints the built-in
# delta as d_(i,j), with parentheses.
_INDEXED = re.compile(r"\b(d_|T|ff|dd)[\[(]([^\])]*)[\])]")
_DUMMY = re.compile(r"\bN(\d+)_\?")
_OUT_FUNC = {"T": "T", "ff": "f", "dd": "d"}


def rename_result(expr: str, program: ColorProgram) -> str:
    """Rewrite FORM's index names and deltas back into the input vocabulary.

    Free indices get their user names, d_ becomes delta or delta_adj by the
    representation of its indices, the internal names of f and d are
    restored, and any FORM dummy (N1_?) left in an open result is named
    s1, s2, ... (suffixed until it collides with no user index).
    """
    taken = set(program.back.values())

    def dummy_name(m):
        base = f"s{m.group(1)}"
        while base in taken:
            base += "x"
        return base

    def replace(m):
        func, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        if func == "d_":
            kind = next((program.kinds.get(a) for a in args if a in program.kinds), FUND)
            func = "delta_adj" if kind == ADJ else "delta"
        else:
            func = _OUT_FUNC[func]
        return f"{func}[{','.join(program.back.get(a, a) for a in args)}]"

    out = _INDEXED.sub(replace, expr)
    return _DUMMY.sub(dummy_name, out)
