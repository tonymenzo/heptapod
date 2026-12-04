"""
# dirac.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Dirac traces: translate closed spin lines into a FORM program.

Each spin line is one trace, written as a product of

    gamma(mu)     gamma^mu                      mu a Lorentz index
    slash(p)      p-slash; slash(p1 - p2) and slash(2*k) are allowed
    g5            gamma_5
    PL, PR        (1 - gamma_5)/2, (1 + gamma_5)/2

times scalars: numbers, symbols such as m or g, I, and the Lorentz objects

    metric(mu,nu)     g^{mu nu}
    dot(p,q)          p.q
    p(mu)             p^mu, for any momentum p
    eps(a,b,c,d)      Levi-Civita; each slot a Lorentz index or a momentum

A Lorentz index that appears twice in the whole product is summed, once is
free, and more than twice is an error. Names fix their role from use: an
argument of slash or dot, or a name called as p(mu), is a momentum; an
argument of gamma or metric is an index; anything else is a symbol.

DIMENSION. "4" traces with FORM's trace4, which uses four-dimensional
identities and allows gamma_5. "D" traces with tracen in D dimensions; a
gamma_5 there needs a scheme (NDR, HV, Larin) that this tool does not pick
for you, so g5, PL, PR and eps are refused in D dimensions rather than
silently given one.

OUTPUT. Dot products print as SP[p,q], vector components as FV[p,mu],
metrics as MT[mu,nu] and the Levi-Civita tensor as Eps[...], the FeynCalc
names, so the result reads as Mathematica. Eps is FORM's e_, fixed by
Tr(g5 gamma^a gamma^b gamma^c gamma^d) = 4 Eps[a,b,c,d], and it contracts as
Eps[a,b,c,d] Eps[a,b,c,d] = +24. A Minkowski tensor contracts to -24, so
Eps is i times a Minkowski Levi-Civita tensor up to its sign convention:
products of two Eps are convention-free, a term linear in Eps is not.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

DIRAC = {"gamma", "slash", "g5", "PL", "PR"}
LORENTZ = {"metric", "dot", "eps"}

#: Names the generated program declares for itself.
RESERVED = {"I", "D", "SP", "FV", "MT", "Eps", "TR",
            "zzp", "zzq", "zzm", "zzn"}

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(.))")


class DiracSyntaxError(ValueError):
    """A spin line could not be read, or uses an object inconsistently."""


def _tokenize(text: str) -> List[str]:
    tokens = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            break
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok and tok.strip():
            if m.group(3) and tok not in "+-*/^(),":
                raise DiracSyntaxError(
                    f"Unexpected character {tok!r} in {text!r}"
                )
            if m.group(2) and not _NAME.fullmatch(tok):
                raise DiracSyntaxError(
                    f"{tok!r} is not a usable name: names are a letter followed "
                    f"by letters or digits (FORM reserves the underscore)"
                )
            tokens.append(tok)
        pos = m.end()
    return tokens


def _call_args(tokens: List[str], start: int) -> Tuple[List[List[str]], int]:
    """Split the argument list opening at tokens[start] == "(".

    Returns (arguments as token lists, index just past the closing paren).
    """
    depth, args, current = 0, [], []
    i = start
    while i < len(tokens):
        tok = tokens[i]
        if tok == "(":
            depth += 1
            if depth > 1:
                current.append(tok)
        elif tok == ")":
            depth -= 1
            if depth == 0:
                args.append(current)
                return args, i + 1
            current.append(tok)
        elif tok == "," and depth == 1:
            args.append(current)
            current = []
        else:
            current.append(tok)
        i += 1
    raise DiracSyntaxError("Unbalanced parentheses")


def _single_name(arg: List[str], func: str) -> str:
    if len(arg) != 1 or not _NAME.fullmatch(arg[0]):
        raise DiracSyntaxError(
            f"{func}(...) takes plain names here, got {' '.join(arg) or 'nothing'!r}"
        )
    return arg[0]


@dataclass
class _Roles:
    momenta: Set[str] = field(default_factory=set)
    indices: Dict[str, int] = field(default_factory=dict)   # name -> uses
    eps_args: List[str] = field(default_factory=list)
    names: Set[str] = field(default_factory=set)
    dirac_used: Set[str] = field(default_factory=set)

    def use_index(self, name: str):
        self.indices[name] = self.indices.get(name, 0) + 1


def _scan(tokens: List[str], roles: _Roles, allow_dirac: bool, where: str):
    """First pass: learn what each name is."""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        is_call = i + 1 < len(tokens) and tokens[i + 1] == "("
        if not _NAME.fullmatch(tok):
            i += 1
            continue
        if tok in DIRAC and not allow_dirac:
            raise DiracSyntaxError(
                f"{tok} is a Dirac matrix and belongs in a spin line, not in {where}"
            )
        if tok in ("g5", "PL", "PR"):
            if is_call:
                raise DiracSyntaxError(f"{tok} takes no arguments")
            roles.dirac_used.add(tok)
            i += 1
            continue
        if not is_call:
            roles.names.add(tok)
            i += 1
            continue

        args, end = _call_args(tokens, i + 1)
        if tok == "gamma":
            if len(args) != 1:
                raise DiracSyntaxError("gamma takes one Lorentz index: gamma(mu)")
            roles.use_index(_single_name(args[0], "gamma"))
            roles.dirac_used.add("gamma")
        elif tok == "slash":
            if len(args) != 1:
                raise DiracSyntaxError("slash takes one momentum: slash(p)")
            for t in args[0]:
                if _NAME.fullmatch(t):
                    roles.momenta.add(t)
            roles.dirac_used.add("slash")
        elif tok == "metric":
            if len(args) != 2:
                raise DiracSyntaxError("metric takes two indices: metric(mu,nu)")
            for a in args:
                roles.use_index(_single_name(a, "metric"))
        elif tok == "dot":
            if len(args) != 2:
                raise DiracSyntaxError("dot takes two momenta: dot(p,q)")
            for a in args:
                roles.momenta.add(_single_name(a, "dot"))
        elif tok == "eps":
            if len(args) != 4:
                raise DiracSyntaxError("eps takes four slots: eps(a,b,c,d)")
            roles.eps_args += [_single_name(a, "eps") for a in args]
        else:
            # p(mu): a component of momentum p.
            if len(args) != 1:
                raise DiracSyntaxError(
                    f"{tok}(...) reads as a vector component p(mu) and takes one "
                    f"index; Dirac objects are {', '.join(sorted(DIRAC))}"
                )
            roles.momenta.add(tok)
            roles.use_index(_single_name(args[0], tok))
        i = end


def _index_counts(tokens: List[str], roles: _Roles, where: str) -> Dict[str, int]:
    """How often each Lorentz index appears in one term of the expansion.

    A sum is a set of alternatives, so its count is the maximum over its
    terms, and every term must carry the same free indices; a product adds
    its factors' counts. Counting the raw text instead would see mu twice in
    -metric(mu,nu) + k(mu)*k(nu)/MV^2, where each term uses it once.
    """
    terms, current, depth = [], [], 0
    for n, tok in enumerate(tokens):
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        unary = n == 0 or tokens[n - 1] in ("^", "*", "/", "(", ",")
        if depth == 0 and tok in ("+", "-") and not unary:
            terms.append(current)
            current = []
            continue
        current.append(tok)
    terms.append(current)

    per_term = [_product_counts(t, roles, where) for t in terms if t]
    free_sets = {frozenset(a for a, c in counts.items() if c == 1) for counts in per_term}
    if len(free_sets) > 1:
        detail = " vs ".join("{" + ", ".join(sorted(f)) + "}" for f in free_sets)
        raise DiracSyntaxError(
            f"The terms of a sum in {where} have different free Lorentz "
            f"indices ({detail}); every term must carry the same ones"
        )
    merged: Dict[str, int] = {}
    for counts in per_term:
        for a, c in counts.items():
            merged[a] = max(merged.get(a, 0), c)
    return merged


def _product_counts(tokens: List[str], roles: _Roles, where: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}

    def add(more: Dict[str, int]):
        for a, c in more.items():
            counts[a] = counts.get(a, 0) + c

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        group = None
        if tok == "(":
            args, end = _call_args(tokens, i)
            group = _index_counts(args[0] if len(args) == 1 else
                                  [t for a in args for t in a], roles, where)
        elif i + 1 < len(tokens) and tokens[i + 1] == "(" and _NAME.fullmatch(tok):
            args, end = _call_args(tokens, i + 1)
            if tok in ("gamma", "metric"):
                group = {a[0]: 1 for a in args}
                if tok == "metric" and args[0][0] == args[1][0]:
                    group = {args[0][0]: 2}
            elif tok == "eps":
                group = {}
                for a in args:
                    if a[0] not in roles.momenta:
                        group[a[0]] = group.get(a[0], 0) + 1
            elif tok in ("slash", "dot"):
                group = {}
            else:
                group = {args[0][0]: 1}
        else:
            i += 1
            continue
        if end < len(tokens) and tokens[end] == "^" and group:
            raise DiracSyntaxError(
                f"A power of an object carrying a Lorentz index in {where} is "
                f"ambiguous; write the product out with distinct indices"
            )
        add(group)
        i = end
    return counts


def _translate(tokens: List[str], line: Optional[int], roles: _Roles) -> str:
    """Second pass: emit FORM. ``line`` is the trace number, None outside a
    spin line."""
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        is_call = i + 1 < len(tokens) and tokens[i + 1] == "("
        if tok == "g5":
            out.append(f"g5_({line})")
        elif tok == "PL":
            out.append(f"(g7_({line})/2)")
        elif tok == "PR":
            out.append(f"(g6_({line})/2)")
        elif tok == "I":
            out.append("i_")
        elif is_call and _NAME.fullmatch(tok):
            args, end = _call_args(tokens, i + 1)
            if tok == "gamma":
                out.append(f"g_({line},{args[0][0]})")
            elif tok == "slash":
                body = "".join(
                    f"g_({line},{t})" if t in roles.momenta else
                    ("i_" if t == "I" else t)
                    for t in args[0]
                )
                out.append(f"({body})")
            elif tok == "metric":
                out.append(f"d_({args[0][0]},{args[1][0]})")
            elif tok == "dot":
                out.append(f"{args[0][0]}.{args[1][0]}")
            elif tok == "eps":
                out.append(f"e_({','.join(a[0] for a in args)})")
            else:
                out.append(f"{tok}({args[0][0]})")
            i = end
            continue
        else:
            out.append(tok)
        i += 1
    return "".join(out)


def _translate_scalar(text: str, roles: _Roles, where: str) -> str:
    tokens = _tokenize(text)
    if not tokens:
        raise DiracSyntaxError(f"{where} is empty")
    probe = _Roles(momenta=set(roles.momenta))
    _scan(tokens, probe, allow_dirac=False, where=where)
    if probe.indices or probe.eps_args:
        raise DiracSyntaxError(f"{where} must be a scalar: no Lorentz indices")
    roles.momenta |= probe.momenta
    roles.names |= probe.names
    return _translate(tokens, None, roles)


_DOT_LHS = re.compile(r"^\s*(?:dot\(\s*(\w+)\s*,\s*(\w+)\s*\)|(\w+)\s*\.\s*(\w+))\s*$")


@dataclass
class DiracProgram:
    code: str
    free_indices: List[str]
    momenta: List[str]
    dimension: str


def build_program(
    spin_lines: List[str],
    factor: Optional[str] = None,
    dimension: str = "4",
    substitutions: Optional[Dict[str, str]] = None,
) -> DiracProgram:
    """The FORM program for the product of the traces of ``spin_lines``,
    times an optional non-Dirac ``factor``.

    ``substitutions`` maps a dot product ("p1.p2" or "dot(p1,p2)") or a
    symbol to a scalar expression, applied after the traces are contracted.
    """
    if not spin_lines:
        raise DiracSyntaxError("Give at least one spin line")
    dimension = str(dimension).strip()
    if dimension not in ("4", "D"):
        raise DiracSyntaxError(f"dimension must be '4' or 'D', got {dimension!r}")

    roles = _Roles()
    line_tokens = []
    for n, text in enumerate(spin_lines, 1):
        tokens = _tokenize(text)
        if not tokens:
            raise DiracSyntaxError(f"Spin line {n} is empty")
        _scan(tokens, roles, allow_dirac=True, where=f"spin line {n}")
        line_tokens.append(tokens)

    factor_tokens = None
    if factor and factor.strip():
        factor_tokens = _tokenize(factor)
        _scan(factor_tokens, roles, allow_dirac=False, where="the factor")

    # eps slots are indices or momenta, decided by the rest of the input.
    for a in roles.eps_args:
        if a in roles.momenta:
            continue
        roles.use_index(a)

    # The traces multiply, so their index counts add.
    counts: Dict[str, int] = {}
    pieces = [(t, f"spin line {n}") for n, t in enumerate(line_tokens, 1)]
    if factor_tokens:
        pieces.append((factor_tokens, "the factor"))
    for tokens, where in pieces:
        for a, c in _index_counts(tokens, roles, where).items():
            counts[a] = counts.get(a, 0) + c

    clash = roles.momenta & set(roles.indices)
    if clash:
        raise DiracSyntaxError(
            f"{', '.join(sorted(clash))} used both as a momentum and as a Lorentz index"
        )
    over = sorted(a for a, c in counts.items() if c > 2)
    if over:
        raise DiracSyntaxError(
            f"Lorentz index {', '.join(over)} appears more than twice; an index "
            f"is free (once) or summed (twice)"
        )
    if dimension == "D":
        chiral = roles.dirac_used & {"g5", "PL", "PR"}
        if chiral or roles.eps_args:
            raise DiracSyntaxError(
                f"{', '.join(sorted(chiral) or ['eps'])} in D dimensions needs a "
                f"gamma_5 scheme (NDR, HV, Larin), which this tool does not "
                f"choose for you. Use dimension='4' for a tree-level trace."
            )

    substitution_lines = []
    sub_roles = _Roles(momenta=set(roles.momenta))
    for lhs, rhs in (substitutions or {}).items():
        m = _DOT_LHS.match(lhs)
        if m:
            p, q = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            for v in (p, q):
                if v not in roles.momenta:
                    raise DiracSyntaxError(
                        f"Substitution {lhs!r} names {v!r}, which is not a momentum "
                        f"in the spin lines"
                    )
            form_lhs = f"{p}.{q}"
        elif _NAME.fullmatch(lhs.strip()) and lhs.strip() in roles.names:
            form_lhs = lhs.strip()
        else:
            raise DiracSyntaxError(
                f"Substitution key {lhs!r} must be a dot product such as 'p1.p2' "
                f"or a symbol used in the input"
            )
        form_rhs = _translate_scalar(str(rhs), sub_roles, f"substitution for {lhs!r}")
        substitution_lines.append(f"id {form_lhs} = {form_rhs};")

    symbols = (roles.names | sub_roles.names) - roles.momenta - set(roles.indices) - {"I"}
    names = symbols | roles.momenta | set(roles.indices)
    taken = sorted(names & RESERVED)
    if taken:
        raise DiracSyntaxError(
            f"{', '.join(taken)} is reserved by the generated program; rename it"
        )
    dirac_names = sorted(names & (DIRAC | LORENTZ))
    if dirac_names:
        raise DiracSyntaxError(
            f"{', '.join(dirac_names)} is used as a plain name; it is a function "
            f"and needs its arguments"
        )
    if not roles.momenta and not roles.indices:
        raise DiracSyntaxError("No gamma matrices or momenta found in the spin lines")

    # Each spin line is multiplied by its own identity, gi_(n): FORM's trace of line n
    # acts only on terms holding a gamma matrix of that line, so a term with none (the
    # m^2 of (p1-slash + m)(p2-slash - m)) would otherwise be left untraced, missing
    # its factor of 4.
    body = "*".join(
        f"gi_({n})*({_translate(t, n, roles)})" for n, t in enumerate(line_tokens, 1)
    )
    if factor_tokens:
        body += f"*({_translate(factor_tokens, None, roles)})"

    lines = ["Off statistics;"]
    sym_list = sorted(symbols | {"I"})
    if dimension == "D":
        # D is declared before Dimension uses it, or FORM warns.
        sym_list = sorted(set(sym_list) | {"D"})
    lines.append("Symbols " + ", ".join(sym_list) + ";")
    if dimension == "D":
        lines.append("Dimension D;")
    if roles.momenta:
        lines.append("Vectors " + ", ".join(sorted(roles.momenta)) + ";")
    if roles.indices:
        lines.append("Indices " + ", ".join(sorted(roles.indices)) + ";")
    lines += [
        "Vectors zzp, zzq;",
        "Indices zzm, zzn;",
        "CFunctions SP(symmetric), FV, MT(symmetric);",
        "",
        f"Local TR = {body};",
        "",
    ]
    trace = "trace4" if dimension == "4" else "tracen"
    lines += [f"{trace},{n};" for n in range(1, len(spin_lines) + 1)]
    lines += ["contract;", ".sort"]
    if substitution_lines:
        lines += substitution_lines + [".sort"]
    lines += [
        "id zzp?.zzq? = SP(zzp,zzq);",
        "id d_(zzm?,zzn?) = MT(zzm,zzn);",
        "id zzp?(zzm?) = FV(zzp,zzm);",
        "id i_ = I;",
        ".sort",
        "Format Mathematica;",
        "Format 255;",
        '#write "SYMBOLIC_RESULT[trace]: %E", TR',
        '#write "STATUS: complete"',
        ".end",
        "",
    ]

    free = sorted(a for a, c in counts.items() if c == 1)
    return DiracProgram(
        code="\n".join(lines),
        free_indices=free,
        momenta=sorted(roles.momenta),
        dimension=dimension,
    )


_EPS = re.compile(r"\be_\[")


def rename_result(expr: str) -> str:
    """FORM's e_ under its FeynCalc-style name; everything else is already
    renamed inside the program."""
    return _EPS.sub("Eps[", expr)
