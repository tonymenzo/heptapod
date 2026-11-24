"""
# lagrangian_to_feynrules.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
LagrangianToFeynRules: a FeynRules .fr from a stated Lagrangian, given as a
compact spec -- the new fields (spin, charge, colour, mass), the couplings and
the interaction terms. Everything else FeynRules needs is generated: the gauge
groups, photon and gluon, class keys (S[n], F[n]), kinetic and mass terms
with covariant derivatives, colour and spinor indices, parameters (real or
complex), hermitian conjugates.

Fermion bilinears with a coloured fermion are written with explicit spinor
indices, since FeynRules drops a dot chain whose fermion carries a written
colour index. Colour indices are tied for the usual cases: a delta between a
triplet and an anti-triplet, T^a_ij for an octet with a triplet pair.

Gauge modes:
  qed      a U(1) with its own photon A (charge e, ee = 0.30282212), standalone
           (WriteFeynArtsModel / FeynRulesToUFO with load_sm=false).
  qcd      an SU(3) with its own gluon G (gs = 1.2177, alpha_s = 0.118), its
           ghost, standalone; for colour octets and gluon dipoles.
  qed+qcd  both, standalone.
  none     no gauge group (scalars and fermions only), standalone.
  sm       an add-on to FeynRules' SM.fr (load_sm=true, lagrangian "LSM + LToy"):
           new fields get SM.fr's covariant derivative from their charge,
           hypercharge and colour; an SU(2) doublet is given as {"doublet": [upper, lower]}
           in terms of declared physical fields, e.g. ["Hc", "(H0 + I A0)/Sqrt[2]"].
"""

import json
import os
import re
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple, Union

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_RESERVED = {"S", "F", "V", "U", "T", "E", "I", "N", "C", "D", "O", "K", "Pi", "Gamma", "A", "G",
             "Z", "W", "H", "ee", "mu", "nu", "cc", "aa", "ii", "jj", "x", "del", "DC", "FS", "Ga", "Re", "Im",
             "ProjM", "ProjP", "IndexDelta", "HC"}
#: FeynArts' SM mass symbols: FeynCalc's FCFAConvert turns them into SMP["m_s"]
#: and the like, so a model mass of that name comes back as another symbol.
_FA_MASSES = {"ME", "MM", "ML", "MU", "MC", "MT", "MD", "MS", "MB", "MW", "MZ", "MH", "MLE", "MQU", "MQD"}
#: FeynCalc's shorthand heads: a model symbol of one of these names is read
#: back by FeynCalc as that object (a charge QP as QuarkPropagator).
_FEYNCALC = {"QP", "GP", "QGV", "GV", "GGV", "GHP", "QO", "SP", "SPD", "SPE", "FV", "FVD", "FVE", "MT", "MTD",
             "MTE", "GA", "GAD", "GAE", "GS", "GSD", "GSE", "LC", "LCD", "FAD", "SFAD", "CFAD", "GFAD", "FCI",
             "FCE", "SD", "SDF", "SUNN", "CA", "CF", "Tf", "TR", "Tr", "DOT", "Eps", "SMP", "PD", "CSP", "KD",
             "CV", "TC", "TP", "SUND", "SUNF", "SUNT", "SUNTF", "DCHN", "PCHN", "Zeta2"}
#: Names an SU(3) of our own (gauge qcd, qed+qcd) defines.
_QCD_RESERVED = {"f", "gs", "ghG", "dSUN", "g", "Colour", "Gluon"}
_SM_CLASSES = {"Z", "W", "G", "ghA", "ghZ", "ghWp", "ghWm", "ghG", "B", "Wi", "ghB", "ghWi", "vl", "l",
               "uq", "dq", "LL", "lR", "QL", "uR", "dR", "H", "G0", "GP", "Phi"}
#: SM.fr's own class numbers, which an add-on must not reuse.
_SM_USED = {"S": {1, 2, 3, 11}, "F": {1, 2, 3, 4, 11, 12, 13, 14, 15}, "V": {1, 2, 3, 4, 11, 12},
            "U": {1, 2, 3, 4, 5}}
#: A symbolic charge: names, numbers and + - * / ( ), e.g. "QF" or "QF + QS".
_CHARGE_EXPR = re.compile(r"^[A-Za-z0-9 +\-*/().]+$")
_CHARGE_SYMBOL = re.compile(r"(?<![\w.])[A-Za-z][A-Za-z0-9]*")
_GAUGES = {"qed": "qed", "qcd": "qcd", "qed+qcd": "qed+qcd", "qcd+qed": "qed+qcd", "qedqcd": "qed+qcd",
           "none": "none", "sm": "sm"}
GS_VALUE = 1.2177157847767195     # sqrt(4 pi 0.118)


class LagrangianSpecError(ValueError):
    pass


def _num(x) -> str:
    """A charge or hypercharge as Mathematica: 2/3, -1, 0; a symbolic
    charge as its expression, parenthesised."""
    if isinstance(x, str):
        return f"({x})"
    f = Fraction(str(x)) if not isinstance(x, Fraction) else x
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _real(x) -> str:
    v = float(x)
    return repr(v).replace("e", "*^")


def parse_value(name: str, v) -> complex:
    """A parameter value: a number, [re, im], {"re", "im"}, or text '0.2+0.1j' / '0.2 + 0.1 I'."""
    try:
        if isinstance(v, bool):
            raise ValueError
        if isinstance(v, (int, float)):
            return complex(float(v), 0.0)
        if isinstance(v, (list, tuple)) and len(v) == 2:
            return complex(float(v[0]), float(v[1]))
        if isinstance(v, dict) and set(v) <= {"re", "im"}:
            return complex(float(v.get("re", 0.0)), float(v.get("im", 0.0)))
        if isinstance(v, str):
            t = v.replace(" ", "").replace("*I", "j").replace("I", "j").replace("i", "j")
            return complex(t)
    except (TypeError, ValueError):
        pass
    raise LagrangianSpecError(f"parameter {name}: value {v!r} is not a number, [re, im], or '0.2+0.1j'")


class _Field:
    def __init__(self, spec: dict, gauge: str):
        self.name = str(spec.get("name", ""))
        if not _NAME.match(self.name):
            raise LagrangianSpecError(f"field name {self.name!r}: letters and digits, starting with a letter")
        qcd = gauge in ("qcd", "qed+qcd")
        if (self.name in _RESERVED or self.name in _FEYNCALC or (gauge == "sm" and self.name in _SM_CLASSES)
                or (qcd and self.name in _QCD_RESERVED)):
            raise LagrangianSpecError(f"field name {self.name!r} is taken (FeynArts and FeynCalc heads, Mathematica built-ins, "
                                f"{'SM.fr classes, ' if gauge == 'sm' else ''}"
                                f"{'the SU(3) symbols f, gs, ghG and the gluon g, ' if qcd else ''}the photon A); "
                                "choose another")
        self.doublet = spec.get("doublet")
        spin = str(spec.get("spin", "0" if self.doublet else "")).strip()
        if spin not in ("0", "1/2", "0.5", "1"):
            raise LagrangianSpecError(f"{self.name}: spin is 0, 1/2 or 1")
        self.vector = spin == "1"
        self.fermion = spin in ("1/2", "0.5")
        self.real = bool(spec.get("self_conjugate", self.vector and not spec.get("charge")))
        if self.fermion and self.real:
            raise LagrangianSpecError(f"{self.name}: Majorana fermions are not supported here")
        if self.vector and (int(spec.get("colour", 1) or 1) != 1 or self.real == bool(spec.get("charge"))):
            raise LagrangianSpecError(f"{self.name}: a vector is a colourless massive field here: real and "
                                      "neutral (Proca), or complex with a charge")
        self.goldstone = spec.get("goldstone")
        self.kappa = spec.get("kappa", 1)
        if (self.goldstone is not None or "kappa" in spec) and not (self.vector and not self.real):
            raise LagrangianSpecError(f"{self.name}: goldstone and kappa belong to a charged vector")
        if self.goldstone is not None and not _NAME.match(str(self.goldstone)):
            raise LagrangianSpecError(f"{self.name}: goldstone {self.goldstone!r} is a field name "
                                      "(letters and digits)")
        if not isinstance(self.kappa, (int, float)) and not (isinstance(self.kappa, str) and _NAME.match(self.kappa)):
            raise LagrangianSpecError(f"{self.name}: kappa is a number or a parameter name")
        raw = spec.get("charge", 0)
        self.charge_symbols: List[str] = []
        if isinstance(raw, str) and _CHARGE_SYMBOL.search(raw):
            if not _CHARGE_EXPR.match(raw):
                raise LagrangianSpecError(f"{self.name}: charge {raw!r} is a number or an expression in "
                                          "charge symbols, e.g. 'QF' or 'QF + QS'")
            self.charge: Union[Fraction, str] = " ".join(raw.split())
            self.charge_symbols = sorted(set(_CHARGE_SYMBOL.findall(raw)))
        else:
            try:
                self.charge = Fraction(str(raw))
            except (ValueError, ZeroDivisionError):
                raise LagrangianSpecError(f"{self.name}: charge {raw!r} is not a number") from None
        if self.real and self.charge:
            raise LagrangianSpecError(f"{self.name}: a self-conjugate field has no charge")
        try:
            self.colour = int(spec.get("colour", 1))
        except (TypeError, ValueError):
            self.colour = 0
        if self.colour not in (1, 3, 8):
            raise LagrangianSpecError(f"{self.name}: colour is 1 (singlet), 3 (triplet) or 8 (octet, adjoint)")
        if self.real and self.colour != 1:
            raise LagrangianSpecError(f"{self.name}: a coloured field is complex here (self_conjugate false)")
        if self.colour == 8 and gauge not in ("qcd", "qed+qcd", "sm"):
            raise LagrangianSpecError(f"{self.name}: a colour octet needs SU(3): gauge 'qcd', 'qed+qcd' or 'sm' "
                                "(the generators T^a and the gluon come with it; gluon diagrams can be "
                                "kept out later with OneLoopAmplitude's exclude_particles)")
        self.hypercharge = spec.get("hypercharge")
        if self.doublet is not None:
            if gauge != "sm":
                raise LagrangianSpecError(f"{self.name}: a doublet needs gauge 'sm'")
            if not (isinstance(self.doublet, list) and len(self.doublet) == 2) or self.hypercharge is None:
                raise LagrangianSpecError(f"{self.name}: doublet is [upper, lower] in terms of physical fields, "
                                    "with a hypercharge")
            self.mass_sym, self.mass_val = None, None
            return
        if spec.get("mass") in (0, "0") and not self.vector:
            self.mass_sym, self.mass_val = "0", 0.0
            return
        self.mass_sym = str(spec.get("mass", f"M{self.name}"))
        if not _NAME.match(self.mass_sym):
            raise LagrangianSpecError(f"{self.name}: mass symbol {self.mass_sym!r}")
        if self.mass_sym in _FEYNCALC:
            raise LagrangianSpecError(f"{self.name}: mass symbol {self.mass_sym} is a FeynCalc shorthand head, "
                                      f"which FeynCalc reads as that object: choose another, e.g. {self.mass_sym}x")
        if self.mass_sym in _FA_MASSES:
            raise LagrangianSpecError(f"{self.name}: mass symbol {self.mass_sym} is one of FeynArts' SM masses, "
                                      f"which FeynCalc renames (SMP[...]): choose another, e.g. {self.mass_sym}x")
        self.mass_val = spec.get("mass_value", 100.0)

    @property
    def index_names(self) -> List[str]:
        """FeynRules index types of the class, in order (spinor first for a fermion)."""
        out = ["Spin"] if self.fermion else []
        if self.colour == 3:
            out.append("Colour")
        elif self.colour == 8:
            out.append("Gluon")
        return out


def _expand_conjugates(term: str, fields: Dict[str, _Field]) -> str:
    """X^dag, X^\\dagger, X^* -> Xbar."""
    return re.sub(r"\b([A-Za-z][A-Za-z0-9]*)\s*\^\s*(?:dag|\\dagger|\*|†)", r"\1bar", term)


# ── interaction terms: dot chains, spinor and colour indices ────────────

_DIRAC = re.compile(r"(?<![\w$])(ProjM|ProjP)(?![\w$\[])|(?<![\w$])Ga\[\s*([^\[\],]+?)\s*\]")


def _match_back(s: str, i: int, open_c: str, close_c: str) -> int:
    """Index of the bracket that opens the one closing at s[i]."""
    depth = 0
    for k in range(i, -1, -1):
        if s[k] == close_c:
            depth += 1
        elif s[k] == open_c:
            depth -= 1
            if depth == 0:
                return k
    raise LagrangianSpecError(f"unbalanced {open_c}{close_c} in {s!r}")


def _match_fwd(s: str, i: int, open_c: str, close_c: str) -> int:
    depth = 0
    for k in range(i, len(s)):
        if s[k] == open_c:
            depth += 1
        elif s[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    raise LagrangianSpecError(f"unbalanced {open_c}{close_c} in {s!r}")


def _atom_left(s: str, i: int) -> Tuple[int, int]:
    """The operand that ends just before position i (a Dot): (start, end)."""
    j = i - 1
    while j >= 0 and s[j] == " ":
        j -= 1
    end = j + 1
    if j < 0:
        raise LagrangianSpecError(f"a '.' with nothing before it in {s!r}")
    if s[j] == ")":
        return _match_back(s, j, "(", ")"), end
    if s[j] == "]":
        j = _match_back(s, j, "[", "]") - 1
    k = j
    while k >= 0 and (s[k].isalnum() or s[k] in "$"):
        k -= 1
    if k == j:
        raise LagrangianSpecError(f"cannot read the operand before a '.' in {s!r}")
    return k + 1, end


def _atom_right(s: str, i: int) -> Tuple[int, int]:
    j = i + 1
    while j < len(s) and s[j] == " ":
        j += 1
    start = j
    if j >= len(s):
        raise LagrangianSpecError(f"a '.' with nothing after it in {s!r}")
    if s[j] == "(":
        return start, _match_fwd(s, j, "(", ")") + 1
    k = j
    while k < len(s) and (s[k].isalnum() or s[k] in "$"):
        k += 1
    if k == j:
        raise LagrangianSpecError(f"cannot read the operand after a '.' in {s!r}")
    if k < len(s) and s[k] == "[":
        k = _match_fwd(s, k, "[", "]") + 1
    return start, k


def _dots(s: str) -> List[int]:
    """Positions of Dot operators (not decimal points)."""
    out = []
    for i, ch in enumerate(s):
        if ch != ".":
            continue
        before = re.search(r"[\w$]*$", s[:i]).group(0)
        after = re.match(r"[\w$]*", s[i + 1:]).group(0)
        if (before and before[0].isdigit()) or (after and after[0].isdigit()) or (not before and not after
                                                                                  and i + 1 < len(s) and s[i + 1].isdigit()):
            continue
        out.append(i)
    return out


def _chains(s: str) -> List[List[Tuple[int, int]]]:
    """Dot chains as lists of operand spans, in order."""
    chains: List[List[Tuple[int, int]]] = []
    for d in _dots(s):
        left, right = _atom_left(s, d), _atom_right(s, d)
        if chains and chains[-1][-1] == left:
            chains[-1].append(right)
        else:
            chains.append([left, right])
    return chains


def _occurrence(atom: str, fields: Dict[str, _Field]) -> Optional[Tuple[_Field, bool, Optional[List[str]]]]:
    """(field, barred, indices or None) when the atom is a field occurrence."""
    m = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9]*?)(bar)?(?:\[(.*)\])?\s*", atom)
    if not m:
        return None
    name, bar, idx = m.group(1), bool(m.group(2)), m.group(3)
    f = fields.get(name)
    if f is None:
        return None
    return f, bar, ([x.strip() for x in idx.split(",")] if idx is not None else None)


def _split_terms(s: str) -> List[str]:
    """Top-level additive terms of s, each with its sign."""
    terms, depth, cur = [], 0, ""
    for k, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in "+-" and depth == 0 and cur.strip():
            prev = cur.rstrip()
            if not (prev.endswith("^") or (prev[-1] in "eE" and len(prev) > 1 and prev[-2].isdigit())
                    or prev.endswith("*")):
                terms.append(cur)
                cur = ch
                continue
        cur += ch
    if cur.strip():
        terms.append(cur)
    return terms


def _index_dirac(atom: str, a: str, b: str, term: str) -> str:
    """A Dirac matrix (or a linear combination of them) between spinor indices a, b."""
    def one(t: str) -> str:
        found = list(_DIRAC.finditer(t))
        if len(found) > 1:
            raise LagrangianSpecError(f"term {term!r}: a product of Dirac matrices without '.' in {t.strip()!r}; "
                                "write the chain with '.', e.g. Fbar.Ga[mu].ProjM.G")
        if not found:
            sign = ""
            body = t.strip()
            if body[:1] in "+-":
                sign, body = body[0], body[1:].strip()
            return f" {sign} ({body}) IndexDelta[{a}, {b}]" if body else ""
        mt = found[0]
        rep = (f"{mt.group(1)}[{a}, {b}]" if mt.group(1) else f"Ga[{mt.group(2)}, {a}, {b}]")
        return " " + t[:mt.start()].strip() + " " + rep + " " + t[mt.end():].strip()
    s = atom.strip()
    if s.startswith("(") and s.endswith(")") and _match_fwd(s, 0, "(", ")") == len(s) - 1:
        return "(" + " ".join(one(t) for t in _split_terms(s[1:-1])).strip() + ")"
    if _DIRAC.fullmatch(s):
        return one(s).strip()
    raise LagrangianSpecError(f"term {term!r}: cannot read {s!r} as a Dirac matrix between two fermions "
                        "(ProjM/PL, ProjP/PR, Ga[5]/g5, Ga[mu], or a combination like (cL PL + cR PR))")


def _fresh(prefix: str, used: set) -> str:
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    used.add(f"{prefix}{n}")
    return f"{prefix}{n}"


_WORKING_FORM = ("e.g. 'Sc Tqbar.(lL PL + lR PR).mu' (the colour is tied for you) or every index written "
                 "out, 'Sc[cc] Tqbar[sp1, cc] (lL ProjM[sp1, sp2] + lR ProjP[sp1, sp2]) mu[sp2]'; an octet "
                 "Chi with a triplet pair: 'Phibar Chibar.(aL PL + aR PR).bq' (T^a tied for you) or "
                 "'Phibar[c1] Chibar[sp1, a1] (aL ProjM[sp1, sp2] + aR ProjP[sp1, sp2]) bq[sp2, c2] T[a1, c1, c2]'")


def _index_term(term: str, fields: Dict[str, _Field], qcd: bool) -> Tuple[str, List[str]]:
    """Write a term's coloured fields with their indices: a fermion bilinear
    that holds a coloured fermion in explicit spinor-index form, the colour
    indices tied (delta, or T^a for an octet and a triplet pair). Terms
    without coloured fields are returned as they are."""
    notes: List[str] = []
    occ_re = re.compile(r"(?<![\w$])([A-Za-z][A-Za-z0-9]*)(?![\w$])(\[[^\[\]]*\])?")
    occs = []
    for m in occ_re.finditer(term):
        o = _occurrence(m.group(0), fields)
        if o is not None:
            occs.append((m.start(), m.end(), *o))
    coloured = [o for o in occs if o[2].colour != 1]
    if not coloured:
        return term, notes
    chains = _chains(term)
    # the unchanged case: one fermion bilinear of a single colour representation,
    # nothing else coloured -- FeynRules contracts the implicit indices in Fbar.F
    if (len(coloured) == 2 and all(o[4] is None for o in coloured) and len(chains) == 1
            and coloured[0][2].fermion and coloured[1][2].fermion
            and coloured[0][2].colour == coloured[1][2].colour
            and (coloured[0][0], coloured[1][1]) == (chains[0][0][0], chains[0][-1][1])):
        return term, notes
    used = set(re.findall(r"[A-Za-z][A-Za-z0-9]*", term))
    # each occurrence's new text, keyed by span; and its spinor index
    spin: Dict[Tuple[int, int], str] = {}
    pieces: Dict[Tuple[int, int], str] = {}
    for ch in chains:
        first = _occurrence(term[ch[0][0]:ch[0][1]], fields)
        last = _occurrence(term[ch[-1][0]:ch[-1][1]], fields)
        if not (first and last and first[0].fermion and last[0].fermion):
            if any(o[0] >= ch[0][0] and o[1] <= ch[-1][1] for o in coloured):
                raise LagrangianSpecError(f"term {term!r}: the dot chain {term[ch[0][0]:ch[-1][1]]!r} does not run "
                                    f"from a fermion's conjugate (Fbar) to a fermion; write it so, "
                                    f"{_WORKING_FORM}")
            continue
        if not first[1] or last[1]:
            raise LagrangianSpecError(f"term {term!r}: a fermion bilinear runs from the conjugate to the field, "
                                f"Fbar.(...).G, not {term[ch[0][0]:ch[-1][1]]!r}")
        if first[0].colour == 1 and last[0].colour == 1:
            continue
        idx = [_fresh("sp", used) for _ in range(len(ch) - 1)]
        spin[ch[0]] = idx[0]
        spin[ch[-1]] = idx[-1]
        for k, span in enumerate(ch[1:-1]):
            pieces[span] = _index_dirac(term[span[0]:span[1]], idx[k], idx[k + 1], term)
        if len(ch) == 2:   # Fbar.G: the two spinor indices are one
            spin[ch[-1]] = idx[0]
    # colour: occurrences that need an index
    need, given = [], []
    for (s0, s1, f, bar, ids) in occs:
        nidx = len(f.index_names)
        has_spin = (s0, s1) in spin
        if f.colour == 1:
            if has_spin:
                if ids not in (None, []):
                    raise LagrangianSpecError(f"term {term!r}: {term[s0:s1]} has indices written on a dot chain; "
                                        f"leave them off, {_WORKING_FORM}")
                pieces[(s0, s1)] = f"{f.name}{'bar' if bar else ''}[{spin[(s0, s1)]}]"
            continue
        if ids is not None and len(ids) == nidx:
            if has_spin:
                raise LagrangianSpecError(f"term {term!r}: {term[s0:s1]} has its spinor index written on a dot chain; "
                                    f"write the bilinear one way, {_WORKING_FORM}")
            given.append((s0, s1))
            continue
        if ids is not None and not (has_spin and len(ids) == 1):
            raise LagrangianSpecError(f"term {term!r}: {term[s0:s1]} needs {nidx} index(es) "
                                f"({', '.join(f.index_names)}); {_WORKING_FORM}")
        if f.fermion and not has_spin:
            raise LagrangianSpecError(f"term {term!r}: the coloured fermion {f.name} is not in a bilinear "
                                f"Fbar.(...).G; {_WORKING_FORM}")
        if ids:     # a fermion on a dot chain with its colour index written: kept
            given.append((s0, s1))
            pieces[(s0, s1)] = f"{f.name}{'bar' if bar else ''}[{spin[(s0, s1)]}, {ids[0]}]"
        else:
            need.append((s0, s1, f, bar))
    if need and given:
        raise LagrangianSpecError(f"term {term!r}: some coloured fields have their colour index written and some "
                            f"not; write all or none, {_WORKING_FORM}")
    extra = ""
    if need:
        trip_b = [n for n in need if n[2].colour == 3 and n[3]]
        trip_u = [n for n in need if n[2].colour == 3 and not n[3]]
        octs = [n for n in need if n[2].colour == 8]
        assign: Dict[Tuple[int, int], str] = {}
        cannot = LagrangianSpecError(
            f"term {term!r}: cannot tie the colour of {[term[n[0]:n[1]] for n in need]} automatically "
            "(it ties a triplet with an anti-triplet, two octets, or an octet with a triplet and an "
            f"anti-triplet via T^a); write the colour indices out, {_WORKING_FORM}")
        if len(octs) == 1:
            if not (len(trip_b) == 1 and len(trip_u) == 1):
                raise cannot
            if not qcd:
                raise LagrangianSpecError(f"term {term!r}: T^a needs SU(3): gauge 'qcd', 'qed+qcd' or 'sm'")
            a = _fresh("ca", used)
            i, j = _fresh("ci", used), _fresh("ci", used)
            assign[(octs[0][0], octs[0][1])] = a
            assign[(trip_b[0][0], trip_b[0][1])] = i
            assign[(trip_u[0][0], trip_u[0][1])] = j
            extra = f" T[{a}, {i}, {j}]"
            notes.append(f"term {term!r}: colour T^a_ij with a = {octs[0][2].name}, i = "
                         f"{trip_b[0][2].name}bar (anti-triplet), j = {trip_u[0][2].name} (triplet)")
        else:
            if len(octs) not in (0, 2) or len(trip_b) + len(trip_u) not in (0, 2):
                raise cannot
            if octs:
                a = _fresh("ca", used)
                for n in octs:
                    assign[(n[0], n[1])] = a
            if trip_b or trip_u:
                c = "cc" if "cc" not in used else _fresh("cc", used)
                used.add(c)
                for n in trip_b + trip_u:
                    assign[(n[0], n[1])] = c
                if len(trip_b) != 1:
                    both = "anti-triplets (barred)" if trip_b else "triplets"
                    pair = " and ".join(term[n[0]:n[1]] for n in trip_b + trip_u)
                    if qcd:
                        raise LagrangianSpecError(
                            f"term {term!r}: {pair} are both {both}, and a delta between them is not SU(3) "
                            "invariant. Use the conjugate of one of them (declare it with the opposite charge, "
                            "or write Xbar for X), so the term pairs a triplet with an anti-triplet")
                    notes.append(f"term {term!r}: the colour of two {both} is tied with a delta, which counts "
                                 "N_c correctly with a photon only; under SU(3) it would not be invariant")
        for (s0, s1, f, bar) in need:
            c = assign[(s0, s1)]
            if (s0, s1) in spin:
                pieces[(s0, s1)] = f"{f.name}{'bar' if bar else ''}[{spin[(s0, s1)]}, {c}]"
            else:
                pieces[(s0, s1)] = f"{f.name}{'bar' if bar else ''}[{c}]"
    # rebuild: replaced spans, and the rewritten chains' dots become products
    dots = set()
    for ch in chains:
        if ch[0] in spin:
            for a_, b_ in zip(ch, ch[1:]):
                dots.update(k for k in range(a_[1], b_[0]) if term[k] == ".")
    res, pos = [], 0
    for span in sorted(pieces):
        res.append("".join(" " if k in dots else term[k] for k in range(pos, span[0])))
        res.append(pieces[span])
        pos = span[1]
    res.append("".join(" " if k in dots else term[k] for k in range(pos, len(term))))
    text = re.sub(r"  +", " ", "".join(res)).strip() + extra
    return text, notes


#: The four-index Lorentz Eps of a spec term (not a longer name ending in Eps).
_EPS4 = re.compile(r"(?<![\w$`])Eps\[")

#: The note a term with a Lorentz Eps gets.
EPS_NOTE = ("Eps[mu, nu, rho, sigma] in a spec has eps^{0123} = +1 (Tr[g^mu g^nu g^rho g^sigma g5] = "
            "-4 I eps^{mu nu rho sigma}). FeynRules and the UFO (ALOHA, MadGraph) have eps^{0123} = -1, "
            "so the .fr carries -Eps[...]: the UFO describes the operator the spec states. "
            "WriteFeynArtsModel converts back for FeynCalc ($LeviCivitaSign = -1, eps^{0123} = +1)")


def site_eps_to_feynrules(term: str) -> Tuple[str, int]:
    """Each four-index Eps[a, b, c, d] of a term as (-Eps[a, b, c, d]), and how
    many: a spec's Eps has eps^{0123} = +1, FeynRules' eps^{0123} = -1. A
    two- or three-index Eps (an SU(2) or SU(3) epsilon) is left as it is."""
    out, i, n = [], 0, 0
    for m in _EPS4.finditer(term):
        if m.start() < i:
            continue
        depth, j, commas = 0, m.end() - 1, 0
        while j < len(term):
            ch = term[j]
            if ch in "[({":
                depth += 1
            elif ch in "])}":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1:
                commas += 1
            j += 1
        if j >= len(term) or commas != 3:
            continue
        out.append(term[i:m.start()] + "(-" + term[m.start():j + 1] + ")")
        i, n = j + 1, n + 1
    out.append(term[i:])
    return "".join(out), n


def _normalise(term: str, fields: Dict[str, _Field], qcd: bool = False) -> Tuple[str, bool, List[str]]:
    t = term.strip()
    hc = False
    m = re.search(r"\+\s*(?:h\.?\s*c\.?|H\.?\s*C\.?|hermitian conjugate)\s*$", t)
    if m:
        t, hc = t[:m.start()].strip(), True
    t = re.sub(r"\bPL\b", "ProjM", t)
    t = re.sub(r"\bPR\b", "ProjP", t)
    t = re.sub(r"\bg5\b|\bgamma5\b", "Ga[5]", t)
    t = t.replace("**", "^")
    t = _expand_conjugates(t, fields)
    t, notes = _index_term(t, fields, qcd)
    t, n_eps = site_eps_to_feynrules(t)
    if n_eps:
        notes = notes + [f"term {term.strip()!r}: {EPS_NOTE}"]
    return t, hc, notes


def lagrangian_to_feynrules(spec: dict) -> Dict[str, object]:
    """The .fr text and what to pass to WriteFeynArtsModel / FeynRulesToUFO."""
    gauge_in = str(spec.get("gauge", "qed")).lower().replace(" ", "")
    if gauge_in not in _GAUGES:
        raise LagrangianSpecError("gauge is 'qed' (standalone, own photon), 'qcd' (standalone, own gluon), "
                            "'qed+qcd', 'none', or 'sm' (add-on to SM.fr)")
    gauge = _GAUGES[gauge_in]
    has_qed = gauge in ("qed", "qed+qcd")
    has_qcd = gauge in ("qcd", "qed+qcd")
    name = str(spec.get("name", "ToyModel"))
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise LagrangianSpecError("name: letters, digits and _")
    fields = {}
    for fs in spec.get("fields") or []:
        f = _Field(fs, gauge)
        if f.name in fields:
            raise LagrangianSpecError(f"field {f.name} declared twice")
        fields[f.name] = f
    if not fields:
        raise LagrangianSpecError("no fields")
    charged_vectors = [f for f in fields.values() if f.vector and not f.real]
    if charged_vectors and gauge not in ("qed", "qed+qcd"):
        raise LagrangianSpecError("a charged vector needs gauge 'qed' or 'qed+qcd'")
    for w in charged_vectors:
        if w.goldstone is None:
            continue
        if w.goldstone in fields:
            raise LagrangianSpecError(f"{w.name}: goldstone {w.goldstone} is declared as a field; the "
                                      "goldstone is generated with the vector's charge and mass")
        fields[w.goldstone] = _Field({"name": w.goldstone, "spin": 0, "charge": w.charge if isinstance(w.charge, str)
                                      else str(w.charge), "mass": w.mass_sym, "mass_value": w.mass_val}, gauge)
    params = dict(spec.get("parameters") or {})
    values = {}
    for p, v in params.items():
        if not _NAME.match(p) or p in _RESERVED or p in fields or (has_qcd and p in _QCD_RESERVED):
            raise LagrangianSpecError(f"parameter name {p!r} is not usable")
        if p in _FEYNCALC:
            raise LagrangianSpecError(f"parameter name {p!r} is a FeynCalc shorthand head, which FeynCalc reads "
                                      "as that object: choose another")
        values[p] = parse_value(p, v)
    if gauge in ("none", "qcd") and any(f.charge for f in fields.values()):
        raise LagrangianSpecError("charged fields need gauge 'qed', 'qed+qcd' or 'sm'")
    # symbolic charges: external parameters without an interaction order,
    # valued from parameters when given there, else 1
    charge_symbols = sorted({c for f in fields.values() for c in f.charge_symbols})
    if charge_symbols and gauge == "sm":
        raise LagrangianSpecError("symbolic charges need gauge 'qed' or 'qed+qcd': under 'sm' the charge "
                                  "comes from a numeric hypercharge")
    for c in charge_symbols:
        if c in _RESERVED or c in fields or (has_qcd and c in _QCD_RESERVED):
            raise LagrangianSpecError(f"charge symbol {c!r} is not usable as a parameter name")
        if c in _FEYNCALC:
            raise LagrangianSpecError(f"charge symbol {c!r} is a FeynCalc shorthand head (QP is QuarkPropagator), "
                                      "which FeynCalc reads as that object: choose another, e.g. "
                                      f"{c}x")
        if c in values and values[c].imag:
            raise LagrangianSpecError(f"charge symbol {c}: a charge is real")
    charge_notes = [f"{c}: a symbolic charge with no value in parameters; Value -> 1 in the model "
                    "(results keep the symbol)" for c in charge_symbols if c not in values]
    # physical fields that are components of a doublet: their kinetic terms
    # come with the doublet's DC[Phibar[ii], mu] DC[Phi[ii], mu]
    in_doublet = {f.name for f in fields.values()
                  if any(re.search(rf"(?<![\w$]){f.name}(?![\w$])", c)
                         for g in fields.values() for c in (g.doublet or []))}
    notes = (_sm_hypercharges(fields, in_doublet) if gauge == "sm" else []) + charge_notes

    lines = [f'(* {name}.fr -- written by heptapod LagrangianToFeynRules. *)', "",
             f'M$ModelName = "{name}";', "",
             'M$Information = { Authors -> {"heptapod LagrangianToFeynRules"}, Version -> "1.0" };', ""]
    groups = []
    if has_qed:
        groups.append("  U1QED == { Abelian -> True, CouplingConstant -> ee, GaugeBoson -> A, Charge -> Q }")
    if has_qcd:
        groups.append("  SU3C == { Abelian -> False, CouplingConstant -> gs, GaugeBoson -> G, StructureConstant -> f, "
                      "Representations -> {T, Colour}, SymmetricTensor -> dSUN }")
    if groups:
        lines += ["M$GaugeGroups = {", ",\n".join(groups), "};", ""]
    if gauge != "sm" and (has_qcd or any(f.colour == 3 for f in fields.values())):
        lines += ["IndexRange[Index[Colour]] = NoUnfold[Range[3]];", "IndexStyle[Colour, c];"]
        if has_qcd:
            lines += ["IndexRange[Index[Gluon]] = NoUnfold[Range[8]];", "IndexStyle[Gluon, a];"]
        lines.append("")
    plines = []
    if has_qed:
        plines.append("  ee == { ParameterType -> External, Value -> 0.30282212, "
                      "InteractionOrder -> {QED, 1}, TeX -> e }")
    if has_qcd:
        plines.append(f"  gs == {{ ParameterType -> External, Value -> {_real(GS_VALUE)}, "
                      "InteractionOrder -> {QCD, 1}, TeX -> Subscript[g, s] }")
    for c in charge_symbols:
        v = values.pop(c, complex(1.0))
        plines.append(f"  {c} == {{ ParameterType -> External, Value -> {_real(v.real)} }}")
    complex_params = {}
    for p, v in values.items():
        if v.imag == 0 and not isinstance(params[p], (list, tuple, dict, str)):
            plines.append(f"  {p} == {{ ParameterType -> External, Value -> {_real(v.real)}, "
                          f"InteractionOrder -> {{NP, 1}} }}")
            continue
        # complex: real and imaginary parts external (UFO wants real inputs),
        # the parameter itself internal and complex, so HC conjugates it
        re_, im_ = f"{p}re", f"{p}im"
        for q in (re_, im_):
            if q in params or q in fields:
                raise LagrangianSpecError(f"parameter {p} is complex and its parts are named {re_}, {im_}: rename {q}")
        plines.append(f"  {re_} == {{ ParameterType -> External, Value -> {_real(v.real)} }}")
        plines.append(f"  {im_} == {{ ParameterType -> External, Value -> {_real(v.imag)} }}")
        plines.append(f"  {p} == {{ ParameterType -> Internal, ComplexParameter -> True, "
                      f"Value -> {re_} + I*{im_}, InteractionOrder -> {{NP, 1}} }}")
        complex_params[p] = [v.real, v.imag]
    if plines:
        lines += ["M$Parameters = {", ",\n".join(plines), "};", ""]

    # classes
    used = {k: set(v) for k, v in _SM_USED.items()} if gauge == "sm" else {"S": set(), "F": set(), "V": set(),
                                                                          "U": set()}

    def next_index(kind: str) -> int:
        n = 1
        while n in used[kind]:
            n += 1
        used[kind].add(n)
        return n

    classes = []
    if has_qed:
        used["V"].add(1)
        classes.append('  V[1] == { ClassName -> A, SelfConjugate -> True, Mass -> 0, Width -> 0, '
                       'ParticleName -> "a", PDG -> 22, FullName -> "Photon" }')
    if has_qcd:
        nv, nu = next_index("V"), next_index("U")
        classes.append(f'  V[{nv}] == {{ ClassName -> G, SelfConjugate -> True, Indices -> {{Index[Gluon]}}, '
                       'Mass -> 0, Width -> 0, ParticleName -> "g", PDG -> 21, FullName -> "Gluon" }')
        classes.append(f'  U[{nu}] == {{ ClassName -> ghG, SelfConjugate -> False, Indices -> {{Index[Gluon]}}, '
                       'Ghost -> G, QuantumNumbers -> {GhostNumber -> 1}, Mass -> 0, Width -> 0, PDG -> 82 }')
    particle_names = {}
    pdg = 9000100
    for f in fields.values():
        pdg += 1
        if f.doublet is not None:
            n = next_index("S")
            classes.append(f"  S[{n}] == {{ ClassName -> {f.name}, Unphysical -> True, Indices -> {{Index[SU2D]}}, "
                           f"FlavorIndex -> SU2D, SelfConjugate -> False, "
                           f"QuantumNumbers -> {{Y -> {_num(f.hypercharge)}}}, "
                           f"Definitions -> {{ {f.name}[1] -> {f.doublet[0]}, {f.name}[2] -> {f.doublet[1]} }} }}")
            continue
        kind = "F" if f.fermion else "V" if f.vector else "S"
        n = next_index(kind)
        qn = [f"Q -> {_num(f.charge)}"] if f.charge else []
        if gauge == "sm" and f.hypercharge is not None and not f.real:
            qn.append(f"Y -> {_num(f.hypercharge)}")
        items = [f"ClassName -> {f.name}", f"SelfConjugate -> {'True' if f.real else 'False'}"]
        if f.colour == 3:
            items.append("Indices -> {Index[Colour]}")
        elif f.colour == 8:
            items.append("Indices -> {Index[Gluon]}")
        items.append("Mass -> 0" if f.mass_sym == "0" else f"Mass -> {{{f.mass_sym}, {_real(f.mass_val)}}}")
        items.append("Width -> 0")
        if qn:
            items.append(f"QuantumNumbers -> {{{', '.join(qn)}}}")
        if f.real:
            items.append(f'ParticleName -> "{f.name}"')
            particle_names[f.name] = (f.name,)
        else:
            sign = 0 if isinstance(f.charge, str) else f.charge
            plus = "+" if sign > 0 else "-" if sign < 0 else ""
            minus = "-" if sign > 0 else "+" if sign < 0 else "~"
            pn, an = (f.name + plus, f.name + minus) if plus else (f.name, f.name + "~")
            items.append(f'ParticleName -> "{pn}", AntiParticleName -> "{an}"')
            particle_names[f.name] = (pn, an)
        items.append(f"PDG -> {pdg}")
        classes.append(f"  {kind}[{n}] == {{ " + ", ".join(items) + " }")
    lines += ["M$ClassesDescription = {", ",\n".join(classes), "};", ""]

    # kinetic and mass terms
    d = "del" if gauge == "none" else "DC"
    kin = []
    if has_qed:
        kin.append("-1/4 FS[A, mu, nu] FS[A, mu, nu]")
    if has_qcd:
        kin.append("-1/4 FS[G, mu, nu, aa] FS[G, mu, nu, aa]")
        kin.append("-ghGbar[aa].del[DC[ghG[aa], mu], mu]")
    for f in fields.values():
        if f.doublet is not None:
            kin.append(f"DC[{f.name}bar[ii], mu] DC[{f.name}[ii], mu]")
        elif f.name in in_doublet:
            kin.append(f"- 1/2 {f.mass_sym}^2 {f.name}^2" if f.real
                       else f"- {f.mass_sym}^2 {f.name}bar {f.name}")
        elif f.fermion:
            kin.append(f"I {f.name}bar.Ga[mu].{d}[{f.name}, mu] - {f.mass_sym} {f.name}bar.{f.name}")
        elif f.vector and not f.real:
            continue
        elif f.vector:
            kin.append(f"-1/4 FS[{f.name}, mu, nu] FS[{f.name}, mu, nu] + 1/2 {f.mass_sym}^2 {f.name}[mu] {f.name}[mu]")
        elif f.real:
            kin.append(f"1/2 del[{f.name}, mu] del[{f.name}, mu] - 1/2 {f.mass_sym}^2 {f.name}^2")
        else:
            idx = "[cc]" if f.colour == 3 else "[aa]" if f.colour == 8 else ""
            kin.append(f"{d}[{f.name}bar{idx}, mu] {d}[{f.name}{idx}, mu] "
                       f"- {f.mass_sym}^2 {f.name}bar{idx} {f.name}{idx}")
    # "+" ends a line, never starts one: Get reads a line that completes an
    # expression as the whole statement, and the next "+ ..." is lost.
    for w in charged_vectors:
        kin.append(_charged_vector_kinetic(w))
        lines.append(f"Fmn{w.name}[mu_, nu_] := DC[{w.name}[nu], mu] - DC[{w.name}[mu], nu];")
        lines.append(f"Fmn{w.name}bar[mu_, nu_] := DC[{w.name}bar[nu], mu] - DC[{w.name}bar[mu], nu];")
    lines.append("LKin := " + " +\n        ".join(f"({k})" for k in kin) + ";")

    terms, written = [], []
    for raw in spec.get("interactions") or []:
        t, hc, tnotes = _normalise(str(raw), fields, has_qcd or gauge == "sm")
        notes += tnotes
        written.append(t + (" + h.c." if hc else ""))
        terms.append(f"({t}) + HC[{t}]" if hc else f"({t})")
    for w in charged_vectors:
        if w.goldstone is None:
            continue
        mix = f"(-I) ee {_num(w.charge)} {w.mass_sym} A[mu] {w.name}bar[mu] {w.goldstone}"
        written.append(mix + " + h.c.")
        terms.append(f"({mix}) + HC[{mix}]")
        for raw in spec.get("interactions") or []:
            yuk, note = _goldstone_yukawa(str(raw), w, fields)
            if note:
                notes.append(note)
            if yuk:
                t, hc, tnotes = _normalise(yuk, fields, has_qcd)
                notes += tnotes
                written.append(t + (" + h.c." if hc else ""))
                terms.append(f"({t}) + HC[{t}]" if hc else f"({t})")
    lines.append("LInt := " + (" +\n        ".join(terms) if terms else "0") + ";")
    lines.append("LToy := LKin + LInt;")
    text = "\n".join(lines) + "\n"
    return {"fr": text, "load_sm": gauge == "sm",
            "lagrangian": "LSM + LToy" if gauge == "sm" else "LToy",
            "particle_names": {k: list(v) for k, v in particle_names.items()},
            "photon": "a" if gauge in ("qed", "qed+qcd", "sm") else None,
            "gluon": "g" if gauge in ("qcd", "qed+qcd", "sm") else None,
            "interactions": written, "complex_parameters": complex_params,
            "charges": {f.name: f.charge for f in fields.values() if isinstance(f.charge, str)},
            "massive_vectors": [f.name for f in fields.values() if f.vector],
            "notes": notes}


def _charged_vector_kinetic(w: "_Field") -> str:
    """-1/2 |D_mu W_nu - D_nu W_mu|^2 + M^2 |W|^2 - i kappa e Q F^{mu nu} W*_mu W_nu:
    kappa = 1 makes the A W W* vertex Yang-Mills."""
    n, q = w.name, _num(w.charge)
    return (f"-1/2 Fmn{n}bar[mu, nu] Fmn{n}[mu, nu] + {w.mass_sym}^2 {n}bar[mu] {n}[mu] "
            f"- ({_num(w.kappa) if not isinstance(w.kappa, str) else w.kappa}) I ee {q} FS[A, mu, nu] "
            f"{n}bar[mu] {n}[nu]")


_CHIRAL = re.compile(r"^\(\s*(?:(?P<l>[^()]+?)\s+PL)?\s*\+?\s*(?:(?P<r>[^()]+?)\s+PR)?\s*\)$")


def _goldstone_yukawa(raw: str, w: "_Field", fields: Dict[str, "_Field"]) -> Tuple[Optional[str], Optional[str]]:
    """The would-be Goldstone's coupling for a term
    W[mu] Fbar.Ga[mu].(gL PL + gR PR).f + h.c.: (i/M_W) phi Fbar[(gR m_f - gL M_F) PL
    + (gL m_f - gR M_F) PR].f + h.c. ([Lavoura] hep-ph/0302221 eq. 49)."""
    if not re.search(rf"(?<![\w$]){w.name}(bar)?\[", raw):
        return None, None
    m = re.fullmatch(rf"\s*{w.name}\[(\w+)\]\s+(\w+)bar\.Ga\[\1\]\.(\(.*\))\.(\w+)\s*\+\s*h\.c\.\s*", raw)
    ch = _CHIRAL.match(m.group(3).strip()) if m else None
    big, small = (fields.get(m.group(2)), fields.get(m.group(4))) if m else (None, None)
    if not (ch and (ch.group("l") or ch.group("r")) and big and small and big.fermion and small.fermion):
        return None, (f"{w.name}: no Goldstone coupling generated for '{raw}' (the form "
                      f"'{w.name}[mu] Fbar.Ga[mu].(gL PL + gR PR).f + h.c.' gets one): write it")
    gl, gr = (f"({ch.group(k).strip()})" if ch.group(k) else "0" for k in ("l", "r"))
    mF, mf = big.mass_sym, small.mass_sym
    return (f"I/{w.mass_sym} {w.goldstone} {big.name}bar.(({gr} {mf} - {gl} {mF}) PL + ({gl} {mf} - {gr} {mF}) PR)"
            f".{small.name} + h.c."), None


def _sm_hypercharges(fields: Dict[str, "_Field"], in_doublet) -> list:
    """Under gauge 'sm' a field couples to the photon and the Z only through
    SM.fr's covariant derivative, which reads the hypercharge Y (Q = T3 + Y):
    a charged singlet written without Y has no photon vertex at all, and
    FeynRules says nothing. Every field here other than a doublet and its
    components is an SU(2) singlet (T3 = 0), so Y = Q: defaulted, with a
    note; a Y that contradicts Q is refused."""
    notes = []
    for f in fields.values():
        if f.doublet is not None or f.name in in_doublet or f.real:
            continue
        if f.hypercharge is None:
            if f.charge:
                f.hypercharge = f.charge
                notes.append(f"{f.name}: no hypercharge given; as an SU(2) singlet (T3 = 0) it gets "
                             f"Y = Q = {_num(f.charge)}, which gives its photon and Z couplings. An "
                             "SU(2) doublet is declared with 'doublet' and its own hypercharge")
            continue
        try:
            y = Fraction(str(f.hypercharge))
        except (ValueError, ZeroDivisionError):
            raise LagrangianSpecError(f"{f.name}: hypercharge {f.hypercharge!r} is not a number") from None
        if y != f.charge:
            raise LagrangianSpecError(
                f"{f.name}: hypercharge {_num(y)} with charge {_num(f.charge)} is ambiguous for an SU(2) "
                "singlet, which has Q = T3 + Y with T3 = 0, so Y = Q. Give Y = Q (or leave it out), or "
                "declare an SU(2) doublet with 'doublet' if the field belongs to one")
        f.hypercharge = y
    return notes


def apply_lagrangian_spec(tool, spec, base_directory: str, stem: str) -> Optional[str]:
    """For a tool given lagrangian_spec instead of a .fr: write the .fr and set the
    tool's model_path, lagrangian and load_sm. Returns an error text or None."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as exc:
            return f"lagrangian_spec is not JSON: {exc}"
    try:
        out = lagrangian_to_feynrules(spec)
    except LagrangianSpecError as exc:
        return str(exc)
    path = os.path.join(base_directory, f"{spec.get('name') or stem}.fr")
    with open(path, "w") as fh:
        fh.write(out["fr"])
    tool.model_path, tool.lagrangian, tool.load_sm = path, out["lagrangian"], out["load_sm"]
    if (out["massive_vectors"] and hasattr(tool, "feynman_gauge")
            and "feynman_gauge" not in getattr(tool, "model_fields_set", set())):
        tool.feynman_gauge = False
    return None


# ── the tool ─────────────────────────────────────────────────────────────


class LagrangianToFeynRules(BaseTool):
    """
    Write a FeynRules .fr from a stated Lagrangian: the new fields, their
    couplings and the interaction terms, without FeynRules syntax. The
    generated file goes to WriteFeynArtsModel (one-loop pipeline) or
    FeynRulesToUFO (UFO, MaRTIn) with the load_sm and lagrangian this tool
    returns.

    gauge: "qed" (standalone, with its own photon 'a' and coupling e),
    "qcd" (standalone SU(3), its own gluon 'g', coupling gs, and ghost),
    "qed+qcd" (both), "none" (no gauge group), or "sm" (an add-on to
    FeynRules' SM.fr: W, Z, photon, gluon, SM fermions as SM.fr has them).
    Covariant derivatives are FeynRules': D = d - i e Q A - i gs T^a G^a.

    fields: [{"name", "spin": 0 | "1/2" | 1, "self_conjugate" (real scalar),
      "charge" (e.g. "2/3", or symbolic: "QF", "QF + QS" -- each symbol an
      external parameter, valued from parameters or 1, kept in the vertices;
      gauge qed or qed+qcd; such a field is named X and X~), "colour": 1 | 3 | 8 (8: the adjoint, needs
      gauge qcd, qed+qcd or sm), "mass" (symbol, default M<name>; 0 for a massless fermion or scalar),
      "mass_value", "hypercharge" (gauge 'sm' only)}]. With gauge 'qed' a
      triplet's colour only counts (no gluon). Under gauge 'sm' the
      photon and Z couplings come from the hypercharge Y (Q = T3 + Y): a
      charged field that is not in a doublet is an SU(2) singlet, Y = Q, and
      Y defaults to Q (said in "notes"); a Y that contradicts Q is refused.
      A gauge 'sm' SU(2) doublet:
      {"name": "Phi2", "doublet": ["Hc", "(H0 + I A0)/Sqrt[2]"], "hypercharge": "1/2"}
      in terms of declared physical fields (their masses are put in directly).
      A spin-1 field is a real, neutral massive vector (Proca: -1/4 V_{mu nu}^2
      + M^2 V^2/2); its interactions carry its Lorentz index, e.g.
      "Vx[mu] FLbar.Ga[mu].(gL PL + gR PR).f + h.c.", "gS Sz Vx[mu] Vx[mu]".
      With a "charge" it is a charged massive vector W (gauge qed or qed+qcd):
      -1/2 |D_mu W_nu - D_nu W_mu|^2 + M^2 |W|^2 - i kappa e Q F^{mu nu} W*_mu W_nu,
      where "kappa" (a number or a parameter name, default 1) is the magnetic
      coupling and kappa = 1 makes the A W W* vertex Yang-Mills. "goldstone":
      "Gp" adds its would-be Goldstone (a complex scalar with W's charge and
      mass), the mixing -i e Q M_W A^mu (W*_mu Gp - W_mu Gp*), and, for each
      interaction "W[mu] Fbar.Ga[mu].(gL PL + gR PR).f + h.c.", the Goldstone's
      Yukawa (i/M_W) Gp Fbar[(gR m_f - gL M_F) P_L + (gL m_f - gR M_F) P_R] f + h.c.
      ([Lavoura] hep-ph/0302221 eq. 49; other forms get a note to write it):
      with these, loops of W and Gp are the 't Hooft-Feynman-gauge ones
      where no ghost couples (a photon on the W and Goldstone lines; not
      S -> V V through W, whose ghosts need the full gauge sector, e.g. the
      SM). The FeynArts model of a spec with a vector is built in unitary
      gauge (feynman_gauge=false: no ghosts are generated); OneLoopAmplitude's
      propagator for a massive vector is -i g/(k^2 - M^2), the 't Hooft-Feynman one.
    parameters: {"y": 0.8, "mu": 300, "lR": [0.16, 0.12], ...} -- every
      coupling the terms use. A complex coupling is [re, im] (or "0.16+0.12j"):
      it is a complex FeynRules parameter (lR, built from external lRre and
      lRim), "+ h.c." conjugates it, and results hold lR and conjugate(lR) --
      give it a complex value at evaluation ([re, im] in points).
    interactions: Lagrangian terms, FeynRules notation with conveniences:
      fermion bilinears Fbar.F, Fbar.Ga[5].F (g5 accepted), Fbar.(cL PL + cR PR).G
      (PL, PR = P_L, P_R); a complex scalar's conjugate Xbar (X^dag accepted);
      "+ h.c." at the end adds the hermitian conjugate. Colour is tied for you:
      Sqbar Sq -> Sqbar[cc] Sq[cc]; a bilinear with a coloured fermion is
      rewritten with explicit spinor indices (FeynRules drops a dot chain
      whose fermion carries a written colour index) -- write
      "-Sc Tqbar.(lL PL + lR PR).mu + h.c." (Sc a triplet, Tq a triplet);
      an octet Chi with a triplet pair gets T^a_ij,
      "-Phibar Chibar.(aL PL + aR PR).bq + h.c." -> Phibar[i] Chibar^a T^a_ij bq[j].
      Or write every index yourself:
      "Sc[cc] Tqbar[sp1, cc] (lL ProjM[sp1, sp2] + lR ProjP[sp1, sp2]) mu[sp2]",
      "T[a, i, j]" for T^a_ij. Kinetic and mass terms, and every gauge
      coupling, are generated: do not write them.
      Levi-Civita: Eps[mu, nu, rho, sig] has eps^{0123} = +1 (Tr[g^mu g^nu
      g^rho g^sig g5] = -4 I eps^{mu nu rho sig}), e.g. S F Ftilde as
      "-gT/8 Sz Eps[mu, nu, rho, sig] FS[A, mu, nu] FS[A, rho, sig]". FeynRules
      and the UFO have eps^{0123} = -1, so the .fr carries -Eps[...] and the
      UFO (MadGraph) describes the operator as stated; WriteFeynArtsModel
      converts back for FeynCalc. A .fr written by hand is in FeynRules'
      convention.

    Example (S -> gamma gamma through a coloured fermion and a charged scalar):
      {"name": "SAA", "gauge": "qed",
       "fields": [{"name": "Sz", "spin": 0, "self_conjugate": true, "mass_value": 250},
                  {"name": "Fq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass_value": 150},
                  {"name": "ph", "spin": 0, "charge": 1, "mass_value": 200}],
       "parameters": {"y": 0.8, "muS": 300},
       "interactions": ["-y Sz Fqbar.Fq", "-muS Sz phbar ph"]}

    Output: {"status", "fr_path", "load_sm", "lagrangian", "particle_names"
    (per field: particle, antiparticle -- use these in processes), "photon",
    "gluon", "interactions" (each term as written to the .fr), "notes"
    (defaults applied, colour contractions), "complex_parameters", "next":
    the WriteFeynArtsModel / FeynRulesToUFO arguments, "charges" (the
    symbolic ones, per field), "fr" (the text)}.
    """

    spec: Union[Dict[str, Any], str] = RuntimeField(description="Model spec: name, gauge, fields, parameters, interactions")
    output_path: Optional[str] = RuntimeField(default=None, description=".fr path; default <name>.fr")

    base_directory: str = StateField(description="Working directory")

    def _run(self) -> str:
        from .feynarts_model import fr_syntax_problems
        spec = self.spec
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except json.JSONDecodeError as exc:
                return self.format_error(error="Invalid Input", reason=f"spec is not JSON: {exc}")
        try:
            out = lagrangian_to_feynrules(spec)
        except LagrangianSpecError as exc:
            return self.format_error(error="Invalid Model Spec", reason=str(exc))
        problems = fr_syntax_problems(out["fr"], out["load_sm"])
        if problems:
            return self.format_error(error="Invalid Model Spec", reason="; ".join(problems))
        name = str(spec.get("name", "ToyModel"))
        path = self.output_path or f"{name}.fr"
        path = path if os.path.isabs(path) else os.path.join(self.base_directory, path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            fh.write(out["fr"])
        nxt = {"model_path": path, "lagrangian": out["lagrangian"], "load_sm": out["load_sm"]}
        fa = dict(nxt, name=name, **({"feynman_gauge": False} if out["massive_vectors"] else {}))
        return json.dumps({"status": "ok", "fr_path": path, "load_sm": out["load_sm"],
                           "lagrangian": out["lagrangian"], "particle_names": out["particle_names"],
                           "photon": out["photon"], "gluon": out["gluon"],
                           "interactions": out["interactions"],
                           **({"complex_parameters": out["complex_parameters"]} if out["complex_parameters"] else {}),
                           **({"charges": out["charges"]} if out["charges"] else {}),
                           **({"notes": out["notes"]} if out["notes"] else {}),
                           "next": {"WriteFeynArtsModel": fa,
                                    "FeynRulesToUFO": dict(nxt, output_dir=f"{name}_UFO")},
                           "fr": out["fr"]}, indent=2)
