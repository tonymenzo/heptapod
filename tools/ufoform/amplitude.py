"""
# amplitude.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Tree-level squared amplitudes: UFO diagrams -> FORM programs.

For diagrams M_1..M_N of a process, the result is

    sum over all spins, polarisations and colors of |M_1 + ... + M_N|^2
        = sum_{i,j} delta_i delta_j  C_ij  L_i conj(L_j)

where each diagram is split into COMPONENTS i, one per choice of color
structure at each of its vertices (most vertices have one; the four-gluon
vertex has three), C_i is the component's color tensor and L_i its
Lorentz part. Two FORM programs compute it:

  COLOR. C_ij = sum over colors of C_i conj(C_j), for every pair, reduced
  by the algebra of tools.algebra.color on bare color tensors.

  LORENTZ. sum_ij delta_i delta_j C_ij L_i conj(L_j), each product written
  out explicitly -- open fermion chains closed into traces through spin
  sums, vector indices joined through polarisation sums -- then traced in
  four dimensions and contracted.

Keeping them apart is not an optimisation detail. Reducing color on the
full product multiplies every Lorentz term by every term of the color
expansion (each f^abc becomes two traces, each Fierz step doubles), and
g g > g g did not finish in minutes; separated, it takes seconds.

FERMION CHAINS follow a fermion FLOW (Denner, Eck, Hahn, Kueblbeck 1992),
not fermion number, which is what admits Majorana fermions and
fermion-number-violating vertices; with fermion number conserved it reduces
to the usual Dirac rules. Each vertex has a native flow read from its UFO
spinor indices (out through the row leg, in through the column leg); a
chain meeting it the other way uses Gamma^c = C Gamma^T C^-1. Chains are
written from row end to column end, external spinors fixed by their place
on the flow, propagators i (k-slash + m) / (k^2 - m^2) with k along the
flow. In the conjugate amplitude a chain runs backwards with every vertex
replaced by gamma^0 Gamma^dagger gamma^0: gamma matrices in reverse order,
gamma_5 -> -gamma_5, P_L <-> P_R, i -> -i, couplings conjugated.
The package README records every rule and where it is checked.

CLOSING TRACES. A chain of M_d ending at external x is joined to the
conjugate chain of M_d' through the spin sum at x -- u u-bar = p-slash + m
or v v-bar = p-slash - m by x's place on the flow -- and so on until the
loop closes. Diagrams whose chains pair the externals differently (s- and
t-channel Bhabha) share a single trace in their interference term. Where
the two diagrams' flows disagree (Majorana fermions), a chain is reversed,
u-bar_a Gamma v_b = -u-bar_b Gamma^c v_a, so they meet.

FERMION SIGN. Each diagram carries the parity of the order in which its
chains list the external fermions (row, column, row, column, ...)
relative to sorted order. Relative signs between diagrams are what that
parity fixes; the overall sign of |M|^2 is irrelevant.

POLARISATION SUMS. Massive vectors: -g + k k / M^2. Massless vectors: the
physical (axial-gauge) sum -g + (k n + n k)/(k.n) - n^2 k k/(k.n)^2 with n
another external momentum, preferring a massless one -- except the FIRST
massless vector, which takes -g. That is exact: -g differs from the
physical sum by terms proportional to k, which vanish by the Ward identity
k.M = 0 once every OTHER external gauge boson is physically polarised.
Using -g on two gluons at once is what goes wrong (it needs ghosts), so
it is used on one.

PROPAGATORS. Den(q2, M, W) = 1 / (q2 - M^2 + i M W) and DenC its complex
conjugate, with q2 the line's virtuality in external dot products. A line
with no width uses Den in both amplitudes. Unitary gauge: massive vector
-i (g - k k / M^2) Den; Feynman gauge -i g Den, plus Goldstones i Den.
Massless vectors -i g Den in either gauge; at tree level no ghosts.

SCOPE. Tree level; spin 0, 1/2 (Dirac and Majorana) and 1; color singlets,
triplets and octets. Refused, with a reason, rather than approximated:
vertices with four fermions, spin-2 and spin-3/2, color sextets and
epsilon tensors, and Lorentz Epsilon or Sigma.
"""

import itertools
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tools.algebra.color import REDUCTION as COLOR_REDUCTION

from .diagrams import Current, Diagram, DiagramGenerator, External, describe, parse_process
from .model import Model, Particle, Vertex
from .tensor import TensorTerm


#: UFO Lorentz objects that carry spinor indices (the last two arguments).
_SPINOR_OBJECTS = ("Gamma", "Gamma5", "ProjM", "ProjP", "Identity", "Sigma")


class AmplitudeError(ValueError):
    """The process cannot be built faithfully; the message says why."""


# ---------------------------------------------------------------------------
# Momenta
# ---------------------------------------------------------------------------

Momentum = Dict[int, int]          # external label -> coefficient (physical p_k)


def _mom_add(a: Momentum, b: Momentum, sign: int = 1) -> Momentum:
    out = dict(a)
    for k, c in b.items():
        out[k] = out.get(k, 0) + sign * c
    return {k: c for k, c in out.items() if c}


def _mom_neg(a: Momentum) -> Momentum:
    return {k: -c for k, c in a.items()}


def _vec(k: int) -> str:
    return f"p{k}"


def _mom_terms(m: Momentum, fmt) -> str:
    """Sum over a momentum's components, each formatted by ``fmt(vector)``."""
    if not m:
        return "0"
    parts = []
    for k in sorted(m):
        c = m[k]
        piece = fmt(_vec(k))
        parts.append(f"{'+' if c > 0 else '-'}{abs(c) if abs(c) != 1 else ''}{'*' if abs(c) != 1 else ''}{piece}")
    text = "".join(parts)
    return f"({text[1:] if text.startswith('+') else text})"


def _mom_square(m: Momentum) -> str:
    """k^2 for k = sum c_i p_i, as FORM dot products."""
    terms = []
    keys = sorted(m)
    for i, a in enumerate(keys):
        for b in keys[i:]:
            c = m[a] * m[b] * (1 if a == b else 2)
            terms.append(f"{'+' if c > 0 else '-'}{abs(c)}*{_vec(a)}.{_vec(b)}")
    text = "".join(terms) or "0"
    return f"({text[1:] if text.startswith('+') else text})"


# ---------------------------------------------------------------------------
# Chain elements
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChainTerm:
    """scalar x (product of Dirac objects), with the scalar's conjugate.

    Tokens: ("g", index), ("slash", momentum text), ("g5",), ("PL",), ("PR",).
    """
    scalar: str
    scalar_conj: str
    tokens: Tuple[Tuple[str, ...], ...] = ()

    def form(self, line: int, conj: bool) -> str:
        tokens = list(reversed(self.tokens)) if conj else list(self.tokens)
        sign = 1
        parts = []
        for tok in tokens:
            kind = tok[0]
            if kind == "g":
                parts.append(f"g_({line},{tok[1]})")
            elif kind == "slash":
                parts.append(tok[1].replace("@L", str(line)))
            elif kind == "g5":
                parts.append(f"g5_({line})")
                if conj:
                    sign = -sign
            elif kind in ("PL", "PR"):
                if conj:
                    kind = "PR" if kind == "PL" else "PL"
                parts.append(f"(g{'7' if kind == 'PL' else '6'}_({line})/2)")
        scalar = self.scalar_conj if conj else self.scalar
        body = "*".join([f"({scalar})"] + parts)
        return f"(-{body})" if sign < 0 else body


Element = List[ChainTerm]


def _element_form(element: Element, line: int, conj: bool) -> str:
    return "(" + " + ".join(t.form(line, conj) for t in element) + ")"


def _c_transform(tokens: Tuple[Tuple[str, ...], ...]) -> Tuple[int, Tuple[Tuple[str, ...], ...]]:
    """C Gamma^T C^-1 of a product of Dirac objects: (sign, tokens).

    C (A B)^T C^-1 = (C B^T C^-1)(C A^T C^-1), and with C = i gamma^2
    gamma^0: C gamma^mu^T C^-1 = -gamma^mu, C gamma_5^T C^-1 = gamma_5, so
    P_L and P_R are unchanged. A slashed momentum is a gamma matrix.
    """
    sign = 1
    for tok in tokens:
        if tok[0] in ("g", "slash"):
            sign = -sign
    return sign, tuple(reversed(tokens))


def _c_element(element: Element) -> Element:
    """Gamma^c = C Gamma^T C^-1 of a chain element, term by term."""
    out = []
    for t in element:
        sign, tokens = _c_transform(t.tokens)
        if sign < 0:
            out.append(ChainTerm(f"-({t.scalar})", f"-({t.scalar_conj})", tokens))
        else:
            out.append(ChainTerm(t.scalar, t.scalar_conj, tokens))
    return out


@dataclass
class Chain:
    row_ext: int
    col_ext: int
    elements: List[Element]




@dataclass
class Component:
    """One color choice of one diagram, in one copy (tag "a" for M, "b" for
    conj(M))."""
    diagram: int
    color: str                          # color tensor, FORM, this copy's names
    color_conj: str                     # its complex conjugate
    chains: List[Chain]
    scalar: str                         # bosonic vertices and propagators
    vector_index: Dict[int, str]        # external vector label -> its index
    sequence: List[int]                 # fermion labels in chain order


@dataclass
class AmplitudeResult:
    msq: str                            # Mathematica syntax
    diagrams: int
    components: int
    color_program: Optional[str]
    lorentz_program: str
    descriptions: List[str]


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

@dataclass
class _Inst:
    """A vertex in a diagram, with what each of its legs attaches to."""
    id: int
    vertex: Vertex
    attach: List[Tuple[str, int]]       # ("ext", label) | ("int", line id)


@dataclass
class _Line:
    id: int
    particle: str                       # as emitted by the child toward the parent
    child: int                          # instance ids
    child_pos: int
    parent: int
    parent_pos: int
    mask: int


@dataclass
class _VertexOption:
    """One color structure of a vertex, with the Lorentz terms it multiplies."""
    color: str
    color_conj: str
    element: Element


class SquaredAmplitude:
    """The spin-, polarisation- and color-summed |M|^2 of one process.

    Args:
        model: The loaded model.
        process: "e+ e- > mu+ mu-".
        exclude: Particles forbidden on internal lines.
        nc: Number of colors substituted at the end, or None to keep NC.
        mandelstam: For 2 -> 2 and 1 -> 2, rewrite dot products in s, t, u
            (or in masses, for a decay).
        max_orders, minimal_weighted: Diagram selection by coupling order;
            see :class:`DiagramGenerator`.
        metric_shortcut: Use -g for the first massless vector (exact when the
            amplitude is gauge invariant; see the module docstring). False
            uses the physical sum for every massless vector.
        ward_probe: External label of a massless vector whose polarisation
            sum is replaced by k^mu k^nu, every other massless vector taking
            the physical sum. The result is |k.M|^2, which vanishes for a
            gauge-invariant amplitude; see tools.ufoform.gauge.
    """

    def __init__(self, model: Model, process: str, exclude: Sequence[str] = (),
                 nc: Optional[int] = 3, mandelstam: bool = True,
                 max_orders: Optional[Dict[str, int]] = None,
                 minimal_weighted: bool = False,
                 metric_shortcut: bool = True,
                 ward_probe: Optional[int] = None):
        self.model = model
        self.process = process
        self.externals: List[External] = parse_process(process, model)
        self.n = len(self.externals)
        self.nc = nc
        self.mandelstam = mandelstam

        for e in self.externals:
            p = model.particle(e.particle)
            if p.spin not in (1, 2, 3):
                raise AmplitudeError(f"{p.name} has spin (2s+1) = {p.spin}; supported are 0, 1/2 and 1")

        self.diagrams: List[Diagram] = DiagramGenerator(
            model, self.externals, exclude, max_orders, minimal_weighted).diagrams()
        if not self.diagrams:
            raise AmplitudeError(f"No tree-level diagrams for {process} in this model")

        self._lorentz_indices: Set[str] = set()
        self._color_indices: Dict[str, str] = {}      # name -> "F" | "A"
        self._orientation_cache: Dict[str, Tuple[int, int]] = {}
        massless = [e.label for e in self.externals
                    if self._particle(e.outgoing_name).is_vector
                    and not self._particle(e.outgoing_name).mass]
        if ward_probe is not None and ward_probe not in massless:
            raise AmplitudeError(f"ward_probe {ward_probe} is not an external massless vector")
        self._ward_probe = ward_probe
        use_metric = metric_shortcut and ward_probe is None
        self._metric_gauge_boson = massless[0] if (massless and use_metric) else None

    # -- small helpers ------------------------------------------------------

    def _ext(self, label: int) -> External:
        return self.externals[label - 1]

    def _particle(self, name: str) -> Particle:
        return self.model.particles[name]

    def _q(self, label: int) -> Momentum:
        """Outgoing-convention momentum of external ``label``."""
        return {label: -1 if self._ext(label).incoming else 1}

    def _mass(self, p: Particle) -> Optional[str]:
        return self.model.form_symbol[p.mass] if p.mass else None

    def _width(self, p: Particle) -> Optional[str]:
        return self.model.form_symbol[p.width] if p.width else None

    def _den(self, mom: Momentum, p: Particle) -> Tuple[str, str]:
        """Den and its conjugate for a line of ``p`` carrying ``mom``."""
        m, w = self._mass(p) or "0", self._width(p)
        q2 = _mom_square(mom)
        if w is None:
            d = f"Den({q2},{m},0)"
            return d, d
        return f"Den({q2},{m},{w})", f"DenC({q2},{m},{w})"

    # -- flattening ---------------------------------------------------------

    def _flatten(self, diagram: Diagram) -> Tuple[List[_Inst], List[_Line]]:
        insts: List[_Inst] = []
        lines: List[_Line] = []

        def visit(c: Current) -> int:
            v = self.model.vertices[c.vertex]
            inst = _Inst(len(insts), v, [("", 0)] * len(v.legs))
            insts.append(inst)
            for pos, child in c.children:
                if child.is_leaf:
                    inst.attach[pos] = ("ext", child.leaf)
                else:
                    cid = visit(child)
                    line = _Line(len(lines), self.model.vertices[child.vertex].legs[child.out_pos],
                                 cid, child.out_pos, inst.id, pos, child.mask)
                    lines.append(line)
                    insts[cid].attach[child.out_pos] = ("int", line.id)
                    inst.attach[pos] = ("int", line.id)
            return inst.id

        top = visit(diagram.top)
        insts[top].attach[diagram.top.out_pos] = ("ext", diagram.last)
        return insts, lines

    def _incoming(self, inst: _Inst, pos: int, lines: List[_Line]) -> Momentum:
        """Momentum flowing INTO ``inst`` along leg ``pos``."""
        kind, ref = inst.attach[pos]
        if kind == "ext":
            return _mom_neg(self._q(ref))
        line = lines[ref]
        q: Momentum = {}
        for e in self.externals:
            if line.mask & (1 << (e.label - 1)):
                q = _mom_add(q, self._q(e.label))
        # The child side's externals carry q out, so q flows into the child.
        return q if line.child == inst.id else _mom_neg(q)

    # -- names --------------------------------------------------------------

    def _lorentz(self, name: str) -> str:
        self._lorentz_indices.add(name)
        return name

    def _color(self, name: str, rep: str) -> str:
        if self._color_indices.setdefault(name, rep) != rep:
            raise AmplitudeError(f"internal error: color index {name} used in two representations")
        return name

    def _leg_lorentz(self, tag: str, inst: _Inst, pos: int) -> str:
        return self._lorentz(f"l{tag}{inst.id}x{pos + 1}")

    def _leg_color(self, tag: str, inst: _Inst, pos: int) -> Tuple[str, str]:
        p = self._particle(inst.vertex.legs[pos])
        if abs(p.color) not in (3, 8):
            raise AmplitudeError(f"{p.name} has color {p.color}; supported are 1, 3 and 8")
        rep = "A" if abs(p.color) == 8 else "F"
        kind, ref = inst.attach[pos]
        # Line ids restart in every diagram, and one id can be a gluon line in
        # one diagram and a quark line in the next. Every index is declared
        # once, with one dimension, so a name shared across representations
        # silently gives one of them the wrong dimension; the representation
        # is part of the name. (Without it, u u~ > g g g comes out 20% off.)
        name = f"ce{ref}" if kind == "ext" else f"c{tag}{rep}n{ref}"
        return self._color(name, rep), rep

    # -- vertices -----------------------------------------------------------

    def _fermion_legs(self, inst: _Inst) -> List[int]:
        return [p for p, l in enumerate(inst.vertex.legs) if self._particle(l).is_fermion]

    @staticmethod
    def _spinor_ends(term: TensorTerm) -> Optional[Tuple[int, int]]:
        """(first, last) leg of a Lorentz term's spinor chain, 1-based: the
        leg carrying the chain's row index and the one carrying its column
        index. None for a term without spinor objects."""
        rows, cols = [], []
        for f in term.factors:
            if f.name in _SPINOR_OBJECTS:
                rows.append(f.args[-2])
                cols.append(f.args[-1])
        if not rows:
            return None
        start = [r for r in rows if r > 0 and r not in cols]
        end = [c for c in cols if c > 0 and c not in rows]
        if len(start) != 1 or len(end) != 1:
            return None
        return start[0], end[0]

    def _native_orientation(self, v: Vertex) -> Tuple[int, int]:
        """A fermion vertex's own flow, as (exit leg, entry leg), 0-based.

        Read from the UFO's spinor indices, not from particle names: the
        Lorentz structure is a matrix element (Gamma)_{row,col}, the flow
        leaves through the row leg and enters through the column leg. For
        a Dirac vertex that conserves fermion number this is the leg named
        by the particle and the one named by the antiparticle; for a
        leptoquark's [u, e-, S1~] (ProjM(2,1)) or a Majorana vertex there
        is no such rule, and the indices are the only statement of it.
        The first term with a spinor chain fixes it; other terms written
        the other way round are converted with C (see _lorentz_term).
        """
        if v.name in self._orientation_cache:
            return self._orientation_cache[v.name]
        fermions = [i for i, l in enumerate(v.legs) if self._particle(l).is_fermion]
        if len(fermions) != 2:
            raise AmplitudeError(f"Vertex {v.legs} has {len(fermions)} fermions; "
                                 f"only two-fermion vertices are supported")
        for vt in v.terms:
            lorentz = self.model.lorentz.get(vt.lorentz)
            for term in (lorentz.terms or ()) if lorentz else ():
                ends = self._spinor_ends(term)
                if ends:
                    orientation = (ends[0] - 1, ends[1] - 1)
                    if sorted(orientation) != sorted(fermions):
                        raise AmplitudeError(f"Vertex {v.legs}: spinor chain does not "
                                             f"join its two fermion legs")
                    self._orientation_cache[v.name] = orientation
                    return orientation
        raise AmplitudeError(f"Vertex {v.legs} has fermions but no spinor structure")

    def _vertex_options(self, tag: str, inst: _Inst, lines: List[_Line]) -> List[_VertexOption]:
        """A vertex as one option per color structure, in its native flow."""
        v = inst.vertex
        row_leg = col_leg = None
        if self._fermion_legs(inst):
            row_leg, col_leg = self._native_orientation(v)

        by_color: Dict[Tuple[TensorTerm, ...], Element] = {}
        for vt in v.terms:
            if vt.color is None:
                raise AmplitudeError(f"Vertex {v.legs}: color structure not understood")
            lorentz = self.model.lorentz.get(vt.lorentz)
            if lorentz is None or lorentz.terms is None:
                raise AmplitudeError(f"Vertex {v.legs}: Lorentz structure {vt.lorentz} not understood")
            coupling = self.model.couplings_form[vt.coupling]
            element = by_color.setdefault(vt.color, [])
            for lterm in lorentz.terms:
                scal, tokens = self._lorentz_term(tag, inst, lterm, lines, row_leg, col_leg, vt.lorentz)
                element.append(ChainTerm(
                    scalar=f"{lterm.coeff.to_form()}*{coupling.form}*{scal}",
                    scalar_conj=f"{lterm.coeff.conjugate().to_form()}*{coupling.conj}*{scal}",
                    tokens=tokens,
                ))

        options = []
        for color, element in by_color.items():
            texts, conj_texts = [], []
            for cterm in color:
                c, cc = self._color_text(tag, inst, cterm)
                texts.append(f"{cterm.coeff.to_form()}*{c}")
                conj_texts.append(f"{cterm.coeff.conjugate().to_form()}*{cc}")
            options.append(_VertexOption("(" + "+".join(texts) + ")",
                                         "(" + "+".join(conj_texts) + ")", element))
        return options

    def _color_text(self, tag: str, inst: _Inst, term: TensorTerm) -> Tuple[str, str]:
        parts, parts_conj = [], []

        def idx(a: int, rep: str) -> str:
            if a > 0:
                name, leg_rep = self._leg_color(tag, inst, a - 1)
                if leg_rep != rep:
                    raise AmplitudeError(
                        f"Vertex {inst.vertex.legs}: color index {a} used as "
                        f"{'adjoint' if rep == 'A' else 'fundamental'} on a "
                        f"{'octet' if leg_rep == 'A' else 'triplet'} leg")
                return name
            return self._color(f"c{tag}{rep}{inst.id}m{-a}", rep)

        for f in term.factors:
            if f.name == "T" and len(f.args) == 3:
                a, i, j = idx(f.args[0], "A"), idx(f.args[1], "F"), idx(f.args[2], "F")
                parts.append(f"T({a},{i},{j})")
                parts_conj.append(f"T({a},{j},{i})")
            elif f.name in ("f", "d") and len(f.args) == 3:
                args = ",".join(idx(x, "A") for x in f.args)
                fn = "ff" if f.name == "f" else "dd"
                parts.append(f"{fn}({args})")
                parts_conj.append(f"{fn}({args})")
            elif f.name == "Identity" and len(f.args) == 2:
                leg = next((x for x in f.args if x > 0), None)
                p = self._particle(inst.vertex.legs[leg - 1]) if leg else None
                rep = "A" if p is not None and abs(p.color) == 8 else "F"
                text = f"d_({idx(f.args[0], rep)},{idx(f.args[1], rep)})"
                parts.append(text)
                parts_conj.append(text)
            else:
                raise AmplitudeError(
                    f"Vertex {inst.vertex.legs}: color object {f.name}{f.args} "
                    f"is not supported (only T, f, d and Identity)")
        if not parts:
            return "1", "1"
        return "*".join(parts), "*".join(parts_conj)

    def _lorentz_term(self, tag, inst, term: TensorTerm, lines, row_leg, col_leg, lname):
        """The scalar part of one Lorentz term, and its ordered Dirac tokens.

        The scalar part (metrics, momenta) is real, so it is its own
        conjugate.
        """
        v = inst.vertex
        scalars: List[str] = []
        spinor: List[Tuple[str, Tuple[int, ...]]] = []

        def lidx(a: int) -> str:
            if a > 0:
                if not self._particle(v.legs[a - 1]).is_vector:
                    raise AmplitudeError(f"{lname}: Lorentz index on non-vector leg {a} of {v.legs}")
                return self._leg_lorentz(tag, inst, a - 1)
            return self._lorentz(f"l{tag}{inst.id}m{-a}")

        for f in term.factors:
            if f.name == "Metric":
                scalars.append(f"d_({lidx(f.args[0])},{lidx(f.args[1])})")
            elif f.name == "P":
                # Outgoing along the leg, like the leg names (see model.py).
                mom = _mom_neg(self._incoming(inst, f.args[1] - 1, lines))
                mu = lidx(f.args[0])
                scalars.append(_mom_terms(mom, lambda vec: f"{vec}({mu})"))
            elif f.name in _SPINOR_OBJECTS:
                spinor.append((f.name, f.args))
            elif f.name == "Epsilon":
                # FORM's e_ is the epsilon its gamma_5 traces produce, i times
                # the Minkowski tensor up to the sign of eps^{0123}: e_ e_
                # contracts to +det(d_), the Minkowski product to -det(g). A
                # vertex's real Minkowski epsilon is therefore i_*e_, in the
                # amplitude and its conjugate alike, and each pair in |M|^2
                # comes out right whichever sign is meant. That sign matters
                # only against a gamma_5 trace, refused in lorentz_program.
                self._vertex_epsilon = True
                scalars.append("i_*e_(" + ",".join(lidx(a) for a in f.args) + ")")
            else:
                raise AmplitudeError(f"{lname}: Lorentz object {f.name} is not supported")

        tokens: List[Tuple[str, ...]] = []
        sign = 1
        if spinor:
            if row_leg is None:
                raise AmplitudeError(f"{lname}: spinor objects on a vertex without fermions")
            ends = self._spinor_ends(term)
            if ends == (row_leg + 1, col_leg + 1):
                reverse = False
            elif ends == (col_leg + 1, row_leg + 1):
                # Written for the opposite flow: (Gamma)_{col,row} is
                # (Gamma^T)_{row,col}, and in the flow formalism the
                # transposed term is C Gamma^T C^-1 (Denner et al. 1992).
                reverse = True
            else:
                raise AmplitudeError(f"{lname}: spinor chain does not join legs "
                                     f"{row_leg + 1} and {col_leg + 1} of {v.legs}")
            by_row = {}
            for name, args in spinor:
                row, col = args[-2], args[-1]
                if row in by_row:
                    raise AmplitudeError(f"{lname}: spinor index {row} used twice as a row")
                by_row[row] = (name, args, col)
            cur, last = ends
            used = 0
            while cur != last:
                if cur not in by_row:
                    raise AmplitudeError(f"{lname}: spinor chain broken at index {cur}")
                name, args, col = by_row[cur]
                used += 1
                if name == "Gamma":
                    tokens.append(("g", lidx(args[0])))
                elif name == "Gamma5":
                    tokens.append(("g5",))
                    self._chiral = True
                elif name == "ProjM":
                    tokens.append(("PL",))
                    self._chiral = True
                elif name == "ProjP":
                    tokens.append(("PR",))
                    self._chiral = True
                elif name == "Sigma":
                    raise AmplitudeError(f"{lname}: Sigma is not supported yet")
                cur = col
            if used != len(spinor):
                raise AmplitudeError(f"{lname}: spinor objects outside the chain")
            if reverse:
                sign, reversed_tokens = _c_transform(tuple(tokens))
                tokens = list(reversed_tokens)
        text = "*".join(scalars) if scalars else "1"
        return (text if sign > 0 else f"(-1)*{text}"), tuple(tokens)

    # -- one diagram --------------------------------------------------------

    def _components(self, index: int, tag: str) -> List[Component]:
        d = self.diagrams[index]
        insts, lines = self._flatten(d)
        conj = tag == "b"
        options = {i.id: self._vertex_options(tag, i, lines) for i in insts}

        # Boson propagators: the same for every color choice.
        props: List[str] = []
        for line in lines:
            p = self._particle(line.particle)
            if p.is_fermion:
                continue
            mom = self._incoming(insts[line.child], line.child_pos, lines)
            den, denc = self._den(mom, p)
            den = denc if conj else den
            i_ = "(-i_)" if conj else "i_"
            if p.is_scalar:
                props.append(f"{i_}*{den}")
            elif p.is_vector:
                a = self._leg_lorentz(tag, insts[line.child], line.child_pos)
                b = self._leg_lorentz(tag, insts[line.parent], line.parent_pos)
                m = self._mass(p)
                if m and self.model.gauge == "unitary":
                    kk = _mom_terms(mom, lambda vec: f"{vec}({a})") + "*" + \
                        _mom_terms(mom, lambda vec: f"{vec}({b})")
                    props.append(f"(-{i_})*(d_({a},{b})-{kk}*{m}^-2)*{den}")
                else:
                    props.append(f"(-{i_})*d_({a},{b})*{den}")
            else:
                raise AmplitudeError(f"Internal {p.name} has unsupported spin")

        # Fermion chains. Each is walked from the external chosen as its row
        # end (where the flow exits) to its column end (where it enters);
        # see _orient. A vertex met against its native flow is used as
        # Gamma^c = C Gamma^T C^-1.
        ext_vertex = {}
        for inst in insts:
            for pos, (kind, ref) in enumerate(inst.attach):
                if kind == "ext":
                    ext_vertex[ref] = (inst, pos)
        structure: List[Tuple[int, int, List[Tuple[str, object, bool]]]] = []
        sequence: List[int] = []
        visited: Set[int] = set()
        for e in self.externals:
            if not self._particle(e.outgoing_name).is_fermion or e.label in visited:
                continue
            row, col, items = self._orient(e.label, insts, lines, ext_vertex)
            visited |= {row, col}
            structure.append((row, col, items))
            sequence += [row, col]

        vector_index = {}
        for e in self.externals:
            p = self._particle(e.outgoing_name)
            if p.is_vector:
                inst, pos = ext_vertex[e.label]
                vector_index[e.label] = self._leg_lorentz(tag, inst, pos)
            if abs(p.color) in (3, 8):
                self._color(f"ce{e.label}", "A" if abs(p.color) == 8 else "F")

        bosonic = [i.id for i in insts if not self._fermion_legs(i)]
        ids = [i.id for i in insts]
        components = []
        for choice in itertools.product(*(range(len(options[i])) for i in ids)):
            pick = dict(zip(ids, choice))
            chosen = {i: options[i][pick[i]] for i in ids}
            color = "*".join(chosen[i].color for i in ids)
            color_conj = "*".join(chosen[i].color_conj for i in ids)
            scal = [_element_form(chosen[i].element, 0, conj) for i in bosonic] + props
            chains = [Chain(row, col, [
                (_c_element(chosen[ref].element) if against else chosen[ref].element)
                if kind == "v" else ref
                for kind, ref, against in items])
                for row, col, items in structure]
            components.append(Component(index, color, color_conj, chains,
                                        "*".join(scal) if scal else "1",
                                        vector_index, sequence))
        return components

    def _walk(self, label: int, insts: List[_Inst], lines: List[_Line], ext_vertex):
        """Follow the fermion chain from external ``label`` to its other end.

        Returns (other end, items, vertices met with their native flow,
        vertices met against it). Items are ("v", inst id, against native)
        and ("p", propagator element, False), in order from ``label``.
        The flow runs toward ``label``, so a propagator's momentum k is the
        one flowing into the vertex nearer ``label``.
        """
        inst, pos = ext_vertex[label]
        items: List[Tuple[str, object, bool]] = []
        native = against = 0
        while True:
            exit_leg, entry_leg = self._native_orientation(inst.vertex)
            if pos == exit_leg:
                leave, rev = entry_leg, False
                native += 1
            else:
                leave, rev = exit_leg, True
                against += 1
            items.append(("v", inst.id, rev))
            kind, ref = inst.attach[leave]
            if kind == "ext":
                return ref, items, native, against
            # i (k-slash + m) Den with k along the flow -- the same form for
            # a Dirac line traversed against its fermion number and for a
            # Majorana line, since C S(p)^T C^-1 = S(-p).
            line = lines[ref]
            fp = self._particle(line.particle)
            k = self._incoming(inst, leave, lines)
            den, denc = self._den(k, fp)
            slash = _mom_terms(k, lambda vec: f"g_(@L,{vec})")
            prop: Element = [ChainTerm(f"i_*{den}", f"(-i_)*{denc}", (("slash", slash),))]
            m = self._mass(fp)
            if m:
                prop.append(ChainTerm(f"i_*{m}*{den}", f"(-i_)*{m}*{denc}"))
            items.append(("p", prop, False))
            nxt = (line.parent, line.parent_pos) if line.child == inst.id \
                else (line.child, line.child_pos)
            inst, pos = insts[nxt[0]], nxt[1]

    def _orient(self, label: int, insts, lines, ext_vertex):
        """(row end, column end, items) for the chain through ``label``.

        Either orientation is correct (Denner et al.); the one meeting more
        vertices in their native flow is taken, and on a tie the lower
        label is the row end. For a fermion-number-conserving Dirac chain
        every vertex is then native.
        """
        other, items, native, against = self._walk(label, insts, lines, ext_vertex)
        if native > against or (native == against and label < other):
            return label, other, items
        _, items, _, _ = self._walk(other, insts, lines, ext_vertex)
        return other, label, items

    # -- pairs --------------------------------------------------------------

    def _projector(self, label: int, role: str) -> Element:
        """The spin sum at an external fermion, by its place on the flow.

        Spinors (Denner et al.): at the row end (flow exits) an outgoing
        particle is u-bar(p), an incoming one v-bar(p); at the column end
        (flow enters) an incoming particle is u(p), an outgoing one v(p).
        Particle or antiparticle, Dirac or Majorana, does not enter. So the
        sum is u u-bar = p-slash + m for row-outgoing and column-incoming,
        and v v-bar = p-slash - m for row-incoming and column-outgoing.
        """
        e = self._ext(label)
        m = self._mass(self._particle(e.particle))
        terms = [ChainTerm("1", "1", (("slash", f"g_(@L,{_vec(label)})"),))]
        if m:
            sign = "" if (role == "row") != e.incoming else "-"
            terms.append(ChainTerm(f"{sign}{m}", f"{sign}{m}"))
        return terms

    def _polarisation_sum(self, label: int, a: str, b: str) -> str:
        p = self._particle(self._ext(label).particle)
        k = _vec(label)
        if label == self._ward_probe:
            return f"({k}({a})*{k}({b}))"
        m = self._mass(p)
        if m:
            return f"(-d_({a},{b})+{k}({a})*{k}({b})*{m}^-2)"
        if label == self._metric_gauge_boson:
            return f"(-d_({a},{b}))"
        others = [e for e in self.externals if e.label != label]
        massless = [e for e in others if not self._particle(e.particle).mass]
        ref = _vec((massless or others)[0].label)
        return (f"(-d_({a},{b})+({k}({a})*{ref}({b})+{ref}({a})*{k}({b}))*{k}.{ref}^-1"
                f"-{ref}.{ref}*{k}({a})*{k}({b})*{k}.{ref}^-2)")

    @staticmethod
    def _parity(seq: List[int]) -> int:
        sign = 1
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[i] > seq[j]:
                    sign = -sign
        return sign

    @staticmethod
    def _reversed(chain: Chain) -> Chain:
        """The same chain read the other way: u-bar_a Gamma v_b =
        -u-bar_b Gamma^c v_a. The sign is applied by the caller."""
        return Chain(chain.col_ext, chain.row_ext,
                     [_c_element(el) for el in reversed(chain.elements)])

    def _lorentz_pair(self, A: Component, B: Component) -> Tuple[str, int, int]:
        """L_A conj(L_B) with traces closed; returns (text, traces, sign).

        A loop alternates chains of A and conjugated chains of B, joined at
        each external by its spin sum, which needs the external at the same
        place on the flow (both row ends or both column ends) in A and B.
        With fermion number conserved the orientations always line up. With
        Majorana fermions or fermion-number-violating vertices two diagrams
        can pair the externals differently, and a chain is reversed to make
        them meet; each reversal contributes -1 (the identity above). A
        union of two perfect matchings is a set of even cycles, so this
        always succeeds.
        """
        factors = [A.scalar, B.scalar]
        a_by_ext = {x: i for i, c in enumerate(A.chains) for x in (c.row_ext, c.col_ext)}
        b_by_ext = {x: i for i, c in enumerate(B.chains) for x in (c.row_ext, c.col_ext)}
        used: Set[int] = set()
        line, sign = 0, 1
        for start_index, start in enumerate(A.chains):
            if start_index in used:
                continue
            line += 1
            parts: List[str] = []
            chain, index = start, start_index
            while True:
                used.add(index)
                parts += [_element_form(el, line, False) for el in chain.elements]
                parts.append(_element_form(self._projector(chain.col_ext, "col"), line, False))
                back = B.chains[b_by_ext[chain.col_ext]]
                if back.col_ext != chain.col_ext:
                    back, sign = self._reversed(back), -sign
                parts += [_element_form(el, line, True) for el in reversed(back.elements)]
                parts.append(_element_form(self._projector(back.row_ext, "row"), line, False))
                index = a_by_ext[back.row_ext]
                if index == start_index:
                    if back.row_ext != start.row_ext:
                        raise AmplitudeError("internal error: a fermion loop did not close")
                    break
                chain = A.chains[index]
                if chain.row_ext != back.row_ext:
                    chain, sign = self._reversed(chain), -sign
            # The closed line times its identity, gi_(line): FORM's trace acts only on
            # terms holding a gamma matrix of the line, so a term with none (the m^2 of
            # two spin sums joined by a scalar vertex) would otherwise miss its factor 4.
            factors.append("*".join([f"gi_({line})"] + parts).replace("@L", str(line)))
        for label, ia in A.vector_index.items():
            factors.append(self._polarisation_sum(label, ia, B.vector_index[label]))
        return "*".join(f for f in factors if f != "1") or "1", line, sign

    # -- programs -----------------------------------------------------------

    def _color_header(self) -> List[str]:
        fund = sorted(n for n, r in self._color_indices.items() if r == "F")
        adj = sorted(n for n, r in self._color_indices.items() if r == "A")
        lines = [
            "Off statistics;",
            "Symbols NC, NA, TF, n;",
            # Scratch dummies from the trace rewrite take the default dimension.
            "Dimension NC;",
            "Index jx1=NC, jx2=NC, jx3=NC;",
            "Index wa=NA, wb=NA, wc=NA, wi=NC, wj=NC, wk=NC, wl=NC;",
        ]
        if fund:
            lines.append("Index " + ", ".join(f"{x}=NC" for x in fund) + ";")
        if adj:
            lines.append("Index " + ", ".join(f"{x}=NA" for x in adj) + ";")
        lines.append("CFunctions T, ff, dd;")
        return lines

    def color_program(self, keys: List[Tuple[str, str]]) -> str:
        """FORM computing sum over colors of C_i conj(C_j) for each key."""
        lines = self._color_header() + [""]
        for n, (c, cc) in enumerate(keys):
            lines.append(f"Local CF{n} = {c}*{cc};")
        lines += ["", COLOR_REDUCTION.rstrip(), ".sort", "id NA = NC^2-1;", "id TF = 1/2;"]
        if self.nc:
            lines.append(f"id NC^n? = {int(self.nc)}^n;")
        lines += [".sort", "Format 255;"]
        lines += [f'#write "SYMBOLIC_RESULT[cf{n}]: %E", CF{n}' for n in range(len(keys))]
        lines += ['#write "STATUS: complete"', ".end", ""]
        return "\n".join(lines)

    def kinematics(self) -> Dict[str, str]:
        """Dot-product substitutions: on-shell, and Mandelstam where it applies."""
        subs: Dict[str, str] = {}
        msq = {}
        for e in self.externals:
            m = self._mass(self._particle(e.particle))
            msq[e.label] = f"{m}^2" if m else "0"
            subs[f"p{e.label}.p{e.label}"] = msq[e.label]
        if not self.mandelstam:
            return subs
        inc = [e.label for e in self.externals if e.incoming]
        out = [e.label for e in self.externals if not e.incoming]
        if len(inc) == 2 and len(out) == 2:
            (a, b), (c, d) = inc, out
            subs.update({
                f"p{a}.p{b}": f"(s-{msq[a]}-{msq[b]})/2",
                f"p{c}.p{d}": f"(s-{msq[c]}-{msq[d]})/2",
                f"p{a}.p{c}": f"({msq[a]}+{msq[c]}-t)/2",
                f"p{b}.p{d}": f"({msq[b]}+{msq[d]}-t)/2",
                f"p{a}.p{d}": f"({msq[a]}+{msq[d]}-u)/2",
                f"p{b}.p{c}": f"({msq[b]}+{msq[c]}-u)/2",
            })
        elif len(inc) == 1 and len(out) == 2:
            a, (b, c) = inc[0], out
            subs.update({
                f"p{a}.p{b}": f"({msq[a]}+{msq[b]}-{msq[c]})/2",
                f"p{a}.p{c}": f"({msq[a]}+{msq[c]}-{msq[b]})/2",
                f"p{b}.p{c}": f"({msq[a]}-{msq[b]}-{msq[c]})/2",
            })
        return subs

    def lorentz_program(self, terms: List[str], max_line: int) -> str:
        """FORM computing the color-weighted Lorentz sum."""
        if getattr(self, "_vertex_epsilon", False) and getattr(self, "_chiral", False):
            raise AmplitudeError(
                "a vertex here contains a Levi-Civita tensor (a coupling to F F-dual) and "
                "the process has chiral fermion couplings; their interference depends on "
                "the sign convention of epsilon^{0123}, which this tool does not pin yet, so "
                "it is left out rather than risk a wrong sign.")
        model = self.model
        symbols = set(model.form_symbol.values()) | set(model.form_conj_symbol.values()) \
            | set(model.sqrt_symbols.values()) | set(model.opaque_values) \
            | {"NC", "I", "pi", "s", "t", "u"}
        vectors = [_vec(e.label) for e in self.externals]
        lines = [
            "Off statistics;",
            "Symbols " + ", ".join(sorted(symbols)) + ";",
        ]
        if self._lorentz_indices:
            lines.append("Index " + ", ".join(f"{x}=4" for x in sorted(self._lorentz_indices)) + ";")
        lines += [
            "Vectors " + ", ".join(vectors + ["zzp", "zzq"]) + ";",
            "CFunctions Den, DenC, SP(symmetric);",
            "",
            "Local M2 =",
            "\n".join(f"  {t}" for t in terms) + ";",
            "",
        ]
        lines += [f"trace4,{k};" for k in range(1, max_line + 1)]
        lines += ["contract;", ".sort"]
        # A Levi-Civita tensor left by a gamma_5 trace has only external
        # momenta in it, and FORM does not know they are conserved. Removing
        # the last momentum in those terms (and only those, so Den and the
        # Mandelstam forms are untouched) makes every epsilon of four
        # dependent momenta vanish by multilinearity: all of them for
        # 2 -> 2 and decays. What survives for five or more particles is a
        # genuine epsilon of independent momenta.
        last = self.externals[-1]
        conservation = "+".join(_vec(e.label) for e in self.externals if e.incoming)
        conservation += "".join(f"-{_vec(e.label)}" for e in self.externals
                                if not e.incoming and e.label != last.label)
        lines += ["if ( count(e_,1) );", f"  id {_vec(last.label)} = {conservation};",
                  "endif;", ".sort"]
        subs = self.kinematics()
        # Inverse powers (from polarisation sums) first, while they are still
        # dot products; then the substitutions themselves, also inside Den.
        for lhs, rhs in subs.items():
            inv = _monomial_inverse(rhs)
            if inv:
                lines.append(f"id {lhs}^-1 = {inv};")
        for lhs, rhs in subs.items():
            lines.append(f"id {lhs} = {rhs};")
        lines.append("argument Den, DenC;")
        for lhs, rhs in subs.items():
            lines.append(f"  id {lhs} = {rhs};")
        lines.append("endargument;")
        for arg, sym in model.sqrt_symbols.items():
            lines += [f"repeat id {sym}^2 = {arg};", f"repeat id {sym}^-2 = 1/({arg});"]
        lines += [
            ".sort",
            "id zzp?.zzq? = SP(zzp,zzq);",
            # Inverse powers, from polarisation sums the Mandelstam forms
            # could not absorb (any process but 2 -> 2), need their own rule:
            # the one above matches positive powers only.
            "id 1/zzp?.zzq? = 1/SP(zzp,zzq);",
            "argument Den, DenC;",
            "  id zzp?.zzq? = SP(zzp,zzq);",
            "endargument;",
            "id i_ = I;",
            ".sort",
            "Format Mathematica;",
            "Format 255;",
            '#write "SYMBOLIC_RESULT[msq]: %E", M2',
            '#write "STATUS: complete"',
            ".end",
            "",
        ]
        return "\n".join(lines)

    def compute(self, runner, workdir: str, stem: str = "msq") -> AmplitudeResult:
        """Run both programs. ``runner`` is a tools.form FormRunner."""
        comps_a = [c for i in range(len(self.diagrams)) for c in self._components(i, "a")]
        comps_b = [c for i in range(len(self.diagrams)) for c in self._components(i, "b")]

        colored = any(c.color.strip("()1*") for c in comps_a)
        keys: Dict[Tuple[str, str], int] = {}
        pairs = []
        for A in comps_a:
            for B in comps_b:
                key = (A.color, B.color_conj)
                if colored and key not in keys:
                    keys[key] = len(keys)
                pairs.append((A, B, key))

        color_program = None
        values: Dict[Tuple[str, str], str] = {}
        if colored:
            key_list = sorted(keys, key=keys.get)
            color_program = self.color_program(key_list)
            res = runner.run_code(color_program, save_path=os.path.join(workdir, f"{stem}_color.frm"))
            if not res.success:
                msg = res.errors[0]["message"] if res.errors else res.stderr or res.stdout[-500:]
                raise AmplitudeError(f"FORM color program failed: {msg}")
            sym = res.parsed_results["symbolic"]
            values = {k: sym[f"cf{n}"].replace(" ", "") for k, n in keys.items()}

        terms, max_line = [], 0
        for A, B, key in pairs:
            cf = values.get(key, "1") if colored else "1"
            if cf == "0":
                continue
            body, lines, reversal_sign = self._lorentz_pair(A, B)
            max_line = max(max_line, lines)
            sign = self._parity(A.sequence) * self._parity(B.sequence) * reversal_sign
            terms.append(f"{'-' if sign < 0 else '+'}({cf})*({body})")
        if not terms:
            terms = ["0"]

        lorentz_program = self.lorentz_program(terms, max_line)
        res = runner.run_code(lorentz_program, save_path=os.path.join(workdir, f"{stem}_lorentz.frm"))
        if not res.success:
            msg = res.errors[0]["message"] if res.errors else res.stderr or res.stdout[-500:]
            raise AmplitudeError(f"FORM Lorentz program failed: {msg}")
        return AmplitudeResult(
            # FORM's Levi-Civita, under its FeynCalc-style name.
            msq=re.sub(r"\be_\[", "Eps[", res.parsed_results["symbolic"]["msq"]),
            diagrams=len(self.diagrams),
            components=len(comps_a),
            color_program=os.path.join(workdir, f"{stem}_color.frm") if colored else None,
            lorentz_program=os.path.join(workdir, f"{stem}_lorentz.frm"),
            descriptions=[describe(d, self.model, self.externals) for d in self.diagrams],
        )


def _monomial_inverse(rhs: str) -> Optional[str]:
    """The inverse of a kinematic substitution, when it has one in FORM.

    ``(s-0-0)/2`` is s/2, whose inverse 2*s^-1 FORM can write; ``(s-MZ^2-0)/2``
    is a sum, whose inverse it cannot, so None. Only the shapes
    :meth:`SquaredAmplitude.kinematics` produces are recognised.
    """
    m = re.fullmatch(r"\((.*)\)/2", rhs.replace(" ", ""))
    if not m:
        return None
    terms = [t for t in re.findall(r"[+-]?[^+-]+", m.group(1)) if t.lstrip("+-") != "0"]
    if len(terms) != 1:
        return None
    term = terms[0]
    sign = "-" if term.startswith("-") else ""
    name = term.lstrip("+-")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", name):
        return None
    return f"{sign}2*{name}^-1"
