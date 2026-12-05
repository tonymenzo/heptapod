"""
# four_fermion.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Four-fermion vertices as two bilinears joined by an auxiliary contact line.

QGRAF cannot generate a local four-fermion vertex. MaRTIn's manual
(arXiv:2401.04033, app. B) writes an operator (psibar_1 G psi_2)(psibar_3
G' psi_4) as two fermion-bilinear vertices, each with an auxiliary field,
and an auxiliary "propagator" that is a contact: a metric d_(nu1,nu2)
joining the two bilinears' Lorentz indices, or 1, and no denominator.
QGRAF then generates every way of attaching the operator, Fierz-ordered
fermion signs included.

This module does that decomposition for a UFO vertex. Each Lorentz term
of the vertex is split into its two spinor chains; each colour term is
rewritten in the basis of the chains,

    S = delta(chain A) delta(chain B),   O = T^a(chain A) T^a(chain B),

using SU(N) completeness for colour that crosses the chains,

    delta_{iA jB} delta_{iB jA}     = 2 O + S/N,
    T^a_{iA jB} T^a_{iB jA}         = (1/2 - 1/(2N^2)) S - O/N,

(i the leg in the 3, j the leg in the 3-bar, as the UFO's T(a,i,j)).
Terms with the same pair of chains and colour class are summed into one
"atom"; every atom gets its own auxiliary field pair, so that QGRAF can
join a bilinear only to its own partner.

THE COEFFICIENT

A UFO four-fermion term is MadGraph's: i x S x C x (Gamma x Gamma') for
its own pairing of legs into chains, with no Fermi sign -- the event
generator supplies that from the pairing. C is the Lagrangian
coefficient and S the number of permutations of identical legs that
leave the pairing unchanged. FeynRules writes C (cbar G s)(dbar G u) as
[s~, c, u~, d] with chains (2 -> 1)(4 -> 3) and coupling i C, and
C (dbar G s)(dbar G s) as [s~, d, s~, d] with both pairings, (2 -> 1)
(4 -> 3) and (2 -> 3)(4 -> 1), each with 2 i C.

The auxiliary line is the Lagrangian term itself, and QGRAF supplies the
permutations and their signs. So for a vertex with identical fermions
one pairing per orbit of those permutations is kept, divided by S, and
the others are checked to be its images; a vertex whose terms are not
so related is refused rather than guessed at. The overall sign is
checked by physics: the tree-level W exchange, expanded at low momentum,
equals the operator it matches onto with the SM's own sign
(tests/test_four_fermion.py).

REFUSED

Chains that join two particles or two antiparticles (charge conjugation),
more than one Lorentz index shared between the chains (tensor operators,
sigma x sigma: one auxiliary line carries one index), momenta, Sigma and
Epsilon, colour objects other than Identity and T.
"""

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from tools.ufoform.tensor import Coefficient, Factor, TensorTerm

_SPINOR = ("Gamma", "Gamma5", "ProjM", "ProjP", "Identity", "Sigma")


class FourFermionError(ValueError):
    """A four-fermion vertex this decomposition cannot express."""


@dataclass(frozen=True)
class Chain:
    """A spinor chain from its row leg to its column leg (1-based UFO legs).
    tokens: ("g", "S") a gamma matrix with the index shared with the other
    chain, ("g", k) one with this chain's k-th summed index, ("G5",),
    ("PL",), ("PR",)."""
    row: int
    col: int
    tokens: Tuple[Tuple, ...]

    def relabel(self, perm: Dict[int, int]) -> "Chain":
        return Chain(perm[self.row], perm[self.col], self.tokens)


#: A weight: (coupling, power of 1/nc) -> exact complex coefficient.
Weight = Dict[Tuple[str, int], Coefficient]


@dataclass
class Atom:
    """One auxiliary line: chain A x chain B, colour class, weight."""
    a: Chain
    b: Chain
    shared: int                 # Lorentz indices the chains share: 0 or 1
    colour: str                 # "1" (no colour), "S" or "O"
    weight: Weight

    def key(self):
        return (self.a, self.b, self.shared, self.colour)


def _add(w: Weight, coupling: str, nc_power: int, c: Coefficient) -> None:
    k = (coupling, nc_power)
    old = w.get(k, Coefficient())
    new = Coefficient(old.re + c.re, old.im + c.im)
    if new.is_zero():
        w.pop(k, None)
    else:
        w[k] = new


def _scale(c: Coefficient, q: Fraction) -> Coefficient:
    return Coefficient(c.re * q, c.im * q)


# -- Lorentz ---------------------------------------------------------------

def chains_of(term: TensorTerm, legs: Sequence[str]) -> Tuple[Chain, Chain, int]:
    """The two spinor chains of a four-fermion Lorentz term, in order of
    their row legs, and the number of Lorentz indices they share."""
    factors = list(term.factors)
    # Contract metrics between summed indices into the indices themselves.
    rename: Dict[int, int] = {}
    rest = []
    for f in factors:
        if f.name == "Metric":
            a, b = f.args
            if a > 0 or b > 0:
                raise FourFermionError(f"{legs}: a metric with a leg index in a four-fermion term")
            rename[b] = a
        elif f.name == "P":
            raise FourFermionError(f"{legs}: momentum-dependent four-fermion vertices are not supported")
        elif f.name in _SPINOR:
            rest.append(f)
        else:
            raise FourFermionError(f"{legs}: Lorentz object {f.name} in a four-fermion term")

    def lor(i: int) -> int:
        while i in rename:
            i = rename[i]
        return i

    by_row = {f.args[-2]: f for f in rest}
    cols = {f.args[-1] for f in rest}
    starts = sorted(r for r in by_row if r > 0 and r not in cols)
    if len(starts) != 2:
        raise FourFermionError(f"{legs}: a four-fermion term without two spinor chains")
    walked = []
    for start in starts:
        cur, objs = start, []
        while True:
            f = by_row.get(cur)
            if f is None:
                raise FourFermionError(f"{legs}: spinor chain broken at {cur}")
            objs.append(f)
            cur = f.args[-1]
            if cur > 0:
                break
        walked.append((start, cur, objs))
    if sum(len(o) for _, _, o in walked) != len(rest):
        raise FourFermionError(f"{legs}: spinor objects outside the two chains")

    indices = []
    for _, _, objs in walked:
        ix = []
        for f in objs:
            if f.name == "Sigma":
                raise FourFermionError(f"{legs}: Sigma in a four-fermion term (tensor operators "
                                       f"need two indices on the auxiliary line)")
            if f.name == "Gamma":
                ix.append(lor(f.args[0]))
        indices.append(ix)
    shared = sorted(set(indices[0]) & set(indices[1]))
    if len(shared) > 1:
        raise FourFermionError(f"{legs}: the two chains share {len(shared)} Lorentz indices; "
                               f"one auxiliary line carries one (tensor operators are not supported)")
    for k, ix in enumerate(indices):
        for i in set(ix):
            if i not in shared and ix.count(i) != 2:
                raise FourFermionError(f"{legs}: Lorentz index {i} is not contracted")

    chains = []
    for (row, col, objs), ix in zip(walked, indices):
        local: Dict[int, int] = {}
        tokens = []
        for f in objs:
            if f.name == "Gamma":
                i = lor(f.args[0])
                if i in shared:
                    tokens.append(("g", "S"))
                else:
                    tokens.append(("g", local.setdefault(i, len(local) + 1)))
            elif f.name == "Gamma5":
                tokens.append(("G5",))
            elif f.name == "ProjM":
                tokens.append(("PL",))
            elif f.name == "ProjP":
                tokens.append(("PR",))
            # Identity: the unit matrix
        chains.append(Chain(row, col, tuple(tokens)))
    return chains[0], chains[1], len(shared)


# -- colour ------------------------------------------------------------------

def colour_classes(term: TensorTerm, a: Chain, b: Chain,
                   colour_of: Callable[[int], int]) -> List[Tuple[str, int, Fraction]]:
    """A colour term as [(class, power of 1/nc, coefficient)] in the basis
    S, O of chains a and b ("1" when neither chain is coloured)."""
    def ends(ch: Chain):
        cr, cc = colour_of(ch.row), colour_of(ch.col)
        if cr == 1 and cc == 1:
            return None
        if {cr, cc} != {3, -3}:
            raise FourFermionError(f"chain {ch.row}->{ch.col}: colours {cr}, {cc} are not a "
                                   f"triplet and an anti-triplet")
        return (ch.row, ch.col) if cr == 3 else (ch.col, ch.row)     # (i: 3, j: 3-bar)

    ea, eb = ends(a), ends(b)
    deltas, ts = [], []
    for f in term.factors:
        if f.name == "Identity" and len(f.args) == 2:
            deltas.append(frozenset(f.args))
        elif f.name == "T" and len(f.args) == 3:
            ts.append(f.args)
        else:
            raise FourFermionError(f"colour object {f.name}{f.args} in a four-fermion term")

    if ea is None and eb is None:
        if deltas or ts:
            raise FourFermionError("colour structure on colourless chains")
        return [("1", 0, Fraction(1))]
    if ea is None or eb is None:
        (i, j) = ea or eb
        if ts or deltas != [frozenset((i, j))]:
            raise FourFermionError("a coloured chain against a colourless one must be a delta")
        return [("S", 0, Fraction(1))]

    (ia, ja), (ib, jb) = ea, eb
    direct = {frozenset((ia, ja)), frozenset((ib, jb))}
    crossed = {frozenset((ia, jb)), frozenset((ib, ja))}
    if len(deltas) == 2 and not ts:
        if set(deltas) == direct:
            return [("S", 0, Fraction(1))]
        if set(deltas) == crossed:
            return [("O", 0, Fraction(2)), ("S", 1, Fraction(1))]
    if len(ts) == 2 and not deltas:
        (x, i1, j1), (y, i2, j2) = ts
        if x == y and x < 0:
            pairs = {(i1, j1), (i2, j2)}
            if pairs == {(ia, ja), (ib, jb)}:
                return [("O", 0, Fraction(1))]
            if pairs == {(ia, jb), (ib, ja)}:
                return [("S", 0, Fraction(1, 2)), ("S", 2, Fraction(-1, 2)), ("O", 1, Fraction(-1))]
    raise FourFermionError(f"colour structure {[(f.name, f.args) for f in term.factors]} is not "
                           f"a product of deltas or of generators over the two chains")


# -- the vertex ----------------------------------------------------------------

def _symmetries(legs: Sequence[str]) -> List[Dict[int, int]]:
    """Permutations of identical legs, as {leg: leg} (1-based)."""
    return [{i + 1: p[i] + 1 for i in range(len(legs))}
            for p in itertools.permutations(range(len(legs)))
            if all(legs[i] == legs[p[i]] for i in range(len(legs)))]


def _pairing(atom: Atom):
    return frozenset({(atom.a.row, atom.a.col), (atom.b.row, atom.b.col)})


def _relabel(atom: Atom, perm: Dict[int, int]) -> Atom:
    a, b = atom.a.relabel(perm), atom.b.relabel(perm)
    if (b.row, b.col) < (a.row, a.col):
        a, b = b, a
    return Atom(a, b, atom.shared, atom.colour, dict(atom.weight))


def decompose(legs: Sequence[str], terms, lorentz_terms: Callable[[str], Sequence[TensorTerm]],
              colour_of: Callable[[int], int], is_anti: Callable[[int], bool]) -> List[Atom]:
    """The atoms of a four-fermion UFO vertex, one per auxiliary line.

    Args:
        legs: the vertex's particles (UFO, outgoing).
        terms: its VertexTerms (coupling, colour terms, Lorentz name).
        lorentz_terms: Lorentz name -> its expanded TensorTerms.
        colour_of: 1-based leg -> colour representation (1, 3, -3, 8).
        is_anti: 1-based leg -> whether the leg is an antiparticle.
    """
    merged: Dict = {}
    order: List = []
    for t in terms:
        for lt in lorentz_terms(t.lorentz):
            a, b, shared = chains_of(lt, legs)
            for ch in (a, b):
                if is_anti(ch.row) == is_anti(ch.col):
                    raise FourFermionError(
                        f"{list(legs)}: chain {ch.row}->{ch.col} joins two "
                        f"{'antiparticles' if is_anti(ch.row) else 'particles'}; MaRTIn's "
                        f"fermion lines would need charge conjugation")
            for ct in (t.color or (TensorTerm(Coefficient(Fraction(1)), ()),)):
                for cls, power, q in colour_classes(ct, a, b, colour_of):
                    key = (a, b, shared, cls)
                    if key not in merged:
                        merged[key] = Atom(a, b, shared, cls, {})
                        order.append(key)
                    _add(merged[key].weight, t.coupling, power,
                         _scale(lt.coeff * ct.coeff, q))
    atoms = [merged[k] for k in order if merged[k].weight]

    syms = _symmetries(legs)
    if len(syms) == 1:
        return atoms
    # Identical fermions: keep one pairing per orbit, divided by its
    # stabiliser; the others must be its images (unsigned: MadGraph's
    # convention, see the module docstring).
    by_pairing: Dict = {}
    for at in atoms:
        by_pairing.setdefault(_pairing(at), []).append(at)
    kept, done = [], set()
    for pairing in sorted(by_pairing, key=lambda p: sorted(p)):
        if pairing in done:
            continue
        stab = 0
        for perm in syms:
            image = frozenset({(perm[r], perm[c]) for r, c in pairing})
            if image == pairing:
                stab += 1
            done.add(image)
            expected = {x.key(): x.weight for x in (_relabel(at, perm)
                                                    for at in by_pairing[pairing])}
            found = {x.key(): x.weight for x in by_pairing.get(image, [])}
            if expected != found:
                raise FourFermionError(
                    f"{list(legs)}: the terms for leg pairing {sorted(image)} are not the "
                    f"images of those for {sorted(pairing)}; refusing to guess "
                    f"the Lagrangian of a vertex with identical fermions")
        for at in by_pairing[pairing]:
            kept.append(Atom(at.a, at.b, at.shared, at.colour,
                             {k: _scale(c, Fraction(1, stab)) for k, c in at.weight.items()}))
    return kept


def weight_form(weight: Weight, symbol: Dict[str, str]) -> str:
    """A weight in FORM: sum of coefficient * coupling * nc^-power."""
    parts = []
    for (coupling, power), c in sorted(weight.items()):
        nc = f"*nc^-{power}" if power else ""
        parts.append(f"{c.to_form()}*{symbol[coupling]}{nc}")
    return "+".join(parts)


def dirac_form(chain: Chain, line: str, shared_index: str, dummies: Sequence[str]) -> str:
    """A chain's Dirac string on FORM spin line `line`."""
    out = []
    for tok in chain.tokens:
        if tok[0] == "g":
            idx = shared_index if tok[1] == "S" else dummies[tok[1] - 1]
            out.append(f"g_({line},{idx})")
        elif tok[0] == "G5":
            out.append(f"G5{line}")
        else:
            out.append(f"{tok[0]}{line}")
    return "*".join(out) if out else f"gi_({line})"
