"""
# decays.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Tree-level two-body decay tables from a UFO, and checks against the
widths FeynRules wrote into the model.

CHANNELS. A two-body decay of P at tree level is a single vertex. With
every leg outgoing (the UFO convention), P decaying is anti(P) leaving the
vertex, so the channels are the three-point vertices containing anti(P),
less that leg -- kept when the parent is heavier than the pair. Each
channel then goes through SquaredAmplitude like any other process, so
every vertex carrying that final state is included, with its couplings and
color from the model.

WIDTH. Gamma = |p| / (8 pi M^2) <|M|^2>, with the summed |M|^2 averaged
over the parent's spin and color states and divided by 2 for identical
daughters (rates.decay_width). The closed form is returned too, as
Mathematica text: sqrt(lambda(M^2, m1^2, m2^2)) / (16 pi M^3) times the
averaged |M|^2, in the model's parameters.

THE FEYNRULES CROSS-CHECK. A FeynRules UFO carries decays.py: FeynRules'
own analytic partial widths, derived from the same Lagrangian. Agreement
checks that FeynRules computed and exported them correctly, and that this
translator reads the vertices the way FeynRules wrote them. It does NOT
check the Lagrangian itself -- both sides start from the same vertices; an
independent closed form or a paper's result is needed for that.

HADRONS. Below 2 GeV a vector boson does not decay to free quarks. For a
spin-1 parent there, the u, d and s channels are replaced by the exclusive
hadronic channels measured in e+e- -> hadrons (tools.hadrons, from
arXiv:1801.04847), with the vector couplings to u, d and s read from the
model's own vertices. The replaced tree-level channels, and any c cbar or
b bbar channel below open flavour (a UFO with massless heavy quarks opens
them), are kept under
`replaced` and still go through the FeynRules comparison. Axial couplings
to the light quarks have no such treatment, and the hadronic channels are
then reported as uncomputed. `hadrons="quarks"` keeps the tree-level quarks.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import re

from tools.hadrons import vector_widths as vw
from tools.ufo.width_gate import parse_decays, safe_eval_width

from .amplitude import AmplitudeError, SquaredAmplitude
from .model import Model, ModelError
from .rates import decay_width


@dataclass
class Channel:
    daughters: Tuple[str, ...]
    width: float                      # GeV
    branching_ratio: float = 0.0
    width_formula: str = ""           # Mathematica syntax
    diagrams: int = 0
    source: str = "tree"              # "tree", or "data" for a hadronic channel
    final_states: List[Tuple[float, Tuple[int, ...], str]] = field(default_factory=list)


@dataclass
class DecayTable:
    particle: str
    pdg: int
    mass: float
    channels: List[Channel]
    closed: List[Tuple[str, str]] = field(default_factory=list)
    refused: Dict[str, str] = field(default_factory=dict)   # channel -> reason
    replaced: List[Channel] = field(default_factory=list)   # tree-level quarks the data replaced
    warnings: List[str] = field(default_factory=list)

    @property
    def total_width(self) -> float:
        return sum(c.width for c in self.channels)

    @property
    def complete(self) -> bool:
        """False when an open channel could not be computed: the total width
        and every branching ratio are then lower bounds, not values."""
        return not self.refused


def two_body_channels(model: Model, particle: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """(open, closed) two-body final states of ``particle``, as particle names."""
    p = model.particle(particle)
    leaving = p.antiname
    found = set()
    for v in model.vertices:
        if len(v.legs) != 3 or leaving not in v.legs:
            continue
        legs = list(v.legs)
        legs.remove(leaving)
        found.add(tuple(sorted(legs)))
    ns = model.numeric_namespace()

    def mass(name: str) -> float:
        q = model.particles[name]
        return abs(ns[model.form_symbol[q.mass]].real) if q.mass else 0.0

    m0 = mass(p.name)
    opened = sorted(f for f in found if m0 > mass(f[0]) + mass(f[1]))
    closed = sorted(f for f in found if f not in opened)
    return opened, closed


def _width_formula(amp: SquaredAmplitude, msq: str, states: int, identical: int) -> str:
    """sqrt(lambda) / (16 pi M^3) <|M|^2>, as Mathematica text."""
    def m2(name: str) -> str:
        q = amp.model.particle(name)
        return f"{amp.model.form_symbol[q.mass]}^2" if q.mass else "0"

    a, b, c = (m2(e.particle) for e in amp.externals)
    kallen = f"({a})^2+({b})^2+({c})^2-2*({a})*({b})-2*({a})*({c})-2*({b})*({c})"
    mass = amp.model.form_symbol[amp.model.particle(amp.externals[0].particle).mass]
    return (f"Sqrt[{kallen}]/(16*Pi*{mass}^3) * ({msq}) / {states * identical}")


_LIGHT = {1: "d", 2: "u", 3: "s"}
_TERM = re.compile(r"Gamma\((\d+),(\d+),(-?\d+)\)(\*(ProjM|ProjP|Gamma5)\(-1,(\d+)\))?")
# (vector, axial) parts of each fermion-vector Lorentz term.
_VA = {None: (1.0, 0.0), "ProjM": (0.5, -0.5), "ProjP": (0.5, 0.5), "Gamma5": (0.0, 1.0)}


def _vector_axial(lorentz) -> Tuple[float, float]:
    """(vector, axial) parts of a fermion-fermion-vector Lorentz structure."""
    text = lorentz.text.replace(" ", "")
    names = []

    def symbol(m):
        names.append(m.group(5))
        return f"T{len(names) - 1}"
    expr = _TERM.sub(symbol, text)
    if not names or not re.fullmatch(r"[T\d.+\-*()]+", expr):
        raise ModelError(f"Lorentz {lorentz.name} = {text!r} is not a vector/axial current")
    parts = []
    for k in (0, 1):
        env = {f"T{i}": _VA[n][k] for i, n in enumerate(names)}
        parts.append(float(eval(expr, {"__builtins__": {}}, env)))
    return parts[0], parts[1]


def light_quark_couplings(model: Model, particle: str) -> Dict[str, Tuple[float, float]]:
    """{q: (v_q, a_q)} for u, d, s in L = X qbar gamma^mu (v_q + a_q gamma5) q.

    Read from the vertices [qbar, q, X]: each term's coupling over i, times
    the vector and axial parts of its Lorentz structure. A structure that is
    not a sum of Gamma, Gamma*ProjM, Gamma*ProjP and Gamma*Gamma5 raises.
    """
    p = model.particle(particle)
    out = {q: [0.0, 0.0] for q in _LIGHT.values()}
    for v in model.vertices:
        if len(v.legs) != 3 or p.antiname not in v.legs:
            continue
        others = [model.particles[l] for l in v.legs if l != p.antiname]
        pdgs = {abs(q.pdg) for q in others}
        if len(others) != 2 or len(pdgs) != 1 or not pdgs <= set(_LIGHT) \
                or others[0].pdg != -others[1].pdg:
            continue
        q = _LIGHT[pdgs.pop()]
        for t in v.terms:
            va = _vector_axial(model.lorentz[t.lorentz])
            g = complex(model.coupling_values.get(t.coupling, 0)) / 1j
            if abs(g.imag) > 1e-9 * max(abs(g), 1e-300):
                raise ModelError(f"coupling {t.coupling} of {q} is complex")
            out[q][0] += g.real * va[0]
            out[q][1] += g.real * va[1]
    return {q: (vq, aq) for q, (vq, aq) in out.items()}


def _apply_hadrons(model: Model, p, table: DecayTable) -> None:
    """Replace a light vector's quark channels by hadrons.

    Below the open-flavour thresholds (2 m_D, 2 m_B) c cbar and b bbar
    cannot hadronize, so channels a UFO with massless heavy quarks opens
    there are moved to `replaced`. Below 2 GeV the u, d, s channels become
    the measured hadronic channels.
    """
    heavy = {4: "c", 5: "b"}

    def heavy_pair(c):
        ids = {abs(model.particles[d].pdg) for d in c.daughters}
        return len(ids) == 1 and next(iter(ids)) in heavy and \
            table.mass <= vw.OPEN_FLAVOUR_THRESHOLD[heavy[next(iter(ids))]]
    closed = [c for c in table.channels if heavy_pair(c)]
    table.channels = [c for c in table.channels if c not in closed]
    table.replaced += closed
    if table.mass > vw.DATA_MAX_GEV:
        return
    couplings = light_quark_couplings(model, p.name)
    vector = {q: va[0] for q, va in couplings.items()}
    if not any(any(va) for va in couplings.values()):
        return
    light = [c for c in table.channels
             if {abs(model.particles[d].pdg) for d in c.daughters} <= set(_LIGHT)]
    table.channels = [c for c in table.channels if c not in light]
    table.replaced += light
    if any(va[1] for va in couplings.values()):
        table.refused["hadrons"] = ("axial couplings to u, d or s: no data-driven hadronic "
                                    "width; the tree-level quark widths are under `replaced`")
        return
    result = vw.widths(table.mass, vector)
    for ch in vw.CHANNELS:
        width = result["channels"].get(ch, 0.0)
        if width <= 0:
            continue
        table.channels.append(Channel(
            tuple(ch.split("_")) if ch != "other" else ("other hadrons",), width,
            source="data",
            final_states=vw.hadronic_final_states(table.mass, ch, result["components"][ch])))
    table.warnings += vw.warnings(table.mass, vector)


def decay_table(model: Model, particle: str, runner, workdir: str,
                stem: str = "decay", hadrons: str = "data") -> DecayTable:
    """Every open two-body channel of ``particle``: widths, BRs, formulas.

    hadrons="data" replaces a light vector's u, d, s channels by the
    measured hadronic ones (module docstring); "quarks" keeps them.
    """
    if hadrons not in ("data", "quarks"):
        raise ModelError("hadrons must be 'data' or 'quarks'")
    p = model.particle(particle)
    if not p.mass:
        raise ModelError(f"{p.name} is massless and does not decay")
    ns = model.numeric_namespace()
    table = DecayTable(p.name, p.pdg, abs(ns[model.form_symbol[p.mass]].real), [])
    opened, table.closed = two_body_channels(model, p.name)

    for n, (a, b) in enumerate(opened):
        process = f"{p.name} > {a} {b}"
        try:
            amp = SquaredAmplitude(model, process)
            result = amp.compute(runner, workdir, stem=f"{stem}_{n}")
            width, factors = decay_width(amp, result.msq)
        except AmplitudeError as exc:
            table.refused[f"{a} {b}"] = str(exc)
            continue
        table.channels.append(Channel(
            (a, b), width,
            width_formula=_width_formula(amp, result.msq, factors.initial_states,
                                         factors.identical_factor),
            diagrams=result.diagrams,
        ))
    if hadrons == "data" and p.is_vector and table.mass <= vw.OPEN_FLAVOUR_THRESHOLD["b"]:
        _apply_hadrons(model, p, table)
    total = table.total_width
    for c in table.channels:
        c.branching_ratio = c.width / total if total > 0 else 0.0
    table.channels.sort(key=lambda c: -c.width)
    return table


def slha_block(table: DecayTable, model: Model) -> str:
    """The SLHA DECAY block for a param_card.

    Channels of exactly zero width (a coupling the parameters set to zero)
    are left out. An incomplete table says so in the block, since its total
    is then only a lower bound.
    """
    data = any(c.source == "data" for c in table.channels)
    note = ("tree level, two-body" + ("; hadrons from e+e- data, arXiv:1801.04847" if data else "")
            + ("" if table.complete else "; INCOMPLETE, uncomputed: " + ", ".join(table.refused)))
    lines = [f"DECAY {table.pdg:>9d} {table.total_width:.8e}   # {table.particle} ({note})"]
    if table.total_width > 0:
        lines.append("#        BR         NDA      ID1       ID2")
        for c in table.channels:
            if c.width == 0:
                continue
            if c.final_states:
                for width, ids, comment in c.final_states:
                    lines.append(f"   {width / table.total_width:.8e}   {len(ids)}   "
                                 + "  ".join(f"{i:>8d}" for i in ids) + f"   # {comment}")
                continue
            ids = [model.particles[d].pdg for d in c.daughters]
            lines.append(f"   {c.branching_ratio:.8e}   2   {ids[0]:>8d}  {ids[1]:>8d}   # {' '.join(c.daughters)}")
    return "\n".join(lines)


@dataclass
class WidthComparison:
    """One channel against decays.py.

    status:
        "agree"      both computed, within tolerance
        "disagree"   both computed, outside tolerance -- the finding
        "unchecked"  only one side has a nonzero width (a channel this
                     translator refused, or one FeynRules did not list)
        "zero"       FeynRules lists it at exactly zero width and this
                     translator has no diagram for it: nothing to compare
    """
    daughters: Tuple[str, str]
    ours: Optional[float]
    feynrules: Optional[float]
    rel_diff: Optional[float]
    status: str
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.status in ("agree", "zero")


def compare_with_ufo_decays(model: Model, table: DecayTable,
                            rel_tol: float = 1e-6) -> List[WidthComparison]:
    """Compare each open channel with the UFO's own decays.py, when it has one.

    A channel only one side has is reported, not silently skipped: FeynRules
    listing a channel this translator refused or never generated, or the
    reverse, is information about the model.
    """
    path = os.path.join(model.ufo_dir, "decays.py")
    if not os.path.isfile(path):
        return []
    by_var = model._by_var
    theirs: Dict[Tuple[str, str], str] = {}
    records = parse_decays(model.ufo_dir)
    listed = {by_var.get(r["particle"], r["particle"]) for r in records}
    # decays.py lists particles only; an antiparticle's channels are the
    # particle's with every daughter conjugated (equal widths by CPT).
    lookup, conjugate = table.particle, False
    if lookup not in listed and model.anti(lookup) in listed:
        lookup, conjugate = model.anti(lookup), True
    for rec in records:
        if by_var.get(rec["particle"], rec["particle"]) != lookup:
            continue
        for finals, expr in rec["partial_widths"].items():
            names = [by_var.get(f, f) for f in finals]
            if conjugate:
                names = [model.anti(n) for n in names]
            if len(names) == 2:
                theirs[tuple(sorted(names))] = expr

    values = {k: v for k, v in model.parameter_values.items()}
    out: List[WidthComparison] = []
    ours = {tuple(sorted(c.daughters)): c.width
            for c in table.channels + table.replaced if c.source == "tree"}
    closed = {tuple(sorted(c)) for c in table.closed}
    for key in sorted(set(ours) | set(theirs)):
        if key in closed and key not in ours:
            continue
        mine = ours.get(key)
        fr = None
        if key in theirs:
            try:
                fr = safe_eval_width(theirs[key], values)
            except (ValueError, NameError, ZeroDivisionError, TypeError) as exc:
                out.append(WidthComparison(key, mine, None, None, "unchecked",
                                           f"decays.py expression did not evaluate: {exc}"))
                continue
        if mine is None and fr == 0:
            out.append(WidthComparison(key, None, fr, None, "zero"))
            continue
        if mine is None or fr is None:
            missing = "this translator" if mine is None else "decays.py"
            refused = table.refused.get(" ".join(key)) or table.refused.get(" ".join(reversed(key)))
            note = f"absent from {missing}" + (f": {refused}" if refused else "")
            out.append(WidthComparison(key, mine, fr, None, "unchecked", note))
            continue
        # A channel forbidden at tree level comes out as rounding on both
        # sides (x2+ > a x1+: -1e-17 and -4e-17 GeV in the MSSM, against a
        # total of 2.5 GeV). Below 1e-12 of the total width both are zero.
        floor = 1e-12 * table.total_width
        if max(abs(mine), abs(fr)) <= floor:
            out.append(WidthComparison(key, mine, fr, 0.0, "agree", "zero within rounding"))
            continue
        rel = abs(mine - fr) / max(abs(mine), abs(fr))
        out.append(WidthComparison(key, mine, fr, rel, "agree" if rel <= rel_tol else "disagree"))
    return out
