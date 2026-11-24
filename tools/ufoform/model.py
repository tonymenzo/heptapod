"""
# model.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A UFO model, loaded for tree-level amplitude construction.

Built on the static readers in tools.ufo; nothing here imports the model.
Loading does four things beyond reading:

  GAUGE. A UFO such as MadGraph's `sm` is written in Feynman gauge, with
  Goldstone bosons and ghosts. At tree level ghosts never appear. In
  unitary gauge (the default) Goldstones are dropped along with every
  vertex that contains one, and massive vector propagators carry the
  k^mu k^nu / M^2 term; in Feynman gauge Goldstones stay and the propagator
  is -i g^{mu nu}. Comparing the two is a gauge-invariance check. Ghost
  vertices are dropped unless asked for (ghosts=True, Feynman gauge only):
  a loop calculation in this gauge needs them, a tree-level one never does.

  RESTRICTION. As MadGraph does on `import model sm`, a restrict_*.dat card
  (by default `restrict_default.dat`, when the model has one) fixes
  parameters, and every vertex term whose coupling then vanishes is
  dropped. A mass or width that evaluates to zero becomes exactly zero in
  the generated algebra, not a symbol with a zero value.

  NUMBERS. Every parameter and coupling is evaluated, with the restriction
  and an optional param_card as overrides, for numerical checks.

  COUPLINGS IN FORM. Each GC_n expression is translated into FORM over the
  model's own parameter symbols (ee, sw, cw, G, CKM...), together with its
  complex conjugate, so a squared amplitude reads in physical parameters
  and FORM cancels the factors of i. complexconjugate(x) of a complex
  parameter becomes a separate conjugate symbol; cmath.sqrt(x) becomes a
  symbol sqrt<x> with sqrt<x>^2 = x applied by FORM. A coupling that uses
  anything else (another function, division by a sum) is kept as an
  opaque symbol with its own conjugate, and reported.

LEG CONVENTION. A UFO vertex reads consistently only if its legs are
OUTGOING, names and momenta both -- equivalently, the specification's
"all incoming" applied to the antiparticles of the listed names. Two
independent facts fix this:

  - Spinors. The vertex [t~, b, W+] carries Gamma(3,2,-1)*ProjM(-1,1). Read
    with outgoing legs it is b-bar gamma^mu P_L t W^-, the Standard Model's
    left-handed current; read with incoming legs it would be right-handed.
    For such a vertex the spinor row index sits on the particle's leg (b)
    and the column index on the antiparticle's (t~). In general the
    indices themselves fix the vertex's fermion flow (amplitude.py).
  - Momenta. P(mu,n) taken as incoming flips the sign of every triple-gauge
    vertex. Processes with two such vertices per diagram cannot see it
    (g g > g g comes out exact either way), but q q~ > g g, g g > q q~ and
    q g > q g, which interfere a one-triple-gluon diagram with diagrams
    that have none, are wrong by factors of 1.4 to 37 with P(mu,n) read as
    incoming; read as outgoing, all three match their textbook forms exactly.
"""

import ast
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Set, Tuple

from tools.ufo import (
    card_overrides,
    evaluate_couplings,
    evaluate_parameters,
    is_ghost,
    is_goldstone,
    parse_coupling_orders,
    parse_couplings,
    parse_lorentz,
    parse_parameters,
    parse_particles,
    vertex_couplings,
)

from .tensor import TensorSyntaxError, TensorTerm, parse_tensor


class ModelError(ValueError):
    """The model cannot be used as asked."""


@dataclass(frozen=True)
class Particle:
    name: str
    antiname: str
    pdg: int
    spin: int                 # 2s+1; -1 for ghosts
    color: int                # 1, 3, -3, 6, -6, 8
    mass: Optional[str]       # parameter name, None when massless
    width: Optional[str]      # parameter name, None when stable
    is_anti: bool
    goldstone: bool
    ghost: bool

    @property
    def self_conjugate(self) -> bool:
        return self.name == self.antiname

    @property
    def is_fermion(self) -> bool:
        return self.spin == 2

    @property
    def is_vector(self) -> bool:
        return self.spin == 3

    @property
    def is_scalar(self) -> bool:
        return self.spin == 1


@dataclass(frozen=True)
class VertexTerm:
    """coupling x color structure x Lorentz structure."""
    coupling: str
    color: Tuple[TensorTerm, ...]
    lorentz: str


@dataclass(frozen=True)
class Vertex:
    name: str
    legs: Tuple[str, ...]     # particle names, outgoing convention
    terms: Tuple[VertexTerm, ...]
    orders: Tuple[Tuple[str, int], ...] = ()   # coupling orders, sorted


@dataclass(frozen=True)
class LorentzStructure:
    name: str
    spins: Tuple[int, ...]
    terms: Tuple[TensorTerm, ...]
    text: str


@dataclass
class CouplingForm:
    """A coupling as FORM text, with its complex conjugate."""
    form: str
    conj: str
    opaque: bool = False


# Names the generated programs declare for themselves (amplitude.py), and
# Eps, the name the result gives FORM's e_. A parameter whose name
# collides is renamed in FORM and mapped back for numerics.
RESERVED_NAMES = {
    "I", "NC", "NA", "TF", "SP", "Eps", "Den", "DenC", "T", "ff", "dd", "pi",
    "M2", "n", "s", "t", "u", "zzp", "zzq",
    "wa", "wb", "wc", "wi", "wj", "wk", "wl", "jx1", "jx2", "jx3",
}


def _form_safe(name: str, taken: Set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9]", "", name) or "par"
    if not base[0].isalpha():
        base = "p" + base
    cand = base
    while cand in taken or cand in RESERVED_NAMES or re.fullmatch(r"[pkq]\d+", cand):
        cand += "x"
    taken.add(cand)
    return cand


def _card_path(ufo_dir: str, restriction: Optional[str]) -> Optional[str]:
    if restriction in (None, "", "none", "full"):
        return None
    if os.path.isfile(restriction):
        return restriction
    cand = os.path.join(ufo_dir, f"restrict_{restriction}.dat")
    if os.path.isfile(cand):
        return cand
    if restriction == "default":
        return None
    raise ModelError(
        f"No restriction card {restriction!r}: neither a file nor "
        f"restrict_{restriction}.dat in {ufo_dir}. Use 'default', 'none' "
        f"(the full model), a restriction name or a card path"
    )


class Model:
    """A UFO model prepared for tree-level amplitudes.

    Args:
        ufo_dir: The UFO directory.
        gauge: "unitary" (default) or "feynman".
        restriction: "default" (MadGraph's behaviour: restrict_default.dat
            when present), another restriction name, a card path, or None
            for the full model.
        param_card: An optional SLHA card whose values override the
            restriction's for numerical evaluation. It does not remove
            vertices; only the restriction does.
        ghosts: Keep the ghost vertices, for loop calculations. Feynman
            gauge only: the UFO's ghost sector is written in that gauge.
    """

    def __init__(
        self,
        ufo_dir: str,
        gauge: str = "unitary",
        restriction: Optional[str] = "default",
        param_card: Optional[str] = None,
        ghosts: bool = False,
    ):
        if not os.path.isfile(os.path.join(ufo_dir, "particles.py")):
            raise ModelError(f"{ufo_dir} is not a UFO directory (no particles.py)")
        if gauge not in ("unitary", "feynman"):
            raise ModelError(f"gauge must be 'unitary' or 'feynman', got {gauge!r}")
        if ghosts and gauge != "feynman":
            raise ModelError("ghosts=True needs gauge='feynman': the UFO's ghosts "
                             "belong to its Feynman-gauge Lagrangian")
        self.ufo_dir = os.path.abspath(ufo_dir)
        self.gauge = gauge
        self.ghosts = ghosts
        self.notes: List[str] = []

        # -- numbers -------------------------------------------------------
        restrict_card = _card_path(ufo_dir, restriction)
        self.restriction = restrict_card
        restrict_overrides: Dict[str, float] = {}
        if restrict_card:
            restrict_overrides, _ = card_overrides(ufo_dir, restrict_card)
        card_values: Dict[str, float] = {}
        if param_card:
            card_values, _ = card_overrides(ufo_dir, param_card)

        # Structural zeros come from a restriction card alone. Without one,
        # nothing is zero but the UFO's own ZERO: a coupling or mass that
        # merely defaults to 0 may be set by a param_card, and dropping it
        # would silently remove physics. With one, the diagram set still
        # does not depend on a param_card's numbers.
        if restrict_card:
            restricted_values, _ = evaluate_parameters(ufo_dir, restrict_overrides)
            restricted_couplings, _ = evaluate_couplings(ufo_dir, restrict_overrides)
        else:
            restricted_values, restricted_couplings = {}, {}

        self.parameter_values, unresolved = evaluate_parameters(
            ufo_dir, {**restrict_overrides, **card_values})
        if unresolved:
            self.notes.append(f"Unresolved parameters: {', '.join(unresolved)}")
        self.coupling_values, bad = evaluate_couplings(
            ufo_dir, {**restrict_overrides, **card_values})
        if bad:
            self.notes.append(f"Couplings that did not evaluate: {', '.join(sorted(bad))}")

        params = parse_parameters(ufo_dir)
        self.parameter_types = {p["var"]: p.get("type", "real") for p in params}

        def _is_zero(param: Optional[str]) -> bool:
            if not param or param == "ZERO":
                return True
            v = restricted_values.get(param)
            return v is not None and v == 0

        # -- particles -----------------------------------------------------
        self.particles: Dict[str, Particle] = {}
        self._by_var: Dict[str, str] = {}
        for rec in parse_particles(os.path.join(ufo_dir, "particles.py")):
            # Param.MZ in FeynRules' UFOs; any module alias (C.ZERO) likewise.
            mass = re.sub(r"^[A-Za-z_]\w*\.", "", str(rec.get("mass", "ZERO")))
            width = re.sub(r"^[A-Za-z_]\w*\.", "", str(rec.get("width", "ZERO")))
            p = Particle(
                name=str(rec["name"]),
                antiname=str(rec.get("antiname", rec["name"])),
                pdg=int(rec.get("pdg_code", 0)),
                spin=int(rec.get("spin", 1)),
                color=int(rec.get("color", 1)),
                mass=None if _is_zero(mass) else mass,
                width=None if _is_zero(width) else width,
                is_anti="anti_of" in rec,
                # The UFO's own flags, through tools.ufo: MadGraph's sm says
                # GoldstoneBoson, FeynRules says goldstone. Reading only the
                # first kept a FeynRules model's Goldstones as physical scalars
                # in unitary gauge (t > G+ b got a width).
                goldstone=is_goldstone(rec),
                ghost=is_ghost(rec),
            )
            self.particles[p.name] = p
            self._by_var[str(rec["var"])] = p.name

        has_goldstones = any(p.goldstone for p in self.particles.values())
        massive_vectors = [p.name for p in self.particles.values()
                           if p.is_vector and p.mass and not p.is_anti]
        if gauge == "feynman" and massive_vectors and not has_goldstones:
            raise ModelError(
                "This UFO has no Goldstone bosons, so it is written in unitary "
                "gauge; Feynman gauge would drop the Goldstone exchanges. Use "
                "gauge='unitary'."
            )

        # -- Lorentz structures ----------------------------------------------
        self.lorentz: Dict[str, LorentzStructure] = {}
        for var, rec in parse_lorentz(ufo_dir).items():
            try:
                terms = tuple(parse_tensor(rec["structure"]))
            except TensorSyntaxError as exc:
                # Kept unparsed; a vertex that needs it fails loudly later.
                self.notes.append(f"Lorentz {var}: {exc}")
                terms = None
            self.lorentz[var] = LorentzStructure(var, tuple(rec["spins"]), terms, rec["structure"])

        # -- vertices --------------------------------------------------------
        coupling_orders = parse_coupling_orders(ufo_dir)
        self.order_hierarchy = _order_hierarchy(ufo_dir)
        self.vertices: List[Vertex] = []
        dropped_zero = 0
        for n, rec in enumerate(vertex_couplings(ufo_dir)):
            legs = tuple(self._by_var.get(v, v) for v in rec["particles"])
            parts = [self.particles.get(l) for l in legs]
            if any(p is None for p in parts):
                self.notes.append(f"Vertex {legs}: unknown particle, skipped")
                continue
            if not ghosts and any(p.ghost for p in parts):
                continue
            if gauge == "unitary" and any(p.goldstone for p in parts):
                continue
            colors = []
            for c in rec["color"]:
                try:
                    colors.append(tuple(parse_tensor(c)))
                except TensorSyntaxError as exc:
                    colors.append(None)
                    self.notes.append(f"Vertex {legs} color {c!r}: {exc}")
            terms = []
            for t in rec["couplings"]:
                gc = t["coupling"]
                if restricted_couplings.get(gc, 1) == 0:
                    dropped_zero += 1
                    continue
                terms.append(VertexTerm(
                    coupling=gc,
                    color=colors[t["color_index"]],
                    lorentz=rec["lorentz"][t["lorentz_index"]],
                ))
            # A vertex whose terms carry different coupling orders is split,
            # one vertex per order, so every diagram has a definite order.
            by_order: Dict[Tuple[Tuple[str, int], ...], List[VertexTerm]] = {}
            for term in terms:
                key = tuple(sorted((k, v) for k, v in coupling_orders.get(term.coupling, {}).items() if v))
                by_order.setdefault(key, []).append(term)
            for k, (key, group) in enumerate(sorted(by_order.items())):
                suffix = "" if len(by_order) == 1 else chr(ord("a") + k)
                self.vertices.append(Vertex(f"V{n}{suffix}", legs, tuple(group), key))
        if dropped_zero:
            self.notes.append(
                f"Restriction removed {dropped_zero} vertex terms whose coupling vanishes"
            )

        # -- FORM names and couplings -----------------------------------------
        self._build_form_names()

    # ------------------------------------------------------------------ #

    def anti(self, name: str) -> str:
        return self.particles[name].antiname

    def particle(self, name: str) -> Particle:
        """A particle by name or signed PDG code.

        As in MadGraph, a name that matches exactly one particle ignoring
        case is accepted (w+ for W+). A PDG code (11, -11, 1000022) names
        the particle whatever a tool calls it: MadGraph renames the MSSM's
        sleptons on restriction, so its el- is this UFO's sl1-, and 1000011
        is both.
        """
        if name in self.particles:
            return self.particles[name]
        if re.fullmatch(r"[+-]?\d+", name.strip()):
            code = int(name)
            matches = [p for p in self.particles.values() if p.pdg == code and not p.ghost]
            if len(matches) == 1:
                return matches[0]
        folded = [p for n, p in self.particles.items() if n.lower() == name.lower()]
        if len(folded) == 1:
            return folded[0]
        raise ModelError(
                f"No particle {name!r} in the model. Known: "
                f"{', '.join(sorted(n for n, p in self.particles.items() if self._usable(p)))}"
            )

    def _usable(self, p: Particle) -> bool:
        """Can appear in a process: not a ghost, and not a Goldstone in
        unitary gauge."""
        return not p.ghost and not (p.goldstone and self.gauge == "unitary")

    # ------------------------------------------------------------------ #

    def _build_form_names(self) -> None:
        """FORM symbols for parameters, and every coupling translated."""
        taken: Set[str] = set()
        self.form_symbol: Dict[str, str] = {}        # parameter -> symbol
        self.form_conj_symbol: Dict[str, str] = {}   # complex parameter -> conj symbol
        for var in self.parameter_values:
            self.form_symbol[var] = _form_safe(var, taken)
        for var, typ in self.parameter_types.items():
            if typ == "complex" and var in self.form_symbol:
                self.form_conj_symbol[var] = _form_safe(self.form_symbol[var] + "c", taken)

        self.sqrt_symbols: Dict[str, str] = {}       # FORM argument -> symbol
        self._taken = taken
        self.couplings_form: Dict[str, CouplingForm] = {}
        self.opaque_values: Dict[str, complex] = {}  # opaque symbol -> value
        for gc, expr in parse_couplings(self.ufo_dir).items():
            try:
                self.couplings_form[gc] = CouplingForm(
                    form=self._translate(ast.parse(expr, mode="eval").body, conj=False),
                    conj=self._translate(ast.parse(expr, mode="eval").body, conj=True),
                )
            except (ModelError, SyntaxError):
                sym = _form_safe(gc, taken)
                csym = _form_safe(gc + "c", taken)
                value = complex(self.coupling_values.get(gc, 0))
                self.opaque_values[sym] = value
                self.opaque_values[csym] = value.conjugate()
                self.couplings_form[gc] = CouplingForm(sym, csym, opaque=True)
        opaque = sorted(gc for gc, c in self.couplings_form.items() if c.opaque)
        if opaque:
            self.notes.append(
                f"Couplings kept as symbols (expression not translatable): {', '.join(opaque)}"
            )

    def _translate(self, node: ast.AST, conj: bool) -> str:
        """One coupling-expression node as FORM text."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return f"({Fraction(repr(node.value))})"
        if isinstance(node, ast.Name):
            var = node.id
            if var not in self.form_symbol:
                raise ModelError(f"unknown name {var}")
            if conj and var in self.form_conj_symbol:
                return self.form_conj_symbol[var]
            return self.form_symbol[var]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{self._translate(node.operand, conj)})"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._translate(node.operand, conj)
        if isinstance(node, ast.BinOp):
            a, b = self._translate(node.left, conj), self._translate(node.right, conj)
            if isinstance(node.op, ast.Add):
                return f"({a}+{b})"
            if isinstance(node.op, ast.Sub):
                return f"({a}-{b})"
            if isinstance(node.op, ast.Mult):
                return f"({a}*{b})"
            if isinstance(node.op, ast.Div):
                # FORM divides by a monomial, never by a sum.
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                    raise ModelError("division by a sum")
                return f"({a}/{b})"
            if isinstance(node.op, ast.Pow):
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
                    raise ModelError("non-integer power")
                return f"({a}^{node.right.value})"
        if isinstance(node, ast.Call):
            fname = ast.unparse(node.func)
            if fname == "complex" and len(node.args) == 2:
                re_ = self._translate(node.args[0], conj)
                im_ = self._translate(node.args[1], conj)
                return f"({re_}{'-' if conj else '+'}{im_}*i_)"
            if fname == "complexconjugate" and len(node.args) == 1:
                return self._translate(node.args[0], not conj)
            if fname in ("cmath.sqrt", "sqrt") and len(node.args) == 1:
                arg = self._translate(node.args[0], conj)
                if arg not in self.sqrt_symbols:
                    self.sqrt_symbols[arg] = _form_safe("sqrt" + re.sub(r"[^A-Za-z0-9]", "", arg), self._taken)
                return self.sqrt_symbols[arg]
        if isinstance(node, ast.Attribute) and ast.unparse(node) == "cmath.pi":
            return "pi"
        raise ModelError(f"cannot translate {ast.unparse(node)}")

    # ------------------------------------------------------------------ #

    def numeric_namespace(self) -> Dict[str, complex]:
        """Values for every FORM symbol the translation can emit."""
        import cmath
        ns: Dict[str, complex] = {"pi": cmath.pi}
        for var, sym in self.form_symbol.items():
            ns[sym] = complex(self.parameter_values[var])
        for var, sym in self.form_conj_symbol.items():
            ns[sym] = complex(self.parameter_values[var]).conjugate()
        for arg, sym in self.sqrt_symbols.items():
            ns[sym] = cmath.sqrt(_eval_form_scalar(arg, ns))
        ns.update(self.opaque_values)
        return ns


def _order_hierarchy(ufo_dir: str) -> Dict[str, int]:
    """``{order: hierarchy}`` from coupling_orders.py; QCD 1, QED 2 when the
    file is missing, as MadGraph assumes."""
    path = os.path.join(ufo_dir, "coupling_orders.py")
    out: Dict[str, int] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            tree = ast.parse(fh.read())
    except (OSError, SyntaxError):
        return {"QCD": 1, "QED": 2}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "CouplingOrder":
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            try:
                out[ast.literal_eval(kw["name"])] = int(ast.literal_eval(kw.get("hierarchy", ast.Constant(1))))
            except (KeyError, ValueError):
                continue
    return out or {"QCD": 1, "QED": 2}


def _eval_form_scalar(text: str, ns: Dict[str, complex]) -> complex:
    """Evaluate a small FORM scalar (a sqrt argument) numerically."""
    py = text.replace("^", "**").replace("i_", "1j")
    tree = ast.parse(py, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) or isinstance(node, ast.Attribute):
            raise ModelError(f"unexpected construct in {text!r}")
    return complex(eval(compile(tree, "<form>", "eval"), {"__builtins__": {}}, dict(ns)))
