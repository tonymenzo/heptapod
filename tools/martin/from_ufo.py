"""
# from_ufo.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
MaRTIn model files written from a UFO model.

A MaRTIn model is three files that must agree position by position (see
model_files.py). Written by hand they are where MaRTIn calculations go
wrong; written from a UFO they agree by construction, and lint.py checks
them anyway.

WHAT IS WRITTEN

  <qgraf>.prop.lag   one propagator per particle-antiparticle pair, each
                     with its own pfunct
  <qgraf>.vrtx.lag   one vertex per UFO vertex, each with its own vfunct
  model_<NAME>       the FORM folds. Every vertex gets an explicit rule:
                     fermion vertices in INSERTFERMIONVERTICES (their colour
                     in GROUPTHEORY, where the leg numbers still exist),
                     all others in INSERTVERTICES. MaRTIn's generic vertex
                     classes are left empty: an explicit rule carries the
                     UFO's Lorentz structure as it is, where a generic class
                     would impose MaRTIn's leg order and normalisation.

CONVENTIONS (the UFO side is model.py's reading, checked against
MadGraph; the MaRTIn side is its manual and code/prc/gengraph)

  FIELDS. A UFO vertex reads with outgoing legs; QGRAF names a vertex by
  the fields that annihilate incoming particles. A UFO leg P is therefore
  the QGRAF field named for anti(P). Field names are the UFO names with
  ~ + - spelled bar p m and an f in front: u~ -> fubar, W+ -> fWp.

  FERMION ORDER. MaRTIn reads a fermion vertex as Ff(antifermion,
  fermion, ...). The UFO's spinor indices give each vertex a row leg and
  a column leg (Gamma(mu,row,col)); the row leg's field comes first, the
  column leg's second, the other legs follow in UFO order. The Dirac
  string is then written row to column, which is the order MaRTIn
  multiplies a line in.

  MOMENTA. MaRTIn's vertex momenta are incoming, the UFO's P(mu,n) is
  outgoing along leg n: P(mu,n) -> -v_k(mu), k the leg's QGRAF position.

  NORMALISATION. A UFO coupling carries the factor i of the Feynman rule;
  MaRTIn's propagators carry theirs (i_*Deno, -i_*d_*Deno). Neither is
  changed.

  COUPLINGS. Each UFO coupling is a symbol in the rules, replaced by its
  expression over the model's parameters in INSERTCOUPLINGS, after the
  loop integration. The vertex symbols MaRTIn requires for fermion
  vertices are set to 1 there. sqrt(x) of the UFO is a symbol whose
  square is x.

  COLOUR. MaRTIn's docolour module, included at the end of
  INSERTVERTICES as its manual recommends: T(a,i,j) -> Tcol(i,j,a),
  f -> Fcol, d -> Cold, Identity -> Dcol or Dadcol.

  GAUGE. Feynman gauge, with the UFO's ghosts: a MaRTIn calculation has
  loops, and the UFO's ghost sector is written in that gauge only. The
  generated model does not respond to MaRTIn's GAUGE* variables.

Refused, with a reason: Majorana fermions, vertices that violate fermion
number or carry more than two fermions (these two can instead be dropped
on request, drop_unsupported, and are then listed in the notes), spins above 1, colour beyond
triplets and octets, a fermion vertex whose colour structure varies
between terms or uses a summed index, and Lorentz terms written for the
opposite fermion flow.
"""

import os
import re
import textwrap
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tools.ufoform.model import Model, Particle
from tools.ufoform.tensor import TensorTerm

from .four_fermion import Atom, FourFermionError, decompose, dirac_form, weight_form
from .model_files import QGRAF_LINE

#: Names MaRTIn declares itself (code/prc/maindeclare and
#: maindeclare_folds at MaRTIn 21b1b15), which a generated name must not
#: reuse. Numbered families are in _RESERVED_FAMILIES.
RESERVED = frozenset("""
A AnC5i B C CDT Cold D DDIMi DIRAC Dadcol Dcol Delta Deno F Fcol Ff Flag G5i
GAMMA GAMMAINV HATi I IDi II Int Int1l IntBMU IntBMUd IntDT Intpm JJ Log M
MathDirac Mi Mj Mk NcolA NcolF PL PR Pi Pochhammer Polygamma SAcouplv
SAcouprv SAcoupv SPform SSSSgen SSSSgencf SSSgen SSSgencf SSgen SSgencf SVVgen
SVVgencf Scoupv TEMP TILi Tcol Tmaster USp UbarSp VAcouplv VAcouprv VAcoupv
VGGgen VGGgencf VSSgen VSSgencf VSgen VSgencf VSp VVSSgen VVSSgencf VVVVgen
VVVVgencf VVVgen VVVgencf VVgen VVgencf VbarSp Vcoupv Zeta aa aaa bbb cA cF
cl cold counter d dcol dd ddhat ddtilde deno dummycf dummycfsy dummyf
dummyfcy dummynt dummyspinor dummyt dummyta eM ee eestar ep epfkt
epsilontensor ext fakecf fakef fcol fermion field flagsNDR fname gamep
gamhelp gaminvep gaminvhelp hat heavymass hv ii in indN int invDelta
invPochhammer isumN jj lorentz mIRA mass mmuu mom mu nc ndr nndr nneg nnuu
nom npos one out p pc pi pint pol proj prop q qc qext qmpair spinorFs sumind
tempa tempi tempmu tilde trSU vSAcoup vSAcoupl vSAcoupr vScoup vVAcoup
vVAcoupl vVAcoupr vVcoup vertSS vertSVV vertVGG vertVS vertVSS vertVV
vertVVSS vertVVV vertVVVV vertices vv su3col massorder S2 G5 AnC5 xiqa
""".split())

_RESERVED_FAMILIES = re.compile(
    r"(AnC|DTPHI|FL|G|Gam|GamF|GamT|GammaA|I|J|Li|M|NUM|Num|PL|PR|S|TEMP|TR|"
    r"TR5T|Tdum|a|b|cftensorj|cftensorp|cp|dummycf|dummyf|fakecf|fakef|"
    r"flagNumG|gam|gamAnC|gamhat|gamtilde|gi|i|ind|isum|j|mu|nu|num|p|q|qq|"
    r"tempa|tempi|tempmu|ttp|ttq|uu|v|vSSgen|vVSgen|vVVgen|xx)\d+")

#: Summed indices MaRTIn declares for a vertex rule to use.
_COLOR_DUMMIES = {"A": [f"tempa{k}" for k in (1, 2, 3)],
                  "F": [f"tempi{k}" for k in (1, 2, 3)]}
_LORENTZ_DUMMIES = [f"tempmu{k}" for k in (1, 2, 3, 4)]


class MartinExportError(ValueError):
    """The UFO model cannot be written as a MaRTIn model."""


def _reserved(name: str) -> bool:
    return name in RESERVED or bool(_RESERVED_FAMILIES.fullmatch(name))


def _unique(base: str, taken: Set[str]) -> str:
    cand = base
    while cand in taken or _reserved(cand):
        cand += "x"
    taken.add(cand)
    return cand


@dataclass
class MartinModel:
    """A MaRTIn model as text, with the names it was given."""
    name: str                       # FORM model: model_<name>
    qgraf_name: str                 # QGRAF model: <qgraf_name>.prop.lag, .vrtx.lag
    prop: str
    vrtx: str
    form: str
    fields: Dict[str, str]          # UFO particle -> QGRAF/FORM field
    symbols: Dict[str, str]         # UFO parameter or coupling -> FORM symbol
    masses: Dict[str, float]        # mass symbol -> value
    notes: List[str] = field(default_factory=list)

    def write(self, models_dir: str) -> Dict[str, str]:
        """Write the files in MaRTIn's layout under ``models_dir``:
        qgraf/<qgraf_name>.prop.lag, .vrtx.lag and form/model_<name>."""
        paths = {
            "prop": os.path.join(models_dir, "qgraf", f"{self.qgraf_name}.prop.lag"),
            "vrtx": os.path.join(models_dir, "qgraf", f"{self.qgraf_name}.vrtx.lag"),
            "form": os.path.join(models_dir, "form", f"model_{self.name}"),
        }
        for key, path in paths.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(getattr(self, key))
        return paths


@dataclass
class _Aux:
    """A four-fermion atom as MaRTIn sees it: an auxiliary field pair, and
    the two bilinear vertices it joins (a carries the coupling)."""
    legs: Tuple[str, ...]            # the UFO four-fermion vertex
    atom: Atom
    field: str = ""
    antifield: str = ""
    pfunct: str = ""
    vfunct: Tuple[str, str] = ("", "")
    vsym: Tuple[str, str] = ("", "")


@dataclass
class _MVertex:
    """A UFO vertex as MaRTIn will see it."""
    legs: Tuple[str, ...]            # UFO legs, outgoing
    terms: Tuple                     # VertexTerms of every UFO vertex with these legs
    order: Tuple[int, ...]           # QGRAF position k (0-based) -> UFO leg index
    fermionic: bool
    vfunct: str = ""
    vsym: str = ""                   # fermion vertices: MaRTIn's vertex symbol

    def position(self, ufo_leg: int) -> int:
        """1-based QGRAF position of a 1-based UFO leg."""
        return self.order.index(ufo_leg - 1) + 1


class _Writer:
    def __init__(self, model: Model, name: str, qgraf_name: str,
                 drop_unsupported: bool = False):
        if model.gauge != "feynman" or not model.ghosts:
            raise MartinExportError(
                "Load the UFO with gauge='feynman' and ghosts=True: MaRTIn computes "
                "loops, which need the UFO's ghosts, and those exist in Feynman gauge only.")
        for n, label in ((name, "name"), (qgraf_name, "qgraf_name")):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", n):
                raise MartinExportError(f"{label} must be alphanumeric, got {n!r}")
        if name == "SM":
            # MaRTIn falls back to its own config directory for a model it
            # cannot find, and that directory holds model_SM: a missing
            # generated file would silently become MaRTIn's SM.
            raise MartinExportError("name 'SM' is MaRTIn's own model; choose another")
        self.m = model
        self.name = name
        self.qgraf_name = qgraf_name
        self.notes: List[str] = []
        self.taken: Set[str] = set()
        self.drop_unsupported = drop_unsupported
        self.dropped: List[Tuple[Tuple[str, ...], str]] = []
        self.aux: List[_Aux] = []

        self._check_particles()
        self.fields = self._field_names()
        self.vertices = self._collect_vertices()
        for legs, reason in self.dropped:
            self.notes.append(f"DROPPED vertex {list(legs)}: {reason}. Diagrams with it are "
                              f"missing from every MaRTIn result with this model.")
        self._name_vertices()
        self._name_symbols()
        if self.aux:
            n4 = len({x.legs for x in self.aux})
            self.notes.append(
                f"{n4} four-fermion vertices written as {len(self.aux)} auxiliary contact lines "
                f"(aux1 ... aux{len(self.aux)}). Each insertion of an operator is one "
                f"auxiliary propagator: select them in a problem with iprop over the aux fields "
                f"(RunMartin: insertions), and replace onepi by a bridge filter over the "
                f"physical fields, since a contact line may be a bridge of a 1PI diagram.")

    # -- particles ---------------------------------------------------------

    def _check_particles(self) -> None:
        for p in self.m.particles.values():
            if p.spin not in (-1, 1, 2, 3):
                raise MartinExportError(f"{p.name}: spin {(p.spin - 1) / 2} is not supported")
            if p.is_fermion and p.self_conjugate:
                raise MartinExportError(
                    f"{p.name} is a Majorana fermion; MaRTIn's fermion lines are Dirac "
                    f"(Ff(antifermion, fermion, ...)) and this writer does not insert "
                    f"charge-conjugation matrices")
            if abs(p.color) not in (1, 3, 8):
                raise MartinExportError(f"{p.name}: colour representation {p.color} is not supported")
        widths = sorted({p.width for p in self.m.particles.values() if p.width})
        if widths:
            self.notes.append(f"Widths are not used (MaRTIn propagators have none): {', '.join(widths)}")

    def _field_names(self) -> Dict[str, str]:
        out = {}
        for p in self.m.particles.values():
            base = "f" + p.name.replace("~", "bar").replace("+", "p").replace("-", "m")
            base = re.sub(r"[^A-Za-z0-9]", "", base)
            out[p.name] = _unique(base, self.taken)
        return out

    def qfield(self, ufo_leg: str) -> str:
        """The QGRAF field for a UFO (outgoing) leg."""
        return self.fields[self.m.anti(ufo_leg)]

    def particle(self, name: str) -> Particle:
        return self.m.particles[name]

    # -- vertices ----------------------------------------------------------

    def _collect_vertices(self) -> List[_MVertex]:
        # model.py splits a vertex by coupling order; QGRAF wants one
        # vertex per set of fields, so they are joined again.
        joined: "OrderedDict[Tuple[str, ...], list]" = OrderedDict()
        seen: Dict[Tuple[str, ...], Tuple[str, ...]] = {}
        for v in self.m.vertices:
            key = tuple(sorted(v.legs))
            if key in seen and seen[key] != v.legs:
                raise MartinExportError(f"Vertices {seen[key]} and {v.legs} have the same "
                                        f"fields in different orders")
            seen[key] = v.legs
            joined.setdefault(v.legs, []).extend(v.terms)
        out = []
        for legs, terms in joined.items():
            fermions = [i for i, l in enumerate(legs) if self.particle(l).is_fermion]
            if not fermions:
                out.append(_MVertex(legs, tuple(terms), tuple(range(len(legs))), False))
                continue
            reason = None
            if len(fermions) == 4 and len(legs) == 4:
                try:
                    atoms = decompose(
                        legs, terms, lambda name: self._lorentz_terms(name, legs),
                        lambda k: self._leg_colour(legs[k - 1]),
                        lambda k: self.particle(legs[k - 1]).is_anti)
                except FourFermionError as exc:
                    reason = str(exc)
                else:
                    self.aux += [_Aux(legs, a) for a in atoms]
                    continue
            elif len(fermions) != 2:
                reason = f"{len(fermions)} fermions; only two, or four alone, are supported"
            elif self.particle(legs[fermions[0]]).is_anti == self.particle(legs[fermions[1]]).is_anti:
                reason = "violates fermion number; MaRTIn's fermion lines cannot carry it"
            if reason:
                if not self.drop_unsupported:
                    raise MartinExportError(f"Vertex {legs} {reason}")
                self.dropped.append((legs, reason))
                continue
            row, col = self._orientation(legs, terms)
            rest = [i for i in range(len(legs)) if i not in (row, col)]
            out.append(_MVertex(legs, tuple(terms), (row, col, *rest), True))
        return out

    def _leg_colour(self, leg: str) -> int:
        """A leg's colour representation: a UFO antiparticle carries its
        particle's colour, so an anti-triplet is read off is_anti."""
        p = self.particle(leg)
        return -p.color if (p.is_anti and abs(p.color) == 3) else p.color

    def _orientation(self, legs, terms) -> Tuple[int, int]:
        """(row leg, column leg), 0-based, from the first spinor chain."""
        for t in terms:
            for term in self._lorentz_terms(t.lorentz, legs):
                ends = _spinor_ends(term)
                if ends:
                    return ends[0] - 1, ends[1] - 1
        raise MartinExportError(f"Vertex {legs} has fermions but no spinor structure")

    def _lorentz_terms(self, name: str, legs) -> Tuple[TensorTerm, ...]:
        ls = self.m.lorentz.get(name)
        if ls is None or ls.terms is None:
            raise MartinExportError(f"Vertex {legs}: Lorentz structure {name} not understood")
        return ls.terms

    def _name_vertices(self) -> None:
        for n, v in enumerate(self.vertices, 1):
            if v.fermionic:
                v.vfunct = _unique(f"FV{n}", self.taken)
                v.vsym = _unique(f"vV{n}", self.taken)
            else:
                v.vfunct = _unique(f"V{n}", self.taken)
        for k, x in enumerate(self.aux, 1):
            # MaRTIn's convention for these names (RunMartin finds the
            # auxiliary fields by it): aux<k>, auxbar<k>.
            x.field, x.antifield = f"aux{k}", f"auxbar{k}"
            if {x.field, x.antifield} & self.taken:
                raise MartinExportError(f"auxiliary field name {x.field} is taken")
            self.taken |= {x.field, x.antifield}
            x.pfunct = _unique(f"Paux{k}", self.taken)
            x.vfunct = (_unique(f"FX{k}a", self.taken), _unique(f"FX{k}b", self.taken))
            x.vsym = (_unique(f"vX{k}a", self.taken), _unique(f"vX{k}b", self.taken))

    # -- symbols -----------------------------------------------------------

    def _name_symbols(self) -> None:
        """FORM symbols for couplings and for the parameters they use."""
        couplings = []
        for v in self.vertices:
            for t in v.terms:
                if t.coupling not in couplings:
                    couplings.append(t.coupling)
        for x in self.aux:
            for gc, _ in sorted(x.atom.weight):
                if gc not in couplings:
                    couplings.append(gc)
        self.coupling_symbol = {gc: _unique(gc.replace("_", ""), self.taken) for gc in couplings}

        # Every symbol ufoform's coupling translation can emit; each is
        # renamed below if MaRTIn already uses the name (ee, for one).
        known = (set(self.m.form_symbol.values()) | set(self.m.form_conj_symbol.values())
                 | set(self.m.sqrt_symbols.values()) | set(self.m.opaque_values))

        used: Set[str] = set()
        for gc in couplings:
            used |= set(re.findall(r"[A-Za-z]\w*", self.m.couplings_form[gc].form)) & known
        self.mass_params = sorted({p.mass for p in self.m.particles.values() if p.mass})
        used |= {self.m.form_symbol[p] for p in self.mass_params}
        used.discard("pi")

        self.rename: Dict[str, str] = {}
        for s in sorted(used):
            self.rename[s] = _unique(s, self.taken)
        self.coupling_text = {gc: self._renamed(self.m.couplings_form[gc].form) for gc in couplings}
        self.sqrt_rules = [(self.rename[s], self._renamed(arg))
                           for arg, s in self.m.sqrt_symbols.items() if s in self.rename]
        self.parameters = [self.rename[s] for s in sorted(used)]
        self.mass_symbol = {p: self.rename[self.m.form_symbol[p]] for p in self.mass_params}

    def _renamed(self, text: str) -> str:
        return re.sub(r"[A-Za-z]\w*", lambda mt: self.rename.get(mt.group(0), mt.group(0)), text)

    # -- QGRAF ---------------------------------------------------------------

    def propagators(self) -> List[Tuple[Particle, str]]:
        """(particle, pfunct) per particle-antiparticle pair, particle first."""
        out = []
        for p in self.m.particles.values():
            if p.is_anti:
                continue
            out.append((p, _unique("P" + self.fields[p.name], self.taken)))
        return out

    def qgraf_prop(self, props) -> str:
        lines = [f"* {self.qgraf_name}.prop.lag: propagators of model_{self.name}, written by",
                 f"* HEPTAPOD from the UFO {os.path.basename(os.path.normpath(self.m.ufo_dir))}.",
                 "* Fields are the UFO names with ~ + - spelled bar p m and an f in front.",
                 ""]
        for p, pf in props:
            sign = "-" if (p.is_fermion or p.ghost) else "+"
            mass = self.mass_symbol[p.mass] if p.mass else "M0"
            lines.append(f"  [{self.fields[p.name]},{self.fields[p.antiname]},{sign};"
                         f"pfunct='{pf}',m='{mass}']")
        if self.aux:
            lines += ["", "* Auxiliary fields of four-fermion vertices: contact lines, no",
                      "* denominator. A problem selects how many with iprop.", ""]
            for x in self.aux:
                lines.append(f"  [{x.field},{x.antifield},+;pfunct='{x.pfunct}',m='M0']")
        return _qgraf_text(lines)

    def qgraf_vrtx(self) -> str:
        lines = [f"* {self.qgraf_name}.vrtx.lag: vertices of model_{self.name}, written by",
                 f"* HEPTAPOD from the UFO {os.path.basename(os.path.normpath(self.m.ufo_dir))}.",
                 "* A UFO vertex [P1,...] (outgoing legs) is the QGRAF vertex of the fields",
                 "* anti(P1),...; fermion vertices list the row leg's field first.",
                 ""]
        for v in self.vertices:
            fields = ",".join(self.qfield(v.legs[i]) for i in v.order)
            lines.append(f"* UFO {' '.join(v.legs)}")
            lines.append(f"  [{fields};vfunct='{v.vfunct}']")
        for x in self.aux:
            lines.append(f"* UFO {' '.join(x.legs)}: chains {x.atom.a.row}->{x.atom.a.col}, "
                         f"{x.atom.b.row}->{x.atom.b.col}, colour {x.atom.colour}")
            for chain, aux, vf in ((x.atom.a, x.field, x.vfunct[0]), (x.atom.b, x.antifield, x.vfunct[1])):
                row, col = self.qfield(x.legs[chain.row - 1]), self.qfield(x.legs[chain.col - 1])
                lines.append(f"  [{row},{col},{aux};vfunct='{vf}']")
        return _qgraf_text(lines)

    # -- FORM: translation of one term ----------------------------------------

    def _color(self, v: _MVertex, term: TensorTerm, dummies: Dict) -> str:
        def idx(a: int, rep: str) -> str:
            if a > 0:
                return f"xx{v.position(a)}"
            key = (rep, a)
            if key not in dummies:
                pool = _COLOR_DUMMIES[rep]
                used = sum(1 for k in dummies if k[0] == rep)
                if used >= len(pool):
                    raise MartinExportError(f"Vertex {v.legs}: more summed colour indices "
                                            f"than MaRTIn declares")
                dummies[key] = pool[used]
            return dummies[key]

        parts = []
        for f in term.factors:
            if f.name == "T" and len(f.args) == 3:
                parts.append(f"Tcol({idx(f.args[1], 'F')},{idx(f.args[2], 'F')},{idx(f.args[0], 'A')})")
            elif f.name in ("f", "d") and len(f.args) == 3:
                fn = "Fcol" if f.name == "f" else "Cold"
                parts.append(f"{fn}({','.join(idx(a, 'A') for a in f.args)})")
            elif f.name == "Identity" and len(f.args) == 2:
                leg = next((a for a in f.args if a > 0), None)
                octet = leg is not None and abs(self.particle(v.legs[leg - 1]).color) == 8
                rep = "A" if octet else "F"
                fn = "Dadcol" if octet else "Dcol"
                # docolour names an external fundamental index J or j by
                # the slot it sits in, antifermion first; a delta is
                # symmetric, so its legs go in QGRAF order.
                args = sorted(f.args, key=lambda a: v.position(a) if a > 0 else 99)
                parts.append(f"{fn}({idx(args[0], rep)},{idx(args[1], rep)})")
            else:
                raise MartinExportError(f"Vertex {v.legs}: colour object {f.name}{f.args} "
                                        f"is not supported (T, f, d, Identity)")
        body = "*".join(parts) if parts else "1"
        return f"{term.coeff.to_form()}*{body}"

    def _lorentz(self, v: _MVertex, term: TensorTerm, line: Optional[str]) -> str:
        """One Lorentz term. ``line`` is the FORM spin line (`i') for a
        fermion vertex, None for a bosonic one."""
        dummies: Dict[int, str] = {}

        def lidx(a: int) -> str:
            if a > 0:
                p = self.particle(v.legs[a - 1])
                if not p.is_vector:
                    raise MartinExportError(f"Vertex {v.legs}: Lorentz index on leg {a}, "
                                            f"which is not a vector")
                return f"nu{v.position(a)}"
            if a not in dummies:
                if len(dummies) >= len(_LORENTZ_DUMMIES):
                    raise MartinExportError(f"Vertex {v.legs}: too many summed Lorentz indices")
                dummies[a] = _LORENTZ_DUMMIES[len(dummies)]
            return dummies[a]

        scalars, spinor = [], []
        for f in term.factors:
            if f.name == "Metric":
                scalars.append(f"d_({lidx(f.args[0])},{lidx(f.args[1])})")
            elif f.name == "P":
                scalars.append(f"(-v{v.position(f.args[1])}({lidx(f.args[0])}))")
            elif f.name in _SPINOR_OBJECTS:
                spinor.append(f)
            elif f.name == "Epsilon":
                raise MartinExportError(f"Vertex {v.legs}: Levi-Civita tensors are refused, "
                                        f"as in ufoform (the factor-i convention is not pinned)")
            else:
                raise MartinExportError(f"Vertex {v.legs}: Lorentz object {f.name} is not supported")

        dirac = []
        if spinor:
            if line is None:
                raise MartinExportError(f"Vertex {v.legs}: spinor objects without fermions")
            row, col = v.order[0] + 1, v.order[1] + 1
            ends = _spinor_ends(term)
            if ends != (row, col):
                raise MartinExportError(
                    f"Vertex {v.legs}: a Lorentz term is written for the opposite fermion "
                    f"flow; converting it needs charge conjugation, which is not implemented")
            by_row = {f.args[-2]: f for f in spinor}
            cur, n = row, 0
            while cur != col:
                f = by_row.get(cur)
                if f is None:
                    raise MartinExportError(f"Vertex {v.legs}: spinor chain broken at {cur}")
                n += 1
                if f.name == "Gamma":
                    dirac.append(f"g_({line},{lidx(f.args[0])})")
                elif f.name == "Gamma5":
                    dirac.append(f"G5{line}")
                elif f.name == "ProjM":
                    dirac.append(f"PL{line}")
                elif f.name == "ProjP":
                    dirac.append(f"PR{line}")
                elif f.name == "Sigma":
                    raise MartinExportError(f"Vertex {v.legs}: Sigma is not supported")
                cur = f.args[-1]
            if n != len(spinor):
                raise MartinExportError(f"Vertex {v.legs}: spinor objects outside the chain")
        if line is not None and not dirac:
            dirac.append(f"gi_({line})")
        return "*".join([term.coeff.to_form()] + scalars + dirac)

    # -- FORM: rules ---------------------------------------------------------

    def _vertex_pattern(self, v: _MVertex, fermion_line: bool) -> str:
        n = len(v.legs)
        moms = ",".join(f"v{k}?" for k in range(1, n + 1))
        if fermion_line:
            idx = ",".join(f"nu{k}?" for k in range(3, n + 1))
            return f"FL`i'(?a,{v.vsym},lorentz,{idx},mom,{moms})"
        legs = ",".join(f"xx{k}?" for k in range(1, n + 1))
        idx = ",".join(f"nu{k}?" for k in range(1, n + 1))
        return f"{v.vfunct}({legs},lorentz,{idx},mom,{moms})"

    def bosonic_rule(self, v: _MVertex) -> str:
        cdummies: Dict = {}
        terms = []
        for t in v.terms:
            colors = "+".join(self._color(v, c, cdummies) for c in t.color) if t.color else "1"
            lorentz = "+".join(self._lorentz(v, lt, None)
                               for lt in self._lorentz_terms(t.lorentz, v.legs))
            terms.append(f"  +{self.coupling_symbol[t.coupling]}*({colors})*({lorentz})")
        rhs = "\n".join(terms)
        head = f"* {v.vfunct}: UFO {list(v.legs)}"
        if cdummies:
            summed = ",".join(sorted(set(cdummies.values())))
            return (f"{head}\nrepeat;\nid once {self._vertex_pattern(v, False)} =\n{rhs};\n"
                    f"sum {summed};\nendrepeat;")
        return f"{head}\nid {self._vertex_pattern(v, False)} =\n{rhs};"

    def fermion_rules(self, v: _MVertex) -> Tuple[str, str]:
        """(GROUPTHEORY statement or "", INSERTFERMIONVERTICES statement)."""
        colors = {t.color for t in v.terms}
        if len(colors) != 1:
            raise MartinExportError(f"Vertex {v.legs}: colour structure differs between "
                                    f"terms; MaRTIn attaches a fermion vertex's colour "
                                    f"before its Dirac structure is known")
        color = next(iter(colors))
        group = ""
        if any(c.factors for c in color):
            dummies: Dict = {}
            text = "+".join(self._color(v, c, dummies) for c in color)
            if dummies:
                raise MartinExportError(f"Vertex {v.legs}: summed colour index on a fermion vertex")
            n = len(v.legs)
            legs = ",".join(f"xx{k}" for k in range(1, n + 1))
            pat = ",".join(f"xx{k}?" for k in range(1, n + 1))
            group = f"id {v.vfunct}({pat},?a) = {v.vfunct}({legs},?a)*({text});"
        terms = []
        for t in v.terms:
            lorentz = "+".join(self._lorentz(v, lt, "`i'")
                               for lt in self._lorentz_terms(t.lorentz, v.legs))
            terms.append(f"  +{self.coupling_symbol[t.coupling]}*({lorentz})")
        rule = (f"* {v.vfunct}: UFO {list(v.legs)}\n"
                f"id {self._vertex_pattern(v, True)} =\n  FL`i'(?a)*(\n" + "\n".join(terms) + ");")
        return group, rule

    def aux_rules(self, x: _Aux) -> Tuple[List[str], List[str], str]:
        """(GROUPTHEORY statements, INSERTFERMIONVERTICES statements,
        INSERTPROPAGATORS statement) of a four-fermion atom."""
        group, rules = [], []
        for side, chain in enumerate((x.atom.a, x.atom.b)):
            vf, vs = x.vfunct[side], x.vsym[side]
            if any(t[0] == "g" and t[1] != "S" for t in chain.tokens):
                raise MartinExportError(f"Vertex {x.legs}: a Lorentz index summed within one "
                                        f"chain of a four-fermion term is not supported")
            colours = [self._leg_colour(x.legs[chain.row - 1]), self._leg_colour(x.legs[chain.col - 1])]
            if x.atom.colour == "S" and 3 in colours:
                group.append(f"id {vf}(xx1?,xx2?,xx3?,?a) = {vf}(xx1,xx2,xx3,?a)*Dcol(xx1,xx2);")
            elif x.atom.colour == "O":
                i, j = ("xx1", "xx2") if colours[0] == 3 else ("xx2", "xx1")
                group.append(f"id {vf}(xx1?,xx2?,xx3?,?a) = {vf}(xx1,xx2,xx3,?a)*Tcol({i},{j},xx3);")
            weight = f"({weight_form(x.atom.weight, self.coupling_symbol)})*" if side == 0 else ""
            dirac = dirac_form(chain, "`i'", "nu3", [])
            rules.append(f"id FL`i'(?a,{vs},lorentz,nu3?,mom,v1?,v2?,v3?) =\n"
                         f"  FL`i'(?a)*{weight}{dirac};")
        lorentz = "d_(nu1,nu2)" if x.atom.shared else "1"
        colour = "*Dadcol(xx1,xx2)" if x.atom.colour == "O" else ""
        prop = (f"* {x.pfunct}: contact line of UFO {list(x.legs)}\n"
                f"id {x.pfunct}(xx1?pos_,xx2?pos_,lorentz,nu1?,nu2?,mom,?p,mass,M?,field,fname?) =\n"
                f"   {lorentz}{colour};")
        return group, [f"* {x.vfunct[0]}, {x.vfunct[1]}: UFO {list(x.legs)}"] + rules, prop

    def propagator_rule(self, p: Particle, pf: str) -> str:
        color = ""
        if abs(p.color) == 3:
            color = "*Dcol(xx1,xx2)"
        elif abs(p.color) == 8:
            color = "*Dadcol(xx1,xx2)"
        if p.is_fermion:
            return (f"id {pf}(xx1?pos_,xx2?pos_,lorentz,?x,mom,?p,mass,M?,field,fname?) =\n"
                    f"   i_*F(xx1,xx2,mom,?p,mass,M,field,fname)*Deno(?p,M){color};")
        if p.is_vector:
            return (f"id {pf}(xx1?pos_,xx2?pos_,lorentz,nu1?,nu2?,mom,?p,mass,M?,field,fname?) =\n"
                    f"   -i_*d_(nu1,nu2)*Deno(?p,M){color};")
        return (f"id {pf}(xx1?pos_,xx2?pos_,lorentz,?x,mom,?p,mass,M?,field,fname?) =\n"
                f"   i_*Deno(?p,M){color};")

    def polarization(self, sets: Dict[str, List[str]]) -> str:
        n = self.name
        out = [f"id dummyspinor(xx1?, xx2?neg_, xx3?neg_) = dummyspinor(xx1, nneg(-xx2), nneg(-xx3));",
               f"id pol(xx1?{n}fields, xx2?neg_, q1?) = pol(xx1, nneg(-xx2), q1);", ""]
        spinor_rules = []
        for kind, col in (("quark", "su3col, "), ("lepton", "")):
            particles, antis = f"{n}{kind}", f"{n}anti{kind}"
            if not sets[particles]:
                continue
            spinor_rules += [
                f"id pol(xx2?{particles},nneg(xx1?even_),q1?)*dummyspinor(xx3?, ?b, nneg(xx1?), ?c)*DIRAC(xx3?,?a)\n"
                f"   = UbarSp(xx2, {col}{'JJ[xx1], ' if col else ''}mom, q1)*DIRAC(xx3,?a)*dummyspinor(xx3, ?b, nneg(xx1), ?c);",
                f"id pol(xx2?{antis},nneg(xx1?even_),q1?)*dummyspinor(xx3?, ?b, nneg(xx1?), ?c)*DIRAC(xx3?,?a)\n"
                f"   = DIRAC(xx3,?a)*VSp(xx2, {col}{'jj[xx1], ' if col else ''}mom, q1)*dummyspinor(xx3, ?b, nneg(xx1), ?c);",
                f"id pol(xx2?{particles},nneg(xx1?odd_),q1?)*dummyspinor(xx3?, ?b, nneg(xx1?), ?c)*DIRAC(xx3?,?a)\n"
                f"   = DIRAC(xx3,?a)*USp(xx2, {col}{'jj[xx1], ' if col else ''}mom, q1)*dummyspinor(xx3, ?b, nneg(xx1), ?c);",
                f"id pol(xx2?{antis},nneg(xx1?odd_),q1?)*dummyspinor(xx3?, ?b, nneg(xx1?), ?c)*DIRAC(xx3?,?a)\n"
                f"   = VbarSp(xx2, {col}{'JJ[xx1], ' if col else ''}mom, q1)*DIRAC(xx3,?a)*dummyspinor(xx3, ?b, nneg(xx1), ?c);",
            ]
        if spinor_rules:
            out += ["repeat;"] + spinor_rules + ["endrepeat;", ""]
        out.append("id dummyspinor(?a) = 1;")
        out.append("")
        for p in self.m.particles.values():
            if p.ghost or p.is_fermion:
                continue
            f = self.fields[p.name]
            if p.is_vector:
                col = "su3col, bbb[xx2], " if abs(p.color) == 8 else ""
                out.append(f"id pol({f}, nneg(xx2?odd_), q1?) = ee({f}, {col}mom, q1, lorentz, mmuu[xx2]);")
                out.append(f"id pol({f}, nneg(xx2?even_), q1?) = eestar({f}, {col}mom, q1, lorentz, mmuu[xx2]);")
            elif p.color == 1:
                out.append(f"id pol({f}, nneg(xx2?odd_), q1?) = pol({f}, mom, q1, in);")
                out.append(f"id pol({f}, nneg(xx2?even_), q1?) = pol({f}, mom, q1, out);")
            else:
                self.notes.append(f"{p.name}: no external-leg rule for a coloured scalar")
        out.append(".sort")
        return "\n".join(out)

    # -- FORM: the file ------------------------------------------------------

    def form(self, props) -> str:
        n = self.name
        fields = [self.fields[p] for p in self.m.particles]
        external = [self.fields[p.name] for p in self.m.particles.values()
                    if not p.ghost and not (p.is_scalar and p.color != 1)]
        sets = {f"{n}quark": [], f"{n}antiquark": [], f"{n}lepton": [], f"{n}antilepton": []}
        for p in self.m.particles.values():
            if p.is_fermion:
                kind = "quark" if p.color != 1 else "lepton"
                sets[f"{n}{'anti' if p.is_anti else ''}{kind}"].append(self.fields[p.name])

        fermion_vertices = [v for v in self.vertices if v.fermionic]
        bosonic_vertices = [v for v in self.vertices if not v.fermionic]
        group, fermion_rules = [], []
        for v in fermion_vertices:
            g, r = self.fermion_rules(v)
            if g:
                group.append(g)
            fermion_rules.append(r)
        bosonic_rules = [self.bosonic_rule(v) for v in bosonic_vertices]
        aux_props = []
        for x in self.aux:
            g, r, pr = self.aux_rules(x)
            group += g
            fermion_rules.append("\n".join(r))
            aux_props.append(pr)
        aux_vf = [vf for x in self.aux for vf in x.vfunct]
        aux_vs = [vs for x in self.aux for vs in x.vsym]

        def decl(kw: str, names: Sequence[str]) -> str:
            if not names:
                return ""
            rows = [",".join(names[i:i + 8]) for i in range(0, len(names), 8)]
            return f"{kw} " + ",\n  ".join(rows) + ";"

        def fold(name: str, body: str) -> str:
            return f"*--#[ {name} :\n{body}\n*--#] {name} :\n"

        def listing(names: Sequence[str]) -> str:
            return "\n".join(f"{x}," for x in names)

        masses = sorted(self.mass_symbol.values(), key=lambda s: (self.mass_values[s], s))
        def_body = "\n".join(x for x in [
            '#define DIMENSION "4"', "",
            "* Fields", decl("s", fields + [f for x in self.aux for f in (x.field, x.antifield)]),
            decl(f"set {n}fields:", external),
            *[decl(f"set {k}:", v) for k, v in sets.items() if v],
            "s su3col;", "",
            "* Parameters, masses among them", decl("s", self.parameters), "",
            "* Propagator and vertex functions",
            decl("cf", [pf for _, pf in props] + [x.pfunct for x in self.aux]),
            decl("cf", [v.vfunct for v in self.vertices] + aux_vf), "",
            "* Fermion-vertex symbols (set to 1) and UFO couplings",
            decl("s", [v.vsym for v in fermion_vertices] + aux_vs),
            decl("s", list(self.coupling_symbol.values())),
        ] if x is not None)
        couplings = [f"id {v.vsym} = 1;" for v in fermion_vertices] + [f"id {vs} = 1;" for vs in aux_vs]
        couplings += [f"id {self.coupling_symbol[gc]} = {text};" for gc, text in self.coupling_text.items()]
        if self.sqrt_rules:
            couplings.append("repeat;")
            for sym, arg in self.sqrt_rules:
                couplings.append(f"  id {sym}^2 = {arg};")
                couplings.append(f"  id {sym}^-2 = 1/({arg});")
            couplings.append("endrepeat;")

        header = "\n".join([
            f"* model_{n}: MaRTIn model written by HEPTAPOD (tools/martin/from_ufo.py)",
            f"* from the UFO at {self.m.ufo_dir}",
            f"* restriction: {self.m.restriction or 'none'}; Feynman gauge, with ghosts.",
            f"* QGRAF files: {self.qgraf_name}.prop.lag, {self.qgraf_name}.vrtx.lag",
            "* Every vertex has an explicit rule; the generic-class folds are empty.",
            "* The GAUGE* variables of a problem file have no effect on this model.",
            "*", ""])
        empty_lists = [f for f in _LIST_FOLDS if f not in ("FF", "VERTICES")]
        parts = [
            header,
            fold("DEF", def_body),
            fold("POLARIZATION", self.polarization(sets)),
            fold("GROUPTHEORY", "\n".join(group)),
            fold("INSERTPROPAGATORS", "\n\n".join([self.propagator_rule(p, pf) for p, pf in props]
                                                    + aux_props)),
            fold("INSERTVERTICES", "\n\n".join(bosonic_rules) + "\n.sort\n\n" + PRECOLOUR_HOOK
                 + "#include docolour\n"),
            fold("INSERTFERMIONVERTICES", "\n\n".join(fermion_rules)),
            fold("FF", listing([v.vfunct for v in fermion_vertices] + aux_vf)),
            fold("VERTICES", listing([v.vsym for v in fermion_vertices] + aux_vs)),
            *[fold(f, "") for f in empty_lists],
            fold("AMASSES", f"set massorder: {','.join(masses)};\n#$massnum = {len(masses)};"),
            fold("INSERTCOUPLINGS", "\n".join(couplings)),
        ]
        return "\n".join(parts)

    @property
    def mass_values(self) -> Dict[str, float]:
        return {self.mass_symbol[p]: abs(complex(self.m.parameter_values[p])) for p in self.mass_params}

    def build(self) -> MartinModel:
        props = self.propagators()
        symbols = {gc: s for gc, s in self.coupling_symbol.items()}
        inverse = {v: k for k, v in self.m.form_symbol.items()}
        for old, new in self.rename.items():
            symbols[inverse.get(old, old)] = new
        return MartinModel(
            name=self.name, qgraf_name=self.qgraf_name,
            prop=self.qgraf_prop(props), vrtx=self.qgraf_vrtx(), form=self.form(props),
            fields=dict(self.fields), symbols=symbols, masses=self.mass_values,
            notes=self.notes)


_SPINOR_OBJECTS = ("Gamma", "Gamma5", "ProjM", "ProjP", "Identity", "Sigma")
_LIST_FOLDS = (
    "FF", "VERTICES", "VVgenCOUP", "vVVgenCOUP1", "vVVgenCOUP2", "vVVgenCOUP3",
    "SSgenCOUP", "vSSgenCOUP1", "vSSgenCOUP2", "VSgenCOUP", "vVSgenCOUP1",
    "VVVgenCOUP", "vVVVgenCOUP", "SVVgenCOUP", "vSVVgenCOUP", "SSSgenCOUP", "vSSSgenCOUP",
    "SSSSgenCOUP", "vSSSSgenCOUP", "VVSSgenCOUP", "vVVSSgenCOUP", "VVVVgenCOUP",
    "vVVVVgenCOUP", "VSSgenCOUP", "vVSSgenCOUP", "VGGgenCOUP", "vVGGgenCOUP",
    "VVCOUP", "VVACOUPV", "VVACOUPL", "VVACOUPR", "SCOUPV", "SACOUPV", "SACOUPLV", "SACOUPRV",
)


def _spinor_ends(term: TensorTerm) -> Optional[Tuple[int, int]]:
    """(row leg, column leg), 1-based, of a Lorentz term's spinor chain;
    None without one."""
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


#: Before docolour: a problem's PRECOLOUR fold, if it has one and it has
#: not run yet. docolour stops on a colour trace with open adjoint
#: indices, so a problem must be able to project colour before the first
#: docolour -- here, or in the problem's FOLD1 for a model without this.
PRECOLOUR_HOOK = """#ifdef `PRECOLOUR'
  #ifndef `PRECOLOURDONE'
    #define PRECOLOURDONE "1"
    #include `PROBLEM' # PRECOLOUR
    .sort
  #endif
#endif
"""


def _qgraf_text(lines: List[str]) -> str:
    """QGRAF file text, every line within QGRAF_LINE: comments wrapped, a
    long statement broken after a comma (QGRAF reads a statement across
    lines)."""
    out = []
    for line in lines:
        if len(line) <= QGRAF_LINE:
            out.append(line)
        elif line.startswith("*"):
            out += textwrap.wrap(line[1:].strip(), QGRAF_LINE - 2, initial_indent="* ",
                                 subsequent_indent="* ", break_on_hyphens=False)
        else:
            current = ""
            for piece in re.split(r"(?<=,)", line):
                if current and len(current) + len(piece) > QGRAF_LINE:
                    out.append(current)
                    current = "    "
                current += piece
            out.append(current)
            if any(len(l) > QGRAF_LINE for l in out[-2:]):
                raise MartinExportError(f"QGRAF statement cannot be split to {QGRAF_LINE} "
                                        f"characters: {line}")
    return "\n".join(out) + "\n"


def martin_model(model: Model, name: str, qgraf_name: Optional[str] = None,
                 drop_unsupported: bool = False) -> MartinModel:
    """Write a UFO model as a MaRTIn model.

    Args:
        model: A ufoform Model loaded with gauge="feynman", ghosts=True.
        name: The FORM model name (model_<name>; MODEL1 in a problem file).
        qgraf_name: The QGRAF file stem; defaults to ``name`` in lower case.
        drop_unsupported: leave out, instead of refusing, the vertices
            MaRTIn's fermion lines cannot carry -- fermion-number violating
            ones, and those with more than two fermions. Each is named in
            the notes: every result is then missing its diagrams, which is
            harmless only for processes that cannot contain it.

    Raises:
        MartinExportError: naming what the model uses that MaRTIn, or this
            writer, cannot express.
    """
    return _Writer(model, name, qgraf_name or name.lower(), drop_unsupported).build()
