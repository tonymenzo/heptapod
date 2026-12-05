"""
# lint.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Static checks of a MaRTIn model across its QGRAF and FORM files.

A MaRTIn model is read positionally in several places, and MaRTIn does not
check the correspondences. Its manual (arXiv:2401.04033, sec. 5.2.2): "If
the ordering of functions and symbols is not in exact correspondence, the
Feynman rules will be inserted in a wrong way." gengraph concatenates each
list fold, model after model, into one FORM set and pairs entries by index,
so a single short list in one model shifts every later pairing.

What is checked, without running anything:

  structure    every fold MaRTIn #includes is present, once, closed;
               QGRAF statements parse, and no QGRAF line is longer than
               the 80 characters QGRAF reads
  declarations fields, masses, pfunct and vfunct, vertex and coupling
               symbols are declared in a DEF fold
  propagators  every pfunct has an `id` rule in INSERTPROPAGATORS
  fermions     fermion vertices list the antifermion first, the fermion
               second, and are all in FF; FF and VERTICES have equal length
  generic      each generic class's parallel lists have equal length
  alignment    a VERTICES symbol in a vector-coupling list (VVCOUP,
               VVACOUPV) must belong, by position, to an FF vertex whose
               third leg is a vector; one in a scalar list (SCOUPV,
               SACOUPV) to a vertex whose third leg is a scalar. This is
               the check that sees a misaligned FF/VERTICES pair, which
               MaRTIn would silently turn into wrong Feynman rules.
  bosonic      functions in generic bosonic classes belong to vertices of
               the right spins in the order the class requires (SVV:
               scalar first; VVSS: vectors first; VSS, VGG: vector first)
  coverage     every vertex is substituted somewhere
  masses       AMASSES orders every non-zero mass, and $massnum is its size
  external     every field has an external-leg rule in POLARIZATION
               (a warning: an internal-only field needs none)

SPINS are read from the FORM propagator rules, since QGRAF marks Dirac
fermions and ghosts alike as anticommuting: a fermion propagator must use
MaRTIn's numerator function F(...) (manual sec. 5.2.4), and a vector
propagator carries a metric d_(...).
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .model_files import (
    LIST_FOLDS, REQUIRED_FOLDS, FormModel, QgrafModel, read_form, read_qgraf,
)


@dataclass
class Finding:
    severity: str             # "error" or "warning"
    check: str
    message: str
    file: str = ""
    line: int = 0

    def as_dict(self) -> dict:
        out = {"severity": self.severity, "check": self.check, "message": self.message}
        if self.file:
            out["file"] = self.file
        if self.line:
            out["line"] = self.line
        return out


#: Generic bosonic classes: function fold, coupling folds, and the spins of
#: the legs in QGRAF order. "S" is any Lorentz-scalar leg -- scalars and
#: ghosts alike, as the SM's SSS class holds h-ghost-ghost vertices.
BOSONIC_CLASSES = {
    "VVgenCOUP": (("vVVgenCOUP1", "vVVgenCOUP2", "vVVgenCOUP3"), "VV"),
    "SSgenCOUP": (("vSSgenCOUP1", "vSSgenCOUP2"), "SS"),
    "VSgenCOUP": (("vVSgenCOUP1",), "VS"),
    "VVVgenCOUP": (("vVVVgenCOUP",), "VVV"),
    "SVVgenCOUP": (("vSVVgenCOUP",), "SVV"),
    "SSSgenCOUP": (("vSSSgenCOUP",), "SSS"),
    "SSSSgenCOUP": (("vSSSSgenCOUP",), "SSSS"),
    "VVSSgenCOUP": (("vVVSSgenCOUP",), "VVSS"),
    "VVVVgenCOUP": (("vVVVVgenCOUP",), "VVVV"),
    "VSSgenCOUP": (("vVSSgenCOUP",), "VSS"),
    "VGGgenCOUP": (("vVGGgenCOUP",), "VSS"),
}

#: Generic fermion couplings: the vertex-symbol fold, the parallel folds,
#: and the spin the vertex's third leg must have.
FERMION_CLASSES = {
    "VVCOUP": ((), "V"),
    "VVACOUPV": (("VVACOUPL", "VVACOUPR"), "V"),
    "SCOUPV": ((), "S"),
    "SACOUPV": (("SACOUPLV", "SACOUPRV"), "S"),
}

_NUMBER = re.compile(r"^[+-]?\d+(/\d+)?$")


def lint_files(qgraf_files: Sequence[str], form_files: Sequence[str]) -> List[Finding]:
    """Lint one MaRTIn model (or several loaded together) from its files."""
    return Linter(read_qgraf(list(qgraf_files)), [read_form(f) for f in form_files]).run()


class Linter:
    def __init__(self, qgraf: QgrafModel, forms: List[FormModel]):
        self.qgraf = qgraf
        self.forms = forms
        self.findings: List[Finding] = []
        self.declared: Dict[str, Set[str]] = {}
        for f in forms:
            for kind, names in f.declarations().items():
                self.declared.setdefault(kind, set()).update(names)
        self.sets: Dict[str, List[str]] = {}
        for f in forms:
            self.sets.update(f.set_members())

    def _add(self, severity, check, message, file="", line=0):
        self.findings.append(Finding(severity, check, message, file, line))

    # -- classification ---------------------------------------------------

    def _propagator_rules(self) -> Dict[str, List[str]]:
        rules: Dict[str, List[str]] = {}
        for f in self.forms:
            for name, rhs in f.substitution_targets("INSERTPROPAGATORS").items():
                rules.setdefault(name, []).extend(rhs)
        return rules

    def _kinds(self) -> Dict[str, str]:
        """field name -> "F" (Dirac fermion), "G" (ghost), "V", "S", or "?"."""
        rules = self._propagator_rules()
        kinds = {}
        for p in self.qgraf.propagators:
            rhs = " ".join(rules.get(p.pfunct, []))
            if not rhs:
                kind = "?"
            elif p.fermionic:
                kind = "F" if re.search(r"\bF\s*\(", rhs) else "G"
            else:
                kind = "V" if re.search(r"\bd_\s*\(", rhs) else "S"
            kinds[p.field] = kinds[p.antifield] = kind
        return kinds

    # -- checks ---------------------------------------------------------------

    def run(self) -> List[Finding]:
        self._structure()
        kinds = self._kinds()
        self._declarations()
        self._propagators()
        self._fermion_vertices(kinds)
        self._lists_and_alignment(kinds)
        self._bosonic(kinds)
        self._masses()
        self._external(kinds)
        return self.findings

    def _structure(self):
        for path, line, text in self.qgraf.problems:
            self._add("error", "qgraf-syntax", text, path, line)
        for f in self.forms:
            for fold in REQUIRED_FOLDS:
                if fold not in f.folds:
                    self._add("error", "fold-missing",
                              f"fold {fold} is missing; MaRTIn #includes it", f.path)
            for fold in f.duplicate_folds:
                self._add("error", "fold-duplicate", f"fold {fold} appears twice",
                          f.path, f.fold_lines.get(fold, 0))
            for fold in f.unclosed_folds:
                self._add("error", "fold-unclosed", f"fold {fold} is never closed",
                          f.path, f.fold_lines.get(fold, 0))

    def _declarations(self):
        symbols = self.declared.get("symbol", set())
        cfunctions = self.declared.get("cfunction", set())
        for p in self.qgraf.propagators:
            for name in {p.field, p.antifield}:
                if name not in symbols:
                    self._add("error", "field-undeclared",
                              f"field {name} is not declared as a symbol in DEF", p.file, p.line)
            if p.mass and p.mass != "M0" and p.mass not in symbols:
                self._add("error", "mass-undeclared",
                          f"mass {p.mass} of {p.field} is not declared as a symbol", p.file, p.line)
            if p.pfunct not in cfunctions:
                self._add("error", "pfunct-undeclared",
                          f"pfunct {p.pfunct} is not declared as a commuting function", p.file, p.line)
        for v in self.qgraf.vertices:
            if v.vfunct not in cfunctions:
                self._add("error", "vfunct-undeclared",
                          f"vfunct {v.vfunct} is not declared as a commuting function", v.file, v.line)

    def _propagators(self):
        rules = self._propagator_rules()
        for p in self.qgraf.propagators:
            if p.pfunct not in rules:
                self._add("error", "pfunct-unsubstituted",
                          f"pfunct {p.pfunct} of {p.field} has no `id {p.pfunct}(...)` rule "
                          f"in INSERTPROPAGATORS", p.file, p.line)

    def _fermion_vertices(self, kinds):
        fields = self.qgraf.field_map()
        ff = set()
        for f in self.forms:
            ff.update(f.list_fold("FF"))
        for v in self.qgraf.vertices:
            unknown = [x for x in v.fields if x not in fields]
            if unknown:
                self._add("error", "vertex-unknown-field",
                          f"vertex {list(v.fields)} uses {', '.join(unknown)}, "
                          f"which no propagator defines", v.file, v.line)
                continue
            positions = [i for i, x in enumerate(v.fields) if kinds.get(x) == "F"]
            if not positions:
                continue
            if positions != [0, 1]:
                self._add("error", "fermion-order",
                          f"vertex {list(v.fields)}: the two fermions must be the first two "
                          f"fields (antifermion, fermion)", v.file, v.line)
                continue
            first, second = fields[v.fields[0]], fields[v.fields[1]]
            if first.field != first.antifield and v.fields[0] != first.antifield:
                self._add("error", "fermion-order",
                          f"vertex {list(v.fields)}: the first field must be an antifermion "
                          f"({v.fields[0]} is the fermion of [{first.field},{first.antifield}])",
                          v.file, v.line)
            if second.field != second.antifield and v.fields[1] != second.field:
                self._add("error", "fermion-order",
                          f"vertex {list(v.fields)}: the second field must be a fermion "
                          f"({v.fields[1]} is the antifermion of [{second.field},{second.antifield}])",
                          v.file, v.line)
            if v.vfunct not in ff:
                self._add("error", "ff-missing",
                          f"fermion vertex {list(v.fields)} has vfunct {v.vfunct}, which is "
                          f"not listed in any FF fold", v.file, v.line)

    def _lists_and_alignment(self, kinds):
        by_vfunct: Dict[str, List] = {}
        for v in self.qgraf.vertices:
            by_vfunct.setdefault(v.vfunct, []).append(v)
        symbols = self.declared.get("symbol", set())

        for f in self.forms:
            ff, vertices = f.list_fold("FF"), f.list_fold("VERTICES")
            if len(ff) != len(vertices):
                self._add("error", "ff-vertices-length",
                          f"FF has {len(ff)} entries and VERTICES {len(vertices)}: MaRTIn pairs "
                          f"them by position", f.path, f.fold_lines.get("VERTICES", 0))
            for fold, entries in (("FF", ff), ("VERTICES", vertices)):
                dupes = sorted({e for e in entries if entries.count(e) > 1})
                if dupes:
                    self._add("error", "list-duplicate",
                              f"{fold} lists {', '.join(dupes)} more than once", f.path,
                              f.fold_lines.get(fold, 0))
            for name in ff:
                vs = by_vfunct.get(name, [])
                if not vs:
                    # Harmless to MaRTIn (the pairing is kept), and the SM lists
                    # vertices its QGRAF file has commented out; but worth seeing.
                    self._add("warning", "ff-unknown",
                              f"FF lists {name}, the vfunct of no QGRAF vertex", f.path,
                              f.fold_lines.get("FF", 0))
                elif not any(kinds.get(x) == "F" for v in vs for x in v.fields):
                    self._add("error", "ff-not-fermionic",
                              f"FF lists {name}, whose vertices have no fermions", f.path,
                              f.fold_lines.get("FF", 0))
            for name in vertices:
                if name not in symbols:
                    self._add("error", "vertex-symbol-undeclared",
                              f"VERTICES symbol {name} is not declared", f.path,
                              f.fold_lines.get("VERTICES", 0))

            # Generic fermion couplings: equal lengths, known symbols, and the
            # spin of the third leg of the vertex each symbol is paired with.
            paired = dict(zip(vertices, ff))
            substituted = set()
            for head, (parallel, spin) in FERMION_CLASSES.items():
                entries = f.list_fold(head)
                substituted.update(entries)
                for other in parallel:
                    others = f.list_fold(other)
                    if len(others) != len(entries):
                        self._add("error", "generic-length",
                                  f"{head} has {len(entries)} entries and {other} {len(others)}: "
                                  f"they are paired by position", f.path, f.fold_lines.get(other, 0))
                    for e in others:
                        if not _NUMBER.match(e) and e not in symbols:
                            self._add("error", "coupling-undeclared",
                                      f"{other} entry {e} is neither a number nor a declared "
                                      f"symbol", f.path, f.fold_lines.get(other, 0))
                for e in entries:
                    if e not in vertices:
                        self._add("error", "generic-unknown-symbol",
                                  f"{head} lists {e}, which is not in VERTICES", f.path,
                                  f.fold_lines.get(head, 0))
                        continue
                    fn = paired.get(e)
                    for v in by_vfunct.get(fn, []):
                        rest = [kinds.get(x, "?") for x in v.fields[2:]]
                        want = "V" if spin == "V" else "S"
                        ok = len(rest) == 1 and (rest[0] == want or (want == "S" and rest[0] == "G"))
                        if not ok and "?" not in rest:
                            self._add(
                                "error", "alignment",
                                f"{head} makes {e} a {'vector (gamma^mu)' if spin == 'V' else 'scalar'} "
                                f"coupling, but by position {e} is paired with {fn}, the vertex "
                                f"{list(v.fields)} whose remaining legs are "
                                f"{''.join(rest) or 'none'}: FF and VERTICES are probably "
                                f"misaligned", f.path, f.fold_lines.get("VERTICES", 0))
            manual = f.code("INSERTFERMIONVERTICES")
            for e in vertices:
                if e not in substituted and not re.search(rf"\b{re.escape(e)}\b", manual):
                    self._add("error", "fermion-vertex-unsubstituted",
                              f"vertex symbol {e} is in no generic fermion fold and not used in "
                              f"INSERTFERMIONVERTICES; MaRTIn will stop with a leftover fermion line",
                              f.path, f.fold_lines.get("VERTICES", 0))

    def _bosonic(self, kinds):
        by_vfunct: Dict[str, List] = {}
        for v in self.qgraf.vertices:
            by_vfunct.setdefault(v.vfunct, []).append(v)
        symbols = self.declared.get("symbol", set())
        generic: Set[str] = set()
        manual = " ".join(f.code("INSERTVERTICES") for f in self.forms)

        for f in self.forms:
            for head, (couplings, pattern) in BOSONIC_CLASSES.items():
                entries = f.list_fold(head)
                generic.update(entries)
                for fold in couplings:
                    values = f.list_fold(fold)
                    if len(values) != len(entries):
                        self._add("error", "generic-length",
                                  f"{head} has {len(entries)} entries and {fold} {len(values)}: "
                                  f"they are paired by position", f.path, f.fold_lines.get(fold, 0))
                    for e in values:
                        if not _NUMBER.match(e) and e not in symbols:
                            self._add("error", "coupling-undeclared",
                                      f"{fold} entry {e} is neither a number nor a declared symbol",
                                      f.path, f.fold_lines.get(fold, 0))
                for fn in entries:
                    vs = by_vfunct.get(fn)
                    if not vs:
                        self._add("warning", "generic-unknown-function",
                                  f"{head} lists {fn}, the vfunct of no QGRAF vertex", f.path,
                                  f.fold_lines.get(head, 0))
                        continue
                    for v in vs:
                        spins = "".join("S" if kinds.get(x) in ("S", "G") else kinds.get(x, "?")
                                        for x in v.fields)
                        if "?" not in spins and spins != pattern:
                            self._add(
                                "error", "generic-shape",
                                f"{head} expects legs {pattern} in that order, but {fn} is the "
                                f"vertex {list(v.fields)} with legs {spins}", v.file, v.line)

        for v in self.qgraf.vertices:
            if any(kinds.get(x) == "F" for x in v.fields):
                continue
            if v.vfunct not in generic and not re.search(rf"\b{re.escape(v.vfunct)}\s*\(", manual):
                self._add("error", "vertex-unsubstituted",
                          f"vertex {list(v.fields)} ({v.vfunct}) is in no generic class and has "
                          f"no rule in INSERTVERTICES", v.file, v.line)

    def _masses(self):
        masses = {p.mass for p in self.qgraf.propagators if p.mass and p.mass != "M0"}
        ordered: List[str] = []
        count: Optional[int] = None
        for f in self.forms:
            text = f.code("AMASSES")
            m = re.search(r"set\s+massorder\s*:([^;]*);", text, re.I)
            if m:
                ordered += [x.strip() for x in m.group(1).split(",") if x.strip()]
            n = re.search(r"#\$massnum\s*=\s*(\d+)", text)
            if n:
                count = int(n.group(1))
        missing = sorted(masses - set(ordered))
        if missing:
            self._add("error", "mass-order",
                      f"AMASSES does not order {', '.join(missing)}; the two-loop master "
                      f"integrals need the hierarchy of every mass")
        if count is not None and count != len(ordered):
            self._add("error", "mass-count",
                      f"$massnum is {count} but massorder has {len(ordered)} entries")

    def _external(self, kinds):
        text = " ".join(f.code("POLARIZATION") for f in self.forms)
        mentioned = set(re.findall(r"[A-Za-z]\w*", text))
        covered = set(mentioned)
        for name, members in self.sets.items():
            if name in mentioned:
                covered.update(members)
        for p in self.qgraf.propagators:
            # Ghosts, and the contact lines from_ufo writes for
            # four-fermion vertices, are never external.
            if kinds.get(p.field) == "G" or re.match(r"aux\d+$", p.field):
                continue
            for name in {p.field, p.antifield}:
                if name not in covered:
                    self._add("warning", "no-external-rule",
                              f"{name} has no rule in POLARIZATION, so it cannot be an "
                              f"external particle", p.file, p.line)


def summarise(findings: List[Finding]) -> Tuple[int, int]:
    errors = sum(f.severity == "error" for f in findings)
    return errors, len(findings) - errors
