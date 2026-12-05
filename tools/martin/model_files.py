"""
# model_files.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Reading MaRTIn model files: QGRAF propagators and vertices, and the folds
of a FORM model file.

A MaRTIn model is two halves that must agree (MaRTIn manual, arXiv:2401.04033,
section 5):

  QGRAF  model.prop.lag   [field, antifield, +|-; pfunct='F', m='M']
         model.vrtx.lag   [field, field, ...; vfunct='V']
  FORM   model_NAME       about fifty folds  *--#[ NAME : ... *--#] NAME :
                          none of which may be omitted

This module only reads; lint.py checks. Nothing here runs FORM or QGRAF.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

#: Every fold a FORM model file must contain: the folds MaRTIn's code
#: #includes from it (code/main.frm, code/prc/*, at MaRTIn 21b1b15). The
#: manual: "None of these folds may be omitted from the file." The empty
#: template also carries SACOUPLM and SACOUPRM, which no code includes and
#: the shipped model_SM omits, so they are not required.
REQUIRED_FOLDS = (
    "DEF", "POLARIZATION", "GROUPTHEORY", "INSERTPROPAGATORS", "INSERTVERTICES",
    "INSERTFERMIONVERTICES", "FF", "VERTICES",
    "VVgenCOUP", "vVVgenCOUP1", "vVVgenCOUP2", "vVVgenCOUP3",
    "SSgenCOUP", "vSSgenCOUP1", "vSSgenCOUP2",
    "VSgenCOUP", "vVSgenCOUP1",
    "VVVgenCOUP", "vVVVgenCOUP",
    "SVVgenCOUP", "vSVVgenCOUP",
    "SSSgenCOUP", "vSSSgenCOUP",
    "SSSSgenCOUP", "vSSSSgenCOUP",
    "VVSSgenCOUP", "vVVSSgenCOUP",
    "VVVVgenCOUP", "vVVVVgenCOUP",
    "VSSgenCOUP", "vVSSgenCOUP",
    "VGGgenCOUP", "vVGGgenCOUP",
    "VVCOUP", "VVACOUPV", "VVACOUPL", "VVACOUPR",
    "SCOUPV", "SACOUPV", "SACOUPLV", "SACOUPRV",
    "AMASSES", "INSERTCOUPLINGS",
)

#: Folds that are comma-separated lists, read positionally by MaRTIn.
LIST_FOLDS = tuple(f for f in REQUIRED_FOLDS if f not in (
    "DEF", "POLARIZATION", "GROUPTHEORY", "INSERTPROPAGATORS", "INSERTVERTICES",
    "INSERTFERMIONVERTICES", "AMASSES", "INSERTCOUPLINGS"))

_FOLD_OPEN = re.compile(r"^\*--#\[\s*([A-Za-z0-9_]+)\s*:")
_FOLD_CLOSE = re.compile(r"^\*--#\]\s*([A-Za-z0-9_]+)\s*:")


@dataclass
class Propagator:
    field: str
    antifield: str
    fermionic: bool           # QGRAF '-': Dirac fermions AND ghosts
    pfunct: str
    mass: str
    line: int
    file: str


@dataclass
class Vertex:
    fields: Tuple[str, ...]
    vfunct: str
    line: int
    file: str


@dataclass
class QgrafModel:
    propagators: List[Propagator] = field(default_factory=list)
    vertices: List[Vertex] = field(default_factory=list)
    problems: List[Tuple[str, int, str]] = field(default_factory=list)   # (file, line, text)

    def field_map(self) -> Dict[str, Propagator]:
        """Every field and antifield name -> its propagator."""
        out = {}
        for p in self.propagators:
            out[p.field] = p
            out[p.antifield] = p
        return out


_QGRAF_STATEMENT = re.compile(r"\[([^\]]*)\]")
_KEYWORD = re.compile(r"(\w+)\s*=\s*'([^']*)'")


def _strip_qgraf_comment(line: str) -> str:
    # QGRAF model files take * and % as comment starters at the beginning
    # of a line; MaRTIn's files use both.
    stripped = line.lstrip()
    return "" if stripped.startswith(("*", "%")) else line


#: QGRAF reads records of at most 80 characters (srec = 81 in its
#: source) and stops on a longer one with "line too long".
QGRAF_LINE = 80


def read_qgraf(paths: List[str]) -> QgrafModel:
    """Read QGRAF model files, propagators and vertices in any split; a
    statement may run over several lines, as QGRAF allows."""
    model = QgrafModel()
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        # The text without comments, and for each character the line it is on.
        text, line_of = [], []
        for n, raw in enumerate(lines, 1):
            if len(raw) > QGRAF_LINE:
                model.problems.append((path, n, f"line of {len(raw)} characters; QGRAF reads "
                                                f"at most {QGRAF_LINE} and stops on a longer one"))
            line = _strip_qgraf_comment(raw) + "\n"
            text.append(line)
            line_of += [n] * len(line)
        text = "".join(text)
        for m in _QGRAF_STATEMENT.finditer(text):
            n = line_of[m.start()]
            body = " ".join(m.group(1).split())
            head, _, tail = body.partition(";")
            parts = [p.strip() for p in head.split(",") if p.strip()]
            keys = dict(_KEYWORD.findall(tail))
            if "pfunct" in keys:
                if len(parts) != 3 or parts[2] not in ("+", "-"):
                    model.problems.append((path, n, f"propagator not [f, F, +|-]: {body}"))
                    continue
                model.propagators.append(Propagator(
                    parts[0], parts[1], parts[2] == "-", keys["pfunct"],
                    keys.get("m", ""), n, path))
            elif "vfunct" in keys:
                model.vertices.append(Vertex(tuple(parts), keys["vfunct"], n, path))
            else:
                model.problems.append((path, n, f"neither pfunct nor vfunct: {body}"))
    return model


@dataclass
class FormModel:
    path: str
    folds: Dict[str, str] = field(default_factory=dict)          # name -> body
    fold_lines: Dict[str, int] = field(default_factory=dict)     # name -> first line
    duplicate_folds: List[str] = field(default_factory=list)
    unclosed_folds: List[str] = field(default_factory=list)

    def code(self, name: str, preprocessor: bool = True) -> str:
        """A fold's body with comment lines removed, and preprocessor lines
        too when ``preprocessor`` is False. A preprocessor instruction
        (#define, #ifdef, ...) fills its line and takes no semicolon, so
        left in it would join the next statement."""
        keep = []
        for l in self.folds.get(name, "").splitlines():
            stripped = l.lstrip()
            if stripped.startswith("*"):
                continue
            if not preprocessor and stripped.startswith("#"):
                continue
            keep.append(l)
        return "\n".join(keep)

    def list_fold(self, name: str) -> List[str]:
        """A positional list fold as its entries, in order."""
        text = self.code(name)
        return [t.strip() for t in text.replace("\n", " ").split(",") if t.strip()]

    def declarations(self) -> Dict[str, Set[str]]:
        """Names declared in DEF, by kind: symbol, cfunction, function,
        index, vector, set. FORM keywords may be abbreviated (s, cf, ...)."""
        kinds = {"symbol": set(), "cfunction": set(), "function": set(),
                 "index": set(), "vector": set(), "set": set()}
        text = self.code("DEF", preprocessor=False)
        for statement in text.split(";"):
            statement = " ".join(statement.split())
            if not statement or statement.startswith("#"):
                continue
            keyword, _, rest = statement.partition(" ")
            kind = _declaration_kind(keyword)
            if kind is None:
                continue
            if kind == "set":
                name = rest.split(":", 1)[0].strip()
                if name:
                    kinds["set"].add(name)
                continue
            for item in _split_top_level(rest):
                name = re.split(r"[(=\s]", item.strip(), 1)[0]
                if name:
                    kinds[kind].add(name)
        return kinds

    def set_members(self) -> Dict[str, List[str]]:
        """Members of every set declared in DEF."""
        out = {}
        for statement in self.code("DEF", preprocessor=False).split(";"):
            statement = " ".join(statement.split())
            keyword, _, rest = statement.partition(" ")
            if _declaration_kind(keyword) == "set" and ":" in rest:
                name, members = rest.split(":", 1)
                out[name.strip()] = [m.strip() for m in members.split(",") if m.strip()]
        return out

    def substitution_targets(self, fold: str) -> Dict[str, List[str]]:
        """``id NAME(...) = RHS;`` statements in a fold: NAME -> [RHS, ...]."""
        out: Dict[str, List[str]] = {}
        for statement in self.code(fold, preprocessor=False).split(";"):
            m = re.match(r"\s*(?:id|identify)\s+(?:once\s+|many\s+|all\s+)?([A-Za-z]\w*)\s*\(",
                         statement, re.I)
            if m and "=" in statement:
                out.setdefault(m.group(1), []).append(statement.split("=", 1)[1])
        return out


_KINDS = (
    ("cfunction", ("cf", "cfunction", "cfunctions", "commuting")),
    ("function", ("f", "function", "functions")),
    ("symbol", ("s", "sym", "symbol", "symbols")),
    ("index", ("i", "index", "indices", "idx")),
    ("vector", ("v", "vector", "vectors")),
    ("set", ("set", "sets")),
)


def _declaration_kind(keyword: str) -> Optional[str]:
    k = keyword.lower()
    for kind, spellings in _KINDS:
        if k in spellings:
            return kind
    return None


def _split_top_level(text: str) -> List[str]:
    """Split on commas outside parentheses."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def read_form(path: str) -> FormModel:
    """Read the folds of a FORM model file."""
    model = FormModel(path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    current: Optional[str] = None
    body: List[str] = []
    for n, line in enumerate(lines, 1):
        opened = _FOLD_OPEN.match(line)
        closed = _FOLD_CLOSE.match(line)
        if opened:
            if current is not None:
                model.unclosed_folds.append(current)
            current, body = opened.group(1), []
            if current in model.folds:
                model.duplicate_folds.append(current)
            model.fold_lines[current] = n
        elif closed and current is not None:
            model.folds[current] = "\n".join(body)
            current = None
        elif current is not None:
            body.append(line)
    if current is not None:
        model.unclosed_folds.append(current)
    return model
