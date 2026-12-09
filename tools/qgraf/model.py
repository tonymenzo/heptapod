"""
# model.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
A UFO model as QGRAF reads it: the propagators and vertices, with no
Feynman rules. Enough to generate, count and draw diagrams.

Fields are the UFO names with ~ + - spelled bar p m and an f in front
(t~ -> ftbar, W+ -> fWp), the names WriteMartinModel gives them. A UFO
vertex lists outgoing legs; QGRAF's vertex lists the fields that enter
it, so each vertex is written with the antiparticles of the UFO's legs.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tools.ufo import parse_particles
from tools.ufoform.model import Model, ModelError

QGRAF_LINE = 80


class QgrafModelError(ValueError):
    """The UFO model, or a field named in it, cannot be used."""


@dataclass(frozen=True)
class Field:
    """One UFO particle as a QGRAF field."""
    name: str                # QGRAF field
    anti: str                # QGRAF field of the antiparticle
    ufo: str                 # UFO particle name
    kind: str                # fermion, vector, gluon, scalar, ghost, tensor
    is_anti: bool
    self_conjugate: bool
    massive: bool
    pdg: int
    tex: str                 # LaTeX, without the dollars


#: LaTeX for the Standard Model, by PDG code: MadGraph's UFOs say 'a' for
#: the photon and 've' for a neutrino.
_SM_TEX = {
    1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t",
    11: "e^-", 12: r"\nu_e", 13: r"\mu^-", 14: r"\nu_\mu", 15: r"\tau^-", 16: r"\nu_\tau",
    21: "g", 22: r"\gamma", 23: "Z", 24: "W^+", 25: "H", 250: "G^0", 251: "G^+",
    -11: "e^+", -13: r"\mu^+", -15: r"\tau^+", -24: "W^-", -251: "G^-",
}


def _sm_tex(pdg: int) -> Optional[str]:
    if pdg in _SM_TEX:
        return _SM_TEX[pdg]
    if -pdg in _SM_TEX and (1 <= -pdg <= 6 or -pdg in (12, 14, 16)):
        return rf"\bar{{{_SM_TEX[-pdg]}}}"
    return None


def _clean_tex(text: str, fallback: str) -> str:
    """A UFO texname made safe to typeset: balanced braces and no stray
    characters, or the particle's name as upright text."""
    text = str(text or "").strip().strip("$")
    safe = bool(text) and text.count("{") == text.count("}") and not re.search(r"[#%&$]|\\(?:input|include|write|def|catcode|csname)", text)
    if safe and re.fullmatch(r"[A-Za-z0-9\\{}^_+\-~'*/()., ]+", text):
        text = re.sub(r"(?<![\\A-Za-z{^_])([A-Za-z]{2,})(?![A-Za-z}])", r"\\mathrm{\1}", text)
        return re.sub(r"~", r"\\sim ", text)
    return r"\mathrm{" + re.sub(r"[^A-Za-z0-9+\-]", "", fallback).replace("~", "") + "}"


def field_name(ufo_name: str) -> str:
    """The QGRAF field for a UFO particle name (before uniqueness)."""
    body = ufo_name.replace("~", "bar").replace("+", "p").replace("-", "m")
    return "f" + re.sub(r"[^A-Za-z0-9]", "", body)


@dataclass
class QgrafModel:
    """Propagators and vertices for QGRAF, and what each field is."""
    ufo_dir: str
    gauge: str
    fields: Dict[str, Field]                      # QGRAF field -> Field
    by_ufo: Dict[str, str]                        # UFO particle name -> QGRAF field
    vertices: List[Tuple[str, ...]]               # each a tuple of QGRAF fields
    notes: List[str] = field(default_factory=list)

    def resolve(self, name: str) -> str:
        """A QGRAF field from a UFO particle name or a QGRAF field name."""
        name = name.strip()
        if name in self.by_ufo:
            return self.by_ufo[name]
        if name in self.fields:
            return name
        lowered = {k.lower(): v for k, v in self.by_ufo.items()}
        if name.lower() in lowered and sum(k.lower() == name.lower() for k in self.by_ufo) == 1:
            return lowered[name.lower()]
        known = ", ".join(sorted(self.by_ufo))
        raise QgrafModelError(f"no particle {name!r} in this model; it has: {known}")

    def text(self) -> str:
        """The model file: propagators, then vertices."""
        lines = [f"* QGRAF model written by HEPTAPOD from the UFO {os.path.basename(self.ufo_dir)}",
                 f"* ({self.gauge} gauge). Fields are the UFO names with ~ + - spelled bar p m",
                 "* and an f in front.", ""]
        done: Set[str] = set()
        for f in self.fields.values():
            if f.name in done:
                continue
            done.update((f.name, f.anti))
            sign = "-" if f.kind in ("fermion", "ghost") else "+"
            first = f if not f.is_anti else self.fields[f.anti]
            lines.append(f"  [{first.name},{first.anti},{sign}]")
        lines.append("")
        lines += ["  [" + ",".join(v) + "]" for v in self.vertices]
        return wrap(lines)


def wrap(lines: Sequence[str]) -> str:
    """QGRAF text with every line within its 80 characters: a long statement
    is broken after a comma, which QGRAF reads across lines."""
    out: List[str] = []
    for line in lines:
        if len(line) <= QGRAF_LINE:
            out.append(line)
            continue
        current = ""
        for piece in re.split(r"(?<=,)", line):
            if current and len(current) + len(piece) > QGRAF_LINE:
                out.append(current)
                current = "    "
            current += piece
        out.append(current)
    return "\n".join(out) + "\n"


def _kind(p) -> str:
    if p.ghost:
        return "ghost"
    if p.is_fermion:
        return "fermion"
    if p.is_vector:
        return "gluon" if abs(p.color) == 8 else "vector"
    if p.is_scalar:
        return "scalar"
    return "tensor"


def load(ufo_dir: str, gauge: str = "unitary", restriction: Optional[str] = "default",
         exclude: Sequence[str] = ()) -> QgrafModel:
    """The QGRAF model of a UFO.

    gauge 'unitary' leaves out Goldstone bosons and ghosts, which is what a
    drawn diagram usually wants; 'feynman' keeps them, which is what a loop
    calculation in that gauge sums. exclude names further particles (UFO
    names) to leave out, with every vertex that holds one.
    """
    if gauge not in ("unitary", "feynman"):
        raise QgrafModelError(f"gauge must be 'unitary' or 'feynman', got {gauge!r}")
    try:
        try:
            m = Model(ufo_dir, gauge=gauge, restriction=restriction, ghosts=gauge == "feynman")
        except ModelError as exc:
            if gauge != "feynman" or "unitary" not in str(exc):
                raise
            m = Model(ufo_dir, gauge="unitary", restriction=restriction)      # a UFO with no Goldstones
            gauge = "unitary"
    except ModelError as exc:
        raise QgrafModelError(str(exc)) from exc
    tex = {str(r["name"]): r for r in parse_particles(os.path.join(ufo_dir, "particles.py"))}
    dropped = set()
    for name in exclude:
        if name not in m.particles:
            raise QgrafModelError(f"exclude names {name!r}, which is not a particle of this model")
        dropped.update((name, m.particles[name].antiname))
    keep = {n: p for n, p in m.particles.items()
            if n not in dropped and (gauge == "feynman" or not (p.goldstone or p.ghost))}
    names: Dict[str, str] = {}
    taken: Set[str] = set()
    for n in keep:
        cand = field_name(n)
        while cand in taken:
            cand += "x"
        taken.add(cand)
        names[n] = cand
    fields: Dict[str, Field] = {}
    for n, p in keep.items():
        rec = tex.get(n) or tex.get(p.antiname) or {}
        raw = rec.get("texname") if n in tex else rec.get("antitexname")
        fields[names[n]] = Field(
            name=names[n], anti=names[p.antiname], ufo=n, kind=_kind(p), is_anti=p.is_anti,
            self_conjugate=p.self_conjugate, massive=bool(p.mass), pdg=p.pdg if not p.is_anti or p.pdg < 0 else -p.pdg,
            tex=_sm_tex(p.pdg if not p.is_anti or p.pdg < 0 else -p.pdg) or _clean_tex(raw, n))
    vertices, seen = [], set()
    for v in m.vertices:
        if any(leg not in keep for leg in v.legs):
            continue
        entering = tuple(names[m.particles[leg].antiname] for leg in v.legs)
        key = tuple(sorted(entering))
        if key not in seen:                    # QGRAF wants one vertex per set of fields
            seen.add(key)
            vertices.append(entering)
    if not vertices:
        raise QgrafModelError("no vertex of this model is left")
    return QgrafModel(os.path.abspath(ufo_dir), gauge, fields, names, vertices, list(m.notes))
