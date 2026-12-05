"""
# slha.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The precedence of a run card's forced decays over the SLHA in an LHE header.

Pythia reads the <slha> block of an LHE header at initialisation, after the
card (SLHA:readFrom = 1, the default). A DECAY block there replaces the decay
table the card set with oneChannel, onMode, onIfAny and the like, and a DECAY
with zero width, as MadGraph writes for a particle it left undecayed, makes
the particle stable: the card's forced decays are silently dropped. A MASS
entry for a particle the card defined with zero width does the same.

`card_precedence` finds the particles the card forces a decay for that the
header also has a DECAY block for, and returns a copy of the header's SLHA
without those DECAY blocks (and without the MASS entries and QNUMBERS blocks
of the particles whose mass the card sets itself), for Pythia to read with
SLHA:readFrom = 2 in place of the header. Everything else in the header is
read as before.
"""

import gzip
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .card import FALSE_WORDS, parse_card_line

# The particle-data properties through which a card forces or edits a decay
# table. A channel-level key (23:3:onMode) counts as well.
_DECAY_KEYS = {
    "onechannel",
    "addchannel",
    "maydecay",
    "onmode",
    "onifany",
    "onifall",
    "onifmatch",
    "offifany",
    "offifall",
    "offifmatch",
    "onposifany",
    "onposifall",
    "onposifmatch",
    "onnegifany",
    "onnegifall",
    "onnegifmatch",
}
# The keys through which a card sets a particle's mass.
_MASS_KEYS = {"new", "all", "m0"}

# Pythia ignores SLHA MASS and DECAY input for ids below 1000000 whose
# default mass is below SLHA:minMassSM (100 GeV): the light quarks, the
# leptons, the gluon, photon, Z and W. A card forcing a Z decay is safe.
_PROTECTED = set(range(1, 25)) - {6}


def card_particles(card_text: str) -> Tuple[Set[int], Set[int], Dict[str, str]]:
    """The ids the card forces a decay for, the ids whose mass it sets, and
    its SLHA:* settings (lowercased keys, last value wins)."""
    forced: Set[int] = set()
    massed: Set[int] = set()
    slha: Dict[str, str] = {}
    for raw in card_text.splitlines():
        parsed = parse_card_line(raw)
        if parsed is None:
            continue
        kind, key, value = parsed
        if kind == "setting":
            if key.startswith("slha:"):
                slha[key] = value
            continue
        parts = key.split(":")
        if len(parts) < 2 or not parts[0].lstrip("-").isdigit():
            continue
        pid = abs(int(parts[0]))
        prop = parts[-1]
        if len(parts) == 3 and parts[1].isdigit():
            forced.add(pid)
        elif prop in _DECAY_KEYS:
            if prop == "maydecay" and value.lower() in FALSE_WORDS:
                continue
            forced.add(pid)
        elif prop in _MASS_KEYS:
            massed.add(pid)
    return forced, massed, slha


def lhe_slha(path: str, max_lines: int = 200000) -> Optional[str]:
    """The <slha> block of an LHE file's header, or None."""
    opener = gzip.open if str(path).endswith(".gz") else open
    out: List[str] = []
    inside = False
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for k, line in enumerate(fh):
            low = line.strip().lower()
            if not inside:
                if low.startswith("<init") or low.startswith("<event") or k > max_lines:
                    return None
                if "<slha>" in low:
                    inside = True
                    rest = line.split(">", 1)[1] if ">" in line else ""
                    if rest.strip():
                        out.append(rest)
                continue
            if "</slha>" in low:
                head = line[: line.lower().find("</slha>")]
                if head.strip():
                    out.append(head)
                return "".join(out)
            out.append(line)
    return None


def _ints(tokens: Iterable[str]) -> List[int]:
    out = []
    for t in tokens:
        try:
            out.append(int(t))
        except ValueError:
            break
    return out


def decay_ids(slha_text: str) -> Set[int]:
    """The |ids| with a DECAY block."""
    out = set()
    for line in slha_text.splitlines():
        tok = line.split("#", 1)[0].split()
        if len(tok) >= 2 and tok[0].upper() == "DECAY":
            ids = _ints(tok[1:2])
            if ids:
                out.add(abs(ids[0]))
    return out


def strip_slha(
    slha_text: str, decays: Set[int], masses: Set[int], qnumbers: Set[int]
) -> str:
    """The SLHA without the DECAY blocks of `decays`, the MASS entries of
    `masses` and the QNUMBERS blocks of `qnumbers` (all |PDG id|)."""
    out: List[str] = []
    block: Tuple[str, Optional[int]] = ("", None)
    skip = False
    for line in slha_text.splitlines():
        tok = line.split("#", 1)[0].split()
        head = tok[0].upper() if tok else ""
        if head in ("BLOCK", "DECAY"):
            name = head if head == "DECAY" else (tok[1].upper() if len(tok) > 1 else "")
            ids = _ints(tok[1:2] if head == "DECAY" else tok[2:3])
            block = (name, abs(ids[0]) if ids else None)
            skip = (name == "DECAY" and block[1] in decays) or (
                name == "QNUMBERS" and block[1] in qnumbers
            )
        elif block[0] == "MASS" and tok:
            ids = _ints(tok[:1])
            if ids and abs(ids[0]) in masses:
                continue
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"


def card_precedence(card_text: str, lhe_path: str) -> Optional[Dict[str, object]]:
    """What it takes for the card's forced decays to survive the LHE's SLHA.

    Returns None when nothing is at stake (no SLHA in the header, the card
    forces no decay the header has a DECAY block for, or the card already
    chose where SLHA is read from), else {"ids": the overridden |ids|,
    "slha": the header's SLHA without their DECAY blocks}.
    """
    forced, massed, settings = card_particles(card_text)
    if not forced:
        return None
    if "slha:readfrom" in settings:  # the card chose the source itself
        return None
    try:
        slha = lhe_slha(lhe_path)
    except OSError:
        return None
    if not slha:
        return None
    protected = set() if "slha:minmasssm" in settings else _PROTECTED
    ids = sorted((forced & decay_ids(slha)) - protected)
    if not ids:
        return None
    own = set(ids) & massed
    return {"ids": ids, "slha": strip_slha(slha, set(ids), own, own)}
