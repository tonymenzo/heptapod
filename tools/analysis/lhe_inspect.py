"""
# lhe_inspect.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Summarize Les Houches event files without converting them: the <init> block,
the event weights, the scales, the resonance line shapes and the final-state
content, plus a cross-check of the resonance masses against a Pythia card.
"""

from __future__ import annotations

import gzip
import math
import re
from array import array
from collections import Counter
from typing import Any, Dict, List, Optional

# Names for the summary only; anything else is reported by number.
_NAMES = {
    1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t", 11: "e", 12: "nu_e",
    13: "mu", 14: "nu_mu", 15: "tau", 16: "nu_tau", 21: "g", 22: "gamma",
    23: "Z", 24: "W", 25: "h",
}
_CHARGED_LEPTONS = (11, 13)

# POWHEG-BOX input keys that set a resonance mass and width. These are the
# hvq names (tdec/* are its decay parameters); other processes use their own.
_POWHEG_MASS_KEYS = {
    6: ("qmass", "tdec/twidth"),
    24: ("tdec/wmass", "tdec/wwidth"),
}


def _name(pid: int) -> str:
    return _NAMES.get(abs(pid), str(abs(pid)))


def _open(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _fortran_float(text: str) -> float:
    return float(text.lower().replace("d", "e"))


# ====================================================================== #
# ============================ <init> block ============================ #
# ====================================================================== #

def _init_process(row: List[str]) -> Dict[str, Any]:
    """One process line of <init>: XSECUP XERRUP XMAXUP LPRUP."""
    return {
        "id": int(row[3]),
        "xsec_pb": float(row[0]),
        "xerr_pb": float(row[1]),
        "xmax": float(row[2]),
    }


def parse_init(lines: List[str]) -> Dict[str, Any]:
    """The <init> block: beams, PDFs, weighting strategy and processes."""
    rows = [
        ln.split() for ln in lines
        if ln.strip() and not ln.lstrip().startswith(("<", "#"))
    ]
    if not rows or len(rows[0]) < 10:
        raise ValueError("malformed <init> block")
    head = rows[0]
    procs = [_init_process(row) for row in rows[1:1 + int(head[9])]]
    return {
        "beams": [
            {"id": int(head[0]), "energy_GeV": float(head[2])},
            {"id": int(head[1]), "energy_GeV": float(head[3])},
        ],
        "pdf_group": [int(head[4]), int(head[5])],
        "pdf_set": [int(head[6]), int(head[7])],
        "idwtup": int(head[8]),
        "processes": procs,
        "xsec_pb": sum(p["xsec_pb"] for p in procs),
        "xerr_pb": math.sqrt(sum(p["xerr_pb"] ** 2 for p in procs)),
    }


def _quantiles(values: array, probs=(0.0, 0.1, 0.5, 0.9, 1.0)) -> Dict[str, Any]:
    """n, mean and linearly interpolated quantiles, keyed p0, p10, ..."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    data = sorted(values)
    out: Dict[str, Any] = {"n": n, "mean": sum(data) / n}
    for p in probs:
        x = p * (n - 1)
        lo = int(math.floor(x))
        hi = min(lo + 1, n - 1)
        out[f"p{round(100 * p)}"] = data[lo] + (data[hi] - data[lo]) * (x - lo)
    return out


# ====================================================================== #
# ============================ Scanning ================================ #
# ====================================================================== #

class LHEAccumulator:
    """Running sums over the events of one or more LHE files."""

    def __init__(self) -> None:
        self.n_events = 0
        self.sum_w = 0.0
        self.sum_w2 = 0.0
        self.n_neg = 0
        self.sum_w_neg = 0.0
        self.n_zero = 0
        self.abs_w_min = math.inf
        self.abs_w_max = 0.0
        self.scales = array("d")
        self.nup = Counter()
        self.idprup = Counter()
        self.masses: Dict[int, array] = {}
        self.final_ids = Counter()
        self.n_leptons = Counter()
        self.n_malformed = 0

    def add_event(self, nup: int, idprup: int, w: float, scale: float) -> None:
        """The event line: NUP IDPRUP XWGTUP SCALUP ..."""
        self.n_events += 1
        self.nup[nup] += 1
        self.idprup[idprup] += 1
        self.sum_w += w
        self.sum_w2 += w * w
        if w < 0:
            self.n_neg += 1
            self.sum_w_neg += w
        elif w == 0:
            self.n_zero += 1
        self.abs_w_min = min(self.abs_w_min, abs(w))
        self.abs_w_max = max(self.abs_w_max, abs(w))
        self.scales.append(scale)

    def add_particle(self, pid: int, status: int, mass: float) -> int:
        """One particle line; returns 1 for a final charged lepton."""
        if status == 1:
            self.final_ids[pid] += 1
            return int(abs(pid) in _CHARGED_LEPTONS)
        if status == 2:
            self.masses.setdefault(abs(pid), array("d")).append(mass)
        return 0

    def end_event(self, malformed: bool, leptons: int) -> None:
        self.n_malformed += malformed
        self.n_leptons[leptons] += 1


def starts_tag(line: str, tag: str) -> bool:
    """True when line opens with the element tag ("<init", "</init"), followed
    by ">", "/" or a space: <init> matches, <initrwgt> does not."""
    if not line.startswith(tag):
        return False
    nxt = line[len(tag):len(tag) + 1]
    return nxt == "" or nxt in ">/ \t\r\n"


class _FileScan:
    """Line-by-line state machine over one LHE file:
    header -> init -> body, and ev_head -> event inside the body."""

    def __init__(self, acc: LHEAccumulator, max_events: int) -> None:
        self.acc, self.max_events = acc, max_events
        self.header: List[str] = []
        self.init_lines: List[str] = []
        self.state = "header"
        self.n_here, self.sum_w_here = 0, 0.0
        self.complete = False
        self.expected = self.seen = self.leptons = 0
        self.handlers = {
            "header": self._header, "init": self._init, "body": self._body,
            "ev_head": self._ev_head, "event": self._event,
        }

    def feed(self, line: str) -> bool:
        """Consume one line; False when max_events stops the scan."""
        return self.handlers[self.state](line) is not False

    def _header(self, line: str) -> None:
        if starts_tag(line, "<init"):
            self.state = "init"
        elif len(self.header) < 5000:
            self.header.append(line)

    def _init(self, line: str) -> None:
        if starts_tag(line, "</init"):
            self.state = "body"
        else:
            self.init_lines.append(line)

    def _body(self, line: str):
        if line.startswith("<event"):
            if self.max_events and self.acc.n_events >= self.max_events:
                return False
            self.state = "ev_head"
        elif line.startswith("</LesHouchesEvents"):
            self.complete = True

    def _ev_head(self, line: str) -> None:
        f = line.split()
        if not f:
            return
        self.expected, self.seen, self.leptons = int(f[0]), 0, 0
        w = float(f[2])
        self.acc.add_event(self.expected, int(f[1]), w, float(f[3]))
        self.n_here += 1
        self.sum_w_here += w
        self.state = "event"

    def _event(self, line: str) -> None:
        if line.startswith("</event"):
            self.acc.end_event(self.seen != self.expected, self.leptons)
            self.state = "body"
            return
        if self.seen >= self.expected or line[:1] in ("#", "<"):
            return  # reweighting / comment lines after the record
        f = line.split()
        if len(f) < 11:
            return
        self.seen += 1
        self.leptons += self.acc.add_particle(int(f[0]), int(f[1]), float(f[10]))

    def summary(self) -> Dict[str, Any]:
        if self.state == "event":
            self.acc.n_malformed += 1  # file ends inside an event
        stopped = bool(self.max_events and not self.complete
                       and self.acc.n_events >= self.max_events)
        return {
            "header": "".join(self.header),
            "init": parse_init(self.init_lines) if self.init_lines else None,
            "n_events": self.n_here,
            "sum_w": self.sum_w_here,
            "complete": self.complete,
            "stopped_early": stopped,
        }


def scan_file(
    path: str, acc: LHEAccumulator, max_events: int = 0
) -> Dict[str, Any]:
    """Stream one LHE file into acc. Returns the file's header text (up to
    <init>), its parsed <init>, its own event and weight counts, and whether
    the closing </LesHouchesEvents> tag was seen."""
    scan = _FileScan(acc, max_events)
    with _open(path) as fp:
        for line in fp:
            if not scan.feed(line):
                break
    return scan.summary()


# ====================================================================== #
# ========================= Header parsing ============================= #
# ====================================================================== #

def parse_generator(header: str) -> Dict[str, Any]:
    """Generator name, and its input values where the header echoes them:
    POWHEG-BOX's powheg.input, MadGraph's SLHA MASS and DECAY blocks."""
    if "POWHEG-BOX" in header or "powheg.input" in header:
        out = _powheg_generator(header)
    elif "<MGVersion>" in header or "MadGraph" in header:
        out = _madgraph_generator(header)
    elif "Sherpa" in header or "SHERPA" in header:
        out = {"name": "Sherpa"}
    else:
        out = {"name": "unknown"}
    named = re.findall(r"<weight\s+id=['\"]([^'\"]+)['\"]", header)
    if named:
        out["named_weights"] = {"count": len(named), "first": named[:5]}
    return out


def _powheg_card(header: str) -> Optional[Dict[str, str]]:
    """The powheg.input POWHEG-BOX echoes into the header, as key: value."""
    m = re.search(
        r"powheg\.input contained:\s*\n(.*?)\nEnd of powheg\.input content",
        header, re.S,
    )
    if not m:
        return None
    card: Dict[str, str] = {}
    for raw in m.group(1).splitlines():
        body = re.split(r"[!#]", raw, maxsplit=1)[0].split()
        if len(body) >= 2:
            card[body[0]] = body[1]
    return card


def _powheg_masses(card: Dict[str, str]) -> Dict[int, Dict[str, float]]:
    masses = {}
    for pid, (mkey, wkey) in _POWHEG_MASS_KEYS.items():
        if mkey in card:
            entry = {"m0": _fortran_float(card[mkey])}
            if wkey in card:
                entry["width"] = _fortran_float(card[wkey])
            masses[pid] = entry
    return masses


def _powheg_generator(header: str) -> Dict[str, Any]:
    name = "POWHEG-BOX-V2" if "POWHEG-BOX-V2" in header else "POWHEG-BOX"
    out: Dict[str, Any] = {"name": name}
    card = _powheg_card(header)
    if card is not None:
        out["card"] = card
        masses = _powheg_masses(card)
        if masses:
            out["masses"] = masses
    return out


def _slha_masses(header: str) -> Dict[int, Dict[str, float]]:
    """m0 from the SLHA MASS block and widths from DECAY lines, by |id|."""
    masses: Dict[int, Dict[str, float]] = {}
    block = re.search(r"(?is)^\s*block\s+mass\b(.*?)(?=^\s*(block|decay)\b)",
                      header, re.M)
    if block:
        for raw in block.group(1).splitlines():
            f = raw.split("#")[0].split()
            if len(f) >= 2 and f[0].lstrip("-").isdigit():
                masses.setdefault(abs(int(f[0])), {})["m0"] = float(f[1])
    for d in re.finditer(r"(?im)^\s*decay\s+(-?\d+)\s+([-+.\deE]+)", header):
        masses.setdefault(abs(int(d.group(1))), {})["width"] = float(d.group(2))
    return masses


def _madgraph_generator(header: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": "MadGraph5_aMC@NLO"}
    v = re.search(r"<MGVersion>\s*#?\s*([\w.]+)", header)
    if v:
        out["version"] = v.group(1)
    masses = _slha_masses(header)
    if masses:
        out["masses"] = masses
    return out
