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

import datetime
import glob
import gzip
import json
import math
import os
import re
from array import array
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from orchestral.tools.base.field_utils import RuntimeField, StateField
from orchestral.tools.base.tool import BaseTool

SCHEMA_VERSION = "lhe-inspect-1.0"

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


# ====================================================================== #
# ============================ Summaries =============================== #
# ====================================================================== #

def _finding(severity: str, message: str, suggestion: str) -> Dict[str, str]:
    return {"severity": severity, "message": message, "suggestion": suggestion}


def _file_findings(per_file: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Truncated files, and files whose beams or IDWTUP differ from the
    first file's."""
    out = [
        _finding("warning", f"{f['path']} has no closing </LesHouchesEvents> "
                 "tag: the file is truncated (a run still writing, or "
                 "killed).", "regenerate or exclude the file; Pythia stops "
                 "at the last complete event")
        for f in per_file if not f["complete"] and not f["stopped_early"]
    ]
    ref = next((f["init"] for f in per_file if f["init"]), None)
    for f in per_file[1:]:
        other = f["init"]
        if ref is None or other is None:
            continue
        if other["beams"] != ref["beams"] or other["idwtup"] != ref["idwtup"]:
            out.append(_finding(
                "warning", f"{f['path']} has different beams or IDWTUP from "
                "the first file: these are not runs of the same sample",
                "inspect and shower them separately"))
    return out


def _weight_stats(acc: LHEAccumulator) -> Dict[str, Any]:
    n = acc.n_events
    mean = acc.sum_w / n
    var = max(acc.sum_w2 / n - mean * mean, 0.0)
    spread = acc.abs_w_max - acc.abs_w_min
    denominator = acc.sum_w - 2 * acc.sum_w_neg
    return {
        "n_events": n,
        "sum": acc.sum_w,
        "mean": mean,
        "mean_err": math.sqrt(var / n) if n > 1 else 0.0,
        "n_negative": acc.n_neg,
        "negative_fraction": acc.n_neg / n,
        "negative_sum_fraction": (
            -acc.sum_w_neg / denominator if denominator else 0.0
        ),
        "n_zero": acc.n_zero,
        "abs_min": acc.abs_w_min if n else None,
        "abs_max": acc.abs_w_max,
        "unweighted": acc.abs_w_max > 0 and spread <= 1e-6 * acc.abs_w_max,
        "n_effective": (acc.sum_w ** 2 / acc.sum_w2) if acc.sum_w2 else 0.0,
    }


def _normalization(stats, per_file, init) -> Dict[str, Any]:
    """How the <init> cross section relates to the weights: the mean weight
    (POWHEG), the weight sum of each file (MadGraph), or unclear."""
    mean, xsec = stats["mean"], init["xsec_pb"]
    tol = max(0.01, 3 * stats["mean_err"] / abs(mean)) if mean else 0.01
    if xsec and abs(mean / xsec - 1) < tol:
        return {"normalization": "mean weight = <init> cross section",
                "xsec_from_weights_pb": mean}
    sums = [f["sum_w"] for f in per_file if f["n_events"]]
    xsecs = [f["init"]["xsec_pb"] for f in per_file if f["init"]]
    if xsecs and len(sums) == len(xsecs) and all(
        x and abs(s / x - 1) < 0.01 for s, x in zip(sums, xsecs)
    ):
        return {"normalization": "weight sum per file = <init> cross section",
                "xsec_from_weights_pb": sum(sums) / len(sums)}
    return {"normalization": "unclear"}


def _weight_findings(acc, init) -> List[Dict[str, str]]:
    out = []
    if acc.n_neg and init is not None:
        out.append(_finding(
            "note", f"{acc.n_neg} events "
            f"({100 * acc.n_neg / acc.n_events:.2f}%) have negative weights "
            f"(IDWTUP = {init['idwtup']}). Every histogram must use the "
            "signed event weight.", "Rivet and the generation tools do; a "
            "hand-written analysis must too"))
    if acc.n_malformed:
        out.append(_finding(
            "warning", f"{acc.n_malformed} events have a particle count "
            "different from their NUP", "the file is damaged; regenerate it"))
    return out


def summarize_weights(acc, per_file, init) -> Dict[str, Any]:
    stats = _weight_stats(acc)
    if init is not None:
        stats.update(_normalization(stats, per_file, init))
    return stats


def summarize_resonances(acc: LHEAccumulator) -> List[Dict[str, Any]]:
    """Per status-2 |id|: median, mean, and the IQR as a width estimate."""
    out = []
    for pid in sorted(acc.masses, key=lambda p: -len(acc.masses[p])):
        q = _quantiles(acc.masses[pid], (0.25, 0.5, 0.75))
        iqr = q["p75"] - q["p25"]
        out.append({
            "id": pid,
            "name": _name(pid),
            "count": q["n"],
            "mass_median": q["p50"],
            "mass_mean": q["mean"],
            "width_from_iqr": iqr,
            "fixed_mass": iqr <= 1e-9 * max(abs(q["p50"]), 1.0),
        })
    return out


def summarize_final_state(acc: LHEAccumulator) -> Dict[str, Any]:
    n, nup = acc.n_events, acc.nup
    abs_ids = Counter()
    for pid, count in acc.final_ids.items():
        abs_ids[abs(pid)] += count
    return {
        "particles_per_event": {
            "min": min(nup), "max": max(nup),
            "mean": sum(k * v for k, v in nup.items()) / n,
        },
        "charged_lepton_multiplicity": {
            str(k): v / n for k, v in sorted(acc.n_leptons.items())
        },
        "most_common_ids": [
            {"id": pid, "name": _name(pid), "per_event": c / n}
            for pid, c in abs_ids.most_common(12)
        ],
        "process_ids": {str(k): v for k, v in acc.idprup.most_common(10)},
    }


# ====================================================================== #
# ===================== Pythia card cross-check ======================== #
# ====================================================================== #

def card_particle_values(text: str, card_dir: Optional[str]) -> Dict[int, Dict[str, float]]:
    """m0 and mWidth set in a Pythia card (includes followed), by |id|."""
    from tools.pythia.card import read_statements

    statements, _ = read_statements(text, card_dir=card_dir)
    out: Dict[int, Dict[str, float]] = {}
    for s in statements:
        if s.kind != "particle":
            continue
        pid, _, prop = s.key.partition(":")
        if prop not in ("m0", "mwidth") or not pid.lstrip("-").isdigit():
            continue
        try:
            value = float(s.value)
        except ValueError:
            continue
        out.setdefault(abs(int(pid)), {})["m0" if prop == "m0" else "width"] = value
    return out


def pythia_defaults(ids: Iterable[int]) -> Tuple[Optional[str], Dict[int, Dict[str, float]]]:
    """Pythia's own m0 and mWidth for ids, from the installed Python
    interface (pythia8mc, else pythia8). (None, {}) when neither imports."""
    for module in ("pythia8mc", "pythia8"):
        try:
            mod = __import__(module)
            pythia = mod.Pythia("", False)
        except Exception:
            continue
        pd = pythia.particleData
        version = None
        try:
            version = f"{pythia.settings.parm('Pythia:versionNumber'):.3f}"
        except Exception:
            pass
        return f"{module} {version}" if version else module, {
            pid: {"m0": pd.m0(pid), "width": pd.mWidth(pid)}
            for pid in ids if pd.isParticle(pid)
        }
    return None, {}


def _pythia_value(row, prop, pid, card, defaults, source) -> None:
    """row's pythia_<prop> and where it comes from: card, default, unknown."""
    if prop in card.get(pid, {}):
        value, origin = card[pid][prop], "card"
    elif prop in defaults.get(pid, {}):
        value, origin = defaults[pid][prop], f"default ({source})"
    else:
        value, origin = None, ("not set in the card; Pythia's default "
                               "unknown (no Pythia Python interface)")
    row[f"pythia_{prop}"] = value
    row[f"pythia_{prop}_from"] = origin


def _card_row(res, gen_masses, card, defaults, source) -> Dict[str, Any]:
    pid = res["id"]
    row: Dict[str, Any] = {
        "id": pid, "name": res["name"], "count": res["count"],
        "lhe_mass_median": res["mass_median"],
        "lhe_width_from_iqr": res["width_from_iqr"],
    }
    if pid in gen_masses:
        row["generator_input"] = gen_masses[pid]
    for prop in ("m0", "width"):
        _pythia_value(row, prop, pid, card, defaults, source)
    return row


def _mass_tolerance(res, m0: float, width: Optional[float]) -> float:
    if res["fixed_mass"]:
        return max(1e-4 * abs(m0), 1e-3)
    gamma = width if width else res["width_from_iqr"]
    # Standard error of a Breit-Wigner median is pi*Gamma/(4 sqrt(n)).
    n = res["count"]
    return max(0.15 * gamma, 3 * math.pi * gamma / (4 * math.sqrt(n)), 0.01)


def _mass_finding(row, median: float, m0: float) -> Dict[str, str]:
    generator_m0 = row.get("generator_input", {}).get("m0", round(median, 3))
    return _finding(
        "warning", f"{row['name']} (id {row['id']}): the LHE events were "
        f"generated around m = {median:.3f} GeV, but Pythia's m0 is "
        f"{m0:g} GeV ({row['pythia_m0_from']}). Pythia does not complain; "
        "the two programs then describe different particles, and Pythia "
        "uses its own m0 and mWidth for any decay it performs itself.",
        f"set `{row['id']}:m0 = {generator_m0}` (and mWidth) in the Pythia "
        "card to the generator's values")


def _width_finding(row, res, width) -> Optional[Dict[str, str]]:
    iqr = res["width_from_iqr"]
    if not (width and iqr) or res["fixed_mass"] or res["count"] < 200:
        return None
    row["width_ratio"] = ratio = iqr / width
    if 0.7 <= ratio <= 1.4:
        return None
    return _finding(
        "note", f"{row['name']} (id {row['id']}): the LHE line shape has an "
        f"interquartile range of {iqr:.3g} GeV, against Pythia's mWidth = "
        f"{width:g} GeV ({row['pythia_width_from']}). For a Breit-Wigner the "
        "two are equal; cuts or phase-space limits can also distort the "
        "line shape.", f"check `{row['id']}:mWidth` against the "
        "generator's width")


def _compare(row: Dict[str, Any], res: Dict[str, Any]) -> List[Dict[str, str]]:
    """Findings for one resonance; adds mass_delta/tolerance to row."""
    m0, width = row.get("pythia_m0"), row.get("pythia_width")
    if m0 is None or res["count"] < 20:
        return []
    out = []
    row["mass_delta"] = delta = res["mass_median"] - m0
    row["mass_tolerance"] = tol = _mass_tolerance(res, m0, width)
    if abs(delta) > tol:
        out.append(_mass_finding(row, res["mass_median"], m0))
    note = _width_finding(row, res, width)
    if note:
        out.append(note)
    return out


def _card_values(card, findings) -> Optional[Dict[int, Dict[str, float]]]:
    try:
        return card_particle_values(*card)
    except Exception as exc:
        findings.append(_finding("note", f"could not read pythia_card: {exc}",
                                 "validate it with ValidatePythiaRunCardTool"))
        return None


def card_check(resonances, generator, card, findings):
    """Per resonance: the LHE line shape against the m0 and mWidth Pythia
    will use (card, else Pythia's default). card is (text, directory)."""
    if card is None or not resonances:
        return None
    values = _card_values(card, findings)
    if values is None:
        return None
    unset = [r["id"] for r in resonances
             if not {"m0", "width"} <= set(values.get(r["id"], {}))]
    source, defaults = pythia_defaults(unset)
    rows = []
    for res in resonances:
        row = _card_row(res, generator.get("masses", {}), values, defaults, source)
        findings.extend(_compare(row, res))
        rows.append(row)
    return rows


# ====================================================================== #
# ============================== Tool ================================== #
# ====================================================================== #

class InspectLHETool(BaseTool):
    """
    Summarize one or more Les Houches event files (.lhe or .lhe.gz) without
    converting them, and check them before showering. Use it on generator
    output (POWHEG-BOX pwgevents-*.lhe, MadGraph unweighted_events.lhe.gz)
    before handing the events to Pythia.

    The files are streamed, so a million events take seconds and no event
    data is written. Several files (or a glob such as
    "runs/powheg/pwgevents-*.lhe") are summarized together; a POWHEG manyseeds
    run is one sample split over seeds.

    Reports:
      - generator: detected from the header, with the input values the header
        echoes (POWHEG's powheg.input, MadGraph's SLHA masses and widths)
      - init: beams, PDF ids, IDWTUP, processes and the <init> cross section
        of the first file, plus each file's cross section and event count
      - weights: count and fraction of negative weights, sum and mean, the
        effective number of events (sum w)^2 / sum w^2, whether the events
        are unweighted, and whether the <init> cross section equals the mean
        weight (POWHEG) or the weight sum per file (MadGraph)
      - scale (SCALUP) quantiles: for POWHEG events this is the hardness of
        the POWHEG emission that the shower veto compares against
      - resonances (status 2): per |PDG id| the median mass and the
        interquartile range. For a Breit-Wigner the quartiles sit at
        m0 -/+ Gamma/2, so the IQR estimates the width.
      - final state: particles per event, charged-lepton (e, mu) multiplicity,
        and the most common final-state ids
      - findings: truncated files, events whose particle count does not match
        NUP, inconsistent <init> blocks across files, and resonance masses or
        widths that disagree with the Pythia card

    Inputs (runtime):
      - lhe_paths: files or glob patterns, relative to base_directory
      - pythia_card: optional .cmnd card that will shower these events. Each
        resonance's median mass is compared with the card's `ID:m0`, or with
        Pythia's default when the card does not set it, since a mismatch
        (Pythia's default mt = 173.0 against a 172.5 GeV POWHEG run) is
        silent. Widths are compared with `ID:mWidth`.
      - max_events: stop after this many events in total (0 = all)

    Output (JSON): {"status": "ok", "schema": "lhe-inspect-1.0", "files",
    "generator", "init", "weights", "scale", "resonances", "final_state",
    "pythia_card_check", "findings"}. Each finding has a severity (warning or
    note), a message and a suggestion.
    """

    lhe_paths: List[str] = RuntimeField(
        description="LHE files (.lhe or .lhe.gz) or glob patterns, relative "
        "to base_directory, e.g. ['runs/powheg/pwgevents-*.lhe']"
    )
    pythia_card: str = RuntimeField(
        default="",
        description="Optional Pythia .cmnd card to cross-check the resonance "
        "masses and widths against",
    )
    max_events: int = RuntimeField(
        default=0, description="Stop after this many events in total (0 = all)"
    )

    base_directory: str = StateField(
        default=".", description="Base sandbox root"
    )

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.isdir(self.base_directory):
            raise ValueError(
                f"Base directory does not exist: {self.base_directory}"
            )

    def _safe_path(self, rel: str) -> Optional[str]:
        full = os.path.abspath(os.path.join(self.base_directory, rel))
        if full != self.base_directory and not full.startswith(
            self.base_directory + os.sep
        ):
            return None
        return full

    def _rel(self, path: str) -> str:
        return os.path.relpath(path, self.base_directory)

    def _expand(self) -> Tuple[List[str], Optional[str]]:
        """The files lhe_paths names, or ([], problem)."""
        files: List[str] = []
        for entry in self.lhe_paths or []:
            full = self._safe_path(entry)
            if full is None:
                return [], f"path escapes base_directory: {entry}"
            matches = sorted(glob.glob(full)) if glob.has_magic(full) else [full]
            if not matches or not all(os.path.isfile(m) for m in matches):
                return [], f"no such file: {entry}"
            for m in matches:
                if self._safe_path(m) is None:
                    return [], f"path escapes base_directory: {m}"
                if m not in files:
                    files.append(m)
        if not files:
            return [], "lhe_paths is empty"
        return files, None

    def _scan(self, files: List[str]):
        """(accumulator, per-file summaries, error text or None)."""
        acc, per_file = LHEAccumulator(), []
        for path in files:
            if self.max_events and acc.n_events >= self.max_events:
                break
            try:
                info = scan_file(path, acc, self.max_events)
            except Exception as exc:
                return acc, per_file, self.format_error(
                    error="Read Error", reason=str(exc),
                    context=f"file={self._rel(path)}",
                    suggestion="Check that the file is a Les Houches event file",
                )
            info["path"] = self._rel(path)
            per_file.append(info)
        return acc, per_file, None

    def _read_card(self):
        """((text, directory) or None, error text or None)."""
        if not self.pythia_card:
            return None, None
        path = self._safe_path(self.pythia_card)
        if path is None or not os.path.isfile(path):
            return None, self.format_error(
                error="File Not Found",
                reason="pythia_card does not exist inside base_directory",
                context=self.pythia_card,
            )
        with open(path, encoding="utf-8") as fp:
            return (fp.read(), os.path.dirname(path)), None

    def _inputs(self) -> Dict[str, Any]:
        return {"lhe_paths": list(self.lhe_paths),
                "pythia_card": self.pythia_card or None,
                "max_events": self.max_events}

    @staticmethod
    def _file_row(f: Dict[str, Any]) -> Dict[str, Any]:
        init = f["init"]
        return {
            "path": f["path"],
            "n_events": f["n_events"],
            "xsec_pb": init["xsec_pb"] if init else None,
            "xerr_pb": init["xerr_pb"] if init else None,
            "complete": f["complete"],
        }

    def _report(self, acc, per_file, card) -> Dict[str, Any]:
        first = per_file[0]
        init, generator = first["init"], parse_generator(first["header"])
        resonances = summarize_resonances(acc)
        findings = _file_findings(per_file) + _weight_findings(acc, init)
        check = card_check(resonances, generator, card, findings)
        return {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "tool": "InspectLHETool",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "inputs": self._inputs(),
            "files": [self._file_row(f) for f in per_file],
            "generator": generator,
            "init": init,
            "weights": summarize_weights(acc, per_file, init),
            "scale": _quantiles(acc.scales),
            "resonances": resonances,
            "final_state": summarize_final_state(acc),
            "pythia_card_check": check,
            "findings": findings,
        }

    def _run(self) -> str:
        try:
            self._setup()
        except Exception as exc:
            return self.format_error(error="Path Error", reason=str(exc))
        files, problem = self._expand()
        if problem:
            return self.format_error(
                error="File Not Found" if "no such" in problem else "Access Denied",
                reason=problem,
                suggestion="Give LHE paths (or globs) inside base_directory",
            )
        card, error = self._read_card()
        if error:
            return error
        acc, per_file, error = self._scan(files)
        if error:
            return error
        if acc.n_events == 0:
            return self.format_error(
                error="No Events", reason="no <event> blocks were found",
                context=", ".join(f["path"] for f in per_file),
            )
        report = self._report(acc, per_file, card)
        return json.dumps(report, separators=(",", ":"), ensure_ascii=False)
