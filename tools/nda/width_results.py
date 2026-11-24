"""
# width_results.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Exact partial widths read from the files of the tools that compute them, for
the decay table: every channel of a ComputeUFODecayTable table (its
<stem>_table.json), the measured hadronic channels summed into one
width for the quark channels they replace (and those with gluons or
photons added: the measurement is inclusive), and the width of each MadGraph decay run
(MadGraphFromRunCard's data_dir or manifest.json, or one MG5 process
directory).

A MadGraph process directory gives one channel: its process from the
proc card (`generate P > a b c`, names as the census writes them), its width
and error from the run's results (MadGraph reports a 1 -> n integral in GeV),
from the latest run under Events. A process directory is refused, with the
reason, when it is not one channel's width: not a decay (2 -> n), several
processes summed (`add process`), a decay chain, required s-channels or
excluded particles (`>`, `,`, `$`, `/`), a loop process, a parameter scan,
or generator cuts in its run card. A final state with multiparticle labels
(`define qu = u c`, MadGraph's own j, l+, vl, ...) is one width for every
final state it covers: the entry lists them under "finals" and the decay
table matches it to that group of census channels.

Each width is an entry in the format of the decay table's widths file, with
its provenance: {"parent", "final", "width_gev", "width_gev_error",
"source", "provenance": {"tool", "file", ...}}.
"""

import glob
import json
import os
import re

UFO_DECAY_TABLE_SCHEMA = "heptapod-ufo-decay-table-1"

# Run-card cuts by name: a minimum is off at 0 (or below), a maximum off
# below 0 (MadGraph's -1), a {pdg: value} cut off when empty.
_MIN_CUTS = {
    "ptj", "ptb", "pta", "ptl", "misset", "ptonium", "ptheavy", "ej", "eb", "ea", "el",
    "etajmin", "etabmin", "etaamin", "etalmin", "etaonium",
    "drjj", "drbb", "drll", "draa", "drbj", "draj", "drjl", "drab", "drbl", "dral",
    "mmjj", "mmbb", "mmaa", "mmll", "mmnl", "ptllmin", "xptj", "xptb", "xpta", "xptl",
    "ptj1min", "ptj2min", "ptj3min", "ptj4min", "ptl1min", "ptl2min", "ptl3min", "ptl4min",
    "htjmin", "ht2min", "ht3min", "ht4min", "ihtmin", "xetamin", "deltaeta", "ptgmin",
    "dsqrt_shat", "xqcut", "ktdurham", "ptlund",
}
_ETA_MAX = {"etaj", "etab", "etaa", "etal", "etaonium"}
_PDG_CUTS = {"pt_min_pdg", "pt_max_pdg", "eta_min_pdg", "eta_max_pdg", "mxx_min_pdg", "e_min_pdg", "e_max_pdg"}

_S_RE = re.compile(r"s=\s*([0-9.eE+-]+)\s*(?:&#177;?|\+-|\xb1)\s*([0-9.eE+-]+)\s*\((GeV|pb)\)")
_WEIGHT_RE = re.compile(r"Integrated weight \(pb\)\s*:\s*([0-9.eE+-]+)")


class Refusal(Exception):
    pass


def _rel(path, base):
    return os.path.relpath(path, base)


def _joined_lines(text):
    """Card lines with MadGraph's backslash continuations joined, comments dropped."""
    out, cur = [], ""
    for line in text.splitlines():
        line = line.split("#", 1)[0].rstrip()
        if line.endswith("\\"):
            cur += line[:-1]
            continue
        cur += line
        if cur.strip():
            out.append(cur.strip())
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def _block(text, tag):
    m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), text, re.S)
    if not m:
        return None
    return m.group(1).replace("<![CDATA[", "").replace("]]>", "")


# Final states a multiparticle process may expand to before it is refused.
MAX_EXPANSION = 5000


def _defines(lines):
    """{label: [particle names]} from a card's define lines (MadGraph writes its
    default multiparticles, p, j, l+, l-, vl, vl~, into the proc card too),
    labels within a definition expanded."""
    raw = {}
    for ln in lines:
        t = ln.replace("=", " = ").split()
        if t[0] == "define" and len(t) > 2:
            body = t[3:] if t[2] == "=" else t[2:]
            raw[t[1]] = [x for x in body if x != "="]

    def expand(label, seen=()):
        out = []
        for x in raw[label]:
            for y in (expand(x, seen + (label,)) if x in raw and x not in seen else [x]):
                if y not in out:
                    out.append(y)
        return out

    return {k: expand(k) for k in raw}


def expand_final(final, defines):
    """The final states, each sorted, a final state with multiparticle labels covers."""
    states = [()]
    for t in final:
        states = [s + (x,) for s in states for x in defines.get(t, [t])]
        if len(states) > MAX_EXPANSION:
            raise Refusal("the multiparticle final state covers more than %d final states" % MAX_EXPANSION)
    return sorted({tuple(sorted(s)) for s in states})


def parse_process(proc_card):
    """(parent, final, orders, defines) of a proc card's single 1 -> n process,
    or Refusal; `final` may hold multiparticle labels of `defines`."""
    lines = _joined_lines(proc_card)
    defines = _defines(lines)
    procs = [ln for ln in lines if ln.split()[0] in ("generate", "add")]
    if not procs:
        raise Refusal("the proc card has no 'generate' line")
    if len(procs) > 1:
        raise Refusal("several processes ('add process'): their widths are summed, not one channel")
    proc = procs[0].split(None, 1)[1] if len(procs[0].split()) > 1 else ""
    proc = re.sub(r"@\s*\w+", "", proc)
    if "," in proc:
        raise Refusal("a decay chain (','): the width is not one channel's")
    if "[" in proc:
        raise Refusal("a loop or NLO process ('[...]'): not a tree-level decay width")
    for sym, what in (("$", "excluded s-channels ('$')"), ("/", "excluded particles ('/')")):
        if sym in proc:
            raise Refusal(what + ": the width leaves out diagrams of the channel")
    toks = proc.split()
    orders = [t for t in toks if "=" in t]
    toks = [t for t in toks if t not in orders]
    if toks.count(">") != 1:
        raise Refusal("required s-channel ('a > b > c'): not the full channel")
    i = toks.index(">")
    initial, final = toks[:i], toks[i + 1:]
    if len(initial) != 1:
        raise Refusal("not a decay: %s -> %d (MadGraph's result is a cross section in pb)"
                      % (" ".join(initial) or "nothing", len(final)))
    if initial[0] in defines:
        raise Refusal("multiparticle label %s for the decaying particle: several parents" % initial[0])
    if len(final) < 2:
        raise Refusal("fewer than two final-state particles")
    return initial[0], final, orders, {t: defines[t] for t in final if t in defines}


def _value(v):
    v = v.strip()
    try:
        return float(v.replace("d", "e").replace("D", "e"))
    except ValueError:
        return v


def active_cuts(run_card):
    """The run card's cuts that are on, as ["name = value"]."""
    on = []
    for line in run_card.splitlines():
        line = line.split("!", 1)[0]
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        val, name = line.split("=", 1)
        name, val = name.strip().lower(), val.strip()
        if name in _PDG_CUTS:
            if val.replace(" ", "").lower() not in ("{}", "", "{'default':false}"):
                on.append("%s = %s" % (name, val))
            continue
        stem = name[:-3] if name.endswith("max") else None
        is_max = stem is not None and (stem in _MIN_CUTS or stem + "min" in _MIN_CUTS or stem in _ETA_MAX)
        if not (is_max or name in _MIN_CUTS or name in _ETA_MAX):
            continue
        x = _value(val)
        # A maximum is off at MadGraph's -1; a minimum, or a maximum |eta|, at 0.
        if isinstance(x, float) and (x >= 0 if is_max else x > 0):
            on.append("%s = %s" % (name, val))
    return on


def _runs(pdir):
    ev = os.path.join(pdir, "Events")
    if not os.path.isdir(ev):
        return [], False
    scan = bool(glob.glob(os.path.join(ev, "scan_run_*.txt")))
    runs = sorted(d for d in os.listdir(ev) if os.path.isdir(os.path.join(ev, d)))
    return runs, scan


def mg5_process(pdir, base):
    """The width entry of one MG5 process directory, or Refusal."""
    rel = _rel(pdir, base)
    runs, scan = _runs(pdir)
    if scan:
        raise Refusal("a parameter scan (Events/scan_run_*.txt): one width per point, not one channel's width")
    run = runs[-1] if runs else None
    banner = ""
    if run:
        b = sorted(glob.glob(os.path.join(pdir, "Events", run, "*banner*.txt")))
        if b:
            banner = open(b[-1], encoding="utf-8", errors="replace").read()
    p = os.path.join(pdir, "Cards", "proc_card_mg5.dat")
    if not os.path.isfile(p):
        raise Refusal("no proc card (Cards/proc_card_mg5.dat): not an MG5 process directory")
    proc_card = open(p, encoding="utf-8", errors="replace").read()
    run_card = _block(banner, "MGRunCard") if banner else None
    if run_card is None:
        p = os.path.join(pdir, "Cards", "run_card.dat")
        run_card = open(p, encoding="utf-8", errors="replace").read() if os.path.isfile(p) else ""
    parent, final, orders, defines = parse_process(proc_card)
    cuts = active_cuts(run_card)
    if cuts:
        raise Refusal("generator cuts in the run card (%s): the result is not the partial width" % ", ".join(cuts))
    width = error = None
    source_file = None
    if run:
        h = os.path.join(pdir, "HTML", run, "results.html")
        if os.path.isfile(h):
            m = _S_RE.search(open(h, encoding="utf-8", errors="replace").read())
            if m:
                if m.group(3) != "GeV":
                    raise Refusal("MadGraph reports a cross section in pb, not a width in GeV: not a decay")
                width, error, source_file = float(m.group(1)), float(m.group(2)), h
    if width is None and len(runs) <= 1:
        p = os.path.join(pdir, "SubProcesses", "results.dat")
        if os.path.isfile(p):
            first = open(p).readline().split()
            if len(first) >= 2:
                width, error, source_file = float(first[0]), float(first[1]), p
    if width is None and banner:
        m = _WEIGHT_RE.search(banner)
        if m:
            width, source_file = float(m.group(1)), b[-1]
    if width is None:
        raise Refusal("no integrated result: the process was not launched, or its run holds no results")
    prov = {"tool": "MadGraphFromRunCard", "file": rel, "result": _rel(source_file, base), "run": run,
            "process": "%s > %s" % (parent, " ".join(final))}
    if orders:
        prov["orders"] = orders
    if len(runs) > 1:
        prov["note"] = "%d runs in Events; the latest, %s, is used" % (len(runs), run)
    entry = {"parent": parent, "final": final, "width_gev": width, "width_gev_error": error,
             "source": "MadGraphFromRunCard %s" % rel, "provenance": prov}
    if defines:
        # One width for every final state the labels cover: a group of census channels.
        prov["defines"] = defines
        entry["finals"] = [list(f) for f in expand_final(final, defines)]
    return entry


def _card_dirs(data_dir):
    """Process directories a MadGraphFromRunCard data_dir's card names (output/launch)."""
    from tools.mg5.mg5 import _process_dirs
    card = os.path.join(data_dir, "mg5_command.txt")
    text = open(card, encoding="utf-8", errors="replace").read() if os.path.isfile(card) else ""
    return _process_dirs(text, data_dir, os.path.join(data_dir, "mg5_run.log"))


def _ufo(doc, path, base):
    rel = _rel(path, base)
    parent = doc["particle"]
    entries, refused = [], []
    inputs = doc.get("inputs") or {}
    base_prov = {"tool": "ComputeUFODecayTable", "file": rel}
    if inputs.get("param_card"):
        base_prov["param_card"] = inputs["param_card"]
    hadrons = []
    for c in doc.get("channels") or []:
        if c.get("source") == "data":
            hadrons.append(c)
            continue
        entries.append({"parent": parent, "final": list(c["daughters"]), "width_gev": c["width_GeV"],
                        "width_gev_error": None, "source": "ComputeUFODecayTable %s" % rel,
                        "provenance": dict(base_prov, channel_source=c.get("source", "tree"))})
    if hadrons:
        # The measured exclusive channels are summed into one width for the
        # quark channels they replace, with gluons or photons added or not
        # (e+e- -> hadrons is inclusive), a group of census channels.
        replaced = [list(r["daughters"]) for r in doc.get("replaced") or []]
        entries.append({
            "parent": parent, "final": ["hadrons"], "finals": replaced, "extra": ["g", "a"],
            "width_gev": sum(c["width_GeV"] for c in hadrons), "width_gev_error": None,
            "source": "ComputeUFODecayTable %s (hadrons)" % rel,
            "provenance": dict(base_prov, channel_source="data",
                               note="measured hadronic channels (e+e- data) summed, inclusive, in place of "
                                    "the quark channels " + ", ".join(" ".join(r) for r in replaced)
                                    + " and those with gluons or photons added",
                               exclusive=[{"final": list(c["daughters"]), "width_gev": c["width_GeV"]}
                                          for c in hadrons])})
    for ch, why in (doc.get("uncomputed") or {}).items():
        refused.append({"file": rel, "tool": "ComputeUFODecayTable", "parent": parent, "final": ch.split(),
                        "reason": "not computed: %s" % why})
    return entries, refused


def _is_ufo_table(doc):
    return isinstance(doc, dict) and (doc.get("schema") == UFO_DECAY_TABLE_SCHEMA or (
        "particle" in doc and "channels" in doc and "total_width_GeV" in doc))


def read(paths, base):
    """(entries, refused) from the given files and directories (absolute paths
    inside base): ComputeUFODecayTable tables, MadGraphFromRunCard data
    directories or manifests, MG5 process directories, or a directory of
    ComputeUFODecayTable tables."""
    entries, refused, seen = [], [], set()
    base = os.path.realpath(base)

    def process(pdir, via):
        pdir = os.path.realpath(pdir)
        if pdir in seen:
            return
        seen.add(pdir)
        if not (pdir == base or pdir.startswith(base + os.sep)):
            refused.append({"file": via, "tool": "MadGraphFromRunCard", "reason":
                            "process directory %s is outside base_directory" % pdir})
            return
        try:
            entries.append(mg5_process(pdir, base))
        except Refusal as exc:
            refused.append({"file": _rel(pdir, base), "tool": "MadGraphFromRunCard", "reason": str(exc)})
        except (OSError, ValueError, IndexError) as exc:
            refused.append({"file": _rel(pdir, base), "tool": "MadGraphFromRunCard", "reason": "unreadable: %s" % exc})

    def data_dir(d):
        rel = _rel(d, base)
        dirs = _card_dirs(d)
        if not dirs:
            refused.append({"file": rel, "tool": "MadGraphFromRunCard",
                            "reason": "no process directory named by mg5_command.txt or mg5_run.log"})
        for p in dirs:
            process(p, rel)

    for path in paths:
        path = os.path.realpath(path)
        rel = _rel(path, base)
        if os.path.isfile(path):
            try:
                doc = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError) as exc:
                refused.append({"file": rel, "tool": None, "reason": "not a JSON tool result: %s" % exc})
                continue
            if _is_ufo_table(doc):
                if path in seen:
                    continue
                seen.add(path)
                e, r = _ufo(doc, path, base)
                entries += e
                refused += r
            elif isinstance(doc, dict) and "MadGraph" in str(doc.get("tool", "")):
                if doc.get("scan_detected"):
                    refused.append({"file": rel, "tool": "MadGraphFromRunCard",
                                    "reason": "a parameter scan: one width per point, not one channel's width"})
                    continue
                data_dir(os.path.dirname(path))
            else:
                refused.append({"file": rel, "tool": None, "reason":
                                "neither a ComputeUFODecayTable table nor a MadGraphFromRunCard manifest"})
        elif os.path.isdir(path):
            if os.path.isfile(os.path.join(path, "Cards", "proc_card_mg5.dat")):
                process(path, rel)
            elif os.path.isfile(os.path.join(path, "mg5_command.txt")):
                data_dir(path)
            else:
                found = False
                for f in sorted(glob.glob(os.path.join(path, "*.json"))):
                    try:
                        doc = json.load(open(f, encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if _is_ufo_table(doc) and os.path.realpath(f) not in seen:
                        seen.add(os.path.realpath(f))
                        found = True
                        e, r = _ufo(doc, f, base)
                        entries += e
                        refused += r
                if not found:
                    refused.append({"file": rel, "tool": None, "reason":
                                    "no tool result in the directory (an MG5 process directory, a "
                                    "MadGraphFromRunCard data_dir, or ComputeUFODecayTable tables)"})
        else:
            refused.append({"file": rel, "tool": None, "reason": "not found"})
    return entries, refused
