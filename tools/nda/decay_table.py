"""
# decay_table.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A decay table typeset in LaTeX, from a decay census (EnumerateProcesses
catalogue.json), its NDA estimates (EstimateCatalogueNDA nda.json) and,
optionally, exact widths computed afterwards (MadGraph, ComputeUFODecayTable).

Each channel is a row: its leading diagram drawn with TikZ-Feynman, the
process written beneath it, the NDA estimate as its formula with the
definitions of its symbols, the estimated width and branching fraction, and
the exact width with its ratio to the estimate where one is given. The
leading channels of the new particles (branching fraction at least br_min,
or those listed) form the main table; every channel, of the Standard Model
parents too, is listed in the appendix table, without diagrams. A parent is
new when its PDG code is not a Standard Model one (quarks, leptons, the
gauge bosons and the Higgs), as tools.feynrules classifies a UFO's
particles; a census of Standard Model parents only keeps them all in the
main table. A branching fraction is the channel's width over the sum of its
parent's widths in the census given, the exact width where there is one and
the estimate otherwise.

The diagrams are laid out from the census graph: the decaying particle on
the left, each vertex at its distance from it, the final-state particles
aligned on the right with each vertex's own lines above its subtrees, each
vertex at the mean height of the lines leaving it. Positions are explicit, so the tables build with
pdfLaTeX. Line styles follow the particle: an arrowed line for a fermion with
an antiparticle, a plain line for a Majorana fermion, a dashed line for a
scalar, a wavy line for a vector (a curly one for a gluon). The fragments
need the packages amsmath, booktabs, graphicx, longtable and tikz-feynman.
The main table spans the line width: fixed column widths, the estimate
wrapping in its column and a diagram wider than its column scaled down to
it.

Exact widths come from the tools' result files (tools.nda.width_results:
ComputeUFODecayTable tables, MadGraph decay runs) or a JSON list, each with
the census process id or the parent and final state by name, the width and
its source:

    [{"process": "<census process id>", "width_gev": 1.2e-3, "source": "..."},
     {"parent": "N1", "final": ["mu-", "W+"], "width_gev": 4.1e-2, "source": "..."}]

A width no census channel takes is reported as unmatched; a channel given
two different widths takes neither and is reported as a conflict.
"""

import json
from collections import defaultdict
from pathlib import Path

from .evaluated import number, tex_name

DX, DY = 1.5, 0.8

# Standard Model PDG codes, as tools.feynrules.feynrules classifies a UFO's
# particles: by code, since a model may name its Higgs h1 where SM.fr calls
# it H.
SM_PDG = frozenset(range(1, 7)) | frozenset(range(11, 17)) | {21, 22, 23, 24, 25}


def _particles(catalogue):
    out = {}
    for p in (catalogue.get("model") or {}).get("particles") or []:
        out[p["pdg"]] = p
    return out


def _style(p, forward=True):
    """The TikZ-Feynman style of a line carrying particle p away from the
    decaying particle (forward False when it is drawn the other way)."""
    if p is None:
        return "plain"
    spin, conj = abs(p.get("spin", 0)), p.get("name") == p.get("antiname")
    if spin == 0:
        return "scalar" if conj else ("charged scalar" if forward == (p["pdg"] > 0) else "anti charged scalar")
    if spin == 1:
        if conj:
            return "plain"
        return "fermion" if forward == (p["pdg"] > 0) else "anti fermion"
    if abs(p.get("color", 1)) == 8:
        return "gluon"
    return "photon" if conj else "boson"


def layout(graph):
    """Positions {node: (x, y)} and the edges oriented away from the decaying
    particle, [(from, to, pdg)], for a tree decay graph."""
    edges = graph["edges"]
    adj = defaultdict(list)
    for e in edges:
        adj[e["from"]].append((e["to"], e, True))
        adj[e["to"]].append((e["from"], e, False))
    root = next(n for n in adj if n.startswith("in:"))
    depth, order, oriented, children = {root: 0}, [root], [], defaultdict(list)
    stack = [root]
    while stack:
        n = stack.pop()
        for m, e, fwd in sorted(adj[n], key=lambda t: t[0]):
            if m in depth:
                continue
            depth[m] = depth[n] + 1
            oriented.append((n, m, e["pdg"] if fwd else -e["pdg"]))
            children[n].append(m)
            order.append(m)
            stack.append(m)
    def rank(n):
        return (0, int(n.split(":")[1])) if n.startswith("out:") else (1, n)

    # Leaves in depth-first order, a vertex's own final-state lines before its
    # subtrees, so that every subtree is contiguous and no line overlaps
    # another.
    leaves = []

    def walk(n):
        for c in sorted(children[n], key=rank):
            if c.startswith("out:"):
                leaves.append(c)
            else:
                walk(c)

    walk(root)
    xmax = max(depth[n] for n in depth if not n.startswith("out:")) + 1
    pos = {}
    for i, leaf in enumerate(leaves):
        pos[leaf] = (xmax * DX, (len(leaves) - 1 - i) * DY)

    def y_of(n):
        if n in pos:
            return pos[n][1]
        ys = [y_of(c) for c in children[n]]
        y = sum(ys) / len(ys)
        pos[n] = (depth[n] * DX, y)
        return y

    y_of(root)
    return pos, oriented


def diagram_tikz(diagram, particles, labels=None):
    """A census diagram as a tikzpicture with TikZ-Feynman, positions explicit."""
    labels = labels or {}
    pos, edges = layout(diagram["graph"])

    def name(pdg):
        p = particles.get(pdg)
        return p["name"] if p else str(pdg)

    def label(pdg):
        n = name(pdg)
        return labels.get(n, tex_name(n))

    node = {n: "n%d" % i for i, n in enumerate(sorted(pos))}
    pdg_at = {to: pdg for _, to, pdg in edges}
    root = next(n for n in pos if n.startswith("in:"))
    in_pdg = next(pdg for frm, _, pdg in edges if frm == root)
    lines = [r"\begin{tikzpicture}[baseline=(current bounding box.center)]", r"\begin{feynman}"]
    for n, (x, y) in sorted(pos.items()):
        text = ""
        if n.startswith("out:"):
            text = r"{\(%s\)}" % label(pdg_at[n])
        elif n == root:
            text = r"{\(%s\)}" % label(in_pdg)
        lines.append(r"\vertex (%s) at (%.3f, %.3f) %s;" % (node[n], x, y, text or "{}"))
    body = []
    for frm, to, pdg in edges:
        style = _style(particles.get(pdg), True)
        extra = ""
        if not to.startswith("out:") and not frm.startswith("in:"):
            extra = r", edge label=\(%s\)" % label(pdg)
        body.append(r"(%s) -- [%s%s] (%s)" % (node[frm], style, extra, node[to]))
    lines.append(r"\diagram* { %s };" % ", ".join(body))
    lines += [r"\end{feynman}", r"\end{tikzpicture}"]
    return "\n".join(lines)


def _process_tex(parent, final, labels):
    t = lambda n: labels.get(n, r"\mathrm{hadrons}" if n == "hadrons" else tex_name(n))  # noqa: E731
    return r"\(%s\to %s\)" % (t(parent), r"\,".join(t(x) for x in final))


def _key(parent, final):
    return parent, tuple(sorted(final))


def _same(a, b):
    """Two entries giving one channel the same width from the same file (a
    directory passed twice, or as a data_dir and as its process directory)."""
    return (a.get("width_gev") == b.get("width_gev")
            and (a.get("provenance") or {}).get("file") == (b.get("provenance") or {}).get("file")
            and a.get("source") == b.get("source"))


def match_widths(catalogues, exact):
    """Exact widths matched to census channels, by census process id or by
    the parent and final state by name (in any order). An entry with
    "finals" (a MadGraph multiparticle final state, or measured hadrons in
    place of quark channels) is one width for the group of census channels
    those final states name.

    Returns (matched, groups, unmatched, conflicts): matched is {process id:
    entry}; an entry's "extra" particles (gluons, photons for measured
    hadrons) may be added to its final states. groups is [{"id", "entry",
    "members", "not_in_census",
    "final_states_without_channel"}]; an entry no census channel takes is
    unmatched; a channel given different widths by two entries (two files, a
    group and a channel of it, or a widths file and a tool result) takes
    neither, every entry involved is dropped and the conflict listed, so
    that no width is chosen or counted twice silently."""
    ids, by_names, by_parent = set(), defaultdict(list), defaultdict(list)
    for cat in catalogues:
        for p in cat.get("processes") or []:
            ids.add(p["id"])
            by_names[_key(p["initial"][0], p["final"])].append(p["id"])
            by_parent[p["initial"][0]].append((p["id"], list(p["final"])))
    claims, unmatched = [], []
    for w in exact or []:
        group = bool(w.get("finals"))
        absent, empty = [], 0
        if w.get("process"):
            targets = [w["process"]] if w["process"] in ids else []
        elif group and w.get("parent"):
            targets, used = [], set()
            extra = set(w.get("extra") or ())
            for f in w["finals"]:
                hit = by_names.get(_key(w["parent"], list(f)), [])
                if extra:
                    # also the channel with extra radiation (q q~ g for hadrons)
                    hit = hit + [pid for pid, fin in by_parent[w["parent"]]
                                 if pid not in hit and len(fin) > len(f) and set(fin) - set(f) <= extra
                                 and sorted(x for x in fin if x not in extra) == sorted(f)]
                empty += not hit
                if hit:
                    used.update(f)
                targets += [t for t in hit if t not in targets]
            absent = sorted({x for f in w["finals"] for x in f} - used)
        elif w.get("parent") and w.get("final"):
            targets = by_names.get(_key(w["parent"], list(w["final"])), [])
        else:
            targets = []
        if not targets:
            what = w.get("process") or "%s -> %s" % (w.get("parent"), " ".join(w.get("final") or []))
            note = (w.get("provenance") or {}).get("note")
            unmatched.append({"channel": what, "width_gev": w.get("width_gev"), "source": w.get("source"),
                              "reason": "no census channel" + (" for any of its %d final states" % len(w["finals"])
                                                               if group else "") + ("; " + note if note else "")})
            continue
        if any(_same(w, c["entry"]) and c["targets"] == targets for c in claims):
            continue
        claims.append({"entry": w, "targets": targets, "group": group, "absent": absent, "empty": empty})
    by_pid = defaultdict(list)
    for i, c in enumerate(claims):
        for pid in c["targets"]:
            by_pid[pid].append(i)
    bad, conflicts = set(), []
    for pid, idx in by_pid.items():
        if len(idx) > 1:
            bad.update(idx)
            conflicts.append({"process": pid, "reason": "%d widths given for one channel; none is used" % len(idx),
                              "widths": [{"width_gev": claims[i]["entry"].get("width_gev"),
                                          "source": claims[i]["entry"].get("source"),
                                          **({"group": " ".join(claims[i]["entry"].get("final") or [])}
                                             if claims[i]["group"] else {})} for i in idx]})
    matched, groups = {}, []
    for i, c in enumerate(claims):
        if i in bad:
            continue
        if not c["group"]:
            for pid in c["targets"]:
                matched[pid] = c["entry"]
            continue
        w = c["entry"]
        gid = "group:%s -> %s" % (w["parent"], " ".join(w.get("final") or []))
        while any(g["id"] == gid for g in groups):
            gid += "'"
        groups.append({"id": gid, "entry": w, "members": c["targets"], "not_in_census": c["absent"],
                       "final_states_without_channel": c["empty"]})
    return matched, groups, unmatched, conflicts


def rows(catalogues, nda=(), exact=None, labels=None):
    """One row per census channel: the parent, the final state, the leading
    diagram, the NDA estimate and the exact width where given, and the
    branching fraction within the parent's channels. A group of channels
    given one width has a row of its own (no diagram, its estimate the sum
    of its members' estimates) and its members are marked `covered_by` it,
    with no branching fraction: the parent's total counts the group's width
    once and its members' not at all.

    A channel that is only the on-shell part of a lower-multiplicity one (an
    NDA narrow-width estimate, h' -> A' e+ e- through h' -> A' A') and a
    soft-collinear emission off a channel (A' -> e+ e- gamma off A' -> e+ e-)
    are listed but `covered_by` that channel when it is in the table: its
    width already holds them, so adding them would count the decay twice."""
    labels = labels or {}
    est = {}
    for n in nda:
        for p in n.get("processes") or []:
            est[p["id"]] = p
    matched, groups, _, _ = match_widths(catalogues, exact)
    covered = {pid: g["id"] for g in groups for pid in g["members"]}
    out = []
    for cat in catalogues:
        particles = _particles(cat)
        pdg_of = {q["name"]: q["pdg"] for q in particles.values()}
        for p in cat.get("processes") or []:
            parent, final = p["initial"][0], list(p["final"])
            pdg = (p.get("initial_pdgs") or [pdg_of.get(parent)])[0]
            e = est.get(p["id"]) or {}
            w = matched.get(p["id"])
            diagrams = {d["id"]: d for d in p.get("diagrams") or []}
            lead = diagrams.get(e.get("formula_diagram")) or next(iter(diagrams.values()), None)
            row = {"id": p["id"], "parent": parent, "final": final, "n_final": len(final),
                   "new_parent": pdg is None or abs(int(pdg)) not in SM_PDG,
                   "process_tex": _process_tex(parent, final, labels),
                   "n_diagrams": len(diagrams), "diagram": lead["id"] if lead else None,
                   "nda_status": e.get("status", "not estimated"), "nda_width_gev": e.get("width_gev"),
                   "nda_formula": e.get("formula"), "nda_definitions": e.get("definitions") or [],
                   "exact_width_gev": w.get("width_gev") if w else None,
                   "exact_width_error_gev": w.get("width_gev_error") if w else None,
                   "exact_source": w.get("source") if w else None,
                   "exact_provenance": w.get("provenance") if w else None,
                   "covered_by": covered.get(p["id"])}
            row["width_gev"] = row["exact_width_gev"] if row["exact_width_gev"] is not None else row["nda_width_gev"]
            if lead is not None:
                row["tikz"] = diagram_tikz(lead, particles, labels)
            out.append(row)
    by_id = {r["id"]: r for r in out}
    for g in groups:
        w, members = g["entry"], [by_id[m] for m in g["members"]]
        ndas = [m["nda_width_gev"] for m in members if m["nda_width_gev"] is not None]
        out.append({"id": g["id"], "parent": w["parent"], "final": list(w.get("final") or []),
                    "n_final": len(w.get("final") or []), "new_parent": members[0]["new_parent"],
                    "process_tex": _process_tex(w["parent"], w.get("final") or [], labels),
                    "members": g["members"], "members_tex": [m["process_tex"] for m in members],
                    "not_in_census": g["not_in_census"],
                    "n_diagrams": sum(m["n_diagrams"] for m in members), "diagram": None,
                    "nda_status": "sum of %d channels" % len(members),
                    "nda_width_gev": sum(ndas) if len(ndas) == len(members) else None,
                    "nda_formula": None, "nda_definitions": [],
                    "exact_width_gev": w.get("width_gev"), "exact_width_error_gev": w.get("width_gev_error"),
                    "exact_source": w.get("source"), "exact_provenance": w.get("provenance"),
                    "covered_by": None, "width_gev": w.get("width_gev")})
    by_id = {r["id"]: r for r in out}
    by_name = {}
    for r in out:
        if not r.get("members"):
            by_name.setdefault(_key(r["parent"], r["final"]), r)
    for r in out:
        e = est.get(r["id"]) or {}
        if r["covered_by"] or r.get("members"):
            continue
        targets = [by_name.get(_key(c["parent"], c["final"])) for c in e.get("cascade") or []]
        targets += [by_id.get(t.get("production")) for t in e.get("sequential") or [] if not e.get("cascade")]
        how = "cascade"
        if not targets and e.get("base") and "soft-collinear" in (e.get("methods") or []):
            targets, how = [by_id.get(e["base"])], "emission"
        targets = [by_id.get(t["covered_by"], t) if t["covered_by"] else t for t in targets if t is not None]
        targets = [t for t in targets if t is not r and t["width_gev"] is not None]
        if targets:
            t = targets[0]
            r["covered_by"] = t["id"]
            r["covered_how"] = how
            r["covered_tex"] = t["process_tex"]
    totals = defaultdict(float)
    for r in out:
        if not r["covered_by"]:
            totals[r["parent"]] += r["width_gev"] or 0.0
    for r in out:
        t = totals[r["parent"]]
        r["br"] = (r["width_gev"] or 0.0) / t if (t > 0 and r["width_gev"] is not None
                                                 and not r["covered_by"]) else None
    out.sort(key=lambda r: (r["parent"], -(r["br"] or 0.0), r["n_final"], r["id"]))
    return out


def _num(x):
    return r"\(%s\)" % number(x, 3) if x is not None else "--"


# An exact width shows its error when it is larger than this, relative.
ERROR_SHOWN = 0.01


def _exact_num(r):
    """The exact width, with its error when that exceeds ERROR_SHOWN (a
    MadGraph integration); a member of a group points to it."""
    if r.get("covered_by"):
        if r.get("covered_how"):
            return r"\emph{in} %s" % r["covered_tex"]
        return r"\emph{in group}"
    x, dx = r["exact_width_gev"], r.get("exact_width_error_gev")
    if x is None:
        return "--"
    if dx and x and abs(dx / x) > ERROR_SHOWN:
        return r"\(%s\pm%s\)" % (number(x, 3), number(dx, 2))
    return _num(x)


def _estimate_cell(r):
    """The estimate cell of the main table, wrapping in its column."""
    if r.get("members"):
        return r"{\raggedright \emph{%s}: %s\par}" % (r["nda_status"], ", ".join(r["members_tex"]))
    if r["nda_formula"] is None:
        return r"\emph{%s}" % r["nda_status"].replace("_", " ")
    defs = r"\\ ".join(r"\(%s\)" % d for d in r["nda_definitions"])
    return r"{\raggedright \(%s\)%s\par}" % (r["nda_formula"], (r"\\ {\scriptsize %s}" % defs) if defs else "")


def _exact_cell(r):
    if r["exact_width_gev"] is None:
        return _exact_num(r)
    ratio = (r"\\ {\scriptsize ratio \(%s\)}" % number(r["exact_width_gev"] / r["nda_width_gev"], 3)
             if r["nda_width_gev"] else "")
    return _exact_num(r) + ratio


# The main table's columns as fractions of the line width (diagram, estimate,
# the two widths, BR); the estimate column gives up the column separation.
WIDTHS = (0.22, 0.41, 0.14, 0.14, 0.09)
# A diagram wider than its column is scaled down to it, never up.
_FIT = r"\providecommand\decaytablefit[1]{{\sbox0{#1}\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\usebox0}\else\usebox0\fi}}"


def _right(x):
    return r"{\raggedleft %s\par}" % x


def main_table(selected, label="tab:decay-table", appendix_label="tab:decay-table-all"):
    d, e, g1, g2, br = WIDTHS
    cols = (r"@{}p{%.2f\linewidth} p{\dimexpr%.2f\linewidth-8\tabcolsep\relax} p{%.2f\linewidth} "
            r"p{%.2f\linewidth} p{%.2f\linewidth}@{}" % (d, e, g1, g2, br))
    head = r"\toprule Diagram & NDA estimate & %s & %s & %s \\ \midrule" % (
        _right(r"\(\Gamma_{\rm NDA}\) [GeV]"), _right(r"\(\Gamma\) [GeV]"), _right("BR"))
    L = [r"\begingroup\small\setlength\LTcapwidth{\linewidth}\setlength\tabcolsep{4pt}", _FIT,
         r"\begin{longtable}{%s}" % cols,
         r"\caption{The leading decay channels. Each diagram is the channel's leading one; the estimate is the "
         r"naive-dimensional-analysis width with the definitions of its symbols, the exact width (where computed) "
         r"is given with its ratio to the estimate, and the branching fraction is within the channels of the "
         r"census. Every channel is listed in Table~\ref{%s}.}\label{%s}\\" % (appendix_label, label),
         head, r"\endfirsthead", head, r"\endhead", r"\bottomrule", r"\endfoot"]
    for r in selected:
        diagram = r"{\centering %s%s\par}" % (
            r"\decaytablefit{\scalebox{0.8}{%s}}\\[2pt] " % r["tikz"] if r.get("tikz") else "", r["process_tex"])
        L.append(r"%s & %s & %s & %s & %s \\[6pt]" % (diagram, _estimate_cell(r), _right(_num(r["nda_width_gev"])),
                                                     _right(_exact_cell(r)), _right(_num(r["br"]))))
    L += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(L)


def appendix_table(all_rows, label="tab:decay-table-all"):
    L = [r"\begingroup\small\setlength\LTcapwidth{\linewidth}", r"\begin{longtable}{@{}l r r r r@{}}",
         r"\caption{Every channel of the census, by parent and branching fraction: the number of diagrams, the "
         r"naive-dimensional-analysis width, the exact width where computed, and the branching fraction within "
         r"the census.}\label{%s}\\" % label,
         r"\toprule Channel & Diagrams & \(\Gamma_{\rm NDA}\) [GeV] & \(\Gamma\) [GeV] & BR \\ \midrule",
         r"\endfirsthead",
         r"\toprule Channel & Diagrams & \(\Gamma_{\rm NDA}\) [GeV] & \(\Gamma\) [GeV] & BR \\ \midrule",
         r"\endhead", r"\bottomrule", r"\endfoot"]
    parent = None
    for r in all_rows:
        if r["parent"] != parent:
            if parent is not None:
                L.append(r"\midrule")
            parent = r["parent"]
        nda = _num(r["nda_width_gev"]) if r["nda_width_gev"] is not None else r"\emph{%s}" % r["nda_status"].replace("_", " ")
        L.append(r"%s & %d & %s & %s & %s \\" % (r["process_tex"], r["n_diagrams"], nda,
                                                 _exact_num(r), _num(r["br"])))
    L += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(L)


def build(catalogues, nda=(), exact=None, labels=None, br_min=0.01, leading=None, parents=None, refused=()):
    """The main and appendix tables and the rows. The main table holds the
    channels listed in `leading` (census process ids), else those of the new
    parents with a branching fraction of at least br_min (of every parent
    when none is new); the appendix holds every channel. `exact_widths`
    reports the exact widths used, those no census channel takes, the
    conflicts, and the `refused` results passed in (from width_results)."""
    all_rows = rows(catalogues, nda, exact, labels)
    _, groups, unmatched, conflicts = match_widths(catalogues, exact)
    if parents:
        all_rows = [r for r in all_rows if r["parent"] in parents]
    if leading:
        selected = [r for r in all_rows if r["id"] in set(leading)]
    else:
        new = any(r["new_parent"] for r in all_rows)
        selected = [r for r in all_rows if r["br"] is not None and r["br"] >= br_min
                    and (r["new_parent"] or not new)]
    return {"main": main_table(selected), "appendix": appendix_table(all_rows), "rows": all_rows,
            "leading": [r["id"] for r in selected],
            "exact_widths": {"used": sum(r["exact_width_gev"] is not None for r in all_rows),
                             "groups": [{"id": g["id"], "width_gev": g["entry"].get("width_gev"),
                                         "source": g["entry"].get("source"), "members": g["members"],
                                         "not_in_census": g["not_in_census"],
                                         "final_states_without_channel": g["final_states_without_channel"]}
                                        for g in groups],
                             "unmatched": unmatched, "conflicts": conflicts, "refused": list(refused)}}


def write(out_dir, result):
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "decay-table.tex").write_text(result["main"])
    (d / "decay-table-appendix.tex").write_text(result["appendix"])
    rows_out = [{k: v for k, v in r.items() if k != "tikz"} for r in result["rows"]]
    (d / "decay-table.json").write_text(json.dumps({"leading": result["leading"], "rows": rows_out,
                                                    "exact_widths": result.get("exact_widths")}, indent=1) + "\n")
    return {"main": str(d / "decay-table.tex"), "appendix": str(d / "decay-table-appendix.tex"),
            "rows": str(d / "decay-table.json")}
