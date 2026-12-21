"""
# software.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Which references a set of tool calls owes.

data/software.yaml names the software each tool runs and what that software
asks to be cited; data/software.bib holds the BibTeX of those references as
INSPIRE gives it (scripts/citations.py build). Nothing here reaches the
network, and no reference is written by hand.
"""
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def lookup(ref):
    """The string a reference is found by in the BibTeX file: its arXiv number, DOI or INSPIRE query."""
    return ref.get("arxiv") or ref.get("doi") or ref.get("inspire")


def bib_entries(text):
    """{key: entry} of a BibTeX file, in the file's order."""
    return {m.group(1).strip(): m.group(0) for m in re.finditer(r"@\w+\{([^,]+),.*?\n\}", text, re.S)}


@lru_cache(maxsize=4)
def registry(data=None):
    """(packages, always, {lookup: (key, entry)}) from data/software.yaml and data/software.bib."""
    import yaml

    data = Path(data) if data else DATA
    spec = yaml.safe_load((data / "software.yaml").read_text(encoding="utf-8"))
    bib_path = data / "software.bib"
    by_lookup = {}
    if bib_path.is_file():
        text = bib_path.read_text(encoding="utf-8")
        # Each entry is preceded by a comment line naming what it was looked up by.
        for m in re.finditer(r"^% lookup: ([^\n]+)\n(@\w+\{([^,]+),.*?\n\})", text, re.S | re.M):
            by_lookup[m.group(1).strip()] = (m.group(3).strip(), m.group(2))
    return spec["packages"], list(spec.get("always") or []), by_lookup


def _plain(tool):
    return str(tool).removesuffix("Tool")


def owed(tools, data=None):
    """The packages a set of tool names runs, each with its references:
    [{"package", "name", "url", "tools", "references": [{"key", "when", "bibtex"}]}],
    the always-cited packages first, then in the registry's order. `tools`
    may carry the Tool suffix or not; a name the registry does not know owes
    nothing. With no tools at all nothing is owed."""
    packages, always, by_lookup = registry(str(data) if data else None)
    called = {_plain(t) for t in tools or []}
    if not called:
        return []
    out = []
    for pid in always + [p for p in packages if p not in always]:
        pkg = packages[pid]
        used = sorted(called & {_plain(t) for t in pkg.get("tools") or []})
        if pid not in always and not used:
            continue
        refs = []
        for ref in pkg.get("cite") or []:
            key, entry = by_lookup.get(lookup(ref), (None, None))
            refs.append({"key": key, "when": ref.get("when"), "bibtex": entry, "lookup": lookup(ref)})
        out.append({"package": pid, "name": pkg["name"], "url": pkg.get("url"), "tools": used, "references": refs})
    return out
