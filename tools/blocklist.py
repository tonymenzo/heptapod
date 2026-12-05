"""
# blocklist.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

References the literature tools must not return.

An evaluation that scores an agent against a published result has to keep
that result out of the agent's hands. When the environment variable
HEPTAPOD_BLOCKED_REFERENCES names a file, the arXiv, INSPIRE and HEPData
interfaces refuse to fetch a blocked paper and drop it from search results,
saying how many were withheld. Each line of the file holds one reference:

    2308.05587            an arXiv id (any version)
    hep-ph/0604064        an old-style arXiv id
    ins2687000            an INSPIRE record (also inspire:2687000, recid:2687000)

Blank lines, lines starting with '#', and any other text (author names,
titles, which an evaluation may keep in the same file for its own checks)
are ignored here. With the variable unset nothing is blocked.

This keeps a blocked paper out of HEPTAPOD's own tools. It does not stop an
agent with a shell from fetching the paper another way; an evaluation must
also confine the agent or check its record afterwards.
"""
from __future__ import annotations

import os
import re
from typing import Iterable, Optional, Set, Tuple

ENV = "HEPTAPOD_BLOCKED_REFERENCES"

_NEW = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.I)
_OLD = re.compile(r"^(?:arxiv:)?([a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$", re.I)
_INS = re.compile(r"^(?:inspire:|recid:|ins)\s*(\d+)$", re.I)

_cache: Tuple[Optional[str], float, Set[str], Set[str]] = (None, 0.0, set(), set())


class BlockedReference(ValueError):
    """A request for a reference the evaluation has withheld."""


def _norm_arxiv(value: str) -> Optional[str]:
    s = str(value or "").strip()
    s = re.sub(r"(?i)^https?://(export\.)?arxiv\.org/(abs|pdf|e-print)/", "", s)
    s = re.sub(r"(?i)\.pdf$", "", s)
    m = _NEW.match(s) or _OLD.match(s)
    return m.group(1).lower() if m else None


def load() -> Tuple[Set[str], Set[str]]:
    """(arXiv ids, INSPIRE record ids) blocked now; reread when the file changes."""
    global _cache
    path = os.environ.get(ENV)
    if not path:
        return set(), set()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return set(), set()
    if _cache[0] == path and _cache[1] == mtime:
        return _cache[2], _cache[3]
    arxiv, recids = set(), set()
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.split("#", 1)[0].strip()
            if not s:
                continue
            a = _norm_arxiv(s)
            if a:
                arxiv.add(a)
                continue
            m = _INS.match(s)
            if m:
                recids.add(m.group(1))
    _cache = (path, mtime, arxiv, recids)
    return arxiv, recids


def arxiv_blocked(value: Optional[str]) -> bool:
    a = _norm_arxiv(value) if value else None
    return bool(a) and a in load()[0]


def recid_blocked(value) -> bool:
    s = re.sub(r"(?i)^(inspire:|recid:|ins)", "", str(value or "").strip())
    return s.isdigit() and s in load()[1]


def blocked(arxiv_id: Optional[str] = None, recid=None) -> bool:
    return arxiv_blocked(arxiv_id) or recid_blocked(recid)


def refuse(arxiv_id: Optional[str] = None, recid=None) -> None:
    """Raise BlockedReference when the reference is withheld."""
    if blocked(arxiv_id, recid):
        what = f"arXiv:{arxiv_id}" if arxiv_blocked(arxiv_id) else f"INSPIRE record {recid}"
        raise BlockedReference(f"{what} is withheld in this environment ({ENV})")


def active() -> bool:
    a, r = load()
    return bool(a or r)


def keep(items: Iterable, arxiv_of, recid_of=lambda _x: None):
    """The items that are not blocked, and how many were dropped."""
    items = list(items)
    kept = [x for x in items if not blocked(arxiv_of(x), recid_of(x))]
    return kept, len(items) - len(kept)
