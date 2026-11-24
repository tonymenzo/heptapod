"""
# test_weak_literature.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests of the weak-sector literature collection (LITERATURE.md area 7 and
data/hadrons/build/weak/): every transcribed value is checked against its
saved source by check_quotes.py. The arXiv files are not in the repository,
so a value whose file is absent is not checked here; the PDG files are, and
are always checked.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
WEAK = REPO_ROOT / "data" / "hadrons" / "build" / "weak"
PARTS = sorted(p.name for p in WEAK.glob("*.json"))

spec = importlib.util.spec_from_file_location("check_quotes", WEAK / "check_quotes.py")
cq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cq)


def test_parts_present():
    assert PARTS == ["flag.json", "hnl.json", "other.json", "pdg.json", "pdgrev.json"]


@pytest.mark.parametrize("part", PARTS)
def test_quotes(part):
    bib = (REPO_ROOT / "data" / "hadrons" / "references.bib").read_text()
    counts, problems = cq.check(WEAK / part, bib, require_sources=False)
    assert problems == []
    assert counts["V"] > 0


def test_pdg_values_are_checked_without_fetching():
    """PDG files ship with the repository, so their values are always checked."""
    bib = (REPO_ROOT / "data" / "hadrons" / "references.bib").read_text()
    for part in ("pdg.json", "pdgrev.json"):
        counts, _ = cq.check(WEAK / part, bib, require_sources=True)
        assert counts["absent"] == 0


def test_area_7_is_indexed():
    refs = json.loads((REPO_ROOT / "data" / "hadrons" / "references.json").read_text())["records"]
    keys = [r["key"] for r in refs]
    assert len(keys) == len(set(keys))
    assert sum(1 for r in refs if r["area"] == 7) == 30
    assert "## 7. Weak decays" in (REPO_ROOT / "data" / "hadrons" / "LITERATURE.md").read_text()
