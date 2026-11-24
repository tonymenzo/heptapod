"""
# test_citations.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

No paper HEPTAPOD may not redistribute is tracked, every quoted file is listed
in CITATIONS.md with its hash, and the source strings parse to a reference.
"""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("citations", ROOT / "scripts" / "citations.py")
citations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(citations)


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_no_paper_that_may_not_be_redistributed_is_tracked():
    assert citations.tracked_problems() == []


def test_every_quoted_file_is_in_citations_md():
    text = (ROOT / "CITATIONS.md").read_text()
    for ref in citations.collect().values():
        for f, sha in ref["files"].items():
            assert f"`{f}`, SHA-256 `{sha}`" in text, f


def test_sources_parse():
    r = citations.parse("CMS:2021ugl, arXiv:2103.04956 (TeX source), Eur. Phys. J. C 81 (2021) 488")
    assert (r["key"], r["arxiv"]) == ("CMS:2021ugl", "2103.04956")
    r = citations.parse("BaBar:2005uwr, hep-ex/0504001 (TeX source), Phys. Rev. Lett. 95 (2005) 042001")
    assert r["arxiv"] == "hep-ex/0504001"
    assert citations.parse("CMS:2021ctt, HEPData ins1849964 v2")["hepdata"] == "ins1849964.v2"
    assert citations.kind("data/backgrounds/x/sources/arXiv-1812.10505-TOP-17-001.tex") == "arxiv"
    assert citations.kind("data/hadrons/sources/pdg/M001.json") == "pdg"
