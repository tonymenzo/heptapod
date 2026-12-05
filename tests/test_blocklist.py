"""
# test_blocklist.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A withheld reference never reaches the agent through the literature tools,
and nothing is withheld when the environment variable is unset. No network:
every refusal happens before a request is sent.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import blocklist  # noqa: E402


@pytest.fixture
def blocked(tmp_path, monkeypatch):
    f = tmp_path / "BLOCKED.txt"
    f.write_text("# task\n2308.05587\nhep-ph/0604064v2\nins2687000\nFeng Galon Kling\n")
    monkeypatch.setenv(blocklist.ENV, str(f))
    return f


def test_nothing_is_blocked_without_the_variable(monkeypatch):
    monkeypatch.delenv(blocklist.ENV, raising=False)
    assert not blocklist.active() and not blocklist.blocked("2308.05587", "2687000")


def test_ids_match_in_every_spelling(blocked):
    for a in ("2308.05587", "2308.05587v2", "arXiv:2308.05587", "https://arxiv.org/pdf/2308.05587v1.pdf",
              "hep-ph/0604064", "HEP-PH/0604064v1"):
        assert blocklist.arxiv_blocked(a), a
    for r in ("2687000", "ins2687000", "inspire:2687000", 2687000):
        assert blocklist.recid_blocked(r), r
    assert not blocklist.arxiv_blocked("2308.05588") and not blocklist.recid_blocked("268700")
    with pytest.raises(blocklist.BlockedReference):
        blocklist.refuse(arxiv_id="2308.05587v1")


def test_search_results_drop_blocked_items(blocked):
    kept, n = blocklist.keep([{"a": "2308.05587"}, {"a": "1708.09389"}], lambda x: x["a"])
    assert [k["a"] for k in kept] == ["1708.09389"] and n == 1


def test_inspire_and_hepdata_refuse_before_any_request(blocked):
    from tools.inspire.inspire_interface import InspireInterface
    from tools.hepdata import hepdata_tools as hd
    with pytest.raises(blocklist.BlockedReference):
        InspireInterface().get_paper("2687000")
    with pytest.raises(hd.HEPDataError, match="withheld"):
        hd._get(None, f"{hd.HEPDATA_URL}/record/ins2687000")


def test_arxiv_tools_report_a_withheld_paper(blocked, tmp_path):
    from tools.literature.literature_tools import ArxivPDFTool
    out = ArxivPDFTool(base_directory=str(tmp_path), arxiv_id="2308.05587")._run()
    assert "withheld" in out.lower()
