"""
# test_software_citations.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The software registry names real tools, every reference in it has its BibTeX
from INSPIRE, CITATIONS.md lists them, and a set of tool calls is answered
with the references it owes.
"""
import json
from pathlib import Path

import yaml

from tools.citations import SoftwareCitationsTool, owed, registry
from tools.citations.software import lookup

ROOT = Path(__file__).resolve().parents[1]


def test_the_registry_names_tools_the_toolkit_has():
    packages, always, _ = registry()
    served = {str(t["name"]).removesuffix("Tool") for t in yaml.safe_load((ROOT / "toolkit.yaml").read_text())["tools"]}
    for pid, pkg in packages.items():
        assert pkg.get("name") and pkg.get("cite"), pid
        assert pkg.get("url", "http").startswith("http"), pid
        unknown = set(pkg.get("tools") or []) - served
        assert not unknown, f"{pid} names tools the toolkit does not have: {sorted(unknown)}"
        assert pid in always or pkg.get("tools"), f"{pid} is cited by no tool"
    assert set(always) <= set(packages)


def test_every_reference_has_its_bibtex_and_is_listed():
    packages, _, by_lookup = registry()
    listed = (ROOT / "CITATIONS.md").read_text()
    keys = set()
    for pid, pkg in packages.items():
        for ref in pkg["cite"]:
            assert lookup(ref) in by_lookup, f"{pid}: {lookup(ref)} has no entry in data/software.bib (run scripts/citations.py build)"
            key, entry = by_lookup[lookup(ref)]
            assert entry.startswith("@") and key in entry and f"`{key}`" in listed
            keys.add(key)
    assert len(keys) == len(by_lookup), "one reference is listed under two lookups, or an entry is no longer used"


def test_tool_calls_are_answered_with_what_they_owe():
    assert owed([]) == []
    got = {p["package"]: p for p in owed(["MadGraphFromRunCardTool", "PythiaFromRunCard", "NaturalUnitsConverter"])}
    assert list(got)[0] == "heptapod" and {"madgraph", "lhapdf", "pythia", "hepmc"} <= set(got)
    assert "delphes" not in got and "feyncalc" not in got
    assert [r["key"] for r in got["madgraph"]["references"]] == ["Alwall:2014hca"]
    assert got["madgraph"]["url"] == "https://github.com/mg5amcnlo/mg5amcnlo"
    assert got["madgraph"]["tools"] == ["MadGraphFromRunCard"]
    assert got["lhapdf"]["references"][0]["when"]                     # owed only for some runs, and says which
    assert got["pythia"]["references"][0]["bibtex"].startswith("@article{Bierlich:2022pfr")


def test_the_tool_lists_software_keys_and_bibtex(tmp_path):
    out = json.loads(SoftwareCitationsTool(base_directory=str(tmp_path)).execute(
        tools=["ComputeDecayRate", "DelphesFromHepMCTool", "NaturalUnitsConverter"]))
    assert out["status"] == "ok"
    names = [row["software"] for row in out["software"]]
    assert names[0] == "HEPTAPOD" and {"FeynCalc", "Delphes 3", "FastJet", "HepMC3"} <= set(names)
    assert out["tools_with_no_software_reference"] == ["NaturalUnitsConverter"]
    cited = [c["key"] for row in out["software"] for c in row["cite"]]
    assert len(cited) == len(set(cited)) and all(f"{{{k}," in out["bibtex"] for k in cited)
    assert out["bibtex"].count("\n@") + 1 == len(cited)
    bare = json.loads(SoftwareCitationsTool(base_directory=str(tmp_path)).execute(tools=["RunRivet"], bibtex=False))
    assert "bibtex" not in bare and any(row["software"] == "Rivet 4" for row in bare["software"])
    assert json.loads(SoftwareCitationsTool(base_directory=str(tmp_path)).execute(tools=[]))["status"] == "error"
