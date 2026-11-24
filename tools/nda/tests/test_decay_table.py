"""
# test_decay_table.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The decay table in LaTeX: the diagram layout and line styles, the rows, the
split into main and appendix tables, the tool, and a pdfLaTeX build.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from tools.nda import decay_table as dt  # noqa: E402
from tools.nda.decay_table_tool import DecayTableToLaTeXTool  # noqa: E402

PARTICLES = [
    {"name": "mu-", "antiname": "mu+", "pdg": 13, "spin": 1, "color": 1},
    {"name": "mu+", "antiname": "mu-", "pdg": -13, "spin": -1, "color": 1},
    {"name": "vm", "antiname": "vm~", "pdg": 14, "spin": 1, "color": 1},
    {"name": "vm~", "antiname": "vm", "pdg": -14, "spin": -1, "color": 1},
    {"name": "W+", "antiname": "W-", "pdg": 24, "spin": 2, "color": 1},
    {"name": "W-", "antiname": "W+", "pdg": -24, "spin": -2, "color": 1},
    {"name": "g", "antiname": "g", "pdg": 21, "spin": 2, "color": 8},
    {"name": "N1", "antiname": "N1", "pdg": 9900012, "spin": 1, "color": 1},
    {"name": "S", "antiname": "S", "pdg": 9000005, "spin": 0, "color": 1},
]


def _edge(frm, to, pdg, role="external"):
    return {"from": frm, "to": to, "pdg": pdg, "role": role}


# N1 -> mu- W+, W+ -> mu+ vm: the vertex at N1 has its own line and a subtree.
THREE = {"id": "n-3", "initial": ["N1"], "final": ["mu+", "mu-", "vm"], "diagrams": [{"id": "n-3-d1", "graph": {"edges": [
    _edge("in:0", "v0", 9900012), _edge("v1", "out:0", -13), _edge("v0", "out:1", 13), _edge("v1", "out:2", 14),
    _edge("v0", "v1", 24, "internal")]}}]}
TWO = {"id": "s-2", "initial": ["S"], "final": ["mu+", "mu-"], "diagrams": [{"id": "s-2-d1", "graph": {"edges": [
    _edge("in:0", "v0", 9000005), _edge("v0", "out:0", -13), _edge("v0", "out:1", 13)]}}]}
TWO_B = {"id": "s-2b", "initial": ["S"], "final": ["g", "g"], "diagrams": [{"id": "s-2b-d1", "graph": {"edges": [
    _edge("in:0", "v0", 9000005), _edge("v0", "out:0", 21), _edge("v0", "out:1", 21)]}}]}
CATALOGUE = {"model": {"particles": PARTICLES}, "processes": [THREE, TWO, TWO_B]}
# A Standard Model parent in the census beside the new ones: W+ -> mu+ vm.
W_DECAY = {"id": "w-2", "initial": ["W+"], "initial_pdgs": [24], "final": ["mu+", "vm"], "diagrams": [
    {"id": "w-2-d1", "graph": {"edges": [_edge("in:0", "v0", 24), _edge("v0", "out:0", -13), _edge("v0", "out:1", 14)]}}]}
SM_CATALOGUE = {"model": {"particles": PARTICLES}, "processes": [W_DECAY]}
NDA = {"processes": [
    {"id": "n-3", "status": "estimated", "width_gev": 2e-15, "formula": r"\Gamma\approx\kappa\,g^2 m_N^5/m_W^4",
     "definitions": [r"\kappa=\frac{1}{4}\,\frac{0.8}{2^{7}\,2!\,\pi^{3}}\,\left(\frac{2}{3}\right)^{3}\,r=8.07\times10^{-6},"
                     r"\quad r=1.08"], "formula_diagram": "n-3-d1"},
    {"id": "s-2", "status": "estimated", "width_gev": 0.99, "formula": r"\Gamma\approx\kappa\,y^2 m_S",
     "definitions": [r"\kappa=\tfrac{1}{8\pi}"]},
    {"id": "s-2b", "status": "estimated", "width_gev": 0.01, "formula": r"\Gamma\approx\kappa\,\alpha_s^2 m_S",
     "definitions": []},
    {"id": "w-2", "status": "estimated", "width_gev": 0.23, "formula": r"\Gamma\approx\kappa\,g^2 m_W",
     "definitions": [r"\kappa=\tfrac{1}{48\pi}"]}]}


def test_layout_keeps_subtrees_apart():
    pos, edges = dt.layout(THREE["diagrams"][0]["graph"])
    assert pos["in:0"][1] == pos["v0"][1]
    assert pos["v0"][1] not in (pos["out:1"][1], pos["v1"][1])
    assert {pos[n][0] for n in ("out:0", "out:1", "out:2")} == {3 * dt.DX}
    assert ("v0", "v1", 24) in edges and ("v1", "out:0", -13) in edges


def test_line_styles_follow_spin_and_charge():
    by = {p["name"]: p for p in PARTICLES}
    assert dt._style(by["mu-"]) == "fermion" and dt._style(by["mu+"]) == "anti fermion"
    assert dt._style(by["N1"]) == "plain" and dt._style(by["S"]) == "scalar"
    assert dt._style(by["W+"]) == "boson" and dt._style(by["g"]) == "gluon"
    tex = dt.diagram_tikz(THREE["diagrams"][0], {p["pdg"]: p for p in PARTICLES}, {"N1": "N"})
    assert r"[boson, edge label=\(W^+\)]" in tex and r"{\(N\)}" in tex and "[anti fermion]" in tex


def test_rows_branching_fractions_and_exact_widths():
    exact = [{"parent": "S", "final": ["mu-", "mu+"], "width_gev": 0.89, "source": "mg5/s"}]
    out = dt.build([CATALOGUE], [NDA], exact, br_min=0.05)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["s-2"]["exact_width_gev"] == 0.89 and rows["s-2"]["br"] == pytest.approx(0.89 / 0.90)
    assert rows["s-2b"]["br"] == pytest.approx(0.01 / 0.90) and rows["n-3"]["br"] == pytest.approx(1.0)
    assert out["leading"] == ["n-3", "s-2"]
    assert "ratio" in out["main"] and r"\(S\to g\,g\)" not in out["main"] and r"\(S\to g\,g\)" in out["appendix"]
    assert dt.build([CATALOGUE], [NDA], leading=["s-2b"])["leading"] == ["s-2b"]


# S -> N1 N1; S -> N1 mu- W+ as the on-shell part of it (an NDA narrow-width
# estimate through N1 -> mu- W+); S -> mu+ mu- g as a soft-collinear emission
# off S -> mu+ mu-.
PAIR = {"id": "s-nn", "initial": ["S"], "final": ["N1", "N1"], "diagrams": [{"id": "s-nn-d1", "graph": {"edges": [
    _edge("in:0", "v0", 9000005), _edge("v0", "out:0", 9900012), _edge("v0", "out:1", 9900012)]}}]}
CHAIN = {"id": "s-nmw", "initial": ["S"], "final": ["N1", "mu-", "W+"], "diagrams": [{"id": "s-nmw-d1", "graph": {
    "edges": [_edge("in:0", "v0", 9000005), _edge("v0", "out:0", 9900012), _edge("v1", "out:1", 13),
              _edge("v1", "out:2", 24), _edge("v0", "v1", 9900012, "internal")]}}]}
EMIT = {"id": "s-mmg", "initial": ["S"], "final": ["mu+", "mu-", "g"], "diagrams": [{"id": "s-mmg-d1", "graph": {
    "edges": [_edge("in:0", "v0", 9000005), _edge("v0", "out:0", -13), _edge("v1", "out:1", 13),
              _edge("v1", "out:2", 21), _edge("v0", "v1", 13, "internal")]}}]}
CASCADE_CATALOGUE = {"model": {"particles": PARTICLES}, "processes": [TWO, PAIR, CHAIN, EMIT]}
CASCADE_NDA = {"processes": [
    {"id": "s-2", "status": "estimated", "width_gev": 0.2, "formula": None, "definitions": []},
    {"id": "s-nn", "status": "estimated", "width_gev": 0.8, "formula": None, "definitions": []},
    {"id": "s-nmw", "status": "estimated", "width_gev": 0.5, "formula": None, "definitions": [],
     "methods": ["narrow width"], "cascade": [{"via": "N1", "parent": "S", "final": ["N1", "N1"]}]},
    {"id": "s-mmg", "status": "estimated", "width_gev": 0.05, "formula": None, "definitions": [],
     "methods": ["soft-collinear"], "base": "s-2"}]}


def test_a_cascade_and_an_emission_are_not_counted_twice():
    """Regression: an NDA narrow-width channel (h' -> A' e+ e- through an
    on-shell A') was added to the parent's total beside the two-body channel
    that holds it (h' -> A' A'), so BR(h' -> A' A') came out 0.39, not 1."""
    out = dt.build([CASCADE_CATALOGUE], [CASCADE_NDA], br_min=0.0)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["s-nn"]["br"] == pytest.approx(0.8) and rows["s-2"]["br"] == pytest.approx(0.2)
    assert rows["s-nmw"]["covered_by"] == "s-nn" and rows["s-nmw"]["br"] is None
    assert rows["s-mmg"]["covered_by"] == "s-2" and rows["s-mmg"]["br"] is None
    assert r"\emph{in} " + rows["s-nn"]["process_tex"] in out["appendix"]
    # without the channel it goes through, the cascade is the channel's own width
    alone = {"model": {"particles": PARTICLES}, "processes": [TWO, CHAIN]}
    rows = {r["id"]: r for r in dt.build([alone], [CASCADE_NDA], br_min=0.0)["rows"]}
    assert rows["s-nmw"]["covered_by"] is None and rows["s-nmw"]["br"] == pytest.approx(0.5 / 0.7)


def test_the_main_table_holds_only_the_new_parents():
    out = dt.build([CATALOGUE, SM_CATALOGUE], [NDA], br_min=0.05)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["w-2"]["new_parent"] is False and rows["w-2"]["br"] == pytest.approx(1.0)
    assert rows["n-3"]["new_parent"] and rows["s-2"]["new_parent"]  # by name, without initial_pdgs
    assert out["leading"] == ["n-3", "s-2"]
    assert r"\(W^+\to" not in out["main"] and r"\(W^+\to" in out["appendix"]
    # a census of Standard Model parents only keeps them in the main table
    assert dt.build([SM_CATALOGUE], [NDA])["leading"] == ["w-2"]
    # listed channels go in as listed
    assert dt.build([CATALOGUE, SM_CATALOGUE], [NDA], leading=["w-2"])["leading"] == ["w-2"]


def test_the_main_table_spans_the_line_width():
    main = dt.build([CATALOGUE], [NDA])["main"]
    assert r"\decaytablefit{" in main
    assert sum(dt.WIDTHS) == pytest.approx(1.0)
    assert r"\begin{longtable}{@{}p{0.22\linewidth} p{\dimexpr0.41\linewidth-8\tabcolsep\relax}" in main


def test_a_channel_without_an_estimate_shows_its_status():
    out = dt.build([CATALOGUE], [], br_min=0.0)
    assert all(r["nda_status"] == "not estimated" for r in out["rows"])
    assert r"\emph{not estimated}" in out["appendix"]


def test_the_tool_writes_the_fragments(tmp_path):
    (tmp_path / "cat.json").write_text(json.dumps(CATALOGUE))
    (tmp_path / "nda.json").write_text(json.dumps(NDA))
    out = json.loads(DecayTableToLaTeXTool(base_directory=str(tmp_path)).execute(
        catalogue_paths=["cat.json"], nda_paths=["nda.json"], output_dir="tables", br_min=0.05))
    assert out["files"]["main"] == "tables/decay-table.tex" and out["channels"] == 3 and out["leading"] == 2
    assert out["parents"]["S"]["leading"] == ["mu+ mu-"]
    assert out["parents"]["S"]["new"] is True
    assert (tmp_path / "tables/decay-table.json").is_file()
    assert "Access Denied" in DecayTableToLaTeXTool(base_directory=str(tmp_path)).execute(
        catalogue_paths=["../cat.json"], output_dir="t")


@pytest.mark.skipif(not shutil.which("latexmk"), reason="latexmk not on PATH")
def test_the_tables_build_with_pdflatex(tmp_path):
    out = dt.build([CATALOGUE, SM_CATALOGUE], [NDA], br_min=0.05)
    dt.write(tmp_path, out)
    (tmp_path / "doc.tex").write_text(
        "\\documentclass{article}\\usepackage{amsmath,booktabs,longtable,graphicx}"
        "\\usepackage[compat=1.1.0]{tikz-feynman}\\begin{document}"
        "\\input{decay-table}\\input{decay-table-appendix}\\end{document}\n")
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    log = (tmp_path / "doc.log").read_text(errors="replace")
    assert "Overfull \\hbox" not in log, log[log.find("Overfull"):][:500]


# Exact widths read from the tools' result files (width_results).

UFO_TABLE = {"schema": "heptapod-ufo-decay-table-1", "tool": "ComputeUFODecayTable",
             "inputs": {"model": "m_UFO", "particle": "S", "param_card": "cards/p.dat"},
             "status": "incomplete", "particle": "S", "pdg": 9000005, "mass_GeV": 50.0, "total_width_GeV": 0.9,
             "complete": False,
             "channels": [{"daughters": ["mu+", "mu-"], "width_GeV": 0.9, "branching_ratio": 1.0, "source": "tree"},
                          {"daughters": ["pi+", "pi-"], "width_GeV": 1e-3, "branching_ratio": 0.0, "source": "data"}],
             "uncomputed": {"g g": "its vertex contains a Levi-Civita tensor"}}

RUN_CARD = """  100\t= nevents ! Number of unweighted events requested
  0.0\t= ptl ! minimum pt for the charged leptons
  -1.0\t= ptlmax ! maximum pt for the charged leptons
  -1.0\t= etal ! max rap for the charged leptons
  {}\t= pt_min_pdg ! pt cut for other particles
  15.0\t= bwcutoff ! (M+/-bwcutoff*Gamma)
"""


def _mg5_dir(d, process, value="3.7558e-15 &#177 3.63e-17 (GeV)", run_card=RUN_CARD, defines=()):
    """A MadGraph process directory as MadGraphFromRunCard leaves it, without MadGraph."""
    (d / "Cards").mkdir(parents=True)
    (d / "Cards/proc_card_mg5.dat").write_text(
        "#  comment\nimport model m_UFO\n" + "".join("define %s\n" % x for x in defines)
        + "%s\noutput %s\n" % (process, d.name))
    (d / "Cards/run_card.dat").write_text(run_card)
    (d / "Events/run_01").mkdir(parents=True)
    (d / "Events/run_01/run_01_tag_1_banner.txt").write_text(
        "<MGRunCard>\n<![CDATA[\n%s]]>\n</MGRunCard>\n#  Integrated weight (pb)  :  3.7558e-15\n" % run_card)
    (d / "HTML/run_01").mkdir(parents=True)
    (d / "HTML/run_01/results.html").write_text("<b>s= %s</b><br><br>" % value)
    return d


def test_widths_are_read_from_a_ufo_table_and_an_mg5_run(tmp_path):
    from tools.nda import width_results as wr
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/decay_S_table.json").write_text(json.dumps(UFO_TABLE))
    _mg5_dir(tmp_path / "mg5/run/w_n3", "generate N1 > vm mu- mu+ QED<=4")
    entries, refused = wr.read([str(tmp_path / "scripts/decay_S_table.json"), str(tmp_path / "mg5/run/w_n3")],
                               str(tmp_path))
    out = dt.build([CATALOGUE], [NDA], entries, br_min=0.05, refused=refused)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["s-2"]["exact_width_gev"] == 0.9 and rows["s-2"]["exact_width_error_gev"] is None
    assert rows["s-2"]["exact_provenance"]["tool"] == "ComputeUFODecayTable"
    assert rows["s-2"]["exact_provenance"]["file"] == "scripts/decay_S_table.json"
    assert rows["n-3"]["exact_width_gev"] == 3.7558e-15 and rows["n-3"]["exact_width_error_gev"] == 3.63e-17
    prov = rows["n-3"]["exact_provenance"]
    assert prov["tool"] == "MadGraphFromRunCard" and prov["file"] == "mg5/run/w_n3" and prov["run"] == "run_01"
    assert prov["orders"] == ["QED<=4"] and prov["result"] == "mg5/run/w_n3/HTML/run_01/results.html"
    report = out["exact_widths"]
    assert report["used"] == 2 and report["conflicts"] == []
    # measured hadrons replacing no census channel: reported, not dropped
    [um] = report["unmatched"]
    assert um["channel"] == "S -> hadrons" and "hadronic" in um["reason"]
    # the channel the UFO table could not compute is reported with its reason
    [ref] = report["refused"]
    assert ref["final"] == ["g", "g"] and "Levi-Civita" in ref["reason"]


def test_an_mg5_data_dir_gives_each_process_directory_its_card_names(tmp_path):
    from tools.nda import width_results as wr
    run = tmp_path / "mg5/run"
    _mg5_dir(run / "w_a", "generate N1 > mu- mu+ vm")
    _mg5_dir(run / "w_b", "generate S > mu+ mu-", value="0.5 &#177 0.001 (GeV)")
    (run / "mg5_command.txt").write_text("import model m\ngenerate N1 > mu- mu+ vm\noutput w_a\nlaunch w_a\n"
                                         "generate S > mu+ mu-\noutput w_b\nlaunch w_b\n")
    (run / "manifest.json").write_text(json.dumps({"tool": "MadGraphFromCardTool", "scan_detected": False}))
    for given in (run, run / "manifest.json"):
        entries, refused = wr.read([str(given)], str(tmp_path))
        assert refused == []
        assert {(e["parent"], e["width_gev"]) for e in entries} == {("N1", 3.7558e-15), ("S", 0.5)}


@pytest.mark.parametrize("process,kw,reason", [
    ("generate mu+ mu- > S", {"value": "1.2 &#177 0.01 (pb)"}, "not a decay"),
    ("generate N1 > mu- mu+ vm", {"run_card": RUN_CARD.replace("0.0\t= ptl", "10.0\t= ptl")}, "ptl = 10.0"),
    ("generate N1 > mu- mu+ vm", {"run_card": RUN_CARD.replace("-1.0\t= etal", "2.5\t= etal")}, "etal = 2.5"),
    ("generate N1 > mu- mu+ vm", {"run_card": RUN_CARD.replace("{}\t= pt_min_pdg", "{24: 10}\t= pt_min_pdg")},
     "pt_min_pdg"),
    ("generate l- > mu- mu+ vm", {"defines": ["l- = e- mu-"]}, "several parents"),
    ("generate N1 > mu- W+, W+ > mu+ vm", {}, "decay chain"),
    ("generate N1 > mu- mu+ vm / Z", {}, "excluded particles"),
    ("generate N1 > W+ > mu- mu+ vm", {}, "s-channel"),
])
def test_an_mg5_run_that_is_not_one_channel_width_is_refused(tmp_path, process, kw, reason):
    from tools.nda import width_results as wr
    _mg5_dir(tmp_path / "p", process, **kw)
    entries, refused = wr.read([str(tmp_path / "p")], str(tmp_path))
    assert entries == [] and len(refused) == 1 and reason in refused[0]["reason"], refused
    assert refused[0]["file"] == "p" and refused[0]["tool"] == "MadGraphFromRunCard"


def test_summed_processes_and_scans_are_refused(tmp_path):
    from tools.nda import width_results as wr
    d = _mg5_dir(tmp_path / "p", "generate N1 > mu- mu+ vm\nadd process N1 > mu- e+ ve")
    _, refused = wr.read([str(d)], str(tmp_path))
    assert "add process" in refused[0]["reason"]
    d = _mg5_dir(tmp_path / "q", "generate N1 > mu- mu+ vm")
    (d / "Events/scan_run_01.txt").write_text("")
    _, refused = wr.read([str(d)], str(tmp_path))
    assert "scan" in refused[0]["reason"]
    _, refused = wr.read([str(tmp_path / "missing")], str(tmp_path))
    assert refused[0]["reason"] == "not found"


def test_a_channel_given_two_widths_takes_neither(tmp_path):
    entries = [{"parent": "S", "final": ["mu+", "mu-"], "width_gev": 0.9, "source": "ComputeUFODecayTable a"},
               {"process": "s-2", "width_gev": 0.8, "source": "widths.json"},
               {"parent": "S", "final": ["e+", "e-"], "width_gev": 0.1, "source": "widths.json"}]
    out = dt.build([CATALOGUE], [NDA], entries)
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["s-2"]["exact_width_gev"] is None and rows["s-2"]["width_gev"] == 0.99
    [c] = out["exact_widths"]["conflicts"]
    assert c["process"] == "s-2" and {w["width_gev"] for w in c["widths"]} == {0.9, 0.8}
    assert out["exact_widths"]["unmatched"][0]["channel"] == "S -> e+ e-"
    # the same result given twice is one width, not a conflict
    out = dt.build([CATALOGUE], [NDA], [entries[0], dict(entries[0])])
    assert out["exact_widths"]["conflicts"] == [] and out["exact_widths"]["used"] == 1


def test_the_tool_reads_width_results_beside_a_widths_file(tmp_path):
    (tmp_path / "cat.json").write_text(json.dumps(CATALOGUE))
    (tmp_path / "nda.json").write_text(json.dumps(NDA))
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/decay_S_table.json").write_text(json.dumps(UFO_TABLE))
    _mg5_dir(tmp_path / "mg5/w_n3", "generate N1 > vm mu- mu+")
    (tmp_path / "widths.json").write_text(json.dumps([{"process": "s-2b", "width_gev": 0.02, "source": "paper"}]))
    out = json.loads(DecayTableToLaTeXTool(base_directory=str(tmp_path)).execute(
        catalogue_paths=["cat.json"], nda_paths=["nda.json"], output_dir="tables", br_min=0.05,
        width_results=["scripts", "mg5/w_n3"], widths_path="widths.json"))
    assert out["exact_widths"]["used"] == 3 and out["exact_widths"]["conflicts"] == []
    assert len(out["exact_widths"]["unmatched"]) == 1 and len(out["exact_widths"]["refused"]) == 1
    rows = {r["id"]: r for r in json.loads((tmp_path / "tables/decay-table.json").read_text())["rows"]}
    assert rows["s-2b"]["exact_provenance"] == {"tool": None, "file": "widths.json"}
    assert rows["n-3"]["exact_source"] == "MadGraphFromRunCard mg5/w_n3"
    assert "Access Denied" in DecayTableToLaTeXTool(base_directory=str(tmp_path)).execute(
        catalogue_paths=["cat.json"], output_dir="t", width_results=["../x"])


def _vector_census():
    """A' -> e+ e-, u~ u, d~ d, s~ s, the census of a light dark photon."""
    parts = [{"name": "Ap", "antiname": "Ap", "pdg": 9900032, "spin": 3, "color": 1}]
    for n, pdg in (("e-", 11), ("u", 2), ("d", 1), ("s", 3)):
        bar = "e+" if n == "e-" else n + "~"
        parts += [{"name": n, "antiname": bar, "pdg": pdg, "spin": 2, "color": 3 if pdg < 6 else 1},
                  {"name": bar, "antiname": n, "pdg": -pdg, "spin": -2, "color": -3 if pdg < 6 else 1}]
    procs, nda = [], []
    for bar, n, pdg, w in (("e+", "e-", 11, 2.4e-9), ("u~", "u", 2, 3.2e-9), ("d~", "d", 1, 8e-10),
                           ("s~", "s", 3, 8e-10)):
        pid = "ap-" + n
        procs.append({"id": pid, "initial": ["Ap"], "initial_pdgs": [9900032], "final": [bar, n], "diagrams": [
            {"id": pid + "-d1", "graph": {"edges": [_edge("in:0", "v0", 9900032), _edge("v0", "out:0", -pdg),
                                                    _edge("v0", "out:1", pdg)]}}]})
        nda.append({"id": pid, "status": "estimated", "width_gev": w, "formula": r"\Gamma\approx\kappa",
                    "definitions": []})
    parts.append({"name": "g", "antiname": "g", "pdg": 21, "spin": 3, "color": 8})
    procs.append({"id": "ap-uug", "initial": ["Ap"], "initial_pdgs": [9900032], "final": ["u~", "u", "g"],
                  "diagrams": []})
    nda.append({"id": "ap-uug", "status": "estimated", "width_gev": 1e-9, "formula": r"\Gamma", "definitions": []})
    return {"model": {"particles": parts}, "processes": procs}, {"processes": nda}


AP_TABLE = {"schema": "heptapod-ufo-decay-table-1", "particle": "Ap", "pdg": 9900032, "total_width_GeV": 5.0e-9,
            "complete": True,
            "channels": [{"daughters": ["e+", "e-"], "width_GeV": 2.4e-9, "source": "tree"},
                         {"daughters": ["pi+", "pi-"], "width_GeV": 1.7e-9, "source": "data"},
                         {"daughters": ["pi+", "pi-", "pi0"], "width_GeV": 0.9e-9, "source": "data"}],
            "replaced": [{"daughters": ["d", "d~"], "width_GeV": 8e-10}, {"daughters": ["s", "s~"], "width_GeV": 8e-10},
                         {"daughters": ["u", "u~"], "width_GeV": 3.2e-9}]}


def test_measured_hadrons_are_one_width_for_the_quark_channels(tmp_path):
    from tools.nda import width_results as wr
    cat, nda = _vector_census()
    (tmp_path / "t.json").write_text(json.dumps(AP_TABLE))
    entries, refused = wr.read([str(tmp_path / "t.json")], str(tmp_path))
    out = dt.build([cat], [nda], entries, br_min=0.0)
    rows = {r["id"]: r for r in out["rows"]}
    [g] = [r for r in out["rows"] if r.get("members")]
    assert g["final"] == ["hadrons"] and g["exact_width_gev"] == pytest.approx(2.6e-9)
    # the quark channels, and u u~ g: the measurement is inclusive
    assert sorted(g["members"]) == ["ap-d", "ap-s", "ap-u", "ap-uug"] and g["nda_width_gev"] == pytest.approx(5.8e-9)
    assert [x["final"] for x in g["exact_provenance"]["exclusive"]] == [["pi+", "pi-"], ["pi+", "pi-", "pi0"]]
    # the quarks keep their estimates, take no exact width and no branching fraction
    assert rows["ap-u"]["covered_by"] == g["id"] and rows["ap-u"]["exact_width_gev"] is None
    assert rows["ap-u"]["nda_width_gev"] == 3.2e-9 and rows["ap-u"]["br"] is None
    # the total is e+ e- plus the hadrons, once
    assert g["br"] == pytest.approx(2.6 / 5.0) and rows["ap-e-"]["br"] == pytest.approx(2.4 / 5.0)
    assert out["exact_widths"]["unmatched"] == [] and out["exact_widths"]["groups"][0]["members"] == g["members"]
    assert r"\mathrm{hadrons}" in out["main"] and r"\emph{in group}" in out["appendix"]
    assert r"\emph{sum of 4 channels}" in out["main"]


def test_a_multiparticle_mg5_run_is_one_width_for_the_channels_it_covers(tmp_path):
    from tools.nda import width_results as wr
    cat, nda = _vector_census()
    _mg5_dir(tmp_path / "p", "generate Ap > qq qqb", value="4.0e-09 &#177 1.2e-10 (GeV)",
             defines=["qq = u d c", "qqb = u~ d~ c~"])
    entries, refused = wr.read([str(tmp_path / "p")], str(tmp_path))
    assert refused == [] and entries[0]["provenance"]["defines"] == {"qq": ["u", "d", "c"], "qqb": ["u~", "d~", "c~"]}
    out = dt.build([cat], [nda], entries, br_min=0.0)
    [g] = out["exact_widths"]["groups"]
    # u u~ and d d~ are in the census; c is not, and the cross-flavour pairs have no channel
    assert sorted(g["members"]) == ["ap-d", "ap-u"] and g["not_in_census"] == ["c", "c~"]
    assert g["final_states_without_channel"] == 7
    rows = {r["id"]: r for r in out["rows"]}
    assert rows["ap-s"]["covered_by"] is None and rows["ap-s"]["br"] is not None
    assert rows["ap-uug"]["covered_by"] is None  # radiation is added only for measured hadrons
    # the error, 3%, is shown
    assert r"4.00\times10^{-9}\pm1.2\times10^{-10}" in out["main"]
    # a member also given on its own is a conflict: neither the group nor the member is used
    out = dt.build([cat], [nda], entries + [{"parent": "Ap", "final": ["u", "u~"], "width_gev": 3e-9,
                                             "source": "widths.json"}])
    [c] = out["exact_widths"]["conflicts"]
    assert c["process"] == "ap-u" and {w.get("group") for w in c["widths"]} == {"qq qqb", None}
    assert out["exact_widths"]["groups"] == [] and not any(r.get("members") for r in out["rows"])
    assert all(r["exact_width_gev"] is None and r["covered_by"] is None for r in out["rows"])


def test_mg5_default_multiparticles_expand_through_the_proc_card():
    from tools.nda import width_results as wr
    card = "define l+ = e+ mu+\ndefine l- = e- mu-\ndefine lep = l+ l-\ngenerate N1 > lep vm l-\n"
    parent, final, orders, defines = wr.parse_process(card)
    assert parent == "N1" and defines == {"lep": ["e+", "mu+", "e-", "mu-"], "l-": ["e-", "mu-"]}
    assert ("e+", "e-", "vm") in wr.expand_final(final, defines)


@pytest.mark.skipif(not shutil.which("latexmk"), reason="latexmk not on PATH")
def test_groups_and_errors_build_with_pdflatex(tmp_path):
    cat, nda = _vector_census()
    entries = [{"parent": "Ap", "final": ["hadrons"], "finals": [["u", "u~"], ["d", "d~"]], "width_gev": 2.6e-9,
                "source": "t"},
               {"parent": "Ap", "final": ["e+", "e-"], "width_gev": 2.4e-9, "width_gev_error": 1e-10, "source": "m"}]
    dt.write(tmp_path, dt.build([cat], [nda], entries, br_min=0.0))
    (tmp_path / "doc.tex").write_text(
        "\\documentclass{article}\\usepackage{amsmath,booktabs,longtable,graphicx}"
        "\\usepackage[compat=1.1.0]{tikz-feynman}\\begin{document}"
        "\\input{decay-table}\\input{decay-table-appendix}\\end{document}\n")
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
