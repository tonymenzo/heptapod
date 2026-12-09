"""
# heptapod_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
HEPTAPOD Tool Registry for MCP Servers

Organizes all HEPTAPOD tools into named groups for selective MCP export.
Each group is lazy-loaded so missing optional dependencies (e.g., Pythia,
Sherpa) only cause that group to be skipped rather than crashing the server.

Usage:
    from heptapod_tools import get_tools, get_available_groups

    # Get all tools that can be loaded
    tools = get_tools()

    # Get specific groups
    tools = get_tools("pdg", "units")

    # See what's available
    print(get_available_groups())

Groups:
    pdg              - Particle Data Group database queries
    inspire          - INSPIRE HEP literature search
    nda              - Naive Dimensional Analysis (QuickNDA)
    units            - Natural units & metric prefix conversions
    analysis         - Kinematics, reconstruction, data conversion
    event_gen        - MadGraph, Pythia, Sherpa event generation (requires external software)
    feynrules        - FeynRules-to-UFO conversion (requires Mathematica)
    eda              - Exact Diagrammatic Analysis via FeynCalc (requires Mathematica)
"""

import sys
import os
from pathlib import Path
from typing import Callable

# Repository root for imports
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Default workspace directory for tool output
DEFAULT_WORKSPACE = os.getcwd()


# ================================================================== #
# ======================== Group Factories ========================= #
# ================================================================== #
# Each factory takes a base_directory string and returns a list of
# instantiated BaseTool objects.  Imports happen inside the factory
# so a missing dependency only affects its own group.
# ================================================================== #


def _named(tool, display_name: str):
    """Set a custom MCP display name on a tool instance and return it."""
    tool._mcp_display_name = display_name
    return tool


def _make_pdg_tools(base_dir: str) -> list:
    """PDG database tools — particle properties, masses, widths, branching fractions."""
    from tools.pdg import PDGDatabaseTool, PDGSearchTool
    return [
        _named(PDGDatabaseTool(base_directory=base_dir),  "PDGDatabase"),
        _named(PDGSearchTool(base_directory=base_dir),     "PDGSearch"),
    ]


def _make_inspire_tools(base_dir: str) -> list:
    """INSPIRE HEP tools — literature search, citations, BibTeX, reading list."""
    from tools.inspire import (
        InspireSearchTool, InspirePaperTool, InspireCitationTool,
        InspireBibTeXTool, InspireAuthorTool, InspireReadingListTool,
        InspireNotesTool,
    )
    return [
        _named(InspireSearchTool(base_directory=base_dir),      "INSPIRESearch"),
        _named(InspirePaperTool(base_directory=base_dir),       "INSPIREPaper"),
        _named(InspireCitationTool(base_directory=base_dir),    "INSPIRECitation"),
        _named(InspireBibTeXTool(base_directory=base_dir),      "INSPIREBibTeX"),
        _named(InspireAuthorTool(base_directory=base_dir),      "INSPIREAuthor"),
        _named(InspireReadingListTool(base_directory=base_dir), "INSPIREReadingList"),
        _named(InspireNotesTool(base_directory=base_dir),       "INSPIRENotes"),
    ]


def _make_nda_tools(base_dir: str) -> list:
    """NDA tools — decay width estimation, branching ratios, diagram enumeration, visualization."""
    from tools.nda import EstimateDecayWidthNDATool, EstimateDecayWidthFormulaNDATool, EstimateBranchingRatioNDATool, EstimatePhaseSpaceTool
    from tools.feyngraph import EnumerateDiagramsTool
    from tools.diagrams import DrawDiagrams
    return [
        _named(EstimateDecayWidthNDATool(base_directory=base_dir),      "EstimateDecayWidthNDA"),
        _named(EstimateDecayWidthFormulaNDATool(base_directory=base_dir), "EstimateDecayWidthFormulaNDA"),
        _named(EstimateBranchingRatioNDATool(base_directory=base_dir),  "EstimateBranchingRatioNDA"),
        _named(EstimatePhaseSpaceTool(base_directory=base_dir),         "EstimatePhaseSpace"),
        _named(EnumerateDiagramsTool(base_directory=base_dir),          "EnumerateDiagrams"),
        _named(DrawDiagrams(base_directory=base_dir),                   "DrawDiagrams"),
    ]


def _make_units_tools(base_dir: str) -> list:
    """Unit conversion tools — natural units, metric prefixes."""
    from tools.units import NaturalUnitsConverter, MetricPrefixConverter
    return [
        _named(NaturalUnitsConverter(base_directory=base_dir), "NaturalUnitsConverter"),
        _named(MetricPrefixConverter(base_directory=base_dir), "MetricPrefixConverter"),
    ]


def _make_analysis_tools(base_dir: str) -> list:
    """Analysis tools — kinematics, reconstruction, format conversion."""
    from tools.analysis.kinematics import (
        CalculateInvariantMassTool, CalculateTransverseMomentumTool,
        CalculateDeltaRTool, ApplyCutsTool, GetHardestNTool,
        FilterByPDGIDTool, SortByPtTool, FilterByDeltaRTool,
    )
    from tools.analysis.reconstruction import ResonanceReconstructionTool
    from tools.analysis.conversions import (
        LHEToJSONLTool, EventJSONLToNumpyTool,
    )
    from tools.analysis.lhe_inspect import InspectLHETool
    return [
        _named(CalculateInvariantMassTool(base_directory=base_dir),       "CalculateInvariantMass"),
        _named(CalculateTransverseMomentumTool(base_directory=base_dir),  "CalculateTransverseMomentum"),
        _named(CalculateDeltaRTool(base_directory=base_dir),              "CalculateDeltaR"),
        _named(ApplyCutsTool(base_directory=base_dir),                    "ApplyCuts"),
        _named(GetHardestNTool(base_directory=base_dir),                  "GetHardestN"),
        _named(FilterByPDGIDTool(base_directory=base_dir),                "FilterByPDGID"),
        _named(SortByPtTool(base_directory=base_dir),                     "SortByPT"),
        _named(FilterByDeltaRTool(base_directory=base_dir),               "FilterByDeltaR"),
        _named(ResonanceReconstructionTool(base_directory=base_dir),      "ResonanceReconstruction"),
        _named(LHEToJSONLTool(base_directory=base_dir),                   "LHEToJSONL"),
        _named(InspectLHETool(base_directory=base_dir),                   "InspectLHE"),
        _named(EventJSONLToNumpyTool(base_directory=base_dir),            "EventJSONLToNumpy"),
    ]


def _make_event_gen_tools(base_dir: str) -> list:
    """Event generation tools — MadGraph, Pythia, Sherpa (require external software)."""
    import config
    from tools.mg5 import MadGraphFromRunCardTool
    from tools.pythia import PythiaFromRunCardTool, JetClusterSlowJetTool
    from tools.sherpa import SherpaFromRunCardTool
    tools = [
        _named(MadGraphFromRunCardTool(base_directory=base_dir, mg5_path=config.mg5_path), "MadGraphFromRunCard"),
        _named(PythiaFromRunCardTool(base_directory=base_dir),  "PythiaFromRunCard"),
        _named(JetClusterSlowJetTool(base_directory=base_dir),  "JetClusterSlowJet"),
        _named(SherpaFromRunCardTool(base_directory=base_dir),  "SherpaFromRunCard"),
    ]
    # POWHEG-BOX only when config.py names a POWHEG-BOX-V2 root.
    powheg_box_path = getattr(config, "powheg_box_path", None)
    if powheg_box_path:
        from tools.powheg import PowhegBoxFromInputTool
        tools.append(_named(PowhegBoxFromInputTool(
            base_directory=base_dir, powheg_box_path=powheg_box_path),
            "PowhegBoxFromInput"))
    return tools


def _make_feynrules_tools(base_dir: str) -> list:
    """FeynRules-to-UFO tool — convert .fr model files to UFO format (requires Mathematica)."""
    import config
    from tools.feynrules import FeynRulesToUFOTool
    return [
        _named(FeynRulesToUFOTool(
            base_directory=base_dir,
            feynrules_path=config.feynrules_path,
            wolframscript_path=config.wolframscript_path,
        ), "FeynRulesToUFO"),
    ]


def _make_wolfram_tools(base_dir: str) -> list:
    """Wolfram — generic wolframscript execution (requires Mathematica)."""
    import config
    from tools.wolfram import RunWolframScript, RunWolframScriptBatch
    return [
        _named(RunWolframScript(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScript"),
        _named(RunWolframScriptBatch(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScriptBatch"),
    ]


def _make_eda_tools(base_dir: str) -> list:
    """EDA (Exact Diagrammatic Analysis) — tree-level calculations via FeynCalc (requires Mathematica)."""
    import config
    from tools.wolfram import RunWolframScript, RunWolframScriptBatch
    from tools.eda import ComputeSymbolicAmplitude, ConvertToPython, SimplifyResult, SimplifyResultBatch
    return [
        _named(RunWolframScript(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScript"),
        _named(RunWolframScriptBatch(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScriptBatch"),
        _named(ComputeSymbolicAmplitude(
            base_directory=base_dir,
        ), "ComputeSymbolicAmplitude"),
        _named(ConvertToPython(
            base_directory=base_dir,
        ), "ConvertToPython"),
        _named(SimplifyResult(
            base_directory=base_dir,
        ), "SimplifyResult"),
        _named(SimplifyResultBatch(
            base_directory=base_dir,
        ), "SimplifyResultBatch"),
    ]


# ================================================================== #
# ====================== Composite Groups ========================= #
# ================================================================== #
# Task-specific groups that combine tools from multiple modules.


def _make_eda_toolkit_tools(base_dir: str) -> list:
    """EDA study toolkit — symbolic path via FeynCalc + NDA cross-checks.

    Designed for exact tree-level calculations via FeynCalc,
    with NDA sanity checks and PDG reference values.
    """
    import config
    from tools.nda import EstimateDecayWidthNDATool, EstimateDecayWidthFormulaNDATool
    from tools.wolfram import RunWolframScript, RunWolframScriptBatch
    from tools.eda import ComputeSymbolicAmplitude, ConvertToPython, SimplifyResult, SimplifyResultBatch
    from tools.pdg import PDGDatabaseTool
    return [
        # EDA (exact path)
        _named(ComputeSymbolicAmplitude(base_directory=base_dir), "ComputeSymbolicAmplitude"),
        _named(RunWolframScript(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScript"),
        _named(RunWolframScriptBatch(
            base_directory=base_dir,
            wolframscript_path=config.wolframscript_path,
        ), "RunWolframScriptBatch"),
        _named(SimplifyResult(base_directory=base_dir), "SimplifyResult"),
        _named(SimplifyResultBatch(base_directory=base_dir), "SimplifyResultBatch"),
        _named(ConvertToPython(base_directory=base_dir), "ConvertToPython"),
        # NDA (cross-checks)
        _named(EstimateDecayWidthNDATool(base_directory=base_dir), "EstimateDecayWidthNDA"),
        _named(EstimateDecayWidthFormulaNDATool(base_directory=base_dir), "EstimateDecayWidthFormulaNDA"),
        # PDG (reference values)
        _named(PDGDatabaseTool(base_directory=base_dir), "PDGDatabase"),
    ]


def _make_nda_toolkit_tools(base_dir: str) -> list:
    """NDA study toolkit — NDA + PDG + MadGraph cross-check.

    Designed for multi-channel decay studies: enumerate diagrams, estimate
    rates with NDA, look up PDG reference values, and optionally validate
    against exact MadGraph widths.
    """
    import config
    from tools.nda import EstimateDecayWidthNDATool, EstimateDecayWidthFormulaNDATool, EstimateBranchingRatioNDATool, EstimatePhaseSpaceTool
    from tools.feyngraph import EnumerateDiagramsTool
    from tools.diagrams import DrawDiagrams
    from tools.pdg import PDGDatabaseTool, PDGSearchTool
    from tools.mg5 import MadGraphFromRunCardTool
    return [
        # NDA
        _named(EstimateDecayWidthNDATool(base_directory=base_dir),      "EstimateDecayWidthNDA"),
        _named(EstimateDecayWidthFormulaNDATool(base_directory=base_dir), "EstimateDecayWidthFormulaNDA"),
        _named(EstimateBranchingRatioNDATool(base_directory=base_dir),  "EstimateBranchingRatioNDA"),
        _named(EstimatePhaseSpaceTool(base_directory=base_dir),         "EstimatePhaseSpace"),
        _named(EnumerateDiagramsTool(base_directory=base_dir),          "EnumerateDiagrams"),
        _named(DrawDiagrams(base_directory=base_dir),                   "DrawDiagrams"),
        # PDG
        _named(PDGDatabaseTool(base_directory=base_dir),                "PDGDatabase"),
        _named(PDGSearchTool(base_directory=base_dir),                  "PDGSearch"),
        # MadGraph (exact cross-check)
        _named(MadGraphFromRunCardTool(base_directory=base_dir, mg5_path=config.mg5_path), "MadGraphFromRunCard"),
    ]


def _make_llp_tools(base_dir: str) -> list:
    """LLP reach tools -- the Pythia-driven forward-flux pipeline.

    Pure Python + numpy + yaml; no external software. Chain:
    harvest a Pythia forward flux -> decay parents to the LLP with a
    declared spectrum (decay-in-flight vertices) -> decay-in-volume yields
    with exact g^2 reweighting. The collider vs beam-dump setting lives
    entirely in the geometry / normalization data products the tools
    consume, so the same group serves both.
    """
    from tools.llp import (HarvestForwardFluxTool, MesonDecayToLLPTool,
                           DecayInVolumeVsCouplingTool,
                           DecayInVolumeVsLifetimeTool)
    return [
        _named(HarvestForwardFluxTool(base_directory=base_dir), "HarvestForwardFlux"),
        _named(MesonDecayToLLPTool(base_directory=base_dir),    "MesonDecayToLLP"),
        _named(DecayInVolumeVsCouplingTool(base_directory=base_dir), "DecayInVolumeVsCoupling"),
        _named(DecayInVolumeVsLifetimeTool(base_directory=base_dir), "DecayInVolumeVsLifetime"),
    ]


def _make_pythia_tools(base_dir: str) -> list:
    """Pythia8 event generation (run card -> event JSONL) + jet clustering.

    A lightweight subset of `event_gen` (no MadGraph/Sherpa import), for
    workflows that only need to generate/shower events -- e.g. the LLP
    forward-flux generation that feeds the `llp` group.
    """
    from tools.pythia import PythiaFromRunCardTool, JetClusterSlowJetTool
    return [
        _named(PythiaFromRunCardTool(base_directory=base_dir), "PythiaFromRunCard"),
        _named(JetClusterSlowJetTool(base_directory=base_dir), "JetClusterSlowJet"),
    ]


# ================================================================== #
# ======================== Group Registry ========================== #
# ================================================================== #

TOOL_GROUPS: dict[str, Callable[[str], list]] = {
    "pdg":              _make_pdg_tools,
    "inspire":          _make_inspire_tools,
    "nda":              _make_nda_tools,
    "units":            _make_units_tools,
    "analysis":         _make_analysis_tools,
    "llp":              _make_llp_tools,
    "pythia":           _make_pythia_tools,
    "event_gen":        _make_event_gen_tools,
    "feynrules":        _make_feynrules_tools,
    "wolfram":          _make_wolfram_tools,
    "eda":              _make_eda_tools,
    "nda_toolkit":              _make_nda_toolkit_tools,
    "eda_toolkit":              _make_eda_toolkit_tools,
}

# Groups that work out of the box (no external software)
LIGHTWEIGHT_GROUPS = ["pdg", "inspire", "nda", "units", "llp"]


def get_available_groups(base_dir: str | None = None) -> list[str]:
    """Return names of tool groups that can be successfully imported.

    Attempts to instantiate each group and returns only those that succeed.
    """
    base_dir = _ensure_workspace(base_dir)
    available = []
    for name, factory in TOOL_GROUPS.items():
        try:
            factory(base_dir)
            available.append(name)
        except Exception:
            pass
    return available


def get_tools(*group_names: str, base_dir: str | None = None) -> list:
    """Instantiate and return tools for the requested groups.

    Args:
        *group_names: Names of tool groups to load. If none specified,
                      loads all groups that can be successfully imported.
        base_dir: Override the default workspace directory.

    Returns:
        Flat list of BaseTool instances.
    """
    base_dir = _ensure_workspace(base_dir)

    if not group_names:
        group_names = tuple(TOOL_GROUPS.keys())

    tools = []
    for name in group_names:
        if name not in TOOL_GROUPS:
            print(f"Warning: Unknown tool group '{name}'. "
                  f"Available: {', '.join(TOOL_GROUPS.keys())}", file=sys.stderr)
            continue
        try:
            tools.extend(TOOL_GROUPS[name](base_dir))
        except Exception as e:
            print(f"Warning: Could not load tool group '{name}': {e}", file=sys.stderr)

    return tools


def _ensure_workspace(base_dir: str | None) -> str:
    """Resolve and create the workspace directory."""
    base_dir = base_dir or DEFAULT_WORKSPACE
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    return base_dir
