"""
# gen_fragment.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Write the CMSSW generator fragment a production's first step reads:

  - Pythia 8 alone, from a list of settings (the process, decays, phase-space
    cuts), with optional generator filters;
  - a gridpack (MadGraph, or Powheg with its emission veto) showered by Pythia 8,
    through ExternalLHEProducer;
  - or the fragment of an official McM request, fetched from McM's public API.

The Pythia 8 part always carries the CMS common settings, the CP5 tune of the
beam energy, and (by default) the parton-shower weights, as central fragments do.
The fragment's ExternalLHEProducer nEvents is a placeholder: CMSSWJobSubmitTool's
events_per_job sets it per job.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional

import requests

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.gridpack_records import TEST_LOG, latest_test_record, same_file

SCHEMA_VERSION = "gen-fragment-1.0"

MCM_FRAGMENT_URL = ("https://cms-pdmv-prod.web.cern.ch/mcm/public/restapi/"
                    "requests/get_fragment/")
_PREPID_RE = re.compile(r"^[A-Za-z0-9]+-[A-Za-z0-9_]+-\d{5}$")

# The CP5 tune for each beam energy, as the central fragments import it.
TUNES = {
    13600.0: "Configuration.Generator.MCTunesRun3ECM13p6TeV.PythiaCP5Settings_cfi",
    13000.0: "Configuration.Generator.MCTunes2017.PythiaCP5Settings_cfi",
}


class FragmentError(ValueError):
    def __init__(self, message: str, suggestion: str = ""):
        super().__init__(message)
        self.suggestion = suggestion


def check_fragment(text: str) -> None:
    """Refuse a fragment that is not python or defines no generator."""
    if not isinstance(text, str) or not text.strip():
        raise FragmentError("the fragment is empty")
    try:
        compile(text, "fragment.py", "exec")
    except SyntaxError as exc:
        raise FragmentError(
            f"the fragment is not valid python: line {exc.lineno}: {exc.msg}") from None
    if not re.search(r"^generator\s*=", text, re.M):
        raise FragmentError(
            "the fragment defines no `generator`",
            "A CMS fragment defines `generator = cms.EDFilter(...)`.")


def _settings_lines(settings: List[str]) -> List[str]:
    lines = []
    for s in settings:
        if not isinstance(s, str) or not s.strip() or "\n" in s or not s.isprintable():
            raise FragmentError(f"{s!r} is not a Pythia 8 setting: one printable line each")
        lines.append(f"            {json.dumps(s.strip())},")
    return lines


def check_settings(settings: List[str], lhe: bool) -> Dict[str, Any]:
    """
    Check Pythia 8 settings against Pythia's own settings and particle
    databases, with heptapod's run-card linter (tools.pythia.validate), so a
    misspelt key ("HardQCD:al"), an unknown particle property or an
    out-of-range value is refused here, with a suggestion, instead of failing
    in cmsRun on a batch node. Names are case-insensitive, as in Pythia.

    With a gridpack, an unknown particle id is only a warning: the BSM
    particles come with the gridpack's events. Beam settings are skipped:
    CMSSW sets the energy through comEnergy.
    Returns {"errors", "warnings", "checked_against"}.
    """
    try:
        from tools.pythia.validate import lint_card
    except Exception as exc:  # noqa: BLE001 -- the pythia package is optional here
        return {"errors": [], "warnings": [
            f"settings not checked against Pythia's database ({exc})"],
            "checked_against": None}
    report = lint_card("\n".join(settings), ask_pythia=False, lhe_mode=lhe)
    errors, warnings = [], []
    for f in report.get("findings", []):
        msg = f.get("message", "")
        if "beam energy" in msg or "Beams:" in msg:
            continue
        line = f.get("line") or 0
        where = f"{settings[line - 1]!r}: " if 0 < line <= len(settings) else ""
        text = where + msg + (f" ({f['suggestion']})" if f.get("suggestion") else "")
        if f.get("severity") == "error" and not (
                lhe and "not in Pythia's particle data table" in msg):
            errors.append(text)
        else:
            warnings.append(text)
    db = report.get("database") or {}
    return {"errors": errors, "warnings": warnings,
            "checked_against": f"Pythia {report.get('pythia_version')} "
                               f"({db.get('source', 'bundled')} settings database)"}


def render_fragment(
    settings: Optional[List[str]] = None,
    gridpack: Optional[str] = None,
    lhe_scheme: str = "plain",
    filters: Optional[str] = None,
    com_energy_gev: float = 13600.0,
    tune_import: Optional[str] = None,
    ps_weights: bool = True,
    concurrent: bool = True,
) -> str:
    """
    A Pythia 8 fragment: Pythia alone (settings, no gridpack) or a gridpack
    showered by Pythia (`lhe_scheme` "plain" for MadGraph LO without jet
    matching, "powheg" for Powheg's emission veto).

    No processParameters block is written when there are no settings: an
    empty one named in parameterSets makes cmsRun crash.
    """
    settings = list(settings or [])
    if gridpack is None and not settings:
        raise FragmentError("Pythia 8 alone needs pythia8_settings (the process)",
                            'e.g. ["HardQCD:all = on", "PhaseSpace:pTHatMin = 50."]')
    if lhe_scheme not in ("plain", "powheg"):
        raise FragmentError(f"lhe_scheme must be 'plain' or 'powheg', not {lhe_scheme!r}",
                            "MLM or FxFx jet matching is not written here: take the "
                            "official fragment of a matched sample (mcm_prepid) and edit it.")
    if lhe_scheme == "powheg" and gridpack is None:
        raise FragmentError("lhe_scheme='powheg' needs the Powheg gridpack")
    if lhe_scheme == "powheg" and not any(s.replace(" ", "").startswith("POWHEG:nFinal=")
                                          for s in settings):
        raise FragmentError("Powheg's emission veto needs POWHEG:nFinal",
                            'Add e.g. "POWHEG:nFinal = 2" (final-state particles at Born '
                            "level) to pythia8_settings.")
    tune = tune_import or TUNES.get(float(com_energy_gev))
    if tune is None:
        raise FragmentError(f"no CP5 tune known for {com_energy_gev} GeV",
                            f"Known: {sorted(TUNES)}; or pass tune_import.")

    imports = ["import FWCore.ParameterSet.Config as cms",
               "from Configuration.Generator.Pythia8CommonSettings_cfi import *",
               f"from {tune} import *"]
    blocks = ["pythia8CommonSettingsBlock", "pythia8CP5SettingsBlock"]
    sets = ["pythia8CommonSettings", "pythia8CP5Settings"]
    if ps_weights:
        imports.append("from Configuration.Generator.PSweightsPythia."
                       "PythiaPSweightsSettings_cfi import *")
        blocks.append("pythia8PSweightsSettingsBlock")
        sets.append("pythia8PSweightsSettings")
    if lhe_scheme == "powheg":
        imports.append("from Configuration.Generator.Pythia8PowhegEmissionVetoSettings_cfi import *")
        blocks.append("pythia8PowhegEmissionVetoSettingsBlock")
        sets.append("pythia8PowhegEmissionVetoSettings")
    process = ""
    if settings:
        process = ("        processParameters = cms.vstring(\n"
                   + "\n".join(_settings_lines(settings)) + "\n        ),\n")
        sets.append("processParameters")

    lhe = ""
    if gridpack is not None:
        lhe = f'''externalLHEProducer = cms.EDProducer("ExternalLHEProducer",
    scriptName = cms.FileInPath("GeneratorInterface/LHEInterface/data/run_generic_tarball_cvmfs.sh"),
    outputFile = cms.string("cmsgrid_final.lhe"),
    numberOfParameters = cms.uint32(1),
    args = cms.vstring({json.dumps(gridpack)}),
    nEvents = cms.untracked.uint32(5000),     # set per job by events_per_job
)

'''
    kind = ("Pythia8ConcurrentHadronizerFilter" if gridpack is not None
            else "Pythia8ConcurrentGeneratorFilter")
    if not concurrent:
        kind = kind.replace("Concurrent", "")
    tail = "ProductionFilterSequence = cms.Sequence(generator)\n"
    if filters:
        if "ProductionFilterSequence" not in filters:
            raise FragmentError("filters must define ProductionFilterSequence",
                                "End with e.g. ProductionFilterSequence = "
                                "cms.Sequence(generator * mufilter)")
        tail = filters.strip() + "\n"
    text = (
        "\n".join(imports) + "\n\n" + lhe
        + f'generator = cms.EDFilter("{kind}",\n'
        "    maxEventsToPrint = cms.untracked.int32(1),\n"
        "    pythiaPylistVerbosity = cms.untracked.int32(1),\n"
        "    filterEfficiency = cms.untracked.double(1.0),\n"
        "    pythiaHepMCVerbosity = cms.untracked.bool(False),\n"
        f"    comEnergy = cms.double({float(com_energy_gev)!r}),\n"
        "    PythiaParameters = cms.PSet(\n"
        + "".join(f"        {b},\n" for b in blocks)
        + process
        + "        parameterSets = cms.vstring(" + ", ".join(json.dumps(s) for s in sets) + "),\n"
        "    ),\n)\n\n" + tail)
    check_fragment(text)
    return text


def fetch_mcm_fragment(prepid: str, timeout: float = 60.0) -> str:
    """
    The fragment of an official McM request, from McM's public REST API.

    As observed (2026-12-14): a request that exists answers text/plain with
    the fragment; one that does not answers an HTML error page; a request
    without a generator step (DIGI, RECO, ...) answers an empty body.
    """
    if not _PREPID_RE.match(prepid or ""):
        raise FragmentError(f"{prepid!r} is not a McM request id",
                            "Request ids look like TOP-Run3Summer22EEwmLHEGS-00001.")
    try:
        resp = requests.get(MCM_FRAGMENT_URL + prepid, timeout=timeout)
    except requests.RequestException as exc:
        raise FragmentError(f"could not reach McM for {prepid}: {exc}") from None
    text = resp.text or ""
    kind = (getattr(resp, "headers", {}) or {}).get("content-type", "")
    if "html" in kind.lower() or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
        # A request that does not exist: HTTP 500 with an HTML exception page.
        raise FragmentError(f"McM has no request {prepid} (it answered an error page"
                            f"{', HTTP ' + str(resp.status_code) if getattr(resp, 'status_code', None) else ''})",
                            "Check the id on McM or GrASP.")
    try:
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise FragmentError(f"McM answered {exc} for {prepid}") from None
    if not text.strip():
        raise FragmentError(f"McM request {prepid} has no fragment",
                            "Only a chain's first (generator) request has one, "
                            "e.g. the ...GS or ...wmLHEGS request, not DIGI/RECO/NanoAOD.")
    check_fragment(text)
    return text

class GenFragmentTool(BaseTool):
    """
    Write a CMSSW generator fragment for a production's first step.

    Give ONE of:
      - pythia8_settings (no gridpack): Pythia 8 alone, e.g.
        ["HardQCD:all = on", "PhaseSpace:pTHatMin = 50."];
      - gridpack: a MadGraph (lhe_scheme="plain") or Powheg (lhe_scheme="powheg",
        with "POWHEG:nFinal = N" in pythia8_settings) gridpack showered by Pythia 8;
        pythia8_settings then adds to the shower settings (e.g. decays);
      - mcm_prepid: the official request's own fragment, from McM.

    filters: optional python appended after `generator`, ending by defining
    ProductionFilterSequence (e.g. `cms.Sequence(generator * mufilter)`).

    The fragment carries the CMS common settings, the CP5 tune for
    com_energy_gev (13600 or 13000; else tune_import) and, by default, the
    parton-shower weights. Show it to the user before a long production: a
    wrong decay or cut is cheap to fix now and expensive after the batch jobs.
    The fragment says whether the chain needs an LHE step (it has an
    ExternalLHEProducer); MCMChainTool(run_period=..., fragment_path=...)
    picks the chain from it.

    A gridpack on this filesystem must have passed GridpackTestEventsTool
    (its record in gridpack_tests.jsonl, for this very file: a tarball
    rebuilt since its test does not count). Pass the tarball that test
    reported. untested_gridpack=True skips the check, with a warning.

    Returns {"status", "fragment_path", "lhe", "generator", "source", "text",
    and with a gridpack "gridpack_test"}.
    """

    # ======================== Runtime fields ======================== #
    output_path: str = RuntimeField(
        description="Where to write the fragment, relative to base_directory "
        "(e.g. fragments/MySample_cff.py).")
    pythia8_settings: Optional[List[str]] = RuntimeField(
        default=None,
        description="Pythia 8 settings, one per entry: the process for Pythia "
        "alone, or extra shower settings with a gridpack.")
    gridpack: Optional[str] = RuntimeField(
        default=None,
        description="A gridpack tarball (absolute, or relative to "
        "base_directory) to shower with Pythia 8 through ExternalLHEProducer.")
    lhe_scheme: str = RuntimeField(
        default="plain",
        description="With a gridpack: 'plain' (MadGraph LO, no jet matching) "
        "or 'powheg' (Powheg's emission veto; needs POWHEG:nFinal).")
    filters: Optional[str] = RuntimeField(
        default=None,
        description="Python appended after the generator, defining generator "
        "filters and ending with ProductionFilterSequence.")
    mcm_prepid: Optional[str] = RuntimeField(
        default=None,
        description="Instead of writing one: the official McM request whose "
        "fragment to fetch (e.g. TOP-Run3Summer22EEwmLHEGS-00001).")
    com_energy_gev: float = RuntimeField(
        default=13600.0,
        description="Beam energy (sqrt(s), GeV): 13600 (Run 3) or 13000 (Run 2).")
    tune_import: Optional[str] = RuntimeField(
        default=None,
        description="Override the CP5 tune module, e.g. for another energy.")
    ps_weights: bool = RuntimeField(
        default=True,
        description="Include the parton-shower weights, as central fragments do.")
    untested_gridpack: bool = RuntimeField(
        default=False,
        description="Write the fragment even though the gridpack has no "
        "passing GridpackTestEventsTool record (or changed since it). Only "
        "for a gridpack known good by other means.")
    concurrent: bool = RuntimeField(
        default=True,
        description="Use the Concurrent Pythia 8 filters (Run 3 releases); "
        "False for older releases such as CMSSW_10_6 (Run 2 UL).")
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations")
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _resolve(self, path: str) -> Optional[str]:
        full = os.path.abspath(path if os.path.isabs(path)
                               else os.path.join(self.base_directory, path))
        if os.path.commonpath([full, self.base_directory]) != self.base_directory:
            return None
        return full

    def _check_tested(self, gridpack: str):
        """(record, problem): the gridpack's latest test record, and why it
        does not vouch for this file (None when it does)."""
        rec = latest_test_record(self.base_directory, gridpack)
        name = os.path.basename(gridpack)
        log = os.path.join(self.base_directory, TEST_LOG)
        if rec is None:
            return None, (f"no GridpackTestEventsTool run of {name} is recorded in "
                          f"{log}.")
        if not same_file(rec, gridpack):
            return rec, (f"{name} changed after its test of {rec.get('time')} "
                         "(size or modification time differ): rebuilt or replaced.")
        if not rec.get("passed"):
            return rec, (f"its latest test ({rec.get('time')}) FAILED: "
                         f"{rec.get('reason')}.")
        return rec, None

    def _run(self) -> str:
        try:
            self._setup()
        except Exception as e:  # noqa: BLE001
            return self.format_error(error="Setup Error", reason=str(e))

        out = self._resolve(self.output_path or "")
        if not self.output_path or out is None:
            return self.format_error(
                error="Bad output_path",
                reason=f"{self.output_path!r} is empty or outside base_directory.")
        warnings: List[str] = []
        gridpack = None
        gridpack_test = None
        if self.gridpack and not self.mcm_prepid:
            gridpack = os.path.abspath(self.gridpack if os.path.isabs(self.gridpack)
                                       else os.path.join(self.base_directory, self.gridpack))
            if not os.path.isfile(gridpack):
                warnings.append(
                    f"gridpack {gridpack} does not exist here, so it was not checked "
                    "against a GridpackTestEventsTool record. Fine if it is a path "
                    "the jobs see (e.g. /cvmfs); otherwise transfer it "
                    "(CMSSWJobSubmitTool transfer_input_files).")
            else:
                gridpack_test, problem = self._check_tested(gridpack)
                if problem and not self.untested_gridpack:
                    return self.format_error(
                        error="Gridpack not tested", reason=problem,
                        context="Nothing was written.",
                        suggestion=(f"Run GridpackTestEventsTool(tarball={self.gridpack!r}, "
                                    "expect_mass={...}) and pass the tarball it reports; "
                                    "or, for a gridpack known good by other means, "
                                    "untested_gridpack=True."))
                if problem:
                    warnings.insert(0, f"untested_gridpack=True: {problem}")
                elif not gridpack_test.get("mass_checked"):
                    warnings.append(
                        "The gridpack's test had no expect_mass, so its masses were "
                        "not checked: run GridpackTestEventsTool with expect_mass "
                        "before a long production.")
        try:
            if self.mcm_prepid:
                if self.pythia8_settings or self.gridpack or self.filters:
                    return self.format_error(
                        error="Conflicting inputs",
                        reason="mcm_prepid fetches the official fragment; do not "
                               "also give pythia8_settings, gridpack or filters.",
                        suggestion="Fetch it, then edit the written file.")
                text = fetch_mcm_fragment(self.mcm_prepid)
                source = f"McM {self.mcm_prepid}"
            else:
                if self.pythia8_settings:
                    checked = check_settings(list(self.pythia8_settings),
                                             lhe=gridpack is not None)
                    if checked["errors"]:
                        return self.format_error(
                            error="Pythia 8 settings rejected",
                            reason="; ".join(checked["errors"]),
                            context=f"checked against {checked['checked_against']}",
                            suggestion="Fix the settings named above; Pythia would "
                                       "refuse them when the job starts.")
                    warnings.extend(checked["warnings"])
                text = render_fragment(
                    self.pythia8_settings, gridpack, self.lhe_scheme, self.filters,
                    self.com_energy_gev, self.tune_import, self.ps_weights,
                    self.concurrent)
                source = ("gridpack" if gridpack else "pythia8_settings")
        except FragmentError as exc:
            return self.format_error(error="Fragment not written", reason=str(exc),
                                     suggestion=exc.suggestion or None)

        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            fh.write(text)
        # The generator module, also when wrapped (generator = ExternalGeneratorFilter(_generator)).
        kind = re.search(r'cms\.EDFilter\(\s*["\'](\w+(?:Generator|Hadronizer)Filter)', text)
        result: Dict[str, Any] = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "fragment_path": os.path.relpath(out, self.base_directory),
            "lhe": bool(re.search(r"""EDProducer\s*\(\s*["']ExternalLHEProducer["']""", text)),
            "generator": kind.group(1) if kind else None,
            "source": source,
            "text": text,
        }
        if self.pythia8_settings and not self.mcm_prepid:
            result["settings_checked_against"] = checked["checked_against"]
        if gridpack_test:
            result["gridpack_test"] = {k: gridpack_test.get(k) for k in (
                "passed", "reason", "time", "scram_arch", "cmssw_release",
                "mass_check", "n_events", "work_dir")}
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)
