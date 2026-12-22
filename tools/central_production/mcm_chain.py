"""
# mcm_chain.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Resolve a central CMS dataset (or a McM request prepid) into the ordered,
structured chain of production steps that actually produced it, by walking
McM's own get_setup scripts rather than hand-copying cmsDriver commands.
See skills/central-production/SKILL.md for the procedure this automates.
"""

import json
import os
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

import requests

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.remote_exec import run as _run_cmd
from tools.central_production.premix_files import CMSSET_DEFAULT

SCHEMA_VERSION = "mcm-chain-1.0"

MCM_BASE_URL = "https://cms-pdmv-prod.web.cern.ch/mcm/public/restapi"
MAX_CHAIN_LENGTH = 12  # sanity bound against a malformed/looping chain

# One finished NanoAOD request per Run 3 run period and chain type, for the
# `run_period` input. Within a period every request of a type follows the same
# chained campaign (e.g. chain_Run3Summer22EEwmLHEGS_flowRun3Summer22EEDRPremix
# _flowRun3Summer22EEMiniAODv4_flowRun3Summer22EENanoAODv12), so one request
# gives the period's conditions, era, beamspot, pileup and HLT menu; the chain
# is still read live from McM, not copied here. "lhe": the first step is
# LHE,GEN,SIM, for a fragment that reads a gridpack through ExternalLHEProducer
# (MadGraph, Powheg). "gen": GEN,SIM, for generators that run inside CMSSW
# (Pythia 8 alone, Sherpa, Herwig). Chosen 2026-12-14 from McM's public API;
# all status "done", and each walked to the expected first step. The CMSSW
# release is set per request, so another request of the same campaign can use
# a different patch release.
RUN_PERIODS: Dict[str, Dict[str, str]] = {
    "2022": {"campaign": "Run3Summer22",
             "lhe": "TOP-Run3Summer22NanoAODv12-00001",
             "gen": "BPH-Run3Summer22NanoAODv12-00001"},
    "2022EE": {"campaign": "Run3Summer22EE",
               "lhe": "TOP-Run3Summer22EENanoAODv12-00001",
               "gen": "BPH-Run3Summer22EENanoAODv12-00001"},
    "2023": {"campaign": "Run3Summer23",
             "lhe": "TOP-Run3Summer23NanoAODv12-00001",
             "gen": "BPH-Run3Summer23NanoAODv12-00001"},
    "2023BPix": {"campaign": "Run3Summer23BPix",
                 "lhe": "TOP-Run3Summer23BPixNanoAODv12-00001",
                 "gen": "BPH-Run3Summer23BPixNanoAODv12-00001"},
    "2024": {"campaign": "RunIII2024Summer24",
             "lhe": "TOP-RunIII2024Summer24NanoAODv15-00001",
             "gen": "BPH-RunIII2024Summer24NanoAODv15-00001"},
}

# A fragment that makes an ExternalLHEProducer reads a gridpack: its chain
# must start with an LHE step. Matched on the module definition, not the bare
# word, so a comment mentioning it does not count.
_EXTERNAL_LHE_RE = re.compile(r"""EDProducer\s*\(\s*["']ExternalLHEProducer["']""")


def fragment_reads_lhe(text: str) -> bool:
    """Whether a CMSSW generator fragment defines an ExternalLHEProducer."""
    return bool(_EXTERNAL_LHE_RE.search(text))


def resolve_run_period(name: str) -> Optional[str]:
    """'2022EE', '2022ee' or 'Run3Summer22EE' -> '2022EE'; None if unknown."""
    key = (name or "").strip().lower()
    for period, info in RUN_PERIODS.items():
        if key in (period.lower(), info["campaign"].lower()):
            return period
    return None

# Flags that take no value (next token, if any, is itself a flag or absent).
_BOOLEAN_FLAGS = {
    "no_exec", "mc", "data", "fast", "runUnscheduled", "relval",
}

_CMSDRIVER_LINE_RE = re.compile(
    r"^\s*cmsDriver\.py\s+(?P<args>.*?)\s*\|\|\s*exit\s+\$\?\s*;?\s*$",
    re.MULTILINE,
)
_SCRAM_ARCH_RE = re.compile(r"^export SCRAM_ARCH=(\S+)", re.MULTILINE)
_RELEASE_RE = re.compile(r"scram p CMSSW (CMSSW_\S+)")
# Local chain-internal file references follow McM's own naming convention:
# <PREPID>.root or <PREPID>_<N>.root (the trailing "_<N>" is a chain-index
# suffix McM adds, distinct from a prepid's own hyphen-separated sequence
# number, e.g. "...-00001" -- verified against real get_setup output for
# GEN-SIM, DIGI-RECO, MiniAOD, and NanoAOD requests).
_LOCAL_FILEIN_PREPID_RE = re.compile(r"^(?P<prepid>.+?)(?:_\d+)?\.root$")
# A McM request prepid: <PWG>-<campaign>-<5 digits>, e.g.
# TOP-Run3Summer22EEMiniAODv4-00001. Used to reject anything else a lookup
# prints (dasgoclient exits 0 and prints "jsonparser failure of DAS
# record=..." when DAS's McM service has no record).
_PREPID_RE = re.compile(r"^[A-Za-z0-9]+-[A-Za-z0-9_]+-\d{5}$")


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

def _dasgoclient_mcm_prepid(dataset: str, timeout: float = 60.0,
                            remote_host: Optional[str] = None,
                            ssh_key: Optional[str] = None,
                            proxy: Optional[str] = None) -> Optional[str]:
    """
    Resolve a DAS dataset name to the McM request prepid that produced it,
    via `dasgoclient -query="mcm dataset=<dataset>"`, here or on remote_host
    over ssh (cmsset_default.sh sourced there first).

    Returns None if DAS has no McM tag for the dataset (e.g. it wasn't
    produced through McM at all -- a private/external input). Raises if
    dasgoclient itself is unavailable or fails outright.
    """
    try:
        completed = _run_cmd(
            ["dasgoclient", "-query", f"mcm dataset={dataset}"],
            remote_host=remote_host, ssh_key=ssh_key, proxy=proxy,
            setup=CMSSET_DEFAULT if remote_host else None, timeout=timeout)
    except FileNotFoundError as e:
        raise RuntimeError(
            ("ssh not found on PATH" if remote_host else
             "dasgoclient not found on PATH -- "
             "source /cvmfs/cms.cern.ch/cmsset_default.sh first")
        ) from e
    if completed.returncode != 0:
        raise RuntimeError(
            f"dasgoclient failed for dataset={dataset!r}: {completed.stderr.strip()}"
        )
    lines = [ln.strip() for ln in completed.stdout.splitlines() if ln.strip()]
    if not lines:
        return None
    if not _PREPID_RE.match(lines[0]):
        # dasgoclient reports DAS-side failures on stdout with exit code 0.
        raise RuntimeError(
            f"dasgoclient returned no McM prepid for dataset={dataset!r}: {lines[0][:200]}"
        )
    return lines[0]


def _mcm_produces_prepid(dataset: str, timeout: float = 30.0) -> Optional[str]:
    """
    Resolve a dataset name to the McM request that produced it with McM's
    own public `requests/produces/<dataset>` endpoint: no DAS, no grid
    certificate. Returns None if McM knows no request for it.
    """
    resp = requests.get(f"{MCM_BASE_URL}/requests/produces{dataset}", timeout=timeout)
    resp.raise_for_status()
    results = resp.json().get("results")
    prepid = results.get("prepid") if isinstance(results, dict) else None
    return prepid if prepid and _PREPID_RE.match(prepid) else None


def _dataset_mcm_prepid(dataset: str,
                        das: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """
    The McM prepid that produced `dataset`: McM's requests/produces first,
    then DAS (`dasgoclient -query="mcm dataset=..."`). DAS's McM service can
    return an empty record for a dataset McM knows, so it is the fallback.
    Returns None if both lookups answered and neither found one; if a lookup
    failed outright and neither found one, raises with the reasons, so the
    caller's warning says why the walk stopped. `das` holds keyword
    arguments for the DAS lookup (remote_host, ssh_key, proxy).
    """
    errors = []
    # Looked up at call time so tests (or a site-specific resolver) can
    # replace the module-level functions.
    for name in ("_mcm_produces_prepid", "_dasgoclient_mcm_prepid"):
        try:
            if das and name == "_dasgoclient_mcm_prepid":
                prepid = globals()[name](dataset, **das)
            else:
                prepid = globals()[name](dataset)
        except Exception as e:
            errors.append(f"{name.strip('_')}: {e}")
            continue
        if prepid:
            return prepid
    if errors:
        raise RuntimeError("; ".join(errors))
    return None


def _mcm_get_setup(prepid: str, timeout: float = 30.0) -> str:
    """Fetch a request's get_setup shell script text from McM's public REST API."""
    resp = requests.get(f"{MCM_BASE_URL}/requests/get_setup/{prepid}", timeout=timeout)
    resp.raise_for_status()
    return resp.text


def _tokenize_cmsdriver_args(args_str: str) -> Dict[str, Any]:
    """
    Split one cmsDriver.py invocation's argument string into a flag dict,
    plus an optional leading positional fragment path.

    McM's get_setup always writes each cmsDriver call as a single flattened
    line ending in `|| exit $?`, so no multi-line handling is needed here.
    shlex.split handles quoted values (e.g. --pileup_input "dbs:/...")
    transparently, including stripping the quotes.
    """
    tokens = shlex.split(args_str)
    flags: Dict[str, Any] = {}
    fragment_path = None

    i = 0
    if tokens and not tokens[0].startswith("-"):
        fragment_path = tokens[0]
        i = 1

    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-"):
            # Stray positional token outside the leading-fragment slot --
            # keep it rather than silently dropping it.
            flags.setdefault("_positional", []).append(tok)
            i += 1
            continue
        key = tok.lstrip("-")
        has_value = (
            i + 1 < len(tokens)
            and not tokens[i + 1].startswith("-")
            and key not in _BOOLEAN_FLAGS
        )
        if has_value:
            flags[key] = tokens[i + 1]
            i += 2
        else:
            flags[key] = True
            i += 1

    return {"fragment_path": fragment_path, "flags": flags}


def _parse_mcm_setup_script(script_text: str, prepid: str) -> Dict[str, Any]:
    """
    Parse one McM get_setup script into {cmssw_release, scram_arch, steps}.

    A single request's setup script sets up exactly one CMSSW release but
    can contain more than one cmsDriver.py invocation -- e.g. a DIGI-RECO
    request expands into a separate DIGI/HLT command and RECO command
    sharing one prepid (SKILL.md Section 2, "4 requests, 5 cmsDrivers").
    Every match is returned, in the order they appear.
    """
    scram_match = _SCRAM_ARCH_RE.search(script_text)
    release_match = _RELEASE_RE.search(script_text)
    scram_arch = scram_match.group(1) if scram_match else None
    cmssw_release = release_match.group(1) if release_match else None

    commands = _CMSDRIVER_LINE_RE.findall(script_text)
    steps: List[Dict[str, Any]] = []

    for args_str in commands:
        try:
            parsed = _tokenize_cmsdriver_args(args_str)
            flags = parsed["flags"]
            steps.append({
                "mcm_prepid": prepid,
                "cmssw_release": cmssw_release,
                "scram_arch": scram_arch,
                "needs_fragment": parsed["fragment_path"] is not None,
                "fragment_path": parsed["fragment_path"],
                "step": flags.get("step"),
                "conditions": flags.get("conditions"),
                "era": flags.get("era"),
                "geometry": flags.get("geometry"),
                "eventcontent": flags.get("eventcontent"),
                "datatier": flags.get("datatier"),
                "filein": flags.get("filein"),
                "fileout": flags.get("fileout"),
                "pileup_input": flags.get("pileup_input"),
                "requires_grid_proxy": "pileup_input" in flags,
                "flags": flags,
                "raw_command": f"cmsDriver.py {args_str}",
                "parse_status": "ok",
            })
        except Exception as e:
            steps.append({
                "mcm_prepid": prepid,
                "cmssw_release": cmssw_release,
                "scram_arch": scram_arch,
                "raw_command": f"cmsDriver.py {args_str}",
                "parse_status": "partial",
                "parse_error": str(e),
            })

    return {
        "cmssw_release": cmssw_release,
        "scram_arch": scram_arch,
        "steps": steps,
        "parse_status": "ok" if commands else "no_cmsdriver_found",
    }


def _resolve_parent_prepid(
    filein: Optional[str],
    dasgoclient_fn=None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Given the first cmsDriver command's --filein value for a request,
    determine the prepid of the request that produced its input, if any.

    Returns (parent_prepid, warning). Exactly one of the two is non-None
    unless filein is absent (root request, both None, no warning needed).

    - No filein at all: this is the chain root (GEN-SIM, built from a
      fragment rather than a parent's output). (None, None)
    - "file:X.root": a chain-internal reference to a step run in the same
      job/directory. McM's own local filenames are "<PREPID>[_<N>].root",
      so the parent prepid is read directly off the filename -- no lookup.
    - "dbs:/.../TIER": an external DBS-registered dataset. Resolved by
      _dataset_mcm_prepid (McM's requests/produces, then DAS), the same
      lookup used for the tool's own `dataset` input. If neither has a McM
      request for it (e.g. a private/non-McM predecessor, or pileup input
      -- which is filtered out by the caller before this is reached), the
      walk stops there.

    `dasgoclient_fn` (name kept for compatibility) replaces that lookup.
    """
    if dasgoclient_fn is None:
        # Looked up at call time, not bound as a default, so the module-level
        # name can be replaced (tests, or a site-specific resolver).
        dasgoclient_fn = _dataset_mcm_prepid

    if not filein:
        return None, None

    if filein.startswith("file:"):
        local_name = filein[len("file:"):]
        m = _LOCAL_FILEIN_PREPID_RE.match(local_name)
        if not m:
            return None, (
                f"Could not parse a prepid out of local filein {filein!r} "
                "-- chain walk stopped here."
            )
        return m.group("prepid"), None

    if filein.startswith("dbs:"):
        dataset = filein[len("dbs:"):].strip()
        try:
            parent_prepid = dasgoclient_fn(dataset)
        except Exception as e:
            return None, (
                f"could not resolve parent dataset {dataset!r} to a McM "
                f"request ({e}) -- chain walk stopped here."
            )
        if not parent_prepid:
            return None, (
                f"no McM request found for parent dataset "
                f"{dataset!r} -- chain walk stopped here (it may be a "
                "private or non-McM-produced predecessor)."
            )
        return parent_prepid, None

    return None, f"Unrecognized --filein value {filein!r} -- chain walk stopped here."


# ====================================================================== #
# =============================== Tool =================================== #
# ====================================================================== #

class MCMChainTool(BaseTool):
    """
    Resolve a central CMS dataset (or a known McM request prepid) into the
    ordered, structured chain of production steps used to actually produce
    it -- release, SCRAM_ARCH, and parsed cmsDriver args for every step from
    GEN-SIM through to the requested tier -- pulled from McM's own
    get_setup scripts rather than hand-copied.

    Walks backward from the given dataset/prepid using each step's own
    first cmsDriver command's --filein value: a local "file:X.root"
    reference encodes its producing prepid directly in the filename (McM's
    own naming convention), while a "dbs:/.../TIER" reference is resolved
    with McM's public requests/produces endpoint, falling back to DAS's
    "mcm dataset=" query -- the same lookup used for the tool's own
    `dataset` input. The walk stops once a request has no --filein at all
    (the chain root, generated from a fragment) or when a --filein can't be
    resolved further (e.g. a private predecessor with no McM request).

    (McM's own `input_dataset` request field looks like the obvious source
    for this, but is only populated when a step's input was an
    already-existing DBS dataset at request-authoring time -- it is blank
    for steps whose input hadn't been produced yet, e.g. DIGI-RECO
    following GEN-SIM in the same chain -- so it isn't used here.)

    Companion to skills/central-production/SKILL.md: this tool answers
    "what are the steps", not "run them" -- --filein values in the
    returned steps still point at McM's assumed inputs (local filenames
    that only exist in a validation job, or DBS datasets) and must be
    re-pointed at your own local output files before executing anything
    (SKILL.md Section 4), and any fragment the root step needs still has
    to be fetched separately (get_fragment) and, for an unfiltered
    reproduction, edited by hand (SKILL.md Section 3).

    Input:
        dataset: full DAS dataset name for any tier in the chain (e.g. the
            terminal NanoAODSIM dataset). Resolved to a McM prepid via
            McM's requests/produces endpoint, or failing that
            `dasgoclient -query="mcm dataset=<dataset>"`.
        remote_host / ssh_key / proxy_path: run that dasgoclient fallback
            on a CMS login node over ssh (BatchMode: no password prompt);
            proxy_path is a file on that host. McM itself is reached over
            HTTPS from here.
        request_prepid: a McM request prepid to start from directly,
            skipping the DAS dataset lookup above (use when the dataset
            isn't registered in DBS yet, or the prepid is already known).
        run_period: a Run 3 period ("2022", "2022EE", "2023", "2023BPix",
            "2024", or the campaign name, e.g. "Run3Summer22EE") instead of
            a request. The chain is walked from a finished NanoAOD request
            of that period (RUN_PERIODS), of the type the generator needs:
            an LHE chain (first step LHE,GEN,SIM) for a gridpack, or a GEN
            chain (GEN,SIM) for Pythia 8 alone, Sherpa or Herwig.
        lhe: with run_period, which of the two chains. Optional when
            fragment_path is given: a fragment with an ExternalLHEProducer
            means lhe=True.
        fragment_path: with run_period, the generator fragment the
            production will use (relative to base_directory); the chain type
            is read from it.

    Exactly one of dataset / request_prepid / run_period must be given.

    The result is also written to a file (output_path, default
    chains/<first request>.json), returned as chain_file: pass that to
    CMSDriverChainTool(chain_file=...) instead of copying the steps.
    """

    # ======================== Runtime fields ======================== #
    dataset: Optional[str] = RuntimeField(
        default=None,
        description="Full DAS dataset name for any tier in the chain, e.g. "
        "/TTto2L2Nu_HT-500_NJet-7_.../Run3Summer22EENanoAODv12-.../NANOAODSIM"
    )
    request_prepid: Optional[str] = RuntimeField(
        default=None,
        description="McM request prepid to start from directly, skipping "
        "the DAS dataset lookup (e.g. 'TOP-Run3Summer22EENanoAODv12-00001')"
    )
    run_period: Optional[str] = RuntimeField(
        default=None,
        description="Run 3 period instead of a request: 2022, 2022EE, 2023, "
        "2023BPix or 2024 (or its campaign name, e.g. Run3Summer22EE). Needs "
        "lhe or fragment_path to choose the LHE or the GEN chain."
    )
    lhe: Optional[bool] = RuntimeField(
        default=None,
        description="With run_period: True for a gridpack (MadGraph, Powheg; "
        "first step LHE,GEN,SIM), False for Pythia 8 alone, Sherpa or Herwig "
        "(GEN,SIM). Read from fragment_path when omitted."
    )
    fragment_path: Optional[str] = RuntimeField(
        default=None,
        description="With run_period: the generator fragment, relative to "
        "base_directory. An ExternalLHEProducer in it means the LHE chain."
    )
    remote_host: Optional[str] = RuntimeField(
        default=None,
        description="user@host or ~/.ssh/config alias of a CMS login node: "
        "run the dasgoclient fallback there over ssh (BatchMode: no "
        "password prompt). McM is reached from here either way."
    )
    ssh_key: Optional[str] = RuntimeField(
        default=None, description="Private key for remote_host (optional).")
    proxy_path: Optional[str] = RuntimeField(
        default=None,
        description="Grid proxy for dasgoclient; with remote_host, a path on "
        "that host. Default: the environment's."
    )
    output_path: Optional[str] = RuntimeField(
        default=None,
        description="Where to write the result, relative to base_directory. "
        "Default chains/<request the walk started from>.json. Pass the path "
        "it reports (chain_file) to CMSDriverChainTool."
    )
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        def error(reason: str) -> str:
            return json.dumps({"status": "error", "schema": SCHEMA_VERSION,
                               "reason": reason}, indent=2)

        given = [k for k in ("dataset", "request_prepid", "run_period") if getattr(self, k)]
        if len(given) != 1:
            return error("Provide exactly one of 'dataset', 'request_prepid' or "
                         f"'run_period' (got {given or 'none'}).")
        base = os.path.realpath(self.base_directory)
        if self.output_path is not None:
            out = self._inside(base, self.output_path)
            if out is None or not self.output_path.endswith(".json"):
                return error(f"output_path {self.output_path!r} must be a .json file "
                             "inside base_directory.")

        period_info: Dict[str, Any] = {}
        if self.run_period:
            period = resolve_run_period(self.run_period)
            if not period:
                return error(f"Unknown run_period {self.run_period!r}; known: "
                             + ", ".join(f"{p} ({i['campaign']})" for p, i in RUN_PERIODS.items()))
            lhe = self.lhe
            if self.fragment_path:
                base = os.path.realpath(self.base_directory)
                path = os.path.realpath(os.path.join(base, self.fragment_path))
                if not (path == base or path.startswith(base + os.sep)):
                    return error(f"fragment_path {self.fragment_path!r} is outside base_directory.")
                if not os.path.isfile(path):
                    return error(f"fragment_path {self.fragment_path!r} does not exist.")
                reads_lhe = fragment_reads_lhe(open(path, errors="replace").read())
                if lhe is not None and bool(lhe) != reads_lhe:
                    return error(
                        f"lhe={lhe} but the fragment {'defines' if reads_lhe else 'has no'} "
                        "an ExternalLHEProducer; drop lhe, or fix the fragment.")
                lhe = reads_lhe
            if lhe is None:
                return error("With run_period, give lhe (True for a MadGraph or Powheg "
                             "gridpack, False for Pythia 8 alone, Sherpa or Herwig) or "
                             "fragment_path to read it from.")
            info = RUN_PERIODS[period]
            period_info = {"run_period": period, "campaign": info["campaign"],
                           "lhe": bool(lhe),
                           "example_request": info["lhe" if lhe else "gen"]}

        das = ({"remote_host": self.remote_host, "ssh_key": self.ssh_key,
                "proxy": self.proxy_path}
               if self.remote_host or self.proxy_path else None)
        try:
            start_prepid = (period_info.get("example_request") or self.request_prepid
                            or _dataset_mcm_prepid(self.dataset, das=das))
        except Exception as e:
            return json.dumps({
                "status": "error",
                "schema": SCHEMA_VERSION,
                "reason": str(e),
            }, indent=2)

        if not start_prepid:
            return json.dumps({
                "status": "error",
                "schema": SCHEMA_VERSION,
                "reason": f"neither McM nor DAS found a McM request for dataset={self.dataset!r} "
                "-- check the dataset name, or pass request_prepid directly.",
            }, indent=2)

        try:
            if das:
                chain, warnings = _walk_and_parse_chain(
                    start_prepid,
                    resolve_parent_fn=lambda filein: _resolve_parent_prepid(
                        filein, lambda d: _dataset_mcm_prepid(d, das=das)))
            else:
                chain, warnings = _walk_and_parse_chain(start_prepid)
        except Exception as e:
            return json.dumps({
                "status": "error",
                "schema": SCHEMA_VERSION,
                "reason": str(e),
            }, indent=2)

        steps: List[Dict[str, Any]] = []
        for prepid, parsed in chain:
            steps.extend(parsed["steps"])

        result = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            **period_info,
            "chain_prepids": [prepid for prepid, _ in chain],
            "steps": steps,
        }
        if period_info:
            first = str((steps[0] if steps else {}).get("step") or "")
            if ("LHE" in first.split(",")) != period_info["lhe"]:
                warnings.append(
                    f"{period_info['example_request']}'s chain starts with {first!r}, not the "
                    f"{'LHE' if period_info['lhe'] else 'GEN'} chain RUN_PERIODS says: the "
                    "table needs updating.")
        if warnings:
            result["warnings"] = warnings
        name = self.output_path or os.path.join(
            "chains", re.sub(r"[^A-Za-z0-9_.-]", "_", start_prepid) + ".json")
        out = self._inside(base, name)
        result["chain_file"] = os.path.relpath(out, base)
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(result, fh, indent=2)
            os.replace(tmp, out)
        except OSError as e:
            result.pop("chain_file")
            result.setdefault("warnings", []).append(
                f"The chain was not written to {out} ({e}); pass `steps` instead.")
        return json.dumps(result, indent=2)

    @staticmethod
    def _inside(base: str, path: str) -> Optional[str]:
        full = os.path.realpath(os.path.join(base, path))
        return full if full.startswith(base + os.sep) else None


def _walk_and_parse_chain(
    start_prepid: str,
    get_setup_fn=None,
    resolve_parent_fn=None,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], List[str]]:
    """
    Fetch and parse get_setup for start_prepid and every ancestor, walking
    backward via each step's own --filein (see _resolve_parent_prepid).

    Returns (chain, warnings) where chain is [(prepid, parsed_setup), ...]
    ordered root (GEN-SIM) first, terminal (start_prepid) last.
    """
    if get_setup_fn is None:
        get_setup_fn = _mcm_get_setup
    if resolve_parent_fn is None:
        resolve_parent_fn = _resolve_parent_prepid

    chain: List[Tuple[str, Dict[str, Any]]] = []
    warnings: List[str] = []
    prepid = start_prepid
    seen = set()

    while True:
        if prepid in seen:
            raise RuntimeError(f"Cycle detected in chain at prepid={prepid}")
        if len(chain) >= MAX_CHAIN_LENGTH:
            raise RuntimeError(
                f"Chain exceeded {MAX_CHAIN_LENGTH} steps without reaching a "
                "root request -- likely a parsing bug, not a real chain."
            )
        seen.add(prepid)

        try:
            setup_text = get_setup_fn(prepid)
            parsed = _parse_mcm_setup_script(setup_text, prepid)
        except Exception as e:
            warnings.append(f"{prepid}: failed to fetch/parse get_setup ({e})")
            chain.append((prepid, {"steps": [{
                "mcm_prepid": prepid,
                "parse_status": "fetch_failed",
                "parse_error": str(e),
            }]}))
            break

        if parsed["parse_status"] != "ok":
            warnings.append(
                f"{prepid}: {parsed['parse_status']} -- no cmsDriver command "
                "found in its get_setup script, check it manually."
            )

        chain.append((prepid, parsed))

        first_filein = parsed["steps"][0].get("filein") if parsed["steps"] else None
        parent_prepid, warning = resolve_parent_fn(first_filein)
        if warning:
            warnings.append(f"{prepid}: {warning}")
        if not parent_prepid:
            break
        prepid = parent_prepid

    chain.reverse()
    return chain, warnings
