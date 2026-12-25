"""
# cmssw_condor.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Prepare (and optionally submit) a CMSSW `cmsRun` job as an HTCondor cluster.

Batch is the default execution mode for CMSSW work: `use_condor` defaults to
True, and setting it False emits an equivalent local run script instead. See
skills/condor/SKILL.md for the procedure and the measured facts about the
worker-node environment this encodes.

The static checks here exist because the corresponding failures are silent or
badly misreported at run time:

  * a submit directory the *schedd* cannot read fails as a missing-file error;
  * an input path under /uscms_data, $HOME or POSIX EOS does not exist on the
    worker at all, because the job runs in an apptainer container started with
    --contain;
  * an unseeded multi-job cluster produces N identical copies of the same
    events and never errors.
"""

import calendar
import errno
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.remote_exec import ssh_base as _ssh_base

SCHEMA_VERSION = "cmssw-condor-1.0"

# SCRAM_ARCH prefix -> (apptainer image, human-readable OS). The image is what
# puts the matching libc/libssl in front of the release; getting it wrong is
# the batch-side form of the EL8-on-EL9 failure documented in
# skills/central-production/SKILL.md.
_ARCH_IMAGE_MAP: Dict[str, Tuple[str, str]] = {
    "slc7": ("/cvmfs/singularity.opensciencegrid.org/cmssw/cms:rhel7", "EL7"),
    "el8": ("/cvmfs/singularity.opensciencegrid.org/cmssw/cms:rhel8", "EL8"),
    "el9": ("/cvmfs/singularity.opensciencegrid.org/cmssw/cms:rhel9", "EL9"),
}

# Filesystems local to the login node. The schedd runs on a different host, so
# a submit directory here cannot be read at submission time.
_NONSHARED_PREFIXES = ("/tmp/", "/var/tmp/", "/dev/shm/", "/scratch/")

# Visible from the login node, absent inside the job's container.
_WORKER_INVISIBLE_PREFIXES = (
    "/uscms_data/", "/uscms/home/", "/uscms/homes/", "/eos/uscms/", "/afs/",
)

# Absolute paths appearing in a cfg or fragment. Deliberately loose: it only
# feeds a reachability warning, so a false positive costs a sentence.
# A "file:" prefix (PoolSource fileNames, LHESource) is captured separately:
# the path behind it is just as unreachable, but the job patch does not
# rewrite it, so the advice differs.
_ABS_PATH_RE = re.compile(r"['\"](file:)?(/[^'\"\s]+)['\"]")

_DEFAULT_SEED = 1000


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

def _image_for_arch(scram_arch: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Map a SCRAM_ARCH to its apptainer image, e.g. el8_amd64_gcc10 -> cms:rhel8.

    Returns (image, os_tag), or (None, None) for an unrecognized arch -- the
    caller reports that rather than guessing, since a wrong image produces
    missing-library errors that do not name the image.
    """
    if not scram_arch:
        return None, None
    prefix = scram_arch.split("_", 1)[0]
    image, os_tag = _ARCH_IMAGE_MAP.get(prefix, (None, None))
    return image, os_tag


def _check_submit_dir(job_dir: str) -> Optional[str]:
    """
    Reject a submit directory the schedd cannot read.

    HTCondor submission at a typical CMS site is load-balanced across schedd
    hosts distinct from the interactive node, so `transfer_input_files` is
    read by the schedd, not by your shell. A path under /tmp then fails with
    "(errno 2) No such file or directory", which reads as a missing file.
    """
    resolved = os.path.abspath(job_dir)
    for prefix in _NONSHARED_PREFIXES:
        if resolved == prefix.rstrip("/") or resolved.startswith(prefix):
            return (
                f"Submit directory {resolved!r} is on a filesystem local to this "
                "node. The schedd runs on a different host and reads "
                "transfer_input_files itself, so submission fails there with a "
                "misleading '(errno 2) No such file or directory'. Use a shared "
                "filesystem (e.g. your /uscms_data or home area)."
            )
    return None


def _lhe_gridpacks_to_transfer(cfg_text: str, transferred: List[str]) -> List[str]:
    """
    Files the cfg's ExternalLHEProducer reads that the job must be given.

    cmsDriver dumps the producer as

        process.externalLHEProducer = cms.EDProducer("ExternalLHEProducer",
            args = cms.vstring('/uscms_data/.../X_tarball.tar.xz'),
            ...
        )

    An arg that exists here, under a prefix the worker cannot see, and whose
    basename is not transferred already, is returned; the job patch then
    points the producer at the transferred copy. A /cvmfs gridpack is left
    alone, as is a path that does not exist here (_scan_unreachable_inputs
    warns about that one).
    """
    have = {os.path.basename(p) for p in transferred}
    out: List[str] = []
    for m in re.finditer(r'cms\.EDProducer\(\s*["\']ExternalLHEProducer["\']', cfg_text):
        end = cfg_text.find("\n)", m.end())
        block = cfg_text[m.end(): end if end >= 0 else None]
        args = re.search(r"\bargs\s*=\s*cms\.vstring\(([^)]*)\)", block)
        if not args:
            continue
        for path in re.findall(r"['\"]([^'\"]+)['\"]", args.group(1)):
            if (os.path.isabs(path) and path.startswith(_WORKER_INVISIBLE_PREFIXES)
                    and os.path.isfile(path)
                    and os.path.basename(path) not in have):
                out.append(path)
                have.add(os.path.basename(path))
    return out


def _scan_unreachable_inputs(
    cfg_text: str,
    transferred: List[str],
) -> List[str]:
    """
    Find absolute paths in a cfg that the worker node will not be able to open.

    The job runs under `apptainer --contain` with only /cvmfs, /etc/hosts and
    /etc/grid-security bound, so /uscms_data, $HOME and POSIX /eos/uscms are
    absent. Such a path is fine only if it is also transferred in, in which
    case the cfg should refer to its basename.
    """
    transferred_basenames = {os.path.basename(p) for p in transferred}
    findings: List[str] = []
    for prefix, match in sorted(set(_ABS_PATH_RE.findall(cfg_text))):
        if not match.startswith(_WORKER_INVISIBLE_PREFIXES):
            continue
        if prefix and os.path.basename(match) in transferred_basenames:
            findings.append(
                f"file:{match} is transferred in, but the job patch rewrites "
                "only externalLHEProducer args, so this reference still points "
                "at the submit node. Refer to it as "
                f"'file:{os.path.basename(match)}' (the job runs in the scratch "
                "dir the file is transferred to)."
            )
        elif os.path.basename(match) in transferred_basenames:
            findings.append(
                f"{match} is transferred in, so the job patch will rewrite it "
                "to its absolute location in the scratch dir at run time -- no "
                "action needed. (Do NOT 'fix' it to a bare filename: "
                "ExternalLHEProducer's helper cds into lheevent/ before "
                "untarring, so a relative path breaks.)"
            )
        else:
            findings.append(
                f"{match} does not exist on the worker node (the job runs in a "
                "--contain'd container; /uscms_data, $HOME and POSIX EOS are "
                "not bound). Add it to transfer_input_files, stage it on "
                "/cvmfs, or read it over xrootd."
            )
    return findings


# What a cmsDriver cfg reads and writes, as cmsDriver dumps it (CMSSW_12_4 and
# 13_0, LPC 2026-12-24):
#   process.source = cms.Source("PoolSource",
#       fileNames = cms.untracked.vstring('file:chain_DR.root'),
#   process.AODSIMoutput = cms.OutputModule("PoolOutputModule",
#       fileName = cms.untracked.string('file:chain_AOD.root'),
# A DIGI cfg's process.mixData.input.fileNames is pileup, not the job's input,
# so inputs are read from the source block only.
_OUTPUT_NAME_RE = re.compile(
    r"\bfileName\s*=\s*cms\.(?:untracked\.)?string\(\s*['\"](?:file:)?([^'\"]+)['\"]")
_SOURCE_RE = re.compile(r"process\.source\s*=\s*cms\.Source\(\s*['\"](\w+)['\"]")


def _cfg_outputs(cfg_text: str) -> List[str]:
    """Files the cfg's output modules (and TFileService) write, in order."""
    out: List[str] = []
    for name in _OUTPUT_NAME_RE.findall(cfg_text):
        if name not in out:
            out.append(name)
    return out


def _cfg_local_inputs(cfg_text: str) -> List[str]:
    """Relative `file:` names the cfg's source reads: files that must be in
    the job's scratch dir when the step starts. Absolute paths and dbs/xrootd
    inputs are left to _scan_unreachable_inputs."""
    m = _SOURCE_RE.search(cfg_text)
    if not m:
        return []
    end = cfg_text.find("\n)", m.end())
    block = cfg_text[m.end(): end if end >= 0 else None]
    files = re.search(r"\bfileNames\s*=\s*cms\.untracked\.vstring\(([^)]*)\)", block)
    if not files:
        return []
    return [f[len("file:"):] for f in re.findall(r"['\"]([^'\"]+)['\"]", files.group(1))
            if f.startswith("file:") and not f[len("file:"):].startswith("/")]


# The job refuses to run unless this tool submitted it: the submission record
# is transferred in, and its cluster id must be the job's. Seen at LPC
# (2026-12-24): an agent wrote the files with submit=False and ran
# condor_submit itself, twice, so neither cluster was recorded and the seed
# and one-cluster-per-job_dir checks never saw them.
_NOT_SUBMITTED_RC = 87


def _submission_guard_lines() -> List[str]:
    return [
        "",
        "# Only a cluster CMSSWJobSubmitTool submitted runs: its record comes with",
        "# the job, and names this cluster once condor_submit has reported it.",
        f'if [ ! -f {SUBMISSION_RECORD} ]; then',
        f'  echo "[heptapod] no {SUBMISSION_RECORD}: this cluster was not submitted by '
        'CMSSWJobSubmitTool (submit=True). Nothing was run." >&2',
        f"  exit {_NOT_SUBMITTED_RC}",
        "fi",
        f"REC_CLUSTER=$(sed -n 's/.*\"cluster_id\": *\"\\{{0,1\\}}\\([0-9][0-9]*\\).*/\\1/p' "
        f"{SUBMISSION_RECORD} | head -1)",
        'if [ -n "$REC_CLUSTER" ] && [ "$REC_CLUSTER" != "${2:-}" ]; then',
        f'  echo "[heptapod] {SUBMISSION_RECORD} is for cluster $REC_CLUSTER, this is '
        'cluster ${2:-?}: submitted by hand, not by CMSSWJobSubmitTool. Nothing was run." >&2',
        f"  exit {_NOT_SUBMITTED_RC}",
        "fi",
    ]


def _build_seed_patch() -> str:
    """
    Python appended to the cfg inside the job. Two fixups, both silent failures
    if omitted.

    **Seeding.** Seeds every module registered with RandomNumberGeneratorService
    rather than naming `generator`/`externalLHEProducer` explicitly, so it stays
    correct across cfgs with different module sets. Without this, `queue N`
    yields N identical copies of the same events with no error anywhere.

    Each module gets a seed of its OWN, derived from the job's seed, the
    process name (the step: SIM, HLT, RECO, ...) and the module's label. One
    seed for every module would start the generator, vertex smearing, Geant4,
    the digitizers and the pileup mixing from the same random sequence (the
    engines are of the same type), correlating parts of the simulation that
    must be independent -- again silently. Engines seeded with a set
    (`initialSeedSet`) get a distinct value per entry. Seeds stay in
    [1, 900000000], the range Pythia 8 and MadGraph's gridpack accept.

    Distinct physics is not enough: the outputs also need distinct **event
    IDs**. An `EmptySource` cfg numbers events (run 1, lumi 1, event 1..N)
    regardless of RNG seeds, so N jobs produce N files whose events collide.
    Nothing complains until the files are chained into a later step, where
    PoolSource's duplicate check drops everything but the first file --
    reporting it as an information-level "some events were skipped because of
    duplicate checking" and a correct-looking job. `firstLuminosityBlock` is
    therefore set per job, and unconditionally, since cmsDriver does not write
    the parameter for a hasattr guard to find.

    **Gridpack path.** `ExternalLHEProducer` args must be ABSOLUTE at job run
    time. Its helper `run_generic_tarball_cvmfs.sh` does

        mkdir lheevent; cd lheevent
        tar -xaf ${path}

    so a relative path resolves inside `lheevent/` and the untar fails; while an
    absolute path from the submitting node points at a filesystem the worker
    cannot see at all. Either way the job dies minutes in, during Geant4 init,
    with a `FileOpenError` on `cmsgrid_final.lhe` that names neither cause.
    Rewriting each arg whose basename was transferred into the scratch dir to
    that file's absolute location covers both. Args naming something not
    transferred (a genuine /cvmfs gridpack) are left alone.

    **Events per job.** With HEPTAPOD_EVENTS set (events_per_job, or
    test_events), the generation step (the one reading an EmptySource) gets
    that maxEvents, and its ExternalLHEProducer the same nEvents, so the
    gridpack makes exactly the events the job uses. Later steps keep reading
    all of their input. Without it the cfg's own numbers (cmsDriver -n, the
    fragment's nEvents) stand.

    **Cross section.** A cfg with a `generator` gets a GenXSecAnalyzer on an
    EndPath. At the end of the job it prints the cross section before the
    filter, the filter efficiency and the final cross section, which
    CondorJobStatusTool adds up over the jobs. A Pythia-only sample has no
    gridpack log to take its cross section from, so this is its only source.
    """
    return '''
# --- per-job fixups injected by heptapod CMSSWJobSubmitTool ---
import FWCore.ParameterSet.Config as cms
import hashlib as _hashlib
_seed = int(os.environ["HEPTAPOD_SEED"])
_pname = process.name_() if hasattr(process, "name_") else ""
def _heptapod_seed(_label, _k=0):
    # A module's own seed: the job's seed, the step's process name, the module.
    _h = _hashlib.sha256(f"{_seed}:{_pname}:{_label}:{_k}".encode()).digest()
    return int.from_bytes(_h[:8], "big") % 900000000 + 1
if hasattr(process, "RandomNumberGeneratorService"):
    _rng = process.RandomNumberGeneratorService
    _given = {}
    for _name in _rng.parameterNames_():
        _mod = getattr(_rng, _name)
        if hasattr(_mod, "initialSeed"):
            _mod.initialSeed = cms.untracked.uint32(_heptapod_seed(_name))
            _given[_name] = int(_heptapod_seed(_name))
        if hasattr(_mod, "initialSeedSet"):
            _n = len(_mod.initialSeedSet)
            _mod.initialSeedSet = cms.untracked.vuint32(*[_heptapod_seed(_name, _k) for _k in range(_n)])
    print("[heptapod] job seed", _seed, "->", len(_given), "module seeds, e.g.",
          dict(list(_given.items())[:3]))
if hasattr(process, "source") and process.source.type_() == "EmptySource":
    # Set unconditionally, NOT under hasattr: cmsDriver does not write this
    # parameter, so a hasattr guard skips it and every job emits event IDs
    # (run 1, lumi 1, event 1..N). PoolSource then drops all but the first
    # file's events as duplicates when the outputs are chained downstream.
    process.source.firstLuminosityBlock = cms.untracked.uint32(_seed)
    print("[heptapod] source.firstLuminosityBlock =", _seed)
if os.environ.get("HEPTAPOD_PREMIX_LIST") and hasattr(process, "mixData"):
    # Premix pileup: give each job its own few files out of a pre-made list
    # (one per line), so N jobs do not all hammer the same files.
    _pl = [_l.strip() for _l in open(os.environ["HEPTAPOD_PREMIX_LIST"]) if _l.strip()]
    _n = max(1, min(int(os.environ.get("HEPTAPOD_PREMIX_N", "4")), len(_pl)))
    _proc = int(os.environ.get("HEPTAPOD_PROC", "0"))
    _stride = max(1, len(_pl) // _n)
    _pre = os.environ.get("HEPTAPOD_PREMIX_PREFIX", "")
    _pick = [_pl[(_proc * _n + _k * _stride) % len(_pl)] for _k in range(_n)]
    _pick = [_f if "://" in _f else _pre + _f for _f in _pick]
    process.mixData.input.fileNames = cms.untracked.vstring(*_pick)
    print("[heptapod] mixData.input.fileNames ->", _pick)
if hasattr(process, "externalLHEProducer"):
    _args = []
    for _a in process.externalLHEProducer.args:
        _local = os.path.basename(_a)
        _args.append(os.path.abspath(_local) if os.path.isfile(_local) else _a)
    process.externalLHEProducer.args = cms.vstring(*_args)
    print("[heptapod] externalLHEProducer.args ->", _args)
_events = int(os.environ.get("HEPTAPOD_EVENTS") or 0)
if hasattr(process, "source") and process.source.type_() == "EmptySource":
    # The generation step only: later steps read all of their input.
    if _events > 0:
        process.maxEvents.input = cms.untracked.int32(_events)
        if hasattr(process, "externalLHEProducer"):
            process.externalLHEProducer.nEvents = cms.untracked.uint32(_events)
    _n = getattr(getattr(process, "maxEvents", None), "input", None)
    if _n is not None:
        # Read by CondorJobStatusTool: GenXSecAnalyzer prints no event count
        # unless the sample has a generator filter.
        print("[heptapod] events this job:", _n.value() if hasattr(_n, "value") else _n)
if hasattr(process, "generator") and not hasattr(process, "heptapodGenXSec"):
    # Prints the cross section and filter efficiency at the end of the job.
    process.heptapodGenXSec = cms.EDAnalyzer("GenXSecAnalyzer")
    process.heptapodGenXSecPath = cms.EndPath(process.heptapodGenXSec)
    if process.schedule is not None:
        process.schedule.append(process.heptapodGenXSecPath)
'''


# HTCondor's job (user) log, the `log = logs/job.$(Cluster).log` of the JDL.
# Each event starts "NNN (cluster.proc.subproc) <date> <time> <text>" and ends
# with a "..." line; a 005 (terminated) event carries "(1) Normal termination
# (return value N)" or "(0) Abnormal termination (signal N)", a 012 (held)
# event its reason on the next line. The log is written wherever the jobs run,
# so it still describes jobs that have left the queue, or that a condor_q
# pointed at the wrong schedd cannot see.
_ULOG_EVENT_RE = re.compile(r"^(\d{3}) \((\d+)\.(\d+)\.\d+\) ")
_ULOG_STATE = {"000": "idle", "001": "running", "004": "idle", "005": "completed",
               "009": "removed", "010": "suspended", "011": "running",
               "012": "held", "013": "idle"}


# The job log's submit event names the schedd, e.g. (FNAL LPC, 2026-12-18):
#   000 (31410923.000.000) 2026-12-18 15:40:23 Job submitted from host:
#   <131.225.204.62:9618?addrs=...&alias=lpcschedd5.fnal.gov&noUDP&sock=...>
_SCHEDD_ALIAS_RE = re.compile(
    r"Job submitted from host: <[^>]*?[?&]alias=([A-Za-z0-9][A-Za-z0-9.-]*)")


def _schedd_from_user_log(text: str) -> Optional[str]:
    """The schedd a cluster was submitted to, from its job log, or None."""
    m = _SCHEDD_ALIAS_RE.search(text)
    return m.group(1) if m else None


def _jobs_in_user_log(text: str, cluster: str) -> int:
    """How many jobs of `cluster` the job log saw submitted."""
    return len(set(re.findall(
        r"^000 \(0*" + re.escape(str(cluster)) + r"\.(\d+)\.", text, re.M)))


def _parse_user_log(text: str, cluster: str) -> Dict[str, Dict[str, Any]]:
    """{proc: {"status", "exit_code"?, "signal"?, "hold_reason"?}} for one cluster."""
    jobs: Dict[str, Dict[str, Any]] = {}
    current: Optional[Dict[str, Any]] = None
    code = None
    for line in text.splitlines():
        m = _ULOG_EVENT_RE.match(line)
        if m:
            code, current = m.group(1), None
            if int(m.group(2)) != int(cluster):
                continue
            current = jobs.setdefault(str(int(m.group(3))), {})
            if code in _ULOG_STATE:
                current["status"] = _ULOG_STATE[code]
                if code != "012":
                    current.pop("hold_reason", None)
            continue
        if current is None or line.strip() == "...":
            continue
        if code == "005":
            rv = re.search(r"Normal termination \(return value (-?\d+)\)", line)
            sig = re.search(r"Abnormal termination \(signal (\d+)\)", line)
            if rv:
                current["exit_code"] = rv.group(1)
            elif sig:
                current["signal"] = sig.group(1)
                current["exit_code"] = f"signal {sig.group(1)}"
        elif code == "012" and "hold_reason" not in current and line.strip():
            current["hold_reason"] = line.strip()
    return jobs


# GenXSecAnalyzer's summary, as GeneratorInterface/Core/plugins/GenXSecAnalyzer.cc
# (CMSSW_12_4_X) prints it in endJob:
#   "Before matching: / After matching: total cross section = X +- Y pb"  (LHE input)
#   "Before Filter: total cross section = X +- Y pb"   (hepidwtup == -1: Pythia alone)
#   "Filter efficiency (event-level)= (pass) / (total) = ..."  ONLY if the sample has a
#       generator filter (filterOnlyEffStat_.sumWeights2() > 0); otherwise no event count
#   "After filter: final cross section = X +- Y pb"   (always)
#   "After filter: final fraction of events with negative weights = F +- E"  (always)
# The job's own event count comes from the line the heptapod job patch prints.
_GENXSEC_GREP = ("total cross section|Filter efficiency|final cross section|"
                 "negative weights|events this job")
_XSEC_BEFORE_RE = re.compile(r"(?:Before Filter|After matching): total cross section = "
                             r"([0-9.eE+-]+) \+- ([0-9.eE+-]+) pb")
_XSEC_FINAL_RE = re.compile(r"After filter: final cross section = "
                            r"([0-9.eE+-]+) \+- ([0-9.eE+-]+) pb")
_FILTER_RE = re.compile(r"(?<!HepMC )Filter efficiency \(event-level\)\s*=\s*"
                        r"\(([0-9.eE+-]+)\) / \(([0-9.eE+-]+)\)")
_NEGW_RE = re.compile(r"final fraction of events with negative weights = ([0-9.eE+-]+)")
_EVENTS_RE = re.compile(r"\[heptapod\] events this job: (-?\d+)")


def _parse_genxsec(text: str) -> Dict[str, float]:
    """One job's GenXSecAnalyzer summary (the last report wins)."""
    out: Dict[str, float] = {}
    for m in _XSEC_BEFORE_RE.finditer(text):
        out["xsec_before_pb"], out["xsec_before_err_pb"] = float(m.group(1)), float(m.group(2))
    for m in _XSEC_FINAL_RE.finditer(text):
        out["xsec_final_pb"], out["xsec_final_err_pb"] = float(m.group(1)), float(m.group(2))
    for m in _FILTER_RE.finditer(text):
        out["passed"], out["generated"] = float(m.group(1)), float(m.group(2))
    for m in _NEGW_RE.finditer(text):
        out["negative_weight_fraction"] = float(m.group(1))
    for m in _EVENTS_RE.finditer(text):
        if int(m.group(1)) > 0:
            out["events"] = float(m.group(1))
    if "generated" not in out and "events" in out and "xsec_final_pb" in out:
        # No generator filter: every generated event passes.
        out["generated"] = out["passed"] = out["events"]
        out["no_filter"] = 1.0
    return out


def _combine_genxsec(jobs: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """
    Add up per-job GenXSecAnalyzer summaries: the filter efficiency is total
    passed over total generated; each cross section is the jobs' estimates
    weighted by the events each generated, and its error is those weights
    applied to the jobs' errors, sqrt(sum (N_i err_i)^2) / sum N_i.

    Not inverse-variance weighting: a job's error scales with its own
    estimate (err ~ sigma / sqrt(N)), so 1/err^2 favours the jobs that came
    out low and biases the result low.
    """
    rep = {k: v for k, v in jobs.items() if "generated" in v and v["generated"] > 0}
    if not rep:
        return {}
    gen = sum(v["generated"] for v in rep.values())
    passed = sum(v["passed"] for v in rep.values())
    out: Dict[str, Any] = {"jobs_reporting": len(rep), "events_generated": int(gen),
                           "events_passed": int(passed),
                           "filter_efficiency": passed / gen}
    if all(v.get("no_filter") for v in rep.values()):
        out["note"] = "no generator filter: every generated event passes"
    negw = [v for v in rep.values() if "negative_weight_fraction" in v]
    if negw:
        out["negative_weight_fraction"] = (
            sum(v["negative_weight_fraction"] * v["passed"] for v in negw)
            / max(sum(v["passed"] for v in negw), 1.0))
        if out["negative_weight_fraction"] > 0:
            out["warning"] = ("the sample has negative-weight events: weight every "
                              "event by genWeight when filling histograms")
    for key, name in (("xsec_before_pb", "cross_section_before_filter_pb"),
                      ("xsec_final_pb", "cross_section_pb")):
        have = [v for v in rep.values() if key in v]
        if have:
            w = sum(v["generated"] for v in have)
            out[name] = sum(v[key] * v["generated"] for v in have) / w
            err = key.replace("_pb", "_err_pb")
            if all(err in v for v in have):
                out[name.replace("_pb", "_err_pb")] = math.sqrt(
                    sum((v[err] * v["generated"]) ** 2 for v in have)) / w
    return out


def _stage_out_lines(output_eos_dir: str, names: List[str]) -> List[str]:
    """
    Bash that copies each job output to `output_eos_dir` over xrootd.

    Each copy exits non-zero on failure, so a failed stage-out fails the job
    (and HTCondor's retries apply) even in a wrapper that runs without
    `set -e`; otherwise the job would exit 0 with its output lost, since
    nothing is transferred back when outputs go to EOS.
    """
    eos_dir = output_eos_dir.rstrip("/")
    lines = ["", "# Stage out over xrootd; POSIX /eos/uscms is not mounted here."]
    for name in names:
        lines.append(f'xrdcp -f "{name}" "{eos_dir}/{name}" '
                     f'|| {{ echo "[heptapod] stage-out of {name} failed"; exit 103; }}')
    return lines


def _build_wrapper(
    cfg_files: List[str],
    cmssw_release: str,
    scram_arch: str,
    output_files: List[str],
    first_seed: int,
    output_eos_dir: Optional[str] = None,
    n_threads: Optional[int] = None,
    local: bool = False,
    suffix_outputs: bool = True,
    premix_list: Optional[str] = None,
    premix_n: int = 4,
    premix_prefix: str = "",
    events_per_job: Optional[int] = None,
) -> str:
    """
    Emit the bash the job (or the local run) executes.

    `cfg_files` run in order in a single job, which is what you want for the
    cheap tail of a production chain: intermediate files stay on the worker's
    scratch disk instead of making a round trip through the schedd, and the
    release area is set up once rather than once per step. Splitting steps
    across clusters is only worth it when they need different releases.
    """
    proc_expr = '"$1"' if not local else "0"
    threads_arg = f" -n {n_threads}" if n_threads else ""

    lines = [
        "#!/bin/bash",
        "# Generated by heptapod CMSSWJobSubmitTool -- see skills/condor/SKILL.md",
        "set -euo pipefail",
        "",
        f"PROC={proc_expr}",
        f"SEED=$(( {first_seed} + PROC ))",
        'echo "[heptapod] proc=$PROC seed=$SEED host=$(hostname)"',
    ]
    if not local:
        lines += _submission_guard_lines()
    lines += [
        "",
        "source /cvmfs/cms.cern.ch/cmsset_default.sh",
        "# Logged so a mid-production auth failure can be matched to expiry.",
        'command -v voms-proxy-info >/dev/null 2>&1 && [ -n "${X509_USER_PROXY:-}" ] && echo "[heptapod] proxy seconds left: $(voms-proxy-info -timeleft 2>/dev/null)" || true',
        f"export SCRAM_ARCH={scram_arch}",
    ]

    if local:
        lines += [
            "# Local mode: reuse the release area in the current directory if",
            "# one is already set up, so repeated runs do not rebuild it.",
            f"if [ ! -d {cmssw_release} ]; then cmsrel {cmssw_release}; fi",
        ]
    else:
        lines += [
            "# Condor scratch starts empty; the release area is built per job.",
            f"cmsrel {cmssw_release}",
        ]

    lines += [
        f"cd {cmssw_release}/src",
        "eval `scramv1 runtime -sh`",
        "cd -",
        "",
        "export HEPTAPOD_SEED=$SEED HEPTAPOD_PROC=$PROC",
        f"export HEPTAPOD_EVENTS={int(events_per_job or 0)}",
    ]
    if premix_list:
        lines += [
            f'export HEPTAPOD_PREMIX_LIST="$PWD/{os.path.basename(premix_list)}"',
            f"export HEPTAPOD_PREMIX_N={int(premix_n)}",
        ]
        if premix_prefix:
            lines.append(
                f"export HEPTAPOD_PREMIX_PREFIX={shlex.quote(premix_prefix)}")

    # Each cfg gets its own seeded copy and runs in order. A step that fails
    # aborts the job (set -e), so a later step never runs on a truncated input.
    for idx, cfg in enumerate(cfg_files):
        cfg_base = os.path.basename(cfg)
        job_cfg = f"job_cfg_{idx}.py"
        lines += [
            "",
            f"# --- step {idx + 1}/{len(cfg_files)}: {cfg_base} ---",
            f'echo "[heptapod] step {idx + 1}/{len(cfg_files)}: {cfg_base}"',
            f"cp {cfg_base} {job_cfg}",
            f"cat >> {job_cfg} <<'HEPTAPOD_SEED_PATCH'",
            "import os",
            _build_seed_patch().strip(),
            "HEPTAPOD_SEED_PATCH",
            f"cmsRun{threads_arg} {job_cfg}",
        ]

    lines.append("")

    # A single-job cluster keeps cmsRun's own filenames: the _<Process> suffix
    # exists only to keep N jobs' outputs apart, and renaming here would break
    # the next stage, whose cfg names the file cmsDriver was told to write.
    if suffix_outputs:
        for out in output_files:
            stem, ext = os.path.splitext(out)
            lines.append(f'mv "{out}" "{stem}_${{PROC}}{ext}"')

    if output_eos_dir:
        names = []
        for out in output_files:
            stem, ext = os.path.splitext(out)
            names.append(f"{stem}_${{PROC}}{ext}" if suffix_outputs else out)
        lines += _stage_out_lines(output_eos_dir, names)

    lines.append("")
    return "\n".join(lines)


def _build_chain_wrapper(
    steps: List[Dict[str, str]],
    first_seed: int,
    n_threads: Optional[int] = None,
    premix_list: Optional[str] = None,
    premix_n: int = 4,
    premix_prefix: str = "",
    keep_outputs: Optional[List[str]] = None,
    suffix_outputs: bool = True,
    local: bool = False,
    output_eos_dir: Optional[str] = None,
    events_per_job: Optional[int] = None,
) -> str:
    """
    Emit the bash for ONE job that runs several steps, each in its own CMSSW
    release (e.g. a UL production chain crossing five releases).

    Why one job rather than one cluster per release: intermediates (GEN-SIM
    and DIGI files are GB-scale) stay on the worker's scratch instead of making
    a round trip through the schedd, and the job's seed / lumi block / premix
    selection is decided once.

    Every step runs in a SUBSHELL. `scramv1 runtime -sh` mutates PATH,
    LD_LIBRARY_PATH and PYTHONPATH, and a later release evaluated on top of an
    earlier one's environment picks up the wrong libraries without any
    message. The subshell makes each step start from the job's clean
    environment. Each step's input is deleted once the next step has consumed
    it, to keep scratch use bounded.

    `steps` items: {"cfg", "cmssw_release", "scram_arch", "input", "output"}.
    `input`/`output` are the intermediate filenames (optional); when given,
    `input` is removed after the step succeeds. The last step's output is kept,
    and copied to `output_eos_dir` when given (the JDL then transfers nothing
    back, so without the copy the output would be lost).
    """
    proc_expr = '"$1"' if not local else "0"
    threads_arg = f" -n {n_threads}" if n_threads else ""
    lines = [
        "#!/bin/bash",
        "# Generated by heptapod CMSSWJobSubmitTool (multi-release chain)",
        "set -uo pipefail",
        "",
        f"PROC={proc_expr}",
        f"SEED=$(( {first_seed} + PROC ))",
        'echo "[heptapod] chain job proc=$PROC seed=$SEED host=$(hostname)"',
    ]
    if not local:
        lines += _submission_guard_lines()
    lines += [
        "WORK=$PWD",
        "export HEPTAPOD_SEED=$SEED HEPTAPOD_PROC=$PROC",
        f"export HEPTAPOD_EVENTS={int(events_per_job or 0)}",
    ]
    if premix_list:
        lines += [
            f'export HEPTAPOD_PREMIX_LIST="$WORK/{os.path.basename(premix_list)}"',
            f"export HEPTAPOD_PREMIX_N={int(premix_n)}",
        ]
        if premix_prefix:
            lines.append(f"export HEPTAPOD_PREMIX_PREFIX={shlex.quote(premix_prefix)}")
    lines += [
        "",
        "# Pileup and stage-out read over xrootd; some sites' data servers need",
        "# the GSI server-name check relaxed (otherwise 'Auth failed').",
        'if [ -z "${X509_USER_PROXY:-}" ] && [ -f "$WORK/x509up" ]; then '
        'export X509_USER_PROXY="$WORK/x509up"; fi',
        "export X509_CERT_DIR=${X509_CERT_DIR:-/cvmfs/grid.cern.ch/etc/grid-security/certificates}",
        "export X509_VOMS_DIR=${X509_VOMS_DIR:-/cvmfs/grid.cern.ch/etc/grid-security/vomsdir}",
        "export XrdSecPROTOCOL=gsi XrdSecGSISRVNAMES='*' XRD_REQUESTTIMEOUT=120",
        "source /cvmfs/cms.cern.ch/cmsset_default.sh",
        'command -v voms-proxy-info >/dev/null 2>&1 && [ -n "${X509_USER_PROXY:-}" ] && echo "[heptapod] proxy seconds left: $(voms-proxy-info -timeleft 2>/dev/null)" || true',
        "",
        "run_step() {   # $1=release $2=arch $3=cfg $4=log",
        "  ( export SCRAM_ARCH=$2",
        "    [ -d \"$WORK/$1\" ] || scramv1 project CMSSW $1 >/dev/null || exit 101",
        "    cd \"$WORK/$1/src\" && eval `scramv1 runtime -sh` && cd \"$WORK\" || exit 102",
        f"    cmsRun{threads_arg} $3 > $4 2>&1 )",
        "  rc=$?",
        '  echo "[heptapod]   rc=$rc $(date +%T)"',
        '  if [ $rc -ne 0 ]; then echo "---- tail of $4"; tail -40 "$4"; exit $rc; fi',
        "}",
    ]
    for idx, st in enumerate(steps):
        cfg_base = os.path.basename(st["cfg"])
        job_cfg = f"job_cfg_{idx}.py"
        lines += [
            "",
            f"# --- step {idx + 1}/{len(steps)}: {cfg_base} in {st['cmssw_release']} ---",
            f'echo "[heptapod] step {idx + 1}/{len(steps)}: {cfg_base} '
            f'({st["cmssw_release"]}) $(date +%T)"',
            f"cp {cfg_base} {job_cfg}",
            f"cat >> {job_cfg} <<'HEPTAPOD_SEED_PATCH'",
            "import os",
            _build_seed_patch().strip(),
            "HEPTAPOD_SEED_PATCH",
            f"run_step {st['cmssw_release']} {st['scram_arch']} {job_cfg} "
            f"step{idx + 1}.log",
            "# The step's log stays on the worker: copy GenXSecAnalyzer's summary out.",
            f"grep -hE '{_GENXSEC_GREP}' step{idx + 1}.log | sort -u || true",
        ]
        if st.get("input") and st["input"] in (keep_outputs or []):
            # Asked for back (e.g. the AOD of an AOD -> NanoAOD chain): an
            # input deleted here is missing when HTCondor transfers it.
            lines.append(f"# {st['input']} is kept: it is in output_files")
        elif st.get("input"):
            lines.append(f"rm -f {shlex.quote(st['input'])}")
    lines.append("")
    names = []
    for out in keep_outputs or []:
        stem, ext = os.path.splitext(out)
        if suffix_outputs:
            lines.append(f'mv "{out}" "{stem}_${{PROC}}{ext}"')
            names.append(f"{stem}_${{PROC}}{ext}")
        else:
            names.append(out)
    if output_eos_dir:
        lines += _stage_out_lines(output_eos_dir, names)
    lines += ['echo "[heptapod] chain done $(date)"', ""]
    return "\n".join(lines)


def _build_jdl(
    executable: str,
    transfer_input_files: List[str],
    output_files: List[str],
    image: str,
    n_jobs: int,
    request_cpus: int,
    request_memory_mb: int,
    request_disk_kb: int,
    proxy_path: Optional[str],
    stage_out_to_eos: bool,
    max_retries: int = 3,
    suffix_outputs: bool = True,
    extra_classads: Optional[Dict[str, str]] = None,
    flat_inputs: bool = False,
    use_apptainer_image: bool = True,
) -> str:
    """
    Emit the submit description.

    `extra_classads` become `+Name = value` lines (e.g. REQUIRED_OS,
    DESIRED_Sites, MaxWallTimeMins: sites such as CMS Connect require some of
    these). `flat_inputs` writes transfer_input_files as bare basenames, for
    remote submission where the files are rsynced flat into the submit dir.
    `use_apptainer_image=False` omits +ApptainerImage, for sites whose workers
    run the release natively (CMS Connect EL7 workers) and that select the OS
    through REQUIRED_OS instead.

    `transfer_output_files` is always written explicitly. Left unset, HTCondor
    returns every new file in the job's scratch directory -- which, because the
    wrapper runs `cmsrel` there, means copying a multi-GB release area back to
    the submit directory.
    """
    per_job_outputs = (
        "" if stage_out_to_eos
        else ", ".join(
            (f"{os.path.splitext(o)[0]}_$(Process){os.path.splitext(o)[1]}"
             if suffix_outputs else o)
            for o in output_files
        )
    )

    lines = [
        "# Generated by heptapod CMSSWJobSubmitTool -- see skills/condor/SKILL.md",
        "universe                = vanilla",
        f"executable              = {executable}",
        # The cluster id lets the wrapper check it was this tool's submission.
        "arguments               = $(Process) $(Cluster)",
        "",
        "should_transfer_files   = YES",
        "when_to_transfer_output = ON_EXIT",
    ]
    if transfer_input_files:
        _ins = ([os.path.basename(f) for f in transfer_input_files]
                if flat_inputs else transfer_input_files)
        lines.append("transfer_input_files    = " + ", ".join(_ins))
    # Explicit even when empty: the default would return the whole scratch dir.
    lines.append(f'transfer_output_files   = {per_job_outputs}')
    lines += [
        "",
        "output                  = logs/job.$(Cluster).$(Process).out",
        "error                   = logs/job.$(Cluster).$(Process).err",
        "log                     = logs/job.$(Cluster).log",
        "",
        f"request_cpus            = {request_cpus}",
        f"request_memory          = {request_memory_mb}",
        f"request_disk            = {request_disk_kb}",
        "",
    ]
    if use_apptainer_image:
        lines.append(f'+ApptainerImage         = "{image}"')
    for _k, _v in (extra_classads or {}).items():
        lines.append(f"+{_k:<22}= {_v}")
    if proxy_path:
        lines.append(f"x509userproxy           = {proxy_path}")
    lines += [
        "",
        f"max_retries             = {max_retries}",
        f"queue {n_jobs}",
        "",
    ]
    return "\n".join(lines)


# ====================================================================== #
# =============================== Tools ================================ #
# ====================================================================== #

# ---- submission records: one cluster per job_dir, no repeated seeds ---------
# job_dir/SUBMISSION_RECORD says what was submitted from there. It is written
# BEFORE condor_submit runs, so a call that times out on the caller's side
# (condor_submit may still have queued the cluster) leaves it behind too.
# base_directory/SUBMISSION_LOG lists every submission's seeds, so a second
# production can be told which seeds are taken.
SUBMISSION_RECORD = "heptapod_submission.json"
SUBMISSION_LOG = "condor_submissions.jsonl"


def _read_record(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_record(path: str, record: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=1)
    os.replace(tmp, path)


def _read_submission_log(path: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return entries


def _seed_clashes(
    entries: List[Dict[str, Any]], first: int, last: int, generator_cfg: str,
) -> Tuple[List[str], List[str], int]:
    """
    Productions in `entries` whose seeds overlap [first, last]. Returns
    (same_cfg, other_cfg, next_free): overlaps with a production of the same
    generation cfg (the same events again), overlaps with other cfgs (other
    processes: harmless unless they are the same physics under another name),
    and the first seed above every recorded production.
    """
    same, other = [], []
    next_free = 1
    for e in entries:
        if e.get("test") or e.get("first_seed") is None:
            continue
        lo, hi = int(e["first_seed"]), int(e["last_seed"])
        next_free = max(next_free, hi + 1)
        if hi < first or lo > last:
            continue
        what = (f"cluster {e.get('cluster_id') or '(id unknown)'} from "
                f"{e.get('job_dir')} used seeds {lo}-{hi}")
        (same if e.get("generator_cfg") == generator_cfg else other).append(what)
    return same, other, next_free


class CMSSWJobSubmitTool(BaseTool):
    """
    Prepare a `cmsRun` job for HTCondor -- the default execution mode for
    CMSSW work in this toolkit -- writing a submit description and a job
    wrapper, and optionally submitting them.

    Set use_condor=False to get an equivalent local run script instead. That
    is the documented escape hatch for a quick few-event check; anything past
    a few hundred events belongs in batch, where the per-job wall time and the
    node's memory are not shared with an interactive session.

    What the generated files encode, all of which are silent failures when
    done by hand (skills/condor/SKILL.md):

      * per-job random seeds, so `queue N` produces N *different* samples;
      * an explicit transfer_output_files, so the release area built inside
        the job is not copied back;
      * the apptainer image matching SCRAM_ARCH, so an EL8 release does not
        land on an EL9 worker;
      * a reachability check on absolute paths in the cfg, since the worker
        sees neither /uscms_data nor $HOME nor POSIX EOS;
      * a grid-proxy lifetime check (proxy and VOMS attributes, locally or on
        remote_host) against min_proxy_hours, so a cluster is not submitted
        on a proxy that expires mid-production. submit=True is refused if
        it is too short.

    Nothing is submitted unless submit=True. The default only writes the
    files, for inspection. They cannot be submitted by hand: each job takes
    job_dir/heptapod_submission.json with it and exits at once (code 87)
    unless that record names its cluster, so every cluster passes the checks
    below and is recorded.

    What each cfg reads and writes is checked before anything is written: a
    cfg whose source reads a relative file:<name> that no earlier cfg in the
    job writes (and that is not transferred in) is refused, since each job
    starts in an empty scratch dir and separate clusters pass no files to
    each other. A chain crossing releases runs in ONE job with steps=[...].
    output_files defaults to the files the last cfg writes; a name no cfg
    writes is refused (HTCondor would hold the job at output transfer).

    One cluster per job_dir: a submission leaves job_dir/heptapod_submission.json
    (written before condor_submit runs), and the tool then refuses to write
    into that job_dir again. A second call -- e.g. a retry after a call timed
    out while condor_submit had already queued the jobs -- would queue the
    same seeds twice, and rewriting the wrapper changes jobs still idle.
    CondorJobStatusTool reads the cluster id from that file when given only
    job_dir. resubmit=True overrides. Every submission's seeds are also
    logged in base_directory/condor_submissions.jsonl: a production whose
    seeds overlap an earlier one of the same generation cfg is refused (the
    same events again; allow_seed_overlap=True overrides), and an overlap with
    another cfg is a warning. Both name the first free seed.

    Input:
        cfg_file: path to the cmsRun python config (as produced by
            `cmsDriver.py --no_exec --python_filename ...`).
        cmssw_release / scram_arch: the release to set up in the job, and the
            arch that selects the container image.
        n_jobs: size of the cluster; each job gets seed first_seed + Process.
        output_files: files cmsRun produces that you want back, suffixed with
            _<Process> per job. Default: the last cfg's outputs.
        steps: a chain crossing releases, in one job (see the field).

    Output: JSON with the written paths, the resolved image, `next_step`,
    the cluster id and schedd when submitted, and any warnings.
    """

    # ======================== Runtime fields ======================== #
    cfg_file: Optional[str] = RuntimeField(
        default=None,
        description="Path to the cmsRun python cfg to run (e.g. step1_cfg.py). "
        "Single-cfg shorthand for cfg_files.",
    )
    cfg_files: Optional[List[str]] = RuntimeField(
        default=None,
        description="Several cfgs to run IN ORDER inside one job, e.g. "
        "['digi_cfg.py', 'reco_cfg.py']. Preferred over separate clusters for "
        "consecutive steps sharing a release: intermediates stay on the "
        "worker's scratch instead of round-tripping through the schedd. Steps "
        "in different CMSSW releases go in one job too, with `steps` instead. "
        "A cfg reading a file no earlier cfg writes is refused.",
    )
    cmssw_release: Optional[str] = RuntimeField(
        default=None,
        description="CMSSW release to set up inside the job, e.g. CMSSW_12_4_8",
    )
    scram_arch: Optional[str] = RuntimeField(
        default=None,
        description="SCRAM_ARCH of that release, e.g. el8_amd64_gcc10. Selects "
        "the apptainer image (el8_* -> cms:rhel8).",
    )
    n_jobs: int = RuntimeField(
        default=1,
        description="Number of jobs in the cluster. Each gets a distinct seed.",
    )
    first_seed: int = RuntimeField(
        default=_DEFAULT_SEED,
        description="Seed for Process 0; job N uses first_seed + N.",
    )
    events_per_job: Optional[int] = RuntimeField(
        default=None,
        description="Events each job generates, set when the job runs: the "
        "generation step's maxEvents and its ExternalLHEProducer nEvents. "
        "Unset, the cfg's own numbers (cmsDriver -n, the fragment's nEvents) "
        "stand.",
    )
    test_events: Optional[int] = RuntimeField(
        default=None,
        description="Instead of the production, a ONE-job test of the whole "
        "chain on this many events, in <job_dir>/test: outputs come back to "
        "that directory (no EOS stage-out), kept apart from the production. "
        "Submitted with submit=True like the real cluster; follow it with "
        "CondorJobStatusTool(job_dir=<job_dir>/test), then submit the "
        "production without test_events.",
    )
    output_files: Optional[List[str]] = RuntimeField(
        default=None,
        description="Files to bring back, e.g. ['chain_NanoAOD.root']. Default: "
        "the files the last cfg's output modules write. A name no cfg writes "
        "is refused. With n_jobs > 1 each is renamed <stem>_<Process><ext>.",
    )
    transfer_input_files: Optional[List[str]] = RuntimeField(
        default=None,
        description="Extra files the job needs (gridpack tarball, fragment, "
        "...). The cfg itself is added automatically.",
    )
    output_eos_dir: Optional[str] = RuntimeField(
        default=None,
        description="Optional xrootd destination, e.g. "
        "root://cmseos.fnal.gov//store/user/<you>/<dir>. If set, outputs are "
        "staged out with xrdcp instead of transferred back.",
    )
    request_cpus: int = RuntimeField(
        default=1, description="Cores per job; must cover cmsRun's -n threads.")
    request_memory_mb: int = RuntimeField(
        default=4000, description="Memory per job in MB (GEN-SIM ~4000, "
        "DIGI/RECO with premix wants ~8000).")
    request_disk_kb: int = RuntimeField(
        default=10_000_000, description="Scratch per job in KB.")
    n_threads: Optional[int] = RuntimeField(
        default=None,
        description="Pass -n to cmsRun. Must be <= request_cpus.",
    )
    proxy_path: Optional[str] = RuntimeField(
        default=None,
        description="Grid proxy to ship with the job. Defaults to "
        "$X509_USER_PROXY when set. Needed for xrootd reads (premix pileup) "
        "and EOS stage-out.",
    )
    min_proxy_hours: Optional[float] = RuntimeField(
        default=None,
        description="Lifetime the grid proxy (and its VOMS attributes) must "
        "still have at submission: queue wait plus run time of the slowest "
        "job. Default 72 h, or max_wall_time_mins/60 + 24 h if that is "
        "larger. submit=True is refused below it; otherwise it is a warning.",
    )
    job_dir: Optional[str] = RuntimeField(
        default=None,
        description="Directory to write the submit files into, relative to "
        "base_directory unless absolute. Must be on shared storage, not /tmp.",
    )
    use_condor: bool = RuntimeField(
        default=True,
        description="Run on HTCondor (default). False emits an equivalent "
        "local run script instead -- use only for short interactive checks.",
    )
    allow_nonshared_submit_dir: bool = RuntimeField(
        default=False,
        description="Override the shared-filesystem check on job_dir. That "
        "check is a path heuristic (rejects /tmp, /var/tmp, ...) and is right "
        "wherever the schedd is a separate host; set True at a site where the "
        "schedd shares your node's local disk.",
    )
    submit: bool = RuntimeField(
        default=False,
        description="Actually run condor_submit. Default False only writes "
        "the files: submitted by hand, the jobs exit at once without running.",
    )
    resubmit: bool = RuntimeField(
        default=False,
        description="Write into (and submit from) a job_dir that already "
        "holds a submission record. Only after checking condor_q that its "
        "cluster is gone or unwanted: its idle jobs would start with the new "
        "files, and the same seeds would run again.",
    )
    allow_seed_overlap: bool = RuntimeField(
        default=False,
        description="Submit although an earlier production of the same "
        "generation cfg (condor_submissions.jsonl) used some of these seeds. "
        "Those jobs repeat its events exactly.",
    )
    steps: Optional[List[Dict[str, str]]] = RuntimeField(
        default=None,
        description="Multi-release chain run INSIDE ONE JOB, instead of "
        "cfg_files. List of {cfg, cmssw_release, scram_arch, input?, output?} "
        "in order, each step in its own release and its own subshell "
        "(a clean environment per release). `input` is deleted once its step "
        "succeeds, bounding scratch use, unless output_files names it. "
        "cmssw_release/scram_arch/cfg_file(s) are not needed in this mode; "
        "output_files names the files to return (normally the last step's; "
        "add an intermediate such as the AOD to get it back too). All steps "
        "must share one OS "
        "(e.g. all slc7) unless use_apptainer_image=False.",
    )
    premix_list: Optional[str] = RuntimeField(
        default=None,
        description="File with one premix pileup file per line. Each job picks "
        "premix_files_per_job of them (by job index) and writes them into "
        "process.mixData.input.fileNames of any cfg that has a mixData, and "
        "ships the list with the job. Use this when cmsDriver could not "
        "resolve a dbs: pileup dataset. Lines without '://' get premix_prefix.",
    )
    premix_files_per_job: int = RuntimeField(
        default=4, description="Pileup files per job (see premix_list).")
    premix_prefix: Optional[str] = RuntimeField(
        default=None,
        description="Prefix for premix_list lines that are bare /store paths, "
        "e.g. root://cmsxrootd.fnal.gov/",
    )
    required_os: Optional[str] = RuntimeField(
        default=None,
        description="Value for +REQUIRED_OS (e.g. rhel7) at pools that match "
        "the worker OS that way (CMS Connect / OSPool).",
    )
    desired_sites: Optional[List[str]] = RuntimeField(
        default=None,
        description="Value for +DESIRED_Sites, e.g. ['T1_US_FNAL']. Some "
        "pools inject a long default list if this is omitted.",
    )
    max_wall_time_mins: Optional[int] = RuntimeField(
        default=None,
        description="Value for +MaxWallTimeMins; pools that require it "
        "apply a default if omitted.",
    )
    use_apptainer_image: bool = RuntimeField(
        default=True,
        description="Write +ApptainerImage for the SCRAM_ARCH. Set False on "
        "pools whose workers run the release natively and select the OS with "
        "required_os instead.",
    )
    max_retries: int = RuntimeField(
        default=3, description="max_retries for the cluster.")
    remote_host: Optional[str] = RuntimeField(
        default=None,
        description="user@host, or an ~/.ssh/config alias, of a remote "
        "submit node (an LPC or CMS Connect login node). Files are written "
        "locally, rsynced FLAT to remote_dir, and condor_submit is run over "
        "ssh with BatchMode: no password prompt, so a key, a Kerberos ticket "
        "or an open ControlMaster connection. proxy_path then names a proxy "
        "file ON THE REMOTE HOST: this tool does not copy credentials for you.",
    )
    remote_dir: Optional[str] = RuntimeField(
        default=None,
        description="Submit directory on remote_host (must be on storage the "
        "remote schedd can read). One per job_dir; default "
        "~/heptapod_jobs/<job_dir relative to base_directory>. Letters, "
        "digits and _ . / + - only, with an optional leading ~.",
    )
    allow_remote_dir_reuse: bool = RuntimeField(
        default=False,
        description="Submit into a remote_dir that holds another job_dir's "
        "submit.jdl. Its idle jobs would then run this wrapper: only for a "
        "directory whose cluster is finished or removed.",
    )
    ssh_key: Optional[str] = RuntimeField(
        default=None, description="Private key for remote_host (optional).")
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        chain = list(self.steps or [])
        raw_cfgs = ([st.get("cfg", "") for st in chain] if chain else
                    list(self.cfg_files or ([self.cfg_file] if self.cfg_file else [])))
        if chain:
            bad = [i for i, st in enumerate(chain)
                   if not (st.get("cfg") and st.get("cmssw_release")
                           and st.get("scram_arch"))]
            if bad:
                return self.format_error(
                    error="Incomplete steps",
                    reason=f"steps {bad} lack cfg, cmssw_release or scram_arch.",
                    suggestion="Each step needs {cfg, cmssw_release, scram_arch}.",
                )
            if self.cfg_file or self.cfg_files:
                return self.format_error(
                    error="Conflicting inputs",
                    reason="steps cannot be combined with cfg_file/cfg_files.",
                )
            release_for_image, arch_for_image = (
                chain[0]["cmssw_release"], chain[0]["scram_arch"])
            missing = []
        else:
            release_for_image, arch_for_image = (
                self.cmssw_release, self.scram_arch)
            missing = [n for n in ("cmssw_release", "scram_arch")
                       if not getattr(self, n)]
            if not raw_cfgs:
                missing.insert(0, "cfg_file or cfg_files (or steps)")
        if missing:
            return self.format_error(
                error="Missing required input",
                reason=f"{', '.join(missing)} must be provided.",
                suggestion="cmsDriver.py --no_exec --python_filename <cfg> "
                           "writes the cfg; scram_arch is the one the release "
                           "was built for.",
            )

        cfg_paths: List[str] = []
        for cfg in raw_cfgs:
            path = cfg if os.path.isabs(cfg) else os.path.join(
                self.base_directory, cfg)
            if not os.path.isfile(path):
                return self.format_error(
                    error="cfg not found",
                    reason=f"{path!r} does not exist.",
                    suggestion="Pass paths to existing cmsRun cfgs.",
                )
            cfg_paths.append(path)

        # Distinct basenames: they are transferred into one flat scratch dir,
        # so two cfgs with the same name would silently clobber each other.
        basenames = [os.path.basename(p) for p in cfg_paths]
        if len(set(basenames)) != len(basenames):
            dupes = sorted({b for b in basenames if basenames.count(b) > 1})
            return self.format_error(
                error="Duplicate cfg filenames",
                reason=f"{', '.join(dupes)} appears more than once.",
                suggestion="Condor flattens transferred files into one scratch "
                           "directory, so cfg basenames must be unique even if "
                           "their source directories differ.",
            )

        image, os_tag = _image_for_arch(arch_for_image)
        if chain:
            tags = {_image_for_arch(st["scram_arch"])[1] for st in chain}
            if None in tags:
                return self.format_error(
                    error="Unrecognized SCRAM_ARCH",
                    reason="A step has a SCRAM_ARCH with no known image.",
                    context=f"Known prefixes: {', '.join(sorted(_ARCH_IMAGE_MAP))}.",
                )
            if len(tags) > 1 and self.use_apptainer_image:
                return self.format_error(
                    error="Steps span several operating systems",
                    reason=f"Steps need {sorted(tags)}, but one job runs in "
                           "one container image.",
                    suggestion="Split the chain into one cluster per OS "
                               "(central_production's release groups already "
                               "do), or set use_apptainer_image=False if the "
                               "pool launches each step natively.",
                )
        if image is None:
            return self.format_error(
                error="Unrecognized SCRAM_ARCH",
                reason=f"No container image known for {arch_for_image!r}.",
                context=f"Known prefixes: {', '.join(sorted(_ARCH_IMAGE_MAP))}.",
                suggestion="A wrong image fails with missing-library errors "
                           "that never name the image, so this is not guessed.",
            )

        if self.n_threads and self.n_threads > self.request_cpus:
            return self.format_error(
                error="Thread/slot mismatch",
                reason=f"n_threads={self.n_threads} exceeds "
                       f"request_cpus={self.request_cpus}.",
                suggestion="Raise request_cpus to match, or the job "
                           "oversubscribes its slot and runs slower than "
                           "single-threaded.",
            )

        # A test is one job of the whole chain on test_events events, in its own
        # directory, with its outputs returned rather than staged to EOS.
        test = bool(self.test_events)
        for name in ("events_per_job", "test_events"):
            v = getattr(self, name)
            if v is not None and v < 1:
                return self.format_error(error=f"{name} must be at least 1",
                                         reason=f"got {v}")
        n_jobs = 1 if test else self.n_jobs
        eos_dir = None if test else self.output_eos_dir
        events = self.test_events if test else self.events_per_job

        # Anchored like cfg_file, proxy_path and premix_list: since 3.15 the
        # sandbox hands tools relative paths, and HTCondor resolves a relative
        # transfer_input_files entry against the directory condor_submit runs
        # in (job_dir), where the file is not. URLs are left as given.
        transfer_in: List[str] = []
        for f in self.transfer_input_files or []:
            if "://" not in f and not os.path.isabs(f):
                f = os.path.join(self.base_directory, f)
            if "://" not in f and not os.path.exists(f):
                return self.format_error(
                    error="transfer input not found",
                    reason=f"{f!r} does not exist; condor_submit would refuse "
                           "the job, or the job would go on hold.",
                    suggestion="Give the path relative to the sandbox, or absolute.",
                )
            transfer_in.append(f)

        # Checked before job_dir is created, so a missing file leaves no
        # empty job directory behind.
        premix_list_path = None
        if self.premix_list:
            premix_list_path = (self.premix_list if os.path.isabs(self.premix_list)
                                else os.path.join(self.base_directory, self.premix_list))
            if not os.path.isfile(premix_list_path):
                return self.format_error(
                    error="premix_list not found",
                    reason=f"{premix_list_path!r} does not exist.",
                )
            if premix_list_path not in transfer_in:
                transfer_in.append(premix_list_path)

        job_dir = self.job_dir or "condor_jobs"
        if test:
            job_dir = os.path.join(job_dir, "test")
        if not os.path.isabs(job_dir):
            job_dir = os.path.join(self.base_directory, job_dir)
        job_dir = os.path.abspath(job_dir)

        warnings: List[str] = []

        # What each cfg reads and writes, checked before anything is written.
        # Seen at LPC (2026-12-24): a chain split into one cluster per release
        # whose second cluster read the first one's AOD, which it never had
        # (every job starts in an empty scratch dir), and clusters asking for
        # files their cfgs do not write (the default step1.root; the NanoAOD
        # from a cluster that stopped at AOD). HTCondor ran every job to the
        # end, then held it at output transfer.
        cfg_texts: List[Optional[str]] = []
        for cfg_path in cfg_paths:
            try:
                with open(cfg_path) as fh:
                    cfg_texts.append(fh.read())
            except OSError:
                cfg_texts.append(None)
        have = {os.path.basename(f) for f in transfer_in if "://" not in f}
        written_by: Dict[str, str] = {}
        for cfg_path, text in zip(cfg_paths, cfg_texts):
            if text is None:
                continue
            name = os.path.basename(cfg_path)
            absent = [f for f in _cfg_local_inputs(text)
                      if f not in have and f not in written_by]
            if absent:
                return self.format_error(
                    error="A cfg reads a file this job will not have",
                    reason=(f"{name} reads " + ", ".join(f"file:{f}" for f in absent)
                            + ", which no earlier cfg in this job writes and which "
                            "is not in transfer_input_files."),
                    context=("Nothing was written. A job starts in an empty scratch "
                             "directory, and separate clusters do not pass files to "
                             "each other: a cluster for a later release would find "
                             "nothing to read."),
                    suggestion=("Run the whole chain in one job: steps=[{cfg, "
                                "cmssw_release, scram_arch}, ...] in order, one per cfg, "
                                "each in its own release (CMSDriverChainTool's "
                                "`job_submit` gives the list), and no cfg_files."))
            for f in _cfg_outputs(text):
                written_by.setdefault(f, name)
        last_outputs = _cfg_outputs(cfg_texts[-1]) if cfg_texts and cfg_texts[-1] else []
        if self.output_files:
            output_files = list(self.output_files)
            unknown = [o for o in output_files if o not in written_by]
            if unknown and written_by:
                return self.format_error(
                    error="output_files names a file no cfg writes",
                    reason=(f"{', '.join(unknown)}: the cfgs of this job write "
                            f"{', '.join(written_by)}. HTCondor would run each job "
                            "to the end, then hold it for the missing file."),
                    context="Nothing was written.",
                    suggestion=(f"Leave output_files out to get the last cfg's "
                                f"({', '.join(last_outputs) or 'none found'}), or name "
                                "files from that list. A file of a later release's "
                                "step needs that step in this job (steps=...)."))
            if unknown:
                warnings.append(
                    "No output module found in the cfgs, so output_files was not "
                    "checked against them.")
        elif last_outputs:
            output_files = last_outputs
        else:
            output_files = ["step1.root"]
            warnings.append(
                f"No output module found in {os.path.basename(cfg_paths[-1])}: "
                "output_files defaults to step1.root. If the cfg writes another "
                "file, every job is held at output transfer; pass output_files.")
        # One cluster per job_dir, checked before anything is written there:
        # condor reads the wrapper from job_dir when each job starts.
        record_path = os.path.join(job_dir, SUBMISSION_RECORD)
        log_path = os.path.join(self.base_directory, SUBMISSION_LOG)
        generator_cfg = os.path.realpath(cfg_paths[0])
        first_seed, last_seed = self.first_seed, self.first_seed + n_jobs - 1
        previous = _read_record(record_path) if self.use_condor else None
        if self.use_condor and os.path.exists(record_path):
            previous = previous or {}
            if previous.get("cluster_id"):
                what = (f"cluster {previous['cluster_id']} was submitted from "
                        f"{job_dir} at {previous.get('time')}")
            else:
                what = (f"a condor_submit from {job_dir} at {previous.get('time')} "
                        f"did not report a cluster id ({previous.get('state', 'unknown')}): "
                        "its jobs may be queued")
            what += (f" (seeds {previous.get('first_seed')}-{previous.get('last_seed')}"
                     f", host {previous.get('host')})")
            if not self.resubmit:
                return self.format_error(
                    error="Already submitted from this job_dir",
                    reason=what + ".",
                    context=f"Record: {record_path}. Nothing was written or submitted.",
                    suggestion="Follow it with CondorJobStatusTool(job_dir=...). "
                               "For another production use a new job_dir and a new "
                               "first_seed. Only if condor_q shows that cluster gone "
                               "or unwanted (condor_rm it), pass resubmit=True.")
            warnings.append(f"resubmit=True: {what}. Its wrapper and JDL are rewritten.")
        if self.use_condor and self.submit and not test:
            entries = _read_submission_log(log_path)
            if self.resubmit:   # this job_dir's own earlier cluster is being replaced
                here = os.path.relpath(job_dir, self.base_directory)
                entries = [e for e in entries if e.get("job_dir") != here]
            same, other, next_free = _seed_clashes(
                entries, first_seed, last_seed, generator_cfg)
            if same and not self.allow_seed_overlap:
                return self.format_error(
                    error="Seeds already used for this cfg",
                    reason=(f"seeds {first_seed}-{last_seed} with "
                            f"{os.path.basename(generator_cfg)}: " + "; ".join(same)
                            + ". These jobs would repeat its events exactly."),
                    context=f"Seeds of every submission: {log_path}. Nothing was submitted.",
                    suggestion=f"Use first_seed={next_free} (above every recorded "
                               "production), or allow_seed_overlap=True if repeating "
                               "is intended.")
            for what in same + other:
                warnings.append(
                    f"Seeds {first_seed}-{last_seed} overlap: {what}"
                    + ("" if what in same else
                       " (another cfg: fine for a different process, repeated "
                       "events if it is the same one)")
                    + f". first_seed={next_free} is free.")
        if self.use_condor and not self.allow_nonshared_submit_dir:
            dir_error = _check_submit_dir(job_dir)
            if dir_error:
                return self.format_error(
                    error="Submit directory not on shared storage",
                    reason=dir_error,
                    suggestion="If your site's schedd really does share this "
                               "node's local disk, set "
                               "allow_nonshared_submit_dir=True.",
                )

        rdir: Optional[str] = None
        if self.remote_host:
            rdir = self.remote_dir or _default_remote_dir(
                job_dir, self.base_directory)
            if not _REMOTE_DIR_RE.match(rdir) or ".." in rdir.split("/"):
                return self.format_error(
                    error="Bad remote_dir",
                    reason=f"{rdir!r}: use letters, digits and _ . / + - "
                           "only (an optional leading ~), and no '..'.",
                    context="Nothing was written or submitted.")
        if self.remote_host and self.use_condor and self.submit:
            # The remote directory, too, holds one cluster: checked before
            # anything is written here or copied there.
            found, why = _probe_remote_dir(self.remote_host, rdir, self.ssh_key)
            if found is None:
                return self.format_error(
                    error="Cannot check remote_dir",
                    reason=f"{self.remote_host}:{rdir}: {why}.",
                    context="Nothing was written or submitted.",
                    suggestion=f"Check that `ssh {self.remote_host} true` "
                               "works without a prompt (kinit; keys), then "
                               "retry.")
            mine = _remote_origin(job_dir)
            if (found["has_jdl"] and found["origin"] != mine
                    and not self.allow_remote_dir_reuse):
                return self.format_error(
                    error="remote_dir holds another submission",
                    reason=f"{self.remote_host}:{rdir} already has a "
                           "submit.jdl, from "
                           f"{found['origin'] or 'an unrecorded job_dir'}. "
                           "Condor reads the wrapper there at each job "
                           "start, so its idle jobs would run this one's.",
                    context="Nothing was written or submitted.",
                    suggestion="Leave remote_dir unset (one directory per "
                               "job_dir) or name an empty one. Only if that "
                               "cluster is finished or removed, pass "
                               "allow_remote_dir_reuse=True.")

        os.makedirs(os.path.join(job_dir, "logs"), exist_ok=True)

        # Each cfg is scanned; a later step's --filein usually names an
        # intermediate produced by an earlier step in the same job, which is
        # a relative name and so never trips the absolute-path check.
        reads_premix = bool(self.premix_list)
        for cfg_path in cfg_paths:
            try:
                with open(cfg_path) as fh:
                    cfg_text = fh.read()
                reads_premix = reads_premix or "mixData" in cfg_text
            except OSError as e:  # unreadable cfg is a warning, not a hard stop
                warnings.append(
                    f"Could not read {os.path.basename(cfg_path)} for path "
                    f"checking: {e}")
                continue
            for gridpack in _lhe_gridpacks_to_transfer(cfg_text, transfer_in):
                transfer_in.append(gridpack)
                warnings.append(
                    f"{os.path.basename(cfg_path)}: added {gridpack} to "
                    "transfer_input_files. The cfg's ExternalLHEProducer reads "
                    "it and the worker cannot see that path; the job patch "
                    "points the producer at the transferred copy.")
            for finding in _scan_unreachable_inputs(cfg_text, transfer_in):
                warnings.append(f"{os.path.basename(cfg_path)}: {finding}")

        if n_jobs > 1 and self.first_seed <= 0:
            warnings.append(
                "first_seed <= 0: Pythia8 treats seed 0 as 'pick from the "
                "clock', which makes the run irreproducible."
            )

        proxy = self.proxy_path or os.environ.get("X509_USER_PROXY")
        # The sandbox hands tools relative paths for anything under
        # base_directory (3.15+). Left relative, the proxy would resolve
        # against condor_submit's cwd (job_dir) instead. A remote_host proxy
        # is a path on that host, so it is left exactly as given.
        if proxy and not self.remote_host and not os.path.isabs(proxy):
            proxy = os.path.join(self.base_directory, proxy)
        if not proxy:
            warnings.append(
                "No grid proxy found (proxy_path unset and X509_USER_PROXY "
                "not in the environment). Jobs reading premix pileup over "
                "xrootd, or staging out to EOS, will fail without one; run "
                "voms-proxy-init first."
            )

        # Proxy lifetime. Only probed when the cluster is condor (a local run
        # is short and interactive) and a proxy is named.
        proxy_info: Optional[Dict[str, Any]] = None
        proxy_blocking: List[str] = []
        need_h = self.min_proxy_hours
        if need_h is None:
            need_h = _DEFAULT_PROXY_MARGIN_H
            if self.max_wall_time_mins:
                need_h = max(need_h, self.max_wall_time_mins / 60.0 + 24.0)
        # A remote proxy is probed over ssh only when submitting, so writing
        # the files never needs the network.
        if proxy and self.use_condor and (self.submit or not self.remote_host):
            proxy_info = _probe_proxy(
                proxy,
                ssh=_ssh_base(self.remote_host, self.ssh_key)
                if self.remote_host else None)
            proxy_info["required_hours"] = need_h
            proxy_blocking, advisory = _proxy_findings(
                proxy_info, need_h, reads_premix)
            warnings.extend(advisory)
            if not self.submit:
                warnings.extend(proxy_blocking)

        wrapper_name = "run_cmssw.sh" if self.use_condor else "run_cmssw_local.sh"
        wrapper_path = os.path.join(job_dir, wrapper_name)
        if chain:
            wrapper_text = _build_chain_wrapper(
                steps=[dict(st, cfg=cfg_paths[i]) for i, st in enumerate(chain)],
                first_seed=self.first_seed,
                n_threads=self.n_threads,
                premix_list=premix_list_path,
                premix_n=self.premix_files_per_job,
                premix_prefix=self.premix_prefix or "",
                keep_outputs=output_files,
                suffix_outputs=n_jobs > 1,
                local=not self.use_condor,
                output_eos_dir=eos_dir,
                events_per_job=events,
            )
        else:
            wrapper_text = _build_wrapper(
                cfg_files=cfg_paths,
                cmssw_release=self.cmssw_release,
                scram_arch=self.scram_arch,
                output_files=output_files,
                first_seed=self.first_seed,
                output_eos_dir=eos_dir,
                n_threads=self.n_threads,
                local=not self.use_condor,
                suffix_outputs=n_jobs > 1,
                premix_list=premix_list_path,
                premix_n=self.premix_files_per_job,
                premix_prefix=self.premix_prefix or "",
                events_per_job=events,
            )
        with open(wrapper_path, "w") as fh:
            fh.write(wrapper_text)
        os.chmod(wrapper_path, 0o755)

        written = {"wrapper": wrapper_path}
        result: Dict[str, Any] = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "mode": "condor" if self.use_condor else "local",
            "container_image": image,
            "container_os": os_tag,
            "seeds": [self.first_seed + i for i in range(n_jobs)][:10],
            "n_jobs": n_jobs if self.use_condor else 1,
            "events_per_job": events,
            "job_dir": job_dir,
        }
        if test:
            result["test"] = True
            result["note"] = (
                f"A one-job test of the whole chain on {events} events, in "
                f"{job_dir}: its outputs come back there and are not part of "
                "the production. Check it (CondorJobStatusTool with this "
                "job_dir), then submit the production without test_events.")

        if not self.use_condor:
            result["written"] = written
            result["run_command"] = f"cd {job_dir} && ./{wrapper_name}"
            result.setdefault("note", (
                "Local mode: no seeding parallelism, one sample only. This is "
                "the escape hatch, not the default -- prefer use_condor=True "
                "for anything past a short check."
            ))
            if warnings:
                result["warnings"] = warnings
            return json.dumps(result, indent=2)

        # The record goes with each job, whose wrapper refuses to run without
        # it: a condor_submit by hand, of files written with submit=False,
        # would otherwise run unrecorded (no seed check, no one-cluster lock).
        all_inputs = cfg_paths + transfer_in + [record_path]
        extra: Dict[str, str] = {}
        if self.required_os:
            extra["REQUIRED_OS"] = f'"{self.required_os}"'
        if self.desired_sites:
            extra["DESIRED_Sites"] = '"' + ",".join(self.desired_sites) + '"'
        if self.max_wall_time_mins:
            extra["MaxWallTimeMins"] = str(int(self.max_wall_time_mins))
        remote = bool(self.remote_host)
        if remote and not proxy:
            warnings.append(
                "remote_host set but proxy_path is empty: pass the path of a "
                "proxy file ON THE REMOTE HOST (this tool does not copy "
                "credentials).")
        jdl_path = os.path.join(job_dir, "submit.jdl")
        jdl_text = _build_jdl(
            executable=wrapper_name,
            transfer_input_files=all_inputs,
            output_files=output_files,
            image=image,
            n_jobs=n_jobs,
            request_cpus=self.request_cpus,
            request_memory_mb=self.request_memory_mb,
            request_disk_kb=self.request_disk_kb,
            proxy_path=proxy,
            stage_out_to_eos=bool(eos_dir),
            max_retries=self.max_retries,
            suffix_outputs=n_jobs > 1,
            extra_classads=extra,
            flat_inputs=remote,
            use_apptainer_image=self.use_apptainer_image,
        )
        with open(jdl_path, "w") as fh:
            fh.write(jdl_text)
        written["jdl"] = jdl_path

        result["written"] = written
        if remote:
            result["remote"] = {"host": self.remote_host, "dir": rdir}

        if proxy_info is not None:
            result["proxy"] = {k: (round(v, 1) if isinstance(v, float) else v)
                               for k, v in proxy_info.items()}

        if self.submit and proxy_blocking:
            return self.format_error(
                error="Grid proxy too short-lived to submit",
                reason=" ".join(proxy_blocking),
                context=f"The job files were written to {job_dir}; nothing "
                        "was submitted.",
                suggestion="Renew the proxy and rerun with submit=True, or "
                           "lower min_proxy_hours if the jobs really are "
                           "shorter.",
            )

        if self.submit:
            # Recorded first: if this call is cut off while condor_submit
            # runs, a retry still finds the job_dir taken.
            record = {
                "state": "submitting", "cluster_id": None,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "host": os.uname().nodename,
                "job_dir": os.path.relpath(job_dir, self.base_directory),
                "first_seed": first_seed, "last_seed": last_seed,
                "n_jobs": n_jobs, "test": test, "generator_cfg": generator_cfg,
                "remote_host": self.remote_host or None,
                "remote_dir": rdir,
            }
            _write_record(record_path, record)
            queued: Optional[bool] = None    # None: cannot tell
            try:
                if remote:
                    completed = _remote_submit(
                        self.remote_host, rdir, self.ssh_key, proxy,
                        [wrapper_path, jdl_path] + all_inputs,
                        origin=_remote_origin(job_dir))
                else:
                    completed = _run_condor_cmd(
                        ["condor_submit", "submit.jdl"],
                        cwd=job_dir, capture_output=True, text=True, timeout=180,
                    )
            except FileNotFoundError:
                result["submitted"] = False
                queued = False
                warnings.append(
                    ("ssh or rsync not found on PATH" if remote
                     else "condor_submit not found on PATH")
                    + " -- files were written but not submitted."
                )
            except subprocess.TimeoutExpired:
                result["submitted"] = False
                warnings.append(
                    "submission timed out: condor_submit may still have queued the "
                    f"cluster. Check condor_q before anything else; {record_path} "
                    "keeps this job_dir from being submitted again.")
            else:
                result["submitted"] = completed.returncode == 0
                result["submit_stdout"] = completed.stdout.strip()
                if completed.returncode != 0:
                    result["submit_stderr"] = completed.stderr.strip()
                    queued = False
                else:
                    cluster = _parse_cluster_id(completed.stdout)
                    if cluster:
                        result["cluster_id"] = cluster
                        record["cluster_id"] = cluster
                        queued = True
                    schedd = _parse_schedd(completed.stdout)
                    if schedd:
                        # condor_history and condor_tail need it at LPC.
                        result["schedd_name"] = record["schedd_name"] = schedd
            if queued is False:
                # Nothing queued: free the job_dir again (or restore the
                # record this resubmit replaced).
                if previous:
                    _write_record(record_path, previous)
                else:
                    os.remove(record_path)
            else:
                record["state"] = "submitted" if queued else "unknown"
                _write_record(record_path, record)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(record) + "\n")
                result["submission_record"] = record_path
        else:
            result["submitted"] = False
        if not result.get("submitted"):
            result["next_step"] = (
                "To submit, check the files, then call again with the same "
                "arguments and submit=True. Do not run condor_submit yourself: "
                f"each job needs {SUBMISSION_RECORD}, which this tool writes when "
                f"it submits, and exits at once (code {_NOT_SUBMITTED_RC}) without "
                "it.")
        else:
            result["next_step"] = (
                "Follow it with CondorJobStatusTool(job_dir=<this job_dir>): the "
                "record there names the cluster and its schedd.")

        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)


# A probe that runs on whichever host holds the proxy (locally, or over ssh
# for remote_host). voms-proxy-info gives both lifetimes and the VO; openssl
# is the fallback for the proxy lifetime when voms-proxy-info is absent.
_PROXY_PROBE = (
    "P={p}; "
    "voms-proxy-info -file \"$P\" -timeleft 2>/dev/null; echo @@; "
    "voms-proxy-info -file \"$P\" -actimeleft 2>/dev/null; echo @@; "
    "voms-proxy-info -file \"$P\" -vo 2>/dev/null; echo @@; "
    "openssl x509 -in \"$P\" -noout -enddate 2>/dev/null; echo @@; "
    "test -r \"$P\" && echo readable"
)

_DEFAULT_PROXY_MARGIN_H = 72.0


def _last_int(text: str) -> Optional[int]:
    for tok in reversed((text or "").split()):
        if tok.lstrip("-").isdigit():
            return int(tok)
    return None


def _probe_proxy(proxy: str, ssh: Optional[List[str]] = None,
                 now: Optional[float] = None) -> Dict[str, Any]:
    """
    Remaining life of a grid proxy, and of its VOMS attribute certificate.

    Both matter. The proxy carries the identity; the VOMS AC carries
    "member of cms", which xrootd reads of central data (premix pileup)
    require. They are issued together but can expire separately, and a job
    whose AC lapses fails a file open partway through, not at start-up.

    Returns hours_left / voms_hours_left / vo (None where undeterminable),
    `readable`, and `checked_with`.
    """
    script = _PROXY_PROBE.format(p=shlex.quote(proxy))
    cmd = (ssh + [script]) if ssh else ["sh", "-c", script]
    info: Dict[str, Any] = {"path": proxy, "hours_left": None,
                            "voms_hours_left": None, "vo": None,
                            "readable": None, "checked_with": None}
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=60).stdout or ""
    except (OSError, subprocess.TimeoutExpired):
        return info
    parts = out.split("@@")
    if len(parts) < 5:
        return info
    timeleft, actimeleft, vo, enddate, readable = (x.strip() for x in parts[:5])
    info["readable"] = readable == "readable"
    secs = _last_int(timeleft)
    if secs is not None:
        info["hours_left"] = max(secs, 0) / 3600.0
        info["checked_with"] = "voms-proxy-info"
        ac = _last_int(actimeleft)
        if ac is not None:
            info["voms_hours_left"] = max(ac, 0) / 3600.0
        if vo:
            info["vo"] = vo.split()[0]
    elif enddate.startswith("notAfter="):
        try:
            end = calendar.timegm(time.strptime(
                enddate[len("notAfter="):].strip(), "%b %d %H:%M:%S %Y %Z"))
        except ValueError:
            return info
        now = time.time() if now is None else now
        info["hours_left"] = max(end - now, 0) / 3600.0
        info["checked_with"] = "openssl"
    return info


def _proxy_findings(info: Dict[str, Any], need_h: float,
                    needs_voms: bool) -> Tuple[List[str], List[str]]:
    """
    (blocking, advisory) messages for a probed proxy.

    Blocking ones stop a submit=True: a cluster submitted on a proxy that
    expires before the jobs finish runs for hours and then fails every job
    still reading pileup or staging out -- the most expensive way to find out.
    """
    renew = ("Renew it from a terminal (voms-proxy-init needs a TTY, so an "
             "agent cannot run it): voms-proxy-init -rfc -voms cms -valid "
             "192:00, then resubmit.")
    path = info["path"]
    if info["readable"] is False:
        return [f"Grid proxy {path} does not exist or is not readable. "
                + renew], []
    hours = info["hours_left"]
    if hours is None:
        return [], [f"Could not determine the lifetime of grid proxy {path} "
                    "(neither voms-proxy-info nor openssl gave an answer). "
                    f"Check it is valid for at least {need_h:.0f} h with "
                    "voms-proxy-info -all before relying on it."]
    blocking: List[str] = []
    advisory: List[str] = []
    if hours <= 0:
        blocking.append(f"Grid proxy {path} has expired. " + renew)
        return blocking, advisory
    if hours < need_h:
        blocking.append(
            f"Grid proxy {path} has {hours:.1f} h left, less than the "
            f"{need_h:.0f} h required (queue wait plus run time; set "
            "min_proxy_hours to change it). Jobs still running when it "
            "expires fail on their next xrootd read or stage-out, after "
            "having used their whole slot. " + renew)
    if info["checked_with"] == "voms-proxy-info":
        voms_h = info["voms_hours_left"]
        if voms_h is None or info["vo"] is None:
            msg = (f"Grid proxy {path} has no VOMS attributes (a plain grid "
                   "proxy). It can write your own EOS area but is rejected "
                   "for reading CMS central data such as the premix pileup "
                   "library. " + renew)
            (blocking if needs_voms else advisory).append(msg)
        else:
            if info["vo"] != "cms":
                advisory.append(f"Grid proxy {path} carries VO "
                                f"{info['vo']!r}, not 'cms'.")
            if voms_h < need_h:
                msg = (f"The VOMS attributes on {path} have {voms_h:.1f} h "
                       f"left (the proxy itself has {hours:.1f} h), less "
                       f"than the {need_h:.0f} h required. Reads of premix "
                       "pileup fail once they lapse, even though the proxy "
                       "is still valid. " + renew)
                (blocking if needs_voms else advisory).append(msg)
    elif needs_voms:
        advisory.append(
            f"Only the lifetime of {path} could be checked (openssl; no "
            "voms-proxy-info). These jobs read premix pileup, which needs "
            "the VOMS cms attribute: confirm it with voms-proxy-info -all.")
    return blocking, advisory




# Remote submit directories. Every job_dir gets its own, because the files
# land there FLAT under fixed names (run_cmssw.sh, submit.jdl) and condor
# reads the wrapper from it when each job starts: two submissions sharing one
# directory would run each other's wrapper. The origin file names the job_dir
# that owns the directory.
# condor_tail for the running jobs of one status call shares this many
# seconds, so a hung tail cannot push the call past toolbase serve's
# per-call timeout (60 s by default). A tail gets at least TAIL_MIN_S.
TAIL_BUDGET_S = 15
TAIL_MIN_S = 3
REMOTE_JOBS_ROOT = "~/heptapod_jobs"
REMOTE_ORIGIN = ".heptapod_origin"
# remote_dir goes into remote shell commands unquoted, so that ~ expands:
# allow only characters that need no quoting.
_REMOTE_DIR_RE = re.compile(r"^~?[A-Za-z0-9_./+-]*$")


def _default_remote_dir(job_dir: str, base_directory: str) -> str:
    """REMOTE_JOBS_ROOT/<job_dir relative to the sandbox>, made shell-safe."""
    rel = os.path.relpath(job_dir, base_directory)
    if rel == "." or rel.startswith(".."):
        rel = os.path.basename(os.path.normpath(job_dir)) or "job"
    rel = re.sub(r"[^A-Za-z0-9_./+-]", "_", rel.replace(os.sep, "/"))
    return f"{REMOTE_JOBS_ROOT}/{rel}"


def _remote_origin(job_dir: str) -> str:
    """Who owns a remote submit directory: this host and the local job_dir."""
    return f"{os.uname().nodename}:{job_dir}"


def _probe_remote_dir(host: str, rdir: str, key: Optional[str]
                      ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Look at `rdir` on `host` before anything is copied there.

    Returns ({"has_jdl": bool, "origin": str or None}, None), or
    (None, reason) when the directory could not be checked -- ssh missing or
    failing, a timeout, or output without the end marker.
    """
    script = (f"if test -e {rdir}/submit.jdl; then echo @@JDL; fi; "
              f"if test -r {rdir}/{REMOTE_ORIGIN}; then "
              f"printf '@@ORIGIN '; head -n 1 {rdir}/{REMOTE_ORIGIN}; fi; "
              "echo @@END")
    try:
        done = subprocess.run(_ssh_base(host, key) + [script],
                              capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return None, "ssh is not on PATH"
    except subprocess.TimeoutExpired:
        return None, f"ssh to {host} timed out"
    lines = [ln.strip() for ln in (done.stdout or "").splitlines()]
    if done.returncode != 0 or "@@END" not in lines:
        return None, (f"ssh to {host} failed (exit {done.returncode}): "
                      f"{(done.stderr or '').strip()[:300]}")
    origin = next((ln[len("@@ORIGIN "):] for ln in lines
                   if ln.startswith("@@ORIGIN ")), None)
    return {"has_jdl": "@@JDL" in lines, "origin": origin}, None


def _remote_submit(host: str, rdir: str, key: Optional[str],
                   proxy: Optional[str], files: List[str],
                   origin: Optional[str] = None
                   ) -> subprocess.CompletedProcess:
    """
    rsync the job files FLAT into `rdir` on `host`, then condor_submit there.

    Flat because the generated JDL names transfer_input_files by basename.
    `condor_submit` at some pools (CMS Connect) refuses to run in a
    non-interactive shell unless X509_USER_PROXY already points at a valid
    proxy -- it tries to create one and fails with "Failed to create proxy" --
    so the export is part of the same remote command. `origin` is written to
    rdir/REMOTE_ORIGIN, claiming the directory for this job_dir.
    """
    ssh = _ssh_base(host, key)
    claim = (f" && printf '%s\\n' {shlex.quote(origin)} > {rdir}/{REMOTE_ORIGIN}"
             if origin else "")
    prep = subprocess.run(
        ssh + [f"mkdir -p {rdir}/logs{claim}"],
        capture_output=True, text=True, timeout=60)
    if prep.returncode != 0:
        return prep
    seen, uniq = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    rsh = " ".join(shlex.quote(c) for c in ssh[:-1])
    sync = subprocess.run(
        ["rsync", "-a", "-e", rsh] + uniq + [f"{host}:{rdir}/"],
        capture_output=True, text=True, timeout=900)
    if sync.returncode != 0:
        return sync
    export = f"export X509_USER_PROXY={shlex.quote(proxy)} && " if proxy else ""
    return subprocess.run(
        ssh + [f"cd {rdir} && {export}condor_submit submit.jdl"],
        capture_output=True, text=True, timeout=180)


def _run_condor_cmd(cmd: List[str], **kwargs) -> subprocess.CompletedProcess:
    """
    Run an HTCondor client command, tolerating shebang-less wrapper scripts.

    Some sites (FNAL LPC among them) ship `condor_submit`/`condor_q` as scripts
    whose FIRST LINE is a shell `exec` rather than a `#!` line, to work around
    LD_LIBRARY_PATH:

        exec env LD_LIBRARY_PATH='' /usr/bin/python3 -Ex "$0" "$@"

    A shell runs these fine, but execve() rejects them with ENOEXEC ("Exec
    format error"), so a plain subprocess call fails on a perfectly working
    installation. Retry through /bin/sh -- passing the script as an argument,
    not as a shell string, so no argument quoting is involved.
    """
    try:
        return subprocess.run(cmd, **kwargs)
    except OSError as e:
        if e.errno != errno.ENOEXEC:
            raise
        resolved = shutil.which(cmd[0]) or cmd[0]
        return subprocess.run(["/bin/sh", resolved] + list(cmd[1:]), **kwargs)


_CLUSTER_RE = re.compile(r"submitted to cluster (\d+)")
# LPC's condor_submit wrapper picks a schedd and says which (2026-12-24):
#   Attempting to submit jobs to lpcschedd6.fnal.gov
_SCHEDD_RE = re.compile(r"Attempting to submit jobs to ([A-Za-z0-9][A-Za-z0-9.-]*)")


def _parse_schedd(stdout: str) -> Optional[str]:
    """The schedd condor_submit says it used, or None."""
    match = _SCHEDD_RE.search(stdout or "")
    return match.group(1) if match else None


def _parse_cluster_id(stdout: str) -> Optional[str]:
    """Pull the cluster id out of condor_submit's confirmation line."""
    match = _CLUSTER_RE.search(stdout or "")
    return match.group(1) if match else None


def _last_lines(done) -> str:
    """A failed command's message: the last two non-empty lines of its
    stderr, else of its stdout (LPC's wrappers print refusals there), <= 300 chars."""
    for stream in (done.stderr, done.stdout):
        lines = [l.strip() for l in (stream or "").splitlines() if l.strip()]
        if lines:
            return " ".join(lines[-2:])[:300]
    return ""


class CondorJobStatusTool(BaseTool):
    """
    Report the state of an HTCondor cluster: per-status counts, hold reasons,
    finished-job exit codes and wall times, live progress of running jobs, and
    the tail of a failing job's log.

    Changes nothing on the cluster; for a remote submission it copies this
    cluster's logs into job_dir/logs. At sites which load-balance across
    schedd hosts, a plain `condor_q <cluster>` may not find a job submitted
    through a different schedd -- pass schedd_name (condor_submit reports
    which one it used) when a known-live cluster comes back empty.

    Remote pools: every condor command runs on remote_host over ssh with
    BatchMode (no password prompt: a key, a Kerberos ticket or an open
    ControlMaster connection). With job_dir, remote_host and remote_dir are
    read from CMSSWJobSubmitTool's record there, and this cluster's logs
    (job.<cluster>.*) are rsynced from remote_dir/logs into job_dir/logs
    before they are read, so the job log, error tails and cross section
    work as for a local submission. `remote_logs` in the result says whether
    the copy worked.

    Waiting: wait_seconds > 0 polls until the cluster has no idle, running,
    held-free work left or the time is up, then reports. The whole call must
    fit under the server's per-call timeout: `toolbase serve` stops a call
    after 60 s unless started with --call-timeout. On top of the wait, a call
    spends time on condor_history, the remote log copy and condor_tail (at
    most TAIL_BUDGET_S for all tails together), so the wait is cut to fit
    call_budget_seconds (default 55) with room for those, and the result says
    so in `wait_capped`. Call again to keep waiting; with a longer
    --call-timeout, raise call_budget_seconds to match.
    Running jobs: `running_for_s` gives how long each has been running
    (from JobCurrentStartDate).
    The result's `done` flag says whether every job has left the queue, and
    `all_succeeded` whether each exited 0 (from condor_history).

    Input:
        cluster_id: the cluster to query.
        schedd_name: schedd host, if the cluster is not on the default one.
            With job_dir (or a cluster in condor_submissions.jsonl), read
            from the submission record or the job log, which win over a
            value passed in (condor_history and condor_tail need it at LPC).
            Not the worker node condor_q's RemoteHost names.
        job_dir: the directory submitted from: its record supplies
            cluster_id, remote_host and remote_dir; its logs/ supplies the
            job log, error tails and cross section.
        remote_host / remote_dir / ssh_key: run the condor commands over
            ssh, and fetch logs from remote_dir/logs. Read from job_dir's
            record when not given.
        wait_seconds / poll_seconds: bounded polling, see above.
        include_history: also report finished jobs (exit code, wall time, host).
        tail_running: lines of live stdout to show for up to 3 running jobs
            (condor_tail; stdout only -- other files are not permitted). All
            tails share TAIL_BUDGET_S seconds; a job whose tail timed out,
            failed or was not reached is listed in live_stdout_missing with
            the reason, never silently left out.
    """

    # ======================== Runtime fields ======================== #
    cluster_id: Optional[str] = RuntimeField(
        default=None, description="Cluster id returned by condor_submit. "
        "Optional with job_dir: read from CMSSWJobSubmitTool's record there.")
    schedd_name: Optional[str] = RuntimeField(
        default=None,
        description="Schedd host, e.g. lpcschedd6.fnal.gov. Needed at sites "
        "that spread submissions across several schedds (LPC refuses "
        "condor_history and condor_tail without it). With job_dir, read from "
        "the cluster's job log when not given.",
    )
    job_dir: Optional[str] = RuntimeField(
        default=None,
        description="Job directory containing logs/, for error-log tails.")
    remote_host: Optional[str] = RuntimeField(
        default=None,
        description="user@host or ~/.ssh/config alias: run condor_q/"
        "condor_history/condor_tail on this submit node over ssh (BatchMode: "
        "no password prompt). Read from job_dir's record when not given.")
    remote_dir: Optional[str] = RuntimeField(
        default=None,
        description="The remote submit directory, whose logs/ is copied into "
        "job_dir/logs. Read from job_dir's record when not given.")
    ssh_key: Optional[str] = RuntimeField(
        default=None, description="Private key for remote_host (optional).")
    wait_seconds: int = RuntimeField(
        default=0,
        description="Poll for up to this many seconds until no job is idle, "
        "running or held-and-retrying (i.e. the cluster has left the queue). "
        "0 = single query. The whole call (this wait, plus condor_history, "
        "the log copy and condor_tail) must fit under the server's per-call "
        "timeout: toolbase serve stops a call after 60 s unless started "
        "with --call-timeout.")
    poll_seconds: int = RuntimeField(
        default=30, description="Seconds between polls when waiting.")
    call_budget_seconds: int = RuntimeField(
        default=55,
        description="The most this call may take. The wait ends early enough "
        f"to leave room for the rest (condor_history, the {TAIL_BUDGET_S} s of "
        "tails), and the tails stop at it. Default 55, under toolbase "
        "serve's 60 s; raise it with the server's --call-timeout.")
    include_history: bool = RuntimeField(
        default=True,
        description="Add finished jobs from condor_history: exit code, wall "
        "time and host per job.")
    tail_running: int = RuntimeField(
        default=0,
        description="If > 0, show this many lines of live stdout for up to "
        "three running jobs, via condor_tail (progress, e.g. which step). "
        f"All tails together get at most {TAIL_BUDGET_S} s; jobs without a tail are "
        "listed in live_stdout_missing with the reason.")
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    # ================================================================ #

    _STATUS_NAMES = {
        "1": "idle", "2": "running", "3": "removed",
        "4": "completed", "5": "held", "6": "transferring_output",
        "7": "suspended",
    }

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _exec(self, cmd: List[str], timeout: int = 120):
        """Run a condor command locally or, with remote_host, over ssh."""
        if self.remote_host:
            remote = " ".join(shlex.quote(c) for c in cmd)
            return subprocess.run(
                _ssh_base(self.remote_host, self.ssh_key) + [remote],
                capture_output=True, text=True, timeout=timeout)
        return _run_condor_cmd(cmd, capture_output=True, text=True,
                               timeout=timeout)

    def _queue(self):
        """-> (counts, holds, per_job, error_string_or_None)"""
        cmd = ["condor_q"]
        if self.schedd_name:
            cmd += ["-name", self.schedd_name]
        # HoldReason last: it is the one attribute that holds spaces.
        cmd += [str(self.cluster_id), "-af", "ProcId", "JobStatus",
                "JobCurrentStartDate", "HoldReason"]
        try:
            completed = self._exec(cmd)
        except FileNotFoundError:
            return None, None, None, self.format_error(
                error=("ssh not found" if self.remote_host
                       else "condor_q not found"),
                reason=("ssh is not on PATH." if self.remote_host
                        else "HTCondor client tools are not on PATH."),
                suggestion="Run this from a submit node.")
        except subprocess.TimeoutExpired:
            return None, None, None, self.format_error(
                error="condor_q timed out", reason="No response within 120 s.")
        if completed.returncode != 0:
            return None, None, None, self.format_error(
                error="condor_q failed",
                reason=completed.stderr.strip(),
                context=" ".join(shlex.quote(c) for c in cmd))
        counts: Dict[str, int] = {}
        holds: List[Dict[str, str]] = []
        per_job: Dict[str, str] = {}
        self._started: Dict[str, int] = {}
        self._queue_said: List[str] = []
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split(None, 3)
            # Not a job line: condor_q's own message. Seen at LPC, given a
            # worker node as schedd_name: "All queues are empty", exit 0.
            if len(parts) < 2 or not parts[0].isdigit():
                self._queue_said.append(line.strip())
                continue
            proc, status = parts[0], parts[1]
            start = parts[2] if len(parts) > 2 else ""
            reason = parts[3].strip() if len(parts) > 3 else ""
            name = self._STATUS_NAMES.get(status, f"unknown({status})")
            counts[name] = counts.get(name, 0) + 1
            per_job[proc] = name
            if name == "running" and start.isdigit():
                self._started[proc] = int(start)
            if name == "held" and reason and reason != "undefined":
                holds.append({"proc": proc, "reason": reason})
        return counts, holds, per_job, None

    def _history(self, n_jobs: Optional[int] = None
                 ) -> Tuple[List[Dict[str, str]], Optional[str]]:
        """
        -> (finished jobs, None) or ([], why condor_history gave none).

        n_jobs, when known, becomes -limit: condor_history then stops at the
        cluster's last job instead of reading the schedd's whole history
        (LPC, 2026-12-18: 0.27 s instead of 22 s).
        """
        cmd = ["condor_history"]
        if self.schedd_name:
            cmd += ["-name", self.schedd_name]
        if n_jobs:
            cmd += ["-limit", str(int(n_jobs))]
        cmd += [str(self.cluster_id), "-af", "ProcId", "JobStatus",
                "ExitCode", "RemoteWallClockTime", "LastRemoteHost"]
        try:
            completed = self._exec(cmd, timeout=180)
        except FileNotFoundError:
            return [], ("ssh not found" if self.remote_host
                        else "condor_history not found")
        except subprocess.TimeoutExpired:
            return [], "condor_history gave no answer in 180 s"
        if completed.returncode != 0:
            # LPC's wrapper refuses without -name, on stdout, with exit 1.
            return [], (f"condor_history exited {completed.returncode}: "
                        f"{_last_lines(completed)}")
        rows = []
        for line in completed.stdout.splitlines():
            f = line.split()
            if len(f) < 5:
                continue
            rows.append({
                "proc": f[0],
                "status": self._STATUS_NAMES.get(f[1], f"unknown({f[1]})"),
                "exit_code": f[2],
                "wall_seconds": f[3],
                "host": f[4].split("@")[-1],
            })
        rows.sort(key=lambda r: int(r["proc"]) if r["proc"].isdigit() else 0)
        return rows, None

    def _tail(self, proc: str, nlines: int, seconds: int) -> Tuple[str, Optional[str]]:
        """
        Last `nlines` of a running job's stdout -> (text, None), or
        ("", why) when there is none: condor_tail gave no answer within
        `seconds`, failed, is missing, or the job has printed nothing yet.
        """
        cmd = ["condor_tail"]
        if self.schedd_name:
            cmd += ["-name", self.schedd_name]
        cmd += [f"{self.cluster_id}.{proc}"]
        # `timeout` bounds condor_tail where it runs (also over ssh); the
        # subprocess timeout only catches a wedged ssh.
        try:
            done = self._exec(["timeout", str(seconds)] + cmd,
                              timeout=seconds + 10)
        except FileNotFoundError:
            return "", ("ssh not found" if self.remote_host
                        else "timeout or condor_tail not found")
        except subprocess.TimeoutExpired:
            return "", f"no answer in {seconds + 10} s"
        if done.returncode == 124:
            return "", f"condor_tail gave no answer in {seconds} s"
        if done.returncode == 127:
            return "", "timeout or condor_tail not found"
        if done.returncode != 0:
            # Whatever it printed is an error message, not the job's stdout:
            # LPC's wrapper refuses without -name, on stdout, with exit 1.
            return "", f"condor_tail exited {done.returncode}: {_last_lines(done)}"
        lines = [l for l in (done.stdout or "").splitlines() if l.strip()]
        if not lines:
            return "", "no stdout yet"
        return "\n".join(lines[-nlines:]), None

    def _fetch_remote_logs(self, job_dir: str) -> Dict[str, Any]:
        """
        rsync this cluster's logs from remote_dir/logs into job_dir/logs.

        fetched: True (copied), False (rsync failed or is missing: nothing
        new), None (timed out: some files may have arrived).
        """
        rdir = self.remote_dir or REMOTE_JOBS_ROOT  # records before remote_dir
        info: Dict[str, Any] = {"from": f"{self.remote_host}:{rdir}/logs/"}
        if not _REMOTE_DIR_RE.match(rdir) or ".." in rdir.split("/"):
            info.update(fetched=False, error=f"unsafe remote_dir {rdir!r}")
            return info
        local = os.path.join(job_dir, "logs")
        os.makedirs(local, exist_ok=True)
        ssh = _ssh_base(self.remote_host, self.ssh_key)
        rsh = " ".join(shlex.quote(c) for c in ssh[:-1])
        cmd = ["rsync", "-a", "-e", rsh,
               "--include", f"job.{self.cluster_id}.*", "--exclude", "*",
               f"{self.remote_host}:{rdir}/logs/", local + "/"]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=300)
        except FileNotFoundError:
            info.update(fetched=False, error="rsync or ssh is not on PATH")
            return info
        except subprocess.TimeoutExpired:
            info.update(fetched=None, error="rsync timed out after 300 s; "
                        "the logs read below may be incomplete")
            return info
        if done.returncode != 0:
            info.update(fetched=False, error=(
                f"rsync exit {done.returncode}: "
                f"{(done.stderr or '').strip()[:300]}"))
        else:
            info["fetched"] = True
        return info

    def _run(self) -> str:
        n_jobs: Optional[int] = None      # the cluster's size, if known
        warnings: List[str] = []
        schedd_given = self.schedd_name
        found_job_dir = None
        if not self.job_dir and self.cluster_id:
            # A cluster this tool's sibling submitted is in the submission
            # log, with its job_dir: its record and job log name the schedd.
            for e in reversed(_read_submission_log(
                    os.path.join(self.base_directory, SUBMISSION_LOG))):
                if str(e.get("cluster_id")) == str(self.cluster_id) and e.get("job_dir"):
                    self.job_dir = found_job_dir = e["job_dir"]
                    break
        if self.job_dir:
            # CMSSWJobSubmitTool's record of the submission from job_dir:
            # fills in whatever the call left out.
            jd = (self.job_dir if os.path.isabs(self.job_dir)
                  else os.path.join(self.base_directory, self.job_dir))
            rec = _read_record(os.path.join(jd, SUBMISSION_RECORD)) or {}
            if str(rec.get("cluster_id")) == str(self.cluster_id or rec.get("cluster_id")):
                n_jobs = rec.get("n_jobs")
                rs = rec.get("schedd_name")
                if rs and self.schedd_name and self.schedd_name != rs:
                    warnings.append(
                        f"schedd_name={self.schedd_name} is not the schedd this cluster "
                        f"was submitted to: {rs}, from the submission record. Used {rs}.")
                if rs:
                    self.schedd_name = rs
            if not self.remote_host and rec.get("remote_host"):
                self.remote_host = rec["remote_host"]
                self.remote_dir = self.remote_dir or rec.get("remote_dir")
        if not self.cluster_id and self.job_dir:
            self.cluster_id = rec.get("cluster_id")
            if not self.cluster_id and rec:
                return self.format_error(
                    error="No cluster id recorded",
                    reason=f"the submission from {jd} at {rec.get('time')} did not "
                           f"report a cluster id ({rec.get('state')}).",
                    suggestion="Look for it with condor_q (submitted from host "
                               f"{rec.get('host')}), then pass cluster_id.")
        if not self.cluster_id:
            return self.format_error(
                error="Missing required input",
                reason="cluster_id must be provided (or a job_dir that "
                       "CMSSWJobSubmitTool submitted from).",
            )

        # The schedd, before the first query: from the record (above), else the
        # job log's submit event. Either beats a schedd_name the caller guessed:
        # seen at LPC, the worker node from condor_q's RemoteHost, on which
        # condor_q found nothing and said "All queues are empty".
        schedd_from = ("submission record" if self.schedd_name
                       and self.schedd_name != schedd_given else None)
        if self.job_dir and not self.remote_host and not schedd_from:
            jd = (self.job_dir if os.path.isabs(self.job_dir)
                  else os.path.join(self.base_directory, self.job_dir))
            ulog = os.path.join(jd, "logs", f"job.{self.cluster_id}.log")
            logged = None
            if os.path.isfile(ulog):
                with open(ulog, errors="replace") as fh:
                    logged = _schedd_from_user_log(fh.read())
            if logged and self.schedd_name != logged:
                if self.schedd_name:
                    warnings.append(
                        f"schedd_name={self.schedd_name} is not the schedd this "
                        f"cluster was submitted to: {logged}, from the job log. "
                        f"Used {logged}.")
                self.schedd_name, schedd_from = logged, "job log"

        # Bounded wait: poll until nothing is left in the queue. The wait
        # leaves room for the rest of the call. Seen at LPC: wait_seconds=40
        # plus condor_history and the tails passed toolbase's 60 s limit.
        t0 = time.time()
        budget = max(1, int(self.call_budget_seconds or 55))
        reserve = 10 + (TAIL_BUDGET_S if self.tail_running else 0) + (
            10 if self.remote_host else 0)
        wait = max(0, int(self.wait_seconds))
        allowed = max(0, budget - reserve)
        deadline = t0 + min(wait, allowed)
        polls = 0
        while True:
            counts, holds, per_job, err = self._queue()
            polls += 1
            if err:
                return err
            busy = any(counts.get(k, 0) for k in
                       ("idle", "running", "transferring_output", "suspended"))
            if not self.wait_seconds or not busy or time.time() >= deadline:
                break
            time.sleep(max(1, min(int(self.poll_seconds),
                                  max(1, deadline - time.time()))))

        result: Dict[str, Any] = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "cluster_id": str(self.cluster_id),
            "counts": counts,
        }
        if found_job_dir:
            result["job_dir"] = found_job_dir
            result["job_dir_from"] = SUBMISSION_LOG
        if schedd_from:
            result["schedd_name"] = self.schedd_name
            result["schedd_name_from"] = schedd_from
        said = getattr(self, "_queue_said", [])
        if said:
            result["condor_q_said"] = " ".join(said)[:300]
        if self.wait_seconds:
            result["polls"] = polls
            if wait > allowed:
                result["wait_capped"] = (
                    f"waited at most {allowed} s, not {wait}: the call must "
                    f"fit in call_budget_seconds={budget} with {reserve} s left "
                    "for the rest. Call again to keep waiting.")
        started = getattr(self, "_started", {})
        if started:
            # JobCurrentStartDate is when the job last began running;
            # RemoteWallClockTime stays 0 until a run ends, so it is no use here.
            now = int(time.time())
            result["running_for_s"] = {
                p: max(0, now - started[p])
                for p in sorted(started, key=lambda x: int(x) if x.isdigit() else 0)[:50]}
        if not counts:
            result["note"] = (
                "No jobs in the queue for this cluster: it either finished "
                "(see `finished` from condor_history) or lives on another "
                "schedd (pass schedd_name)."
            )
        if holds:
            result["held_jobs"] = holds[:20]

        if self.job_dir and self.remote_host:
            # The logs are written on the remote submit node: copy this
            # cluster's here, then read them as for a local submission.
            jd = self.job_dir if os.path.isabs(self.job_dir) else os.path.join(
                self.base_directory, self.job_dir)
            if os.path.isdir(jd):
                result["remote_logs"] = self._fetch_remote_logs(jd)
            else:
                result["remote_logs"] = {
                    "fetched": False,
                    "error": f"job_dir {jd} does not exist on this machine"}

        if self.job_dir and (not self.schedd_name or not n_jobs):
            # condor_history and condor_tail need the schedd at sites that
            # spread clusters over several (LPC refuses them without -name);
            # the job log's submit events name it and count the jobs.
            jd = self.job_dir if os.path.isabs(self.job_dir) else os.path.join(
                self.base_directory, self.job_dir)
            ulog = os.path.join(jd, "logs", f"job.{self.cluster_id}.log")
            found = None
            if os.path.isfile(ulog):
                with open(ulog, errors="replace") as fh:
                    text = fh.read()
                n_jobs = n_jobs or _jobs_in_user_log(text, str(self.cluster_id)) or None
                if not self.schedd_name:
                    found = _schedd_from_user_log(text)
                if found:
                    self.schedd_name = found
                    result["schedd_name"] = found
                    result["schedd_name_from"] = "job log"

        if self.include_history:
            fin, history_error = self._history(n_jobs)
            if history_error:
                result["history_error"] = history_error + (
                    "" if self.schedd_name else
                    " (pass schedd_name, from condor_submit, or job_dir with "
                    "the cluster's job log)")
            if fin:
                result["finished"] = fin
                ok = [r for r in fin if r["status"] == "completed"
                      and r["exit_code"] == "0"]
                result["n_succeeded"] = len(ok)
                result["n_failed"] = sum(
                    1 for r in fin
                    if r["status"] == "completed" and r["exit_code"] != "0")

        in_queue = sum(counts.values())
        result["done"] = in_queue == 0

        # HTCondor's own job log for this cluster, when job_dir is given.
        ulog_jobs: Dict[str, Dict[str, Any]] = {}
        if self.job_dir:
            jd = self.job_dir if os.path.isabs(self.job_dir) else os.path.join(
                self.base_directory, self.job_dir)
            ulog = os.path.join(jd, "logs", f"job.{self.cluster_id}.log")
            if os.path.isfile(ulog):
                with open(ulog, errors="replace") as fh:
                    ulog_jobs = _parse_user_log(fh.read(), str(self.cluster_id))
        if ulog_jobs:
            log_counts: Dict[str, int] = {}
            for j in ulog_jobs.values():
                log_counts[j.get("status", "unknown")] = log_counts.get(j.get("status", "unknown"), 0) + 1
            result["job_log"] = {"n_jobs": len(ulog_jobs), "counts": log_counts}
            unfinished = [p for p, j in ulog_jobs.items()
                          if j.get("status") not in ("completed", "removed")]
            if not in_queue and unfinished:
                # condor_q sees nothing, yet the log has jobs that never ended:
                # they live on a schedd this query did not reach.
                result["done"] = False
                result["note"] = (
                    f"condor_q shows nothing for this cluster, but its job log has "
                    f"{len(unfinished)} job(s) not finished: the cluster is on "
                    "another schedd (pass schedd_name, from condor_submit).")
            if "finished" not in result:
                fin = [{"proc": p, "status": j["status"], "exit_code": j.get("exit_code", ""),
                        "source": "job log"}
                       for p, j in sorted(ulog_jobs.items(), key=lambda kv: int(kv[0]))
                       if j.get("status") in ("completed", "removed")]
                if fin:
                    result["finished"] = fin
                    result["n_succeeded"] = sum(1 for r in fin if r["status"] == "completed"
                                                and r["exit_code"] == "0")
                    result["n_failed"] = sum(1 for r in fin if r["status"] == "completed"
                                             and r["exit_code"] != "0")
            held = [{"proc": p, "reason": j["hold_reason"]} for p, j in ulog_jobs.items()
                    if j.get("status") == "held" and j.get("hold_reason")]
            if held and "held_jobs" not in result:
                result["held_jobs"] = held[:20]
        if (schedd_given and schedd_given == self.schedd_name and not counts
                and "finished" not in result):
            warnings.append(
                f"No job of cluster {self.cluster_id} on {schedd_given}. schedd_name "
                "must be the schedd condor_submit used (at LPC lpcscheddN.fnal.gov), "
                "not the worker node RemoteHost or LastRemoteHost names "
                "(slotN@cmswnNNNN). Leave it out and pass job_dir: the submission "
                "record names the schedd.")
        if result["done"] and "finished" in result:
            result["all_succeeded"] = (
                result["n_failed"] == 0 and result["n_succeeded"] > 0
                and not any(r["status"] == "removed"
                            for r in result["finished"]))

        if self.tail_running and per_job:
            running = [p for p, st in sorted(per_job.items(),
                                             key=lambda kv: int(kv[0]))
                       if st == "running"][:3]
            # One budget for all tails: a hung condor_tail must not push the
            # call past the server's per-call timeout (60 s by default).
            tails: Dict[str, str] = {}
            missing: Dict[str, str] = {}
            deadline = min(time.time() + TAIL_BUDGET_S, t0 + budget - 2)
            for p in running:
                left = int(deadline - time.time())
                if left < TAIL_MIN_S:
                    missing[p] = (f"not tried: the {TAIL_BUDGET_S} s tail budget "
                                  "(or the call budget) was used up")
                    continue
                text, why = self._tail(p, int(self.tail_running), left)
                if why:
                    missing[p] = why
                else:
                    tails[p] = text
            if tails:
                result["live_stdout"] = tails
            if missing:
                result["live_stdout_missing"] = missing

        job_dir = self.job_dir
        if job_dir:
            if not os.path.isabs(job_dir):
                job_dir = os.path.join(self.base_directory, job_dir)
            err_dir = os.path.join(job_dir, "logs")
            if os.path.isdir(err_dir):
                tails = {}
                for fname in sorted(os.listdir(err_dir)):
                    if not fname.endswith(".err"):
                        continue
                    fpath = os.path.join(err_dir, fname)
                    try:
                        if os.path.getsize(fpath) == 0:
                            continue
                        with open(fpath) as fh:
                            tails[fname] = "".join(fh.readlines()[-20:])
                    except OSError:
                        continue
                    if len(tails) >= 5:
                        break
                if tails:
                    result["error_log_tails"] = tails

                # GenXSecAnalyzer's summary, from this cluster's job logs
                # (job.<cluster>.<proc>.out/.err), added up over the jobs.
                per_job_xsec: Dict[str, Dict[str, float]] = {}
                prefix = f"job.{self.cluster_id}."
                for fname in sorted(os.listdir(err_dir)):
                    if not (fname.startswith(prefix)
                            and fname.endswith((".out", ".err"))):
                        continue
                    proc = fname[len(prefix):].rsplit(".", 1)[0]
                    try:
                        with open(os.path.join(err_dir, fname),
                                  errors="replace") as fh:
                            found = _parse_genxsec(fh.read())
                    except OSError:
                        continue
                    if found:
                        per_job_xsec.setdefault(proc, {}).update(found)
                generator = _combine_genxsec(per_job_xsec)
                if generator:
                    # Say how much of the cluster the number covers: one job of
                    # two reads like the sample's cross section otherwise.
                    if n_jobs:
                        generator["jobs_expected"] = int(n_jobs)
                        if generator["jobs_reporting"] < int(n_jobs):
                            generator["partial"] = (
                                f"partial: {generator['jobs_reporting']} of "
                                f"{int(n_jobs)} jobs; call again when the "
                                "rest have finished")
                    result["generator"] = generator

        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)
