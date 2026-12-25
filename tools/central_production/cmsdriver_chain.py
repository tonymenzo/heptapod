"""
# cmsdriver_chain.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Turn a resolved production chain into runnable `cmsDriver.py` commands.

This closes the gap between the two ends of the central-production path:
`MCMChainTool` answers "what are the steps" and `CMSSWJobSubmitTool` runs
cfgs on HTCondor, but nothing turned the first into the second -- that was
hand-written shell, retyped per production, and it is where the campaign
conditions get silently mistyped.

The substantive work is re-pointing the inputs. McM's `--filein` values name
files that exist only inside McM's own validation job (`file:<PREPID>.root`)
or datasets in DBS (`dbs:/.../TIER`); neither exists locally. Each step's
input must become the previous step's output. Doing that by hand is
skills/central-production/SKILL.md section 4, and it is the step most often
got wrong, because a stale `--filein` fails late and blames the file.
"""

import json
import os
import re
import shlex
import socket
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.central_production.mcm_chain import fragment_reads_lhe
from tools.background import has_exited
from tools.cms_container import CMS_COMMON, container_command
from tools.gridpack_records import (
    arch_from_name,
    gridpack_in_fragment,
    latest_test_record,
    os_generation,
    same_file,
)

SCHEMA_VERSION = "cmsdriver-chain-1.0"

# Flags that carry McM bookkeeping rather than physics, and that would either
# fight our own event counts or refer to McM-internal filenames.
_DROP_FLAGS = {
    "number", "n", "number_out", "python_filename", "fileout", "filein",
    "no_exec", "customise_commands",
    # Emitted explicitly at the end of every command; passing them through as
    # well would duplicate them on the command line.
    "mc", "data",
}

# Order matters only for readability of the emitted command.
_FLAG_ORDER = [
    "step", "conditions", "beamspot", "era", "eventcontent", "datatier",
    "geometry", "datamix", "procModifiers", "pileup_input", "scenario",
    "customise",
]

# SCRAM_ARCH prefix -> the cmssw-elN wrapper that provides a matching OS.
# Duplicated from the gridpack bundle rather than imported, so the two bundles
# stay installable independently.
_ARCH_CONTAINER: Dict[str, str] = {
    "slc7": "cmssw-el7",
    "el8": "cmssw-el8",
    "el9": "cmssw-el9",
}

_TIER_HINT = {
    "LHE": "LHE", "GEN": "GS", "SIM": "GS", "DIGI": "DR", "RECO": "AOD",
    "PAT": "MiniAOD", "NANO": "NanoAOD",
}


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

def _short_tier(step_value: str, index: int) -> str:
    """
    A short, human-legible name for a step's output, e.g. GS, DR, MiniAOD.

    Derived from the --step value rather than the prepid, so the filenames say
    what the file is instead of which McM request happened to make it.
    """
    parts = [p.split(":")[0] for p in (step_value or "").split(",")]
    if "GEN" in parts and "SIM" not in parts:
        return "GEN"                     # a generator-only first step
    for key in ("NANO", "PAT", "RECO", "DIGI", "SIM", "GEN", "LHE"):
        if key in parts:
            return _TIER_HINT[key]
    return f"step{index + 1}"


# The tiers a chain can stop at, in order, and the --step entry that makes each.
FINAL_TIERS = ("GEN", "GEN-SIM", "AOD", "MINIAOD", "NANOAOD")
_TIER_STEP = {"GEN-SIM": "SIM", "AOD": "RECO", "MINIAOD": "PAT", "NANOAOD": "NANO"}
_STEP_KEYS = ("step", "conditions", "beamspot", "era", "eventcontent", "datatier",
              "geometry", "datamix", "procModifiers", "pileup_input", "scenario")


def _merged_flags(step: Dict[str, Any]) -> Dict[str, Any]:
    flags = dict(step.get("flags") or {})
    for key in _STEP_KEYS:
        if step.get(key) is not None:
            flags[key] = step[key]
    return flags


def _with_flags(step: Dict[str, Any], flags: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of `step` whose parsed values all come from `flags`."""
    out = dict(step, flags=flags)
    for key in _STEP_KEYS:
        out[key] = flags.get(key)
    return out


def _step_parts(step: Dict[str, Any]) -> List[str]:
    return [p.split(":")[0] for p in str(_merged_flags(step).get("step") or "").split(",")]


def _trim_chain(steps: List[Dict[str, Any]], final_tier: str = "NANOAOD",
                pileup: str = "premix") -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Stop the chain at `final_tier`, and with pileup="none" drop the premix.

    GEN: the first step without the detector simulation (--step GEN, or
    LHE,GEN for a gridpack), to measure a filter efficiency and cross section
    in minutes.

    pileup="none", on every DIGI step, following cmsDriver's ConfigBuilder
    (CMSSW_12_4_X):
      - DATAMIX, --datamix and the premix_stage2 modifier go: premix_stage2 is
        "for mixing the premixed pileup library with the signal event".
      - --pileup_input goes too. Without DATAMIX, ConfigBuilder reads it as the
        input of CLASSIC mixing (ConfigBuilder.py:747), so leaving it would mix
        the premix library in the wrong way rather than drop it.
      - --pileup NoPileUp is written explicitly (it is cmsDriver's default), which
        also turns off a classic-mixing chain's --pileup <scenario>.
      - the premix-only PREMIXRAW event content becomes RAWSIM.
    Faster and needs no grid proxy, but not comparable to data in anything
    pileup affects (isolation, jet energies, vertex counts).
    """
    warnings: List[str] = []
    if not steps:
        return steps, warnings
    if final_tier == "GEN":
        flags = _merged_flags(steps[0])
        lhe = "LHE" in _step_parts(steps[0])
        flags["step"] = "LHE,GEN" if lhe else "GEN"
        flags["eventcontent"] = "RAWSIM,LHE" if lhe else "RAWSIM"
        flags["datatier"] = "GEN,LHE" if lhe else "GEN"
        return [_with_flags(steps[0], flags)], warnings
    want = _TIER_STEP[final_tier]
    end = next((i for i, st in enumerate(steps) if want in _step_parts(st)), None)
    if end is None:
        warnings.append(f"No step makes {final_tier} (no {want} in any --step); "
                        "the whole chain is kept.")
        end = len(steps) - 1
    out = []
    removed = False
    for st in steps[:end + 1]:
        if pileup == "none" and "DIGI" in _step_parts(st):
            flags = _merged_flags(st)
            before = dict(flags)
            flags["step"] = ",".join(p for p in str(flags["step"]).split(",") if p != "DATAMIX")
            flags.pop("datamix", None)
            flags.pop("pileup_input", None)
            mods = [m for m in str(flags.get("procModifiers") or "").split(",")
                    if m and m != "premix_stage2"]
            if mods:
                flags["procModifiers"] = ",".join(mods)
            else:
                flags.pop("procModifiers", None)
            if str(flags.get("eventcontent", "")).upper() == "PREMIXRAW":
                flags["eventcontent"] = "RAWSIM"
            flags["pileup"] = "NoPileUp"
            removed = removed or any(before.get(k) != flags.get(k)
                                     for k in ("step", "pileup_input", "pileup"))
            st = _with_flags(st, flags)
        out.append(st)
    if pileup == "none" and end > 0 and not removed:
        warnings.append("pileup='none': no DIGI step had pileup to remove.")
    return out, warnings


def _rewrite_chain(
    steps: List[Dict[str, Any]],
    prefix: str,
    events_per_job: int,
    eventcontent_overrides: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Re-point every step's input at the previous step's output.

    Returns (cfgs, warnings). The first step keeps whatever fragment it needs
    and gets no --filein; every later step reads the file its predecessor
    writes, by bare relative name, because that is what resolves in a condor
    job's scratch directory (PoolSource does not chdir the way
    ExternalLHEProducer's helper does).
    """
    cfgs: List[Dict[str, Any]] = []
    warnings: List[str] = []
    previous_out: Optional[str] = None

    for idx, step in enumerate(steps):
        flags = dict(step.get("flags") or {})
        # MCMChainTool exposes parsed values at the top level too; prefer those.
        for key in ("step", "conditions", "beamspot", "era", "eventcontent",
                    "datatier", "geometry", "datamix", "procModifiers",
                    "pileup_input", "scenario"):
            if step.get(key) is not None:
                flags[key] = step[key]

        tier = _short_tier(flags.get("step", ""), idx)
        fileout = f"{prefix}_{tier}.root"
        name = f"{prefix}_{tier}_cfg.py"

        # Output FORMAT is not a campaign condition. McM's NanoAOD step ships
        # --eventcontent NANOEDMAODSIM, which writes an EDM file: 1390 branches
        # named EventAuxiliary, edmTriggerResults_... and no Jet_pt/Muon_pt at
        # all. uproot opens it happily and reports the right event count, so
        # the sample looks fine until an analysis asks for a physics branch.
        # Carrying it verbatim is faithful and useless; say so.
        if (eventcontent_overrides or {}).get(tier):
            was = flags.get("eventcontent")
            flags["eventcontent"] = eventcontent_overrides[tier]
            warnings.append(
                f"Step {idx + 1} ({tier}): eventcontent overridden "
                f"{was!r} -> {flags['eventcontent']!r} as requested."
            )
        elif str(flags.get("eventcontent", "")).upper() == "NANOEDMAODSIM":
            # The flat tree is the default: a private sample is analysed
            # with uproot or RDataFrame, which the EDM file defeats. Both
            # flags change, as in the PPD exercise and mc_prod.sh.
            flags["eventcontent"] = "NANOAODSIM"
            if str(flags.get("datatier", "")).upper() == "NANOEDMAODSIM":
                flags["datatier"] = "NANOAODSIM"
            warnings.append(
                f"Step {idx + 1} ({tier}): the campaign's --eventcontent "
                "NANOEDMAODSIM was replaced by NANOAODSIM, the flat NanoAOD "
                "tree. NANOEDMAODSIM writes an EDM file with no Jet_pt/Muon_pt "
                "branches, which opens cleanly and reports the right event "
                "count, so it fails only when an analysis reads it. To keep "
                "the campaign's format pass "
                f"eventcontent_overrides={{'{tier}': 'NANOEDMAODSIM'}}."
            )

        original_filein = step.get("filein")
        if idx == 0:
            filein = None
            if original_filein:
                warnings.append(
                    f"Step 1 ({tier}) has --filein {original_filein!r}; it is "
                    "dropped, since the chain root is generated from a "
                    "fragment. If this really is not the root, pass the "
                    "missing upstream steps."
                )
        else:
            filein = f"file:{previous_out}"
            if original_filein and original_filein.startswith("dbs:"):
                warnings.append(
                    f"Step {idx + 1} ({tier}) read {original_filein!r} in "
                    "McM; re-pointed at the local "
                    f"{previous_out}. The upstream dataset is NOT downloaded."
                )

        cfg = {
            "index": idx,
            "tier": tier,
            "python_filename": name,
            "fileout": fileout,
            "filein": filein,
            "cmssw_release": step.get("cmssw_release"),
            "scram_arch": step.get("scram_arch"),
            "needs_fragment": bool(step.get("needs_fragment")),
            "fragment_path": step.get("fragment_path"),
            "flags": flags,
            "events": events_per_job if idx == 0 else -1,
        }
        cfgs.append(cfg)
        previous_out = fileout

    return cfgs, warnings


def _build_cmsdriver_command(
    cfg: Dict[str, Any],
    fragment_path: Optional[str] = None,
) -> str:
    """Render one cmsDriver.py invocation. Always --no_exec: condor runs it."""
    parts = ["cmsDriver.py"]

    if cfg["needs_fragment"]:
        parts.append(fragment_path or cfg.get("fragment_path") or "FRAGMENT.py")

    flags = cfg["flags"]
    for key in _FLAG_ORDER:
        if key in flags and flags[key] is not None:
            parts.append(f"--{key} {shlex.quote(str(flags[key]))}")
    # Anything the campaign carried that is not in the canonical order, so a
    # flag we have not seen before is passed through rather than dropped.
    for key in sorted(flags):
        if key in _FLAG_ORDER or key in _DROP_FLAGS or key.startswith("_"):
            continue
        value = flags[key]
        parts.append(f"--{key}" if value is True
                     else f"--{key} {shlex.quote(str(value))}")

    parts.append(f"--python_filename {cfg['python_filename']}")
    parts.append(f"--fileout file:{cfg['fileout']}")
    if cfg["filein"]:
        parts.append(f"--filein {cfg['filein']}")
    parts.append("--no_exec --mc")
    parts.append(f"-n {cfg['events']}")
    return " \\\n  ".join(parts)


def _group_by_release(cfgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Split the chain at release boundaries, preserving order.

    Steps sharing a release can be generated -- and later run -- in one place;
    a release change means a separate area and a separate condor cluster,
    because a job sets up exactly one CMSSW environment.
    """
    groups: List[Dict[str, Any]] = []
    for cfg in cfgs:
        key = (cfg["cmssw_release"], cfg["scram_arch"])
        if groups and (groups[-1]["cmssw_release"],
                       groups[-1]["scram_arch"]) == key:
            groups[-1]["cfgs"].append(cfg)
        else:
            groups.append({"cmssw_release": cfg["cmssw_release"],
                           "scram_arch": cfg["scram_arch"],
                           "cfgs": [cfg]})
    return groups


def _container_for_arch(scram_arch: Optional[str]) -> Optional[str]:
    """el8_amd64_gcc10 -> cmssw-el8. None for a missing or unrecognized arch."""
    if not scram_arch:
        return None
    return _ARCH_CONTAINER.get(scram_arch.split("_", 1)[0])


def _check_gridpack(gridpack: Optional[str], first: Dict[str, Any],
                    base_directory: str, warnings: List[str]) -> Optional[str]:
    """
    Whether the fragment's gridpack can run in the chain's first step.

    The job runs the gridpack's runcmsgrid.sh, which (genproductions
    runcmsgrid_LO.sh, use_gridpack_env=true by default) does
        export SCRAM_ARCH=${scram_arch_version}
        scramv1 project CMSSW ${cmssw_version}
    with the arch and release it was built with, on the job's OS. Seen at LPC
    (2026-12-22): an el9_amd64_gcc11 / CMSSW_13_2_9 gridpack in a cmssw-el8
    job, through run_generic_tarball_cvmfs.sh of CMSSW_12_4_19, made no
    events: "python3: error while loading shared libraries: libcrypt.so.2"
    and exit 102. A newer OS than the job's is the refusal returned; an
    older one, an unknown arch, or no passing GridpackTestEventsTool record
    are warnings appended to `warnings`.
    """
    if not gridpack:
        warnings.append("The fragment's ExternalLHEProducer names no tarball "
                        "that could be read; its OS was not checked.")
        return None
    name = os.path.basename(gridpack)
    arch, job_arch = arch_from_name(gridpack), first.get("scram_arch")
    built, runs = os_generation(arch), os_generation(job_arch)
    if built is None or runs is None:
        warnings.append(f"The OS of the gridpack {name} ({arch or 'not in its name'}) "
                        f"or of the first step ({job_arch}) is unknown: not checked.")
    elif built > runs:
        return (f"the gridpack {name} was built for {arch}, but the chain's first step "
                f"runs {job_arch}; the gridpack sets up its own release for its arch "
                "inside the job, and an EL9 release does not run on EL8 (no events, "
                "libcrypt.so.2 missing).")
    elif built < runs:
        warnings.append(f"The gridpack {name} was built for {arch} and runs in a "
                        f"{job_arch} job: an older OS than the job's. Run the chain's "
                        "test (a few events) before submitting.")
    path = gridpack if os.path.isabs(gridpack) else os.path.join(base_directory, gridpack)
    if os.path.isfile(path):
        rec = latest_test_record(base_directory, path)
        if rec is None or not rec.get("passed") or not same_file(rec, path):
            warnings.append(f"The fragment's gridpack {name} has no passing "
                            "GridpackTestEventsTool record for this file; "
                            "GenFragmentTool would have refused it.")
    return None


def _launch_dir(paths: List[str]) -> str:
    """
    Deepest directory containing every path the script must be able to read.

    cmssw-elN binds only the cwd (plus /cvmfs and friends), so launching from
    anywhere else makes the script itself vanish inside the container --
    reported as "bash: .../make_cfgs.sh: No such file or directory" even
    though the file plainly exists on the host.
    """
    dirs = [p if os.path.isdir(p) else os.path.dirname(p) for p in paths if p]
    return os.path.commonpath(dirs) if len(dirs) > 1 else dirs[0]


def _build_launch_command(script_path: str, launch_dir: str,
                          container: Optional[str]) -> str:
    """The `cd` is load-bearing: see _launch_dir."""
    script = shlex.quote(script_path)
    if container:
        return (f"cd {shlex.quote(launch_dir)} && "
                f"{container} --command-to-run bash {script}")
    return f"cd {shlex.quote(launch_dir)} && bash {script}"


def _build_make_cfgs_script(
    groups: List[Dict[str, Any]],
    fragment_path: Optional[str],
    work_dir: str,
) -> str:
    """
    Emit the script that writes every cfg.

    cmsDriver has to run inside a release area, so this sets one up per
    release group. It is deliberately a script rather than something the tool
    executes itself: it needs a CMS environment (and often an EL8 container)
    that is the caller's to provide.
    """
    lines = [
        "#!/bin/bash",
        "# Generated by heptapod CMSDriverChainTool.",
        "# Writes every cfg with --no_exec; running them is the condor bundle's job.",
        "set -euo pipefail",
        "unset PYTHONPATH",
        f"BASE={shlex.quote(work_dir)}",
        "cd $BASE",
        "source /cvmfs/cms.cern.ch/cmsset_default.sh",
        "",
    ]
    for gi, group in enumerate(groups):
        release = group["cmssw_release"] or "CMSSW_UNKNOWN"
        arch = group["scram_arch"] or "el8_amd64_gcc10"
        lines += [
            f"# ---------- release group {gi + 1}: {release} / {arch} ----------",
            "cd $BASE",
            f"export SCRAM_ARCH={arch}",
            f"if [ ! -d {release} ]; then cmsrel {release}; fi",
        ]
        needs_fragment = any(c["needs_fragment"] for c in group["cfgs"])
        if needs_fragment and fragment_path:
            frag = os.path.basename(fragment_path)
            lines += [
                f"mkdir -p {release}/src/Configuration/GenProduction/python",
                f"cp {shlex.quote(fragment_path)} "
                f"{release}/src/Configuration/GenProduction/python/",
            ]
        lines += [
            f"cd {release}/src",
            "eval `scram runtime -sh`",
        ]
        if needs_fragment and fragment_path:
            lines.append("scram b -j 4")
        lines.append("")
        for cfg in group["cfgs"]:
            frag_arg = None
            if cfg["needs_fragment"] and fragment_path:
                frag_arg = ("Configuration/GenProduction/python/"
                            + os.path.basename(fragment_path))
            lines.append(f"# step {cfg['index'] + 1}: {cfg['tier']}")
            lines.append(_build_cmsdriver_command(cfg, frag_arg))
            lines.append("")
    lines.append('echo "=== cfgs written ==="')
    return "\n".join(lines)


# ====================================================================== #
# =============================== Tool ================================= #
# ====================================================================== #

# ---- background runs: start detached, then report on later calls -----------
# The run outlives the tool call (its own session), writes its exit code to
# <stem>.rc when it ends, and its pid and host to <stem>.pid when it starts.
# A later call with the same arguments reads those instead of starting a
# second run. The host matters where a login alias spreads users over
# several nodes sharing one filesystem (cmslpc-el8, lxplus): a pid means
# nothing on another node, so a run started elsewhere is reported as such.

def _bg_paths(stem: str) -> Dict[str, str]:
    return {"pid": stem + ".pid", "rc": stem + ".rc", "log": stem + ".log",
            "sig": stem + ".sig"}


def _bg_signature(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _bg_state(stem: str) -> Dict[str, Any]:
    """'none' (never started here), 'running', 'finished' (with returncode),
    'elsewhere' (started on another host, not finished) or 'lost'."""
    p = _bg_paths(stem)
    if not os.path.exists(p["pid"]):
        return {"state": "none"}
    try:
        sig = open(p["sig"]).read().strip()
    except OSError:
        sig = None
    try:
        fields = open(p["pid"]).read().split()
        pid, host = int(fields[0]), (fields[1] if len(fields) > 1 else None)
    except (OSError, ValueError, IndexError):
        return {"state": "lost", "reason": f"unreadable {p['pid']}"}
    if os.path.exists(p["rc"]):
        try:
            rc = int(open(p["rc"]).read().strip())
        except (OSError, ValueError):
            rc = None
        return {"state": "finished", "pid": pid, "returncode": rc, "sig": sig}
    if host and host != socket.gethostname():
        return {"state": "elsewhere", "pid": pid, "host": host, "sig": sig}
    if has_exited(pid):
        if os.path.exists(p["rc"]):         # it wrote its code as it ended
            return _bg_state(stem)
        return {"state": "lost", "pid": pid, "sig": sig,
                "reason": "the process is gone and left no exit code (killed, or the node rebooted)"}
    return {"state": "running", "pid": pid, "sig": sig}


def _bg_start(command: str, cwd: str, stem: str, sig: str) -> int:
    p = _bg_paths(stem)
    with open(p["sig"], "w") as fh:
        fh.write(sig)
    for k in ("rc",):
        if os.path.exists(p[k]):
            os.remove(p[k])
    wrapped = f"{command}; echo $? > {shlex.quote(p['rc'])}"
    with open(p["log"], "w") as log:
        proc = subprocess.Popen(["bash", "-c", wrapped], cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    with open(p["pid"], "w") as fh:
        fh.write(f"{proc.pid} {socket.gethostname()}\n")
    return proc.pid


def _cfgs_not_from_run(stem: str, paths: List[str], st: Dict[str, Any]) -> List[str]:
    """The cfgs on disk changed after the recorded finished run ended (.rc
    is written as it ends): something else wrote them, so neither that run's
    settings nor its signature describe them. Seen at LPC (2026-12-24): a
    background run with pileup='none' finished at 00:01; at 04:25 another
    run, not through the background path, replaced its cfgs with premix ones
    and left .sig and .rc as they were. A later call with the no-pileup
    script, byte for byte the first run's, matched the signature and
    reported the premix cfgs as written by it, so replace_cfgs=True ran
    nothing. (cfgs older than the run are left from an earlier one after a
    failure, which the failure report already covers.)"""
    if st.get("state") != "finished":
        return []
    try:
        end = os.path.getmtime(_bg_paths(stem)["rc"])
    except OSError:
        return []
    return [x for x in paths if os.path.isfile(x) and os.path.getmtime(x) > end + 2.0]


def _write_if_changed(path: str, text: str) -> None:
    """Write a script only when its text changes: a background run may be
    executing it, and bash reads a script as it goes, so truncating it under a
    running build could end that build early."""
    try:
        with open(path) as fh:
            if fh.read() == text:
                return
    except OSError:
        pass
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, 0o755)


def _write_settings(path: str, settings: Dict[str, Any]) -> None:
    """The settings a cfg run was started with, for the next call to compare."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(settings, fh, indent=1)
    os.replace(tmp, path)


def _bg_tail(stem: str, n: int = 15) -> str:
    try:
        with open(_bg_paths(stem)["log"], errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


class CMSDriverChainTool(BaseTool):
    """
    Turn a resolved production chain into runnable cmsDriver commands, with
    every step's input re-pointed at the previous step's output.

    Consumes `MCMChainTool` output directly (pass its `steps` list, or the
    JSON it returned), and produces cfg specifications that feed
    `CMSSWJobSubmitTool`: `job_submit` gives its `steps` and `output_files`,
    the whole chain in one job, each step in its own release.

    What it handles that hand-written shell keeps getting wrong:

      * **Re-pointing `--filein`.** McM's values name files that exist only in
        McM's validation job (`file:<PREPID>.root`) or datasets in DBS. Each
        becomes the previous step's local output; a `dbs:` input that is being
        replaced is reported, since that upstream dataset is not downloaded.
      * **Release boundaries.** The chain is split wherever the release or arch
        changes, because one CMSSW area sets up one environment. The groups
        still run in one job (CMSSWJobSubmitTool's steps, each in a subshell):
        a cluster per group would start with an empty scratch dir and nothing
        to read.
      * **Settings that make a different sample.** pileup has no default and
        is required to run. Cfgs already in work_dir that were made with
        other settings (pileup, fragment, final_tier, events, chain) are not
        replaced unless replace_cfgs=True; <script>.settings.json records them.
      * **Campaign conditions carried verbatim.** Conditions, beamspot, era,
        eventcontent, datatier, geometry, datamix, procModifiers and
        pileup_input are passed through unmodified -- retyping them by hand is
        how a "same conditions as X" sample quietly stops matching X.
      * **`--no_exec` always**, since running is the condor bundle's job, and
        McM's own `-n`/`--number_out` are dropped in favour of your event count.

      * **A gridpack the jobs can run.** ExternalLHEProducer runs the
        gridpack's runcmsgrid.sh inside the job, and that sets up the
        gridpack's own release under the gridpack's SCRAM_ARCH. A gridpack
        built for a newer OS than the chain's (el9 in an el8 job) fails there:
        refused (allow_gridpack_arch_mismatch=True to override).

    Input:
        chain_file: the file MCMChainTool wrote (its `chain_file`). Preferred.
        steps: instead, the `steps` list from MCMChainTool (or the whole JSON).
        prefix: name stem for the generated cfgs and files, e.g. MySignal.
        fragment_path: GEN fragment for the root step. For an unfiltered
            reproduction this is your edited fragment, not McM's.
        events: events for the root step; later steps use -1 (all input).

    Output: JSON with per-step cfg specs, release groups, the generated
    script's path, a ready-to-run `command` (cd to a directory the container
    can see, then cmssw-elN --command-to-run bash <script>), and warnings.
    The tool never runs the script itself.
    """

    # ======================== Runtime fields ======================== #
    chain_file: Optional[str] = RuntimeField(
        default=None,
        description="The chain file MCMChainTool wrote (its `chain_file`, "
        "e.g. chains/<prepid>.json), relative to base_directory. Use this "
        "rather than copying the steps.",
    )
    steps: Optional[Any] = RuntimeField(
        default=None,
        description="Instead of chain_file: MCMChainTool's `steps` list, or "
        "its full JSON output.",
    )
    prefix: str = RuntimeField(
        default="chain",
        description="Name stem for generated cfgs and output files.",
    )
    fragment_path: Optional[str] = RuntimeField(
        default=None,
        description="GEN fragment for the root step. For a reproduction "
        "without the central sample's filters, this is your edited copy.",
    )
    eventcontent_overrides: Optional[Dict[str, str]] = RuntimeField(
        default=None,
        description="Per-tier --eventcontent overrides. A campaign's "
        "NANOEDMAODSIM (an EDM file with no physics branches) is replaced by "
        "the flat NANOAODSIM by default; pass {'NanoAOD': 'NANOEDMAODSIM'} to "
        "keep it. Output FORMAT is the one cmsDriver setting you usually "
        "should NOT inherit; conditions still are.",
    )
    events: int = RuntimeField(
        default=100,
        description="Events for the root step. Later steps read all input.",
    )
    work_dir: Optional[str] = RuntimeField(
        default=None,
        description="Directory the generated script sets up releases in. "
        "Defaults to base_directory.",
    )
    script_name: str = RuntimeField(
        default="make_cfgs.sh",
        description="Filename for the generated cfg-writing script.",
    )
    final_tier: str = RuntimeField(
        default="NANOAOD",
        description="Stop the chain at this tier: GEN (generator only, no "
        "detector simulation: filter efficiency and cross section in minutes), "
        "GEN-SIM, AOD, MINIAOD or NANOAOD (the whole chain).",
    )
    run: bool = RuntimeField(
        default=False,
        description="Run the cfg-writing command here and wait (release "
        "setup and cmsDriver for every step: minutes). Default only writes it.",
    )
    background: bool = RuntimeField(
        default=False,
        description="Run it detached and return at once; call again with the "
        "same arguments to see 'running' or 'finished' with the cfgs checked "
        "('elsewhere' when it was started on another node).",
    )
    rerun: bool = RuntimeField(
        default=False,
        description="With background=True: run again a chain whose earlier run "
        "here ended (finished, failed or lost), after fixing what made it fail. "
        "Without it that run is only reported. Never needed to follow a live run.",
    )
    allow_gridpack_arch_mismatch: bool = RuntimeField(
        default=False,
        description="Use the fragment's gridpack even though it was built for "
        "a newer OS than the chain's first step runs on.",
    )
    pileup: Optional[str] = RuntimeField(
        default=None,
        description="Required with run or background: 'premix' keeps the "
        "campaign's premixed pileup, as the official samples have; 'none' "
        "drops it from the DIGI step (faster, no grid proxy, not comparable to "
        "data where pileup matters). Pass it on every call, also when only "
        "following or re-running a chain.",
    )
    replace_cfgs: bool = RuntimeField(
        default=False,
        description="With run or background: write the cfgs although work_dir "
        "holds cfgs made with other settings (pileup, fragment, final_tier, "
        "events, chain), or cfgs changed after the recorded run ended. Only "
        "when replacing them is the point.",
    )
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _read_chain_file(self):
        """(steps, error): the steps of the file MCMChainTool wrote."""
        base = os.path.realpath(self.base_directory)
        path = os.path.realpath(os.path.join(base, self.chain_file))
        if not path.startswith(base + os.sep):
            return None, f"chain_file {self.chain_file!r} is outside base_directory."
        try:
            with open(path) as fh:
                data = json.load(fh)
        except OSError as e:
            return None, f"cannot read chain_file {self.chain_file!r}: {e.strerror}."
        except ValueError as e:
            return None, f"chain_file {self.chain_file!r} is not JSON: {e}."
        if not (isinstance(data, dict) and str(data.get("schema", "")).startswith("mcm-chain")
                and data.get("status") == "ok" and isinstance(data.get("steps"), list)):
            return None, (f"chain_file {self.chain_file!r} is not a successful "
                          "MCMChainTool result.")
        return data["steps"], None

    def _run(self) -> str:
        if self.chain_file and self.steps:
            return self.format_error(
                error="Conflicting inputs",
                reason="give chain_file or steps, not both.",
                suggestion="Pass only chain_file, the file MCMChainTool wrote.")
        if self.chain_file:
            raw, problem = self._read_chain_file()
            if problem:
                return self.format_error(
                    error="Bad chain_file", reason=problem,
                    suggestion="Pass the chain_file MCMChainTool returned.")
        else:
            raw = self.steps
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as e:
                return self.format_error(
                    error="steps is not valid JSON", reason=str(e),
                    suggestion="Pass chain_file=<the chain_file MCMChainTool "
                               "returned> instead of copying the steps.")
        if isinstance(raw, dict):
            raw = raw.get("steps")
        if not raw or not isinstance(raw, list):
            return self.format_error(
                error="Missing required input",
                reason="chain_file (or steps) must be given: MCMChainTool's result.",
                suggestion="Run MCMChainTool first and pass its chain_file.",
            )

        work_dir = self.work_dir or self.base_directory
        if not os.path.isabs(work_dir):
            work_dir = os.path.join(self.base_directory, work_dir)
        work_dir = os.path.abspath(work_dir)

        # The script cd's into work_dir before copying the fragment, so a
        # relative fragment path (which is what the sandbox hands us since
        # 3.15) must be anchored to base_directory here, not left for bash.
        fragment_path = self.fragment_path
        if fragment_path and not os.path.isabs(fragment_path):
            fragment_path = os.path.join(self.base_directory, fragment_path)
        if fragment_path:
            fragment_path = os.path.abspath(fragment_path)

        if self.final_tier not in FINAL_TIERS:
            return self.format_error(
                error="Unknown final_tier",
                reason=f"{self.final_tier!r}; one of {', '.join(FINAL_TIERS)}.")
        pileup = self.pileup
        pileup_warning = None
        if pileup is None:
            # Seen at LPC (2026-12-24): an agent rebuilding the cfgs of a
            # no-pileup chain left pileup out, and the default (premix) put
            # the campaign's pileup back into the cfgs the production then ran.
            why = ("pileup was not given: 'premix' keeps the campaign's premixed "
                   "pileup, 'none' drops it. There is no default, because the two "
                   "make different samples.")
            if self.run or self.background:
                return self.format_error(
                    error="pileup not given", reason=why,
                    context="Nothing was written.",
                    suggestion="Pass pileup='none' or pileup='premix', as the task says.")
            pileup = "premix"
            pileup_warning = why + " The script written keeps the premix."
        if pileup not in ("premix", "none"):
            return self.format_error(
                error="Unknown pileup",
                reason=f"{pileup!r}; 'premix' or 'none'.")
        chain_sig = _bg_signature(json.dumps(raw, sort_keys=True, default=str))
        raw, trim_warnings = _trim_chain(raw, self.final_tier, pileup)
        if pileup_warning:
            trim_warnings.insert(0, pileup_warning)
        cfgs, warnings = _rewrite_chain(raw, self.prefix, self.events,
                                        self.eventcontent_overrides)
        warnings = trim_warnings + warnings
        groups = _group_by_release(cfgs)

        root = next((c for c in cfgs if c["needs_fragment"]), None)
        if root is not None and not fragment_path:
            # The command then names the chain's own fragment, McM's file name
            # (Configuration/GenProduction/python/<prepid>-fragment.py), which
            # is not in the release area: cmsDriver stops on it. Seen at LPC:
            # the agent read that error as a problem with the hyphens.
            named = root.get("fragment_path") or "FRAGMENT.py"
            why = (f"The root step ({root['tier']}) needs a generator fragment, and "
                   "fragment_path was not given, so its cmsDriver command would "
                   f"name {named}: the chain's fragment from McM, which this tool "
                   "does not fetch or copy, so cmsDriver cannot load it.")
            fix = ("Pass fragment_path=<the file GenFragmentTool wrote> (its "
                   "output_path), with the same other arguments. To reproduce "
                   "the official sample, GenFragmentTool(mcm_prepid=...) fetches "
                   "McM's fragment; an unfiltered reproduction then means removing "
                   "its ProductionFilterSequence filters, not just its cuts.")
            if self.run or self.background:
                return self.format_error(
                    error="No fragment for the root step",
                    reason=why, context="Nothing was written.", suggestion=fix)
            warnings.append(why + " " + fix)

        missing_release = [c["tier"] for c in cfgs if not c["cmssw_release"]]
        if missing_release:
            warnings.append(
                f"No CMSSW release resolved for: {', '.join(missing_release)}. "
                "The generated script will not set up a usable area for those."
            )

        if fragment_path and not os.path.isfile(fragment_path):
            warnings.append(
                f"fragment_path {fragment_path} does not exist; the script's "
                "cp of it will fail."
            )
        elif fragment_path and cfgs and cfgs[0]["needs_fragment"]:
            # A gridpack fragment needs a chain whose first step is LHE, and a
            # fragment without one must not get an LHE step: cmsDriver or
            # cmsRun would fail later, inside the container, without saying why.
            fragment_text = open(fragment_path, errors="replace").read()
            reads_lhe = fragment_reads_lhe(fragment_text)
            first = str(cfgs[0]["flags"].get("step") or "")
            if reads_lhe != ("LHE" in first.split(",")):
                return self.format_error(
                    error="Fragment and chain do not match",
                    reason=(f"the fragment {'reads a gridpack (ExternalLHEProducer)' if reads_lhe else 'has no ExternalLHEProducer'}"
                            f" but the chain's first step is --step {first}"),
                    suggestion=("Use a chain of the other type: MCMChainTool(run_period=..., "
                                "fragment_path=...) picks it from the fragment."),
                )
            if reads_lhe:
                problem = _check_gridpack(gridpack_in_fragment(fragment_text),
                                          cfgs[0], self.base_directory, warnings)
                if problem and not self.allow_gridpack_arch_mismatch:
                    return self.format_error(
                        error="Gridpack will not run in this chain",
                        reason=problem, context="Nothing was written.",
                        suggestion=("Rebuild the gridpack with GridpackBuildTool("
                                    "run_period=<this chain's period>, rebuild=True), "
                                    "leaving scram_arch out: it builds with "
                                    "genproductions' own arch for "
                                    f"EL{os_generation(cfgs[0]['scram_arch'])}, not "
                                    f"necessarily {cfgs[0]['scram_arch']}. Test it "
                                    "and remake the fragment; allow_gridpack_arch_mismatch"
                                    "=True only if you know it runs."))
                if problem:
                    warnings.insert(0, f"allow_gridpack_arch_mismatch=True: {problem}")

        script_path = os.path.join(work_dir, self.script_name)
        script_text = _build_make_cfgs_script(groups, fragment_path, work_dir)

        # The script runs every release group in one shell, so it gets one
        # container. Groups needing different OSes cannot share it.
        containers = {_container_for_arch(g["scram_arch"]) for g in groups}
        containers.discard(None)
        container = None
        if len(containers) == 1:
            container = containers.pop()
        elif len(containers) > 1:
            container = _container_for_arch(groups[0]["scram_arch"])
            warnings.append(
                "Release groups need different OS containers "
                f"({', '.join(sorted(containers))}), but make_cfgs.sh runs "
                f"them all in one shell. The command uses {container}; split "
                "the script at the group boundary and run each part in its "
                "own container."
            )
        elif groups:
            warnings.append(
                "No cmssw-elN container matches the chain's SCRAM_ARCH; the "
                "command runs the script on the host directly."
            )

        launch_dir = _launch_dir(
            [work_dir] + ([fragment_path] if fragment_path else []))
        # Off PATH (no cmsset_default.sh in the server's environment) the
        # bare name fails as "No such file or directory": call it by path.
        container_cmd = container_command(container) if container else None
        if container and container_cmd is None and (self.run or self.background):
            return self.format_error(
                error="Container wrapper not found",
                reason=f"{container} is neither on PATH nor in {CMS_COMMON}.",
                suggestion="Run on a host with /cvmfs/cms.cern.ch mounted (an "
                           "LPC or lxplus login node).",
            )
        if container and container_cmd is None:
            warnings.append(
                f"{container} is neither on PATH nor in {CMS_COMMON} on this "
                "host, so the command will not run here.")
        command = _build_launch_command(script_path, launch_dir,
                                        container_cmd or container)
        if launch_dir != work_dir:
            warnings.append(
                f"The fragment is outside work_dir, so the container is "
                f"launched from {launch_dir}, their common ancestor. Only the "
                "cwd is bind-mounted; launching from work_dir alone would "
                "hide the fragment."
            )

        # --- a background run: refuse to disturb one in progress ----------
        # Before anything is written: bash reads a script as it runs, so
        # rewriting make_cfgs.sh under a running one changes what it does.
        # Seen at LPC: a refused call rewrote it, and the run then in
        # progress wrote only the GS cfg of five. Checked in every mode: a
        # later call without background=True (only writing the script) also
        # rewrote it under a running one, which died after two cfgs of five
        # with "ded: command not found", a fragment of the new script.
        stem = os.path.join(work_dir, os.path.splitext(self.script_name)[0])
        sig = _bg_signature(script_text + command)
        st = _bg_state(stem)
        live = st["state"] in ("running", "elsewhere")
        if live and self.run and not self.background:
            where = f" on {st['host']}" if st["state"] == "elsewhere" else ""
            return self.format_error(
                error="A cfg run is in progress",
                reason=f"pid {st['pid']}{where} is writing cfgs in this work_dir; "
                       "run=True would start a second one beside it.",
                context="Nothing was written.",
                suggestion="Follow it with background=True and the arguments it was "
                           "started with.")
        if live and st.get("sig") not in (None, sig):
            where = f" on {st['host']}" if st["state"] == "elsewhere" else ""
            return self.format_error(
                error="Another cfg run is in progress",
                reason=f"pid {st['pid']}{where} is writing cfgs for a different chain "
                       "in this work_dir.",
                context="Nothing was written.",
                suggestion=f"Wait for it, or stop it (kill {st['pid']}{where}) first; if "
                           f"it is already gone, remove {_bg_paths(stem)['pid']}.")

        # --- cfgs already here, made with other settings ------------------
        # Seen at LPC (2026-12-24): an agent re-ran the chain without
        # pileup='none' and with another copy of the fragment, and the
        # production then ran on the new premix cfgs that replaced the
        # no-pileup ones it had tested. Checked before anything is written.
        expected = [os.path.join(work_dir, g["cmssw_release"], "src", c["python_filename"])
                    for g in groups for c in g["cfgs"]]
        settings = {
            "chain": chain_sig, "pileup": pileup, "final_tier": self.final_tier,
            "events": self.events, "prefix": self.prefix,
            "fragment_path": fragment_path,
            "fragment": (_bg_signature(open(fragment_path, errors="replace").read())
                         if fragment_path and os.path.isfile(fragment_path) else None),
            "eventcontent_overrides": self.eventcontent_overrides or None,
        }
        settings_path = stem + ".settings.json"
        existing = [x for x in expected if os.path.isfile(x)]
        # cfgs changed after the recorded run ended: neither its settings
        # nor its signature describe them.
        not_from_run = _cfgs_not_from_run(stem, existing, st)
        if (self.run or self.background) and existing and not self.replace_cfgs:
            try:
                with open(settings_path) as fh:
                    old = json.load(fh)
            except (OSError, ValueError):
                old = None
            if old is not None:
                changed = [k for k in settings if old.get(k) != settings[k]]
            else:
                # Runs before the settings were recorded: only the signature.
                changed = ([] if st.get("sig") in (None, sig) else ["(not recorded)"])
            if not_from_run and not changed:
                changed = ["(rewritten)"]
            if changed:
                show = {"chain": "the chain (MCMChainTool's steps)",
                        "fragment": "the fragment's content",
                        "(rewritten)": (
                            f"{', '.join(os.path.basename(x) for x in not_from_run)} "
                            "changed after the recorded run ended (the command run "
                            "by hand, or a call of an earlier version), so what made "
                            "them is not known")}
                diffs = []
                for k in changed:
                    if k in ("chain", "fragment", "(not recorded)", "(rewritten)"):
                        diffs.append(show.get(k, "the arguments (earlier run, settings "
                                                 "not recorded)"))
                    else:
                        diffs.append(f"{k}: {old.get(k)!r} -> {settings[k]!r}")
                return self.format_error(
                    error="cfgs made with other settings are here",
                    reason=(f"{len(existing)} cfg(s) in {work_dir} were written with "
                            "other settings than this call's: " + "; ".join(diffs)
                            + ". Running would replace them."),
                    context="Nothing was written.",
                    suggestion=("If this call's settings are the ones the task asks "
                                "for, and the old cfgs are wrong, pass replace_cfgs=True. "
                                "Otherwise call with the settings the cfgs were made "
                                "with. Any job directory written from the old cfgs "
                                "must be written again."))

        os.makedirs(work_dir, exist_ok=True)
        _write_if_changed(script_path, script_text)

        result: Dict[str, Any] = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "script": script_path,
            "launch_dir": launch_dir,
            "container": container,
            "command": command,
            "executed": False,
            "n_steps": len(cfgs),
            "release_groups": [
                {
                    "cmssw_release": g["cmssw_release"],
                    "scram_arch": g["scram_arch"],
                    "cfgs": [c["python_filename"] for c in g["cfgs"]],
                    "final_output": g["cfgs"][-1]["fileout"],
                }
                for g in groups
            ],
            "cfgs": [
                {k: c[k] for k in ("index", "tier", "python_filename",
                                   "filein", "fileout", "cmssw_release",
                                   "scram_arch", "needs_fragment", "events")}
                for c in cfgs
            ],
            "next_step": (
                "Run `command` exactly as given (shell=True); the cd matters, "
                "because the container binds only the cwd (or call with "
                "background=True). The cfgs land in <work_dir>/<release>/src/. "
                "Then run the WHOLE chain in ONE job: CMSSWJobSubmitTool with "
                "job_submit's steps and output_files, first as a test "
                "(test_events=10, submit=True), followed with "
                "CondorJobStatusTool(job_dir=<job_dir>/test) until it succeeded "
                "and the output file is there; then the production, with the "
                "same steps and no test_events. Not one cluster per release "
                "group: a job starts in an empty scratch dir, so a later "
                "group's cluster has nothing to read."
            ),
        }
        # The chain as CMSSWJobSubmitTool's steps: every release group in one
        # job, each step reading the one before it from the worker's scratch.
        submit_steps: List[Dict[str, str]] = []
        for g in groups:
            for c in g["cfgs"]:
                path = os.path.join(work_dir, g["cmssw_release"], "src", c["python_filename"])
                rel = os.path.relpath(path, self.base_directory)
                step = {"cfg": path if rel.startswith("..") else rel,
                        "cmssw_release": g["cmssw_release"], "scram_arch": g["scram_arch"]}
                filein = str(c.get("filein") or "")
                if submit_steps and filein.startswith("file:"):
                    step["input"] = filein[len("file:"):]
                submit_steps.append(step)
        if submit_steps:
            last_out = str(cfgs[-1].get("fileout") or "")
            result["job_submit"] = {
                "steps": submit_steps,
                "output_files": [last_out[len("file:"):] if last_out.startswith("file:")
                                 else last_out] if last_out else [],
            }
            oses = {os_generation(g["scram_arch"]) for g in groups}
            if len(oses) > 1:
                warnings.append(
                    "The release groups need different OSes "
                    f"(EL{', EL'.join(str(o) for o in sorted(oses, key=str))}), and one "
                    "job runs in one container: CMSSWJobSubmitTool refuses "
                    "job_submit's steps as they are. Such a chain needs one cluster "
                    "per OS with the intermediate file staged out (output_eos_dir) and "
                    "read back, which no tool here does yet.")

        if self.run or self.background:
            # A failure is reported once before rerun=True may start the chain
            # again: an agent that keeps rerun=True in "the same arguments"
            # would otherwise restart a failing run each time it ended
            # without ever seeing why.
            seen_marker = stem + ".failure_reported"
            ended_failed = (st["state"] == "finished" and st.get("sig") == sig and (
                st.get("returncode") not in (0, None)
                or any(not os.path.isfile(x) for x in expected)))

            def _report(returncode):
                missing = [os.path.relpath(x, work_dir) for x in expected if not os.path.isfile(x)]
                result.update(executed=True, returncode=returncode, log=_bg_paths(stem)["log"],
                              cfgs_written=len(expected) - len(missing))
                if missing:
                    result["cfgs_missing"] = missing
                if pileup == "none":
                    # The cfgs themselves, not the flags: a no-pileup chain
                    # whose DR cfg still mixes premix reads the premix library
                    # over xrootd in every job and is not what was asked for.
                    mixed = []
                    for x in expected:
                        try:
                            with open(x, errors="replace") as fh:
                                if re.search(r"\bmixData\b|premix_stage2", fh.read()):
                                    mixed.append(os.path.relpath(x, work_dir))
                        except OSError:
                            pass
                    if mixed:
                        result["cfgs_with_premix"] = mixed
                        warnings.append(
                            f"pileup='none', but {', '.join(mixed)} mix premix pileup "
                            "(mixData or premix_stage2): these are not no-pileup cfgs. "
                            "Do not submit them; call again with replace_cfgs=True "
                            "and rerun=True.")
                if returncode not in (0, None) or missing:
                    if self.background:
                        with open(seen_marker, "w") as fh:
                            fh.write(sig + "\n")
                    result["log_tail"] = _bg_tail(stem, 25)
                    warnings.append(
                        "cfg writing failed: see log_tail and the log. Fix the cause, "
                        "then call again with the same arguments and rerun=True "
                        "(with background=True) to run it again.")

            if self.background:
                if st["state"] == "elsewhere":
                    result.update(run_state="elsewhere", pid=st["pid"], host=st["host"],
                                  log_tail=_bg_tail(stem))
                    warnings.append(f"Started on {st['host']} and not finished: call again "
                                    "there. If it was killed, remove "
                                    f"{_bg_paths(stem)['pid']}.")
                elif st["state"] == "running":
                    result.update(run_state="running", pid=st["pid"], log_tail=_bg_tail(stem))
                elif st["state"] == "finished" and st.get("sig") == sig and not (
                        not_from_run) and not (
                        self.rerun and ended_failed and os.path.exists(seen_marker)):
                    result["run_state"] = "finished"
                    _report(st["returncode"])
                    if self.rerun and not ended_failed:
                        warnings.append("rerun=True had nothing to do: this run "
                                        "succeeded. Drop rerun.")
                elif st["state"] == "lost" and st.get("sig") == sig and not self.rerun:
                    result.update(run_state="lost", log_tail=_bg_tail(stem))
                    warnings.append(f"{st['reason']}. Call again with rerun=True to "
                                    "run it again.")
                else:
                    if not_from_run:
                        warnings.append(
                            "The cfgs here were not written by the recorded run ("
                            + ", ".join(os.path.basename(x) for x in not_from_run)
                            + " changed after it ended): running the chain again.")
                    elif st["state"] in ("finished", "lost") and st.get("sig") == sig:
                        warnings.append("rerun=True: running the chain again; the "
                                        "earlier run's log is replaced.")
                    if os.path.exists(seen_marker):
                        os.remove(seen_marker)
                    _write_settings(settings_path, settings)
                    result.update(run_state="started", pid=_bg_start(command, launch_dir, stem, sig))
            else:
                _write_settings(settings_path, settings)
                # Recorded as a background run is, so the next call's state
                # (and its signature) describes these cfgs, not an older run's.
                p = _bg_paths(stem)
                with open(p["sig"], "w") as fh:
                    fh.write(sig)
                if os.path.exists(p["rc"]):
                    os.remove(p["rc"])
                with open(p["pid"], "w") as fh:
                    fh.write(f"{os.getpid()} {socket.gethostname()}\n")
                with open(p["log"], "w") as log:
                    try:
                        done = subprocess.run(command, shell=True, cwd=launch_dir, stdout=log,
                                              stderr=subprocess.STDOUT, timeout=2 * 3600)
                        rc = done.returncode
                    except subprocess.TimeoutExpired:
                        rc = None
                        warnings.append("cfg writing exceeded 2 h and was stopped.")
                with open(p["rc"], "w") as fh:
                    fh.write(f"{-1 if rc is None else rc}\n")
                _report(rc)
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)
