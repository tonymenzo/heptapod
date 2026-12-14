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
from typing import Any, Dict, List, Optional, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.central_production.mcm_chain import fragment_reads_lhe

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
    for key in ("NANO", "PAT", "RECO", "DIGI", "SIM", "GEN", "LHE"):
        if key in parts:
            return _TIER_HINT[key]
    return f"step{index + 1}"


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
            warnings.append(
                f"Step {idx + 1} ({tier}) uses --eventcontent NANOEDMAODSIM, "
                "carried verbatim from the campaign. That writes an EDM file, "
                "NOT the flat NanoAOD tree: it has no Jet_pt/Muon_pt branches, "
                "yet opens cleanly and reports the correct event count, so the "
                "failure only shows up when an analysis reads it. For an "
                "analysable ntuple pass "
                f"eventcontent_overrides={{'{tier}': 'NANOAODSIM'}}."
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

class CMSDriverChainTool(BaseTool):
    """
    Turn a resolved production chain into runnable cmsDriver commands, with
    every step's input re-pointed at the previous step's output.

    Consumes `MCMChainTool` output directly (pass its `steps` list, or the
    JSON it returned), and produces cfg specifications that feed
    `CMSSWJobSubmitTool` -- one condor cluster per release group.

    What it handles that hand-written shell keeps getting wrong:

      * **Re-pointing `--filein`.** McM's values name files that exist only in
        McM's validation job (`file:<PREPID>.root`) or datasets in DBS. Each
        becomes the previous step's local output; a `dbs:` input that is being
        replaced is reported, since that upstream dataset is not downloaded.
      * **Release boundaries.** The chain is split wherever the release or arch
        changes, because one job sets up one CMSSW environment. Each group is
        a separate cluster.
      * **Campaign conditions carried verbatim.** Conditions, beamspot, era,
        eventcontent, datatier, geometry, datamix, procModifiers and
        pileup_input are passed through unmodified -- retyping them by hand is
        how a "same conditions as X" sample quietly stops matching X.
      * **`--no_exec` always**, since running is the condor bundle's job, and
        McM's own `-n`/`--number_out` are dropped in favour of your event count.

    Input:
        steps: the `steps` list from MCMChainTool (or the whole JSON).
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
    steps: Optional[Any] = RuntimeField(
        default=None,
        description="MCMChainTool's `steps` list, or its full JSON output.",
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
        description="Per-tier --eventcontent overrides, e.g. "
        "{'NanoAOD': 'NANOAODSIM'} to get a flat analysable tree instead of "
        "the campaign's NANOEDMAODSIM. Output FORMAT is the one cmsDriver "
        "setting you usually should NOT inherit; conditions still are.",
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
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        raw = self.steps
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as e:
                return self.format_error(
                    error="steps is not valid JSON", reason=str(e))
        if isinstance(raw, dict):
            raw = raw.get("steps")
        if not raw or not isinstance(raw, list):
            return self.format_error(
                error="Missing required input",
                reason="steps must be MCMChainTool's steps list (or its JSON).",
                suggestion="Run MCMChainTool on the dataset first.",
            )

        work_dir = self.work_dir or self.base_directory
        if not os.path.isabs(work_dir):
            work_dir = os.path.join(self.base_directory, work_dir)
        work_dir = os.path.abspath(work_dir)
        os.makedirs(work_dir, exist_ok=True)

        # The script cd's into work_dir before copying the fragment, so a
        # relative fragment path (which is what the sandbox hands us since
        # 3.15) must be anchored to base_directory here, not left for bash.
        fragment_path = self.fragment_path
        if fragment_path and not os.path.isabs(fragment_path):
            fragment_path = os.path.join(self.base_directory, fragment_path)
        if fragment_path:
            fragment_path = os.path.abspath(fragment_path)

        cfgs, warnings = _rewrite_chain(raw, self.prefix, self.events,
                                        self.eventcontent_overrides)
        groups = _group_by_release(cfgs)

        if any(c["needs_fragment"] for c in cfgs) and not fragment_path:
            warnings.append(
                "The root step needs a fragment but fragment_path was not "
                "given; the generated command has a FRAGMENT.py placeholder. "
                "Fetch McM's with get_fragment and edit it -- an unfiltered "
                "reproduction means removing its ProductionFilterSequence "
                "filters, not just its cuts."
            )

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
            reads_lhe = fragment_reads_lhe(open(fragment_path, errors="replace").read())
            first = str(cfgs[0]["flags"].get("step") or "")
            if reads_lhe != ("LHE" in first.split(",")):
                return self.format_error(
                    error="Fragment and chain do not match",
                    reason=(f"the fragment {'reads a gridpack (ExternalLHEProducer)' if reads_lhe else 'has no ExternalLHEProducer'}"
                            f" but the chain's first step is --step {first}"),
                    suggestion=("Use a chain of the other type: MCMChainTool(run_period=..., "
                                "fragment_path=...) picks it from the fragment."),
                )

        script_path = os.path.join(work_dir, self.script_name)
        with open(script_path, "w") as fh:
            fh.write(_build_make_cfgs_script(
                groups, fragment_path, work_dir))
        os.chmod(script_path, 0o755)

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
        command = _build_launch_command(script_path, launch_dir, container)
        if launch_dir != work_dir:
            warnings.append(
                f"The fragment is outside work_dir, so the container is "
                f"launched from {launch_dir}, their common ancestor. Only the "
                "cwd is bind-mounted; launching from work_dir alone would "
                "hide the fragment."
            )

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
                "because the container binds only the cwd. The cfgs land in "
                "<work_dir>/<release>/src/. Then submit each release group as "
                "one CMSSWJobSubmitTool cluster, passing that group's cfgs as "
                "cfg_files so intermediates stay on the worker's scratch."
            ),
        }
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)
