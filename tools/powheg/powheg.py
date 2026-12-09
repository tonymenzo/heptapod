"""
# powheg.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

POWHEG-BOX-V2 event generation with the parallel-stage ("manyseeds")
workflow: stage 1 (importance-sampling grids, several xgrid iterations),
stage 2 (integral and upper bounds), stage 3 (radiation upper bound) and
stage 4 (events), each run as n_seeds concurrent pwhg_main processes in
one directory, as the POWHEG-BOX manual's "Manyseeds" note describes.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from orchestral.tools.base.field_utils import RuntimeField, StateField
from orchestral.tools.base.tool import BaseTool

from tools.analysis.lhe_inspect import LHEAccumulator, scan_file
from tools.jobs.progress import report_progress

SCHEMA_VERSION = "powheg-run-1.0"

# Keys the tool owns: the user's card values for these are overwritten.
_MANAGED_KEYS = ("manyseeds", "parallelstage", "xgriditeration", "numevts")


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

def resolve_pwhg_main(powheg_box_path: str, process: str) -> str:
    """Path of <powheg_box_path>/<process>/pwhg_main; ValueError if missing."""
    if not powheg_box_path or not powheg_box_path.strip():
        raise ValueError("powheg_box_path was not provided")
    if not process or "/" in process or process in (".", ".."):
        raise ValueError(f"invalid process name {process!r}")
    exe = os.path.join(os.path.abspath(powheg_box_path), process, "pwhg_main")
    if not os.path.isfile(exe):
        raise ValueError(
            f"pwhg_main not found at {exe}; build it with "
            f"`make -C {os.path.dirname(exe)} pwhg_main`"
        )
    if not os.access(exe, os.X_OK):
        raise ValueError(f"pwhg_main is not executable at {exe}")
    return exe


def set_powheg_param(card: str, key: str, value) -> str:
    """Set `key value` in a powheg.input text: replace the first active line
    for key (commented-out lines starting with ! or # are left alone and
    later duplicates are dropped), or append it."""
    out: List[str] = []
    done = False
    pattern = re.compile(r"^\s*" + re.escape(key) + r"(\s|$)")
    for line in card.splitlines():
        if pattern.match(line):
            if not done:
                out.append(f"{key} {value}")
                done = True
            continue
        out.append(line)
    if not done:
        out.append(f"{key} {value}")
    return "\n".join(out) + "\n"


def get_powheg_param(card: str, key: str) -> Optional[str]:
    """The value of the first active `key` line, or None."""
    pattern = re.compile(r"^\s*" + re.escape(key) + r"\s+(\S+)")
    for line in card.splitlines():
        m = pattern.match(line)
        if m:
            return m.group(1)
    return None


def stage_plan(xgrid_iterations: int) -> List[Tuple[str, int, Optional[int]]]:
    """(label, parallelstage, xgriditeration) for the whole run."""
    plan: List[Tuple[str, int, Optional[int]]] = [
        (f"stage1_it{i}", 1, i) for i in range(1, xgrid_iterations + 1)
    ]
    plan += [("stage2", 2, None), ("stage3", 3, None), ("stage4", 4, None)]
    return plan


def scan_lhe(path: str) -> Dict[str, float]:
    """Event count, negative-weight count and the <init> cross section
    (XSECUP, XERRUP in pb, summed over processes) of one LHE file."""
    acc = LHEAccumulator()
    init = scan_file(path, acc)["init"] or {}
    return {"n_events": acc.n_events, "n_negative": acc.n_neg,
            "xsec_pb": init.get("xsec_pb", 0.0),
            "xsec_err_pb": init.get("xerr_pb", 0.0)}


def _tail(path: str, n: int = 15) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            return "".join(fp.readlines()[-n:])
    except OSError:
        return ""


_ERROR_LINE = re.compile(r"error|exception|not found|abort|fatal",
                         re.IGNORECASE)


def _log_excerpt(path: str, n: int = 15) -> str:
    """A failed stage's log for the error message: up to 5 lines above the
    last n that name an error, then _tail(path, n). A crash's backtrace can
    fill the tail and push out the line that says why, e.g. LHAPDF's
    "Info file not found for PDF set" at the top of the log."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fp:
            above = fp.readlines()[:-n]
    except OSError:
        return ""
    hits = [line for line in above if _ERROR_LINE.search(line)][:5]
    return "".join(hits) + ("...\n" if hits else "") + _tail(path, n)


# ====================================================================== #
# ========================== POWHEG-BOX tool =========================== #
# ====================================================================== #

class PowhegBoxFromInputTool(BaseTool):
    """
    Generate NLO parton-level events (LHE) with a POWHEG-BOX-V2 process,
    running its four parallel stages over n_seeds concurrent processes.

    Inputs (runtime):
      - process: process directory under powheg_box_path, e.g. "hvq",
        holding a built pwhg_main
      - input_card: relative path to a powheg.input template (the physics
        settings: beams, PDF, masses, scales, decays, integration calls)
      - data_dir: relative output directory; every POWHEG file lands here
      - n_seeds: number of seeds = concurrent processes per stage (16)
      - n_events_total: total LHE events; each seed writes
        ceil(n_events_total / n_seeds). If omitted, the card's numevts is
        used per seed.
      - n_workers: processes run at once (default min(n_seeds, CPUs))
      - xgrid_iterations: stage-1 grid iterations (default 3)
      - seed_base: first random seed written to pwgseeds.dat (default 1001)
      - lhapdf_data_path: optional LHAPDF_DATA_PATH for the PDF set

    The tool sets manyseeds, parallelstage, xgriditeration and numevts in
    the card it runs (data_dir/powheg.input); everything else is the
    template's. Stages whose output files already exist are not skipped:
    rerun into a fresh data_dir.

    Output (JSON):
      {"status": "ok", "data_dir": ..., "lhe_files": [...],
       "n_events": <int>, "xsec_pb": <float>, "xsec_err_pb": <float>,
       "negative_weight_fraction": <float>,
       "stages": [{"label": ..., "seconds": ...}, ...],
       "manifest_json": ...}

    The LHE <init> block carries the combined cross section of all seeds;
    events are signed when the card sets withnegweights 1, and must then be
    histogrammed with their weights. To shower them, pass each file as
    lhe_path to PythiaCPPFromRunCardTool with a card setting POWHEG:veto =
    1 (see skills/powheg).
    """

    # --------------------------- Runtime fields --------------------------- #
    process: str = RuntimeField(description="POWHEG-BOX process directory name, e.g. 'hvq'")
    input_card: str = RuntimeField(description="Relative path to a powheg.input template")
    data_dir: str = RuntimeField(description="Relative output directory, e.g. 'data/powheg_tt'")
    n_seeds: int = RuntimeField(default=16, description="Seeds = parallel processes per stage")
    n_events_total: Optional[int] = RuntimeField(default=None, description="Total LHE events over all seeds (sets numevts per seed)")
    n_workers: Optional[int] = RuntimeField(default=None, description="Processes run at once (default min(n_seeds, CPU count))")
    xgrid_iterations: int = RuntimeField(default=3, description="Stage-1 importance-sampling grid iterations")
    seed_base: int = RuntimeField(default=1001, description="First random seed in pwgseeds.dat")
    lhapdf_data_path: Optional[str] = RuntimeField(default=None, description="LHAPDF_DATA_PATH for the run (optional)")
    timeout_s: Optional[int] = RuntimeField(default=None, description="Per-process timeout in seconds (optional)")
    # ---------------------------------------------------------------------- #

    # ---------------------------- State fields ---------------------------- #
    powheg_box_path: str = StateField(description="POWHEG-BOX-V2 root holding <process>/pwhg_main")
    base_directory: str = StateField(description="Base sandbox root for all file ops")
    # ---------------------------------------------------------------------- #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.isdir(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _safe_path(self, rel: str) -> Optional[str]:
        full = os.path.abspath(os.path.join(self.base_directory, rel))
        if full != self.base_directory and not full.startswith(self.base_directory + os.sep):
            return None
        return full

    def _run_one(self, exe: str, workdir: str, index: int, label: str,
                 env: Dict[str, str]) -> Tuple[int, int, str]:
        log = os.path.join(workdir, f"log_{label}_{index:04d}.txt")
        with open(log, "w", encoding="utf-8") as fp:
            try:
                proc = subprocess.run(
                    [exe], input=f"{index}\n", text=True, cwd=workdir,
                    stdout=fp, stderr=subprocess.STDOUT, env=env,
                    timeout=self.timeout_s,
                )
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = -9
        return index, code, log

    def _check_inputs(self) -> Tuple[Optional[str], Optional[str]]:
        """(pwhg_main path, None), or (None, error)."""
        for key in ("process", "input_card", "data_dir"):
            if getattr(self, key, None) in (None, ""):
                return None, self.format_error(
                    error="Missing Parameter", reason=f"{key} is required",
                    suggestion="Provide process, input_card and data_dir")
        if int(self.n_seeds) < 1 or int(self.xgrid_iterations) < 1:
            return None, self.format_error(
                error="Invalid Parameter",
                reason="n_seeds and xgrid_iterations must be >= 1",
                suggestion="Use e.g. n_seeds=16, xgrid_iterations=3")
        try:
            return resolve_pwhg_main(self.powheg_box_path, self.process), None
        except ValueError as e:
            return None, self.format_error(
                error="POWHEG-BOX Not Found", reason=str(e),
                suggestion="Set powheg_box_path to the POWHEG-BOX-V2 root and "
                "build <process>/pwhg_main; the powheg skill's build notes "
                "give the commit, flags and macOS fixes")

    def _locations(self) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
        """((data_dir, input_card) absolute, None), or (None, error)."""
        outdir = self._safe_path(self.data_dir)
        card_src = self._safe_path(self.input_card)
        if not outdir or not card_src:
            return None, self.format_error(
                error="Access Denied", reason="Path escapes base_directory",
                context=f"data_dir={self.data_dir}, input_card={self.input_card}",
                suggestion="Use paths inside the allowed base directory")
        if not os.path.isfile(card_src):
            return None, self.format_error(
                error="File Not Found", reason="input_card does not exist",
                context=f"path={self.input_card}",
                suggestion="Provide a powheg.input template")
        if os.path.isdir(outdir) and any(
                f.startswith(("pwgevents", "pwg-")) for f in os.listdir(outdir)):
            return None, self.format_error(
                error="Output Exists",
                reason="data_dir already holds POWHEG output",
                context=f"data_dir={self.data_dir}",
                suggestion="Use a fresh data_dir; POWHEG would reuse old grids")
        return (outdir, card_src), None

    def _prepare_card(self, card_src: str) -> Tuple[Optional[str], Optional[str]]:
        """The template with manyseeds and numevts set, or (None, error)."""
        with open(card_src, "r", encoding="utf-8") as fp:
            card = set_powheg_param(fp.read(), "manyseeds", 1)
        if self.n_events_total:
            per_seed = math.ceil(int(self.n_events_total) / int(self.n_seeds))
            return set_powheg_param(card, "numevts", per_seed), None
        if get_powheg_param(card, "numevts") is None:
            return None, self.format_error(
                error="Missing Parameter",
                reason="neither n_events_total nor numevts in the card",
                suggestion="Pass n_events_total")
        return card, None

    def _prepare(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Check everything, write pwgseeds.dat; the run's state or error."""
        exe, problem = self._check_inputs()
        if problem:
            return None, problem
        dirs, problem = self._locations()
        if problem:
            return None, problem
        outdir, card_src = dirs
        os.makedirs(outdir, exist_ok=True)
        card, problem = self._prepare_card(card_src)
        if problem:
            return None, problem
        n_seeds = int(self.n_seeds)
        with open(os.path.join(outdir, "pwgseeds.dat"), "w") as fp:
            fp.write("".join(f"{int(self.seed_base) + i}\n" for i in range(n_seeds)))
        env = dict(os.environ)
        if self.lhapdf_data_path:
            env["LHAPDF_DATA_PATH"] = os.path.abspath(self.lhapdf_data_path)
        return {"exe": exe, "outdir": outdir, "card": card, "env": env,
                "n_seeds": n_seeds,
                "workers": int(self.n_workers or min(n_seeds, os.cpu_count() or 1))}, None

    def _run_stage(self, run: Dict[str, Any], label: str, stage: int,
                   iteration: Optional[int]) -> List[Tuple[int, int, str]]:
        """One stage over all seeds; the (index, exit code, log) failures."""
        run["card"] = set_powheg_param(run["card"], "parallelstage", stage)
        if iteration is not None:
            run["card"] = set_powheg_param(run["card"], "xgriditeration", iteration)
        with open(os.path.join(run["outdir"], "powheg.input"), "w",
                  encoding="utf-8") as fp:
            fp.write(run["card"])
        with ThreadPoolExecutor(max_workers=run["workers"]) as pool:
            results = list(pool.map(
                lambda i: self._run_one(run["exe"], run["outdir"], i, label,
                                        run["env"]),
                range(1, run["n_seeds"] + 1)))
        return [(i, c, log) for i, c, log in results if c != 0]

    def _stage_failed(self, label: str, bad, n_seeds: int) -> str:
        i, code, log = bad[0]
        return self.format_error(
            error="POWHEG Stage Failed",
            reason=f"{label}: {len(bad)} of {n_seeds} processes failed "
            f"(seed index {i} exit {code})",
            context=_log_excerpt(log),
            suggestion="Read the stage log; a PDF set missing from "
            "LHAPDF_DATA_PATH or a misspelled card keyword are the usual "
            "causes")

    def _run_stages(self, run: Dict[str, Any]) -> Optional[str]:
        """Every stage in order; records run["stages"]. Error or None."""
        plan = stage_plan(int(self.xgrid_iterations))
        run["stages"] = []
        for k, (label, stage, iteration) in enumerate(plan):
            report_progress(self, k, len(plan), unit="stages", message=label)
            t0 = time.time()
            bad = self._run_stage(run, label, stage, iteration)
            run["stages"].append(
                {"label": label, "seconds": round(time.time() - t0, 1)})
            if bad:
                return self._stage_failed(label, bad, run["n_seeds"])
        report_progress(self, len(plan), len(plan), unit="stages", message="done")
        return None

    def _write_manifest(self, run, lhe_files, totals) -> str:
        manifest = {
            "schema": SCHEMA_VERSION,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "inputs": {"process": self.process, "input_card": self.input_card,
                       "n_seeds": run["n_seeds"],
                       "n_events_total": self.n_events_total,
                       "xgrid_iterations": int(self.xgrid_iterations),
                       "seed_base": int(self.seed_base),
                       "pwhg_main": run["exe"]},
            "outputs": {"lhe_files": [os.path.basename(f) for f in lhe_files],
                        **totals, "stages": run["stages"]},
        }
        path = os.path.join(run["outdir"], "manifest.json")
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(manifest, fp, indent=2)
        return path

    @staticmethod
    def _totals(lhe_files: List[str]) -> Dict[str, Any]:
        """Summed events and negative weights; the cross section of the
        first file's <init> (every file carries the combined one)."""
        scans = [scan_lhe(f) for f in lhe_files]
        return {"n_events": sum(s["n_events"] for s in scans),
                "n_negative": sum(s["n_negative"] for s in scans),
                "xsec_pb": scans[0]["xsec_pb"],
                "xsec_err_pb": scans[0]["xsec_err_pb"]}

    def _finish(self, run: Dict[str, Any]) -> str:
        outdir = run["outdir"]
        lhe_files = sorted(
            os.path.join(outdir, f) for f in os.listdir(outdir)
            if re.fullmatch(r"pwgevents-\d{4}\.lhe", f))
        if not lhe_files:
            return self.format_error(
                error="No Events", reason="stage 4 wrote no pwgevents-*.lhe",
                context=_log_excerpt(
                    os.path.join(outdir, "log_stage4_0001.txt")),
                suggestion="Check the stage-4 logs")
        totals = self._totals(lhe_files)
        manifest_path = self._write_manifest(run, lhe_files, totals)
        return json.dumps(self._result(run, lhe_files, totals, manifest_path),
                          separators=(",", ":"))

    def _result(self, run, lhe_files, totals, manifest_path) -> Dict[str, Any]:
        def rel(p):
            return os.path.relpath(p, self.base_directory)

        n_events, n_neg = totals["n_events"], totals["n_negative"]
        result = {
            "status": "ok",
            "data_dir": rel(run["outdir"]),
            "lhe_files": [rel(f) for f in lhe_files],
            "n_events": n_events,
            "xsec_pb": totals["xsec_pb"],
            "xsec_err_pb": totals["xsec_err_pb"],
            "negative_weight_fraction": (n_neg / n_events) if n_events else 0.0,
            "stages": run["stages"],
            "manifest_json": rel(manifest_path),
        }
        if n_neg:
            result["warnings"] = [
                f"{n_neg} of {n_events} events have negative weight: "
                "histogram with the event weights (Rivet does)."]
        return result

    def _run(self) -> str:
        run, problem = self._prepare()
        if problem:
            return problem
        problem = self._run_stages(run)
        if problem:
            return problem
        return self._finish(run)
