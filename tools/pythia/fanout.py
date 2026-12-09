"""
# fanout.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Shower several LHE files at once: one worker process per file.

POWHEG-BOX writes one pwgevents-NNNN.lhe per seed, and showering them one
after another wastes the machine. Threads would not help: the generation
loop reduces and writes every batch in Python, so the workers are separate
interpreters, started as `python -m tools.pythia.fanout <spec.json>`. A
worker builds the tool from the spec, runs it on its one file, and writes
the tool's JSON result to the path the spec names.

Separate processes, not multiprocessing: under the MCP server the main
module is the server script, which a spawned multiprocessing child would
import again.
"""

import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_SCHEMA = "pythia-fanout-job-1.0"


def expand_lhe_paths(
    patterns: List[str], safe_path: Callable[[str], Optional[str]]
) -> Tuple[List[str], Optional[Tuple[str, str]]]:
    """Absolute, sorted, de-duplicated files for the patterns (globs
    allowed); or ([], (error, pattern)) for the first pattern that escapes
    the sandbox ("Access Denied") or matches nothing ("File Not Found")."""
    files: List[str] = []
    for pattern in patterns:
        full = safe_path(pattern)
        if not full:
            return [], ("Access Denied", pattern)
        matches = sorted(glob.glob(full)) if glob.has_magic(full) else (
            [full] if os.path.isfile(full) else []
        )
        # A glob may only pick up files inside the sandbox too.
        matches = [m for m in matches if safe_path(m) and os.path.isfile(m)]
        if not matches:
            return [], ("File Not Found", pattern)
        files += [m for m in matches if m not in files]
    return files, None


def job_seeds(seed: int, n: int, seed_max: int) -> List[int]:
    """One distinct seed per job: seed, seed+1, ...; from 1 when the seed
    was left to the card (-1), since every job reading the card's seed
    would shower with the same random stream."""
    base = seed if seed != -1 else 1
    return [(base - 1 + i) % seed_max + 1 for i in range(n)]


def _worker_env() -> Dict[str, str]:
    """The environment for a worker: the repository first on PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + [p for p in [env.get("PYTHONPATH")] if p]
    )
    return env


def _launch(spec: Dict[str, Any], env: Dict[str, str],
            timeout_s: Optional[float]) -> Optional[int]:
    """Write the spec, run one worker on it; its exit code, None on timeout."""
    with open(spec["spec_path"], "w", encoding="utf-8") as fp:
        json.dump(spec, fp, indent=2)
    with open(spec["worker_log"], "w", encoding="utf-8") as log:
        try:
            return subprocess.run(
                [sys.executable, "-m", "tools.pythia.fanout", spec["spec_path"]],
                cwd=str(REPO_ROOT), env=env, stdout=log,
                stderr=subprocess.STDOUT, timeout=timeout_s,
            ).returncode
        except subprocess.TimeoutExpired:
            return None


def _collect(spec: Dict[str, Any], code: Optional[int],
             timeout_s: Optional[float]) -> Dict[str, Any]:
    """The tool's parsed result, or an error dict when there is none."""
    try:
        with open(spec["result_path"], encoding="utf-8") as fp:
            text = fp.read()
    except OSError:
        reason = (f"timed out after {timeout_s:.0f} s" if code is None
                  else f"exited with code {code} without a result")
        return {"status": "error", "error": "Worker Failed", "reason": reason}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # BaseTool.format_error is plain text: "Error: ...".
        return {"status": "error", "error": "Tool Error",
                "reason": text.strip()}


def run_jobs(
    specs: List[Dict[str, Any]], n_jobs: int, timeout_s: Optional[float]
) -> List[Dict[str, Any]]:
    """Run each spec in its own worker process, at most n_jobs at a time.
    Returns, per spec and in order, the tool's parsed result, or an error
    dict when the worker died without writing one."""
    env = _worker_env()

    def one(spec: Dict[str, Any]) -> Dict[str, Any]:
        return _collect(spec, _launch(spec, env, timeout_s), timeout_s)

    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool:
        return list(pool.map(one, specs))


class JobTotals:
    """The jobs of one fan-out run, as the tool reports them, and their
    sums: accepted and failed events, PowhegHooks veto counters, files
    showered to their end, and the jobs' warnings."""

    def __init__(self, streaming: bool) -> None:
        self.streaming = streaming
        self.jobs: List[Dict[str, Any]] = []
        self.hooks: Dict[str, int] = {}
        self.warnings: List[str] = []
        self.exhausted = 0

    @property
    def good(self) -> List[Dict[str, Any]]:
        return [j for j in self.jobs if j["status"] == "ok"]

    def add(self, spec, res, rel: Callable[[str], str]) -> None:
        runtime = spec["runtime"]
        job = {key: runtime[key] for key in ("lhe_path", "data_dir", "seed")}
        job["status"] = res.get("status")
        if job["status"] == "ok":
            job.update(self._ok(res))
        else:
            job["error"] = res.get("error")
            job["reason"] = str(res.get("reason", ""))[-2000:]
            job["worker_log"] = rel(spec["worker_log"])
        self.jobs.append(job)

    def _ok(self, res: Dict[str, Any]) -> Dict[str, Any]:
        job = {"accepted": res.get("accepted", 0), "failed": res.get("failed", 0)}
        xsec = res.get("xsec") or {}
        if "sigmaGen_pb" in xsec:
            job["sigma_pb"] = xsec["sigmaGen_pb"]
            job["sigma_err_pb"] = xsec.get("sigmaErr_pb")
        if self.streaming:
            job["yoda"] = (res.get("rivet") or {}).get("output_yoda")
        else:
            job["events"] = res.get("events")
        self._add_hooks(res.get("powheg_hooks") or {})
        self.exhausted += bool(res.get("lhe_exhausted"))
        # Running a file to its end is the point here.
        self.warnings += [w for w in res.get("warnings", [])
                          if not w.startswith("The LHE file ran out")]
        return job

    def _add_hooks(self, hooks: Dict[str, Any]) -> None:
        for key, value in hooks.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.hooks[key] = self.hooks.get(key, 0) + value


def _worker(spec_path: str) -> int:
    with open(spec_path, encoding="utf-8") as fp:
        spec = json.load(fp)
    if spec.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"{spec_path}: not a {SPEC_SCHEMA} spec")
    from tools.pythia import generate

    cls = getattr(generate, spec["tool"])
    tool = cls(**spec["state"])
    try:
        out = tool.execute(**spec["runtime"])
    except Exception as e:  # recorded, not lost in the worker's log
        out = json.dumps({"status": "error", "error": "Worker Exception",
                          "reason": f"{type(e).__name__}: {e}"})
    with open(spec["result_path"], "w", encoding="utf-8") as fp:
        fp.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(_worker(sys.argv[1]))
