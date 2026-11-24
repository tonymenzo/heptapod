"""
# run_form_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
RunFormScript / RunFormScriptBatch — BaseTools for executing FORM programs.

RunFormScript runs a single program. RunFormScriptBatch runs several
concurrently via a thread pool, returning all results in one call.

Both are general-purpose: they execute whatever FORM the caller supplies.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .form_runner import FormRunner, FormResult
from tools.logging.findings import append_finding


def _sanity_check_results(parsed: dict) -> list:
    """Flag values that came back but are not usable as written.

    Nothing here interprets what a result MEANS -- that is the caller's
    business. Returns a list of warning strings.
    """
    warnings = []
    for category in ("symbolic", "numerical"):
        for key, val in (parsed.get(category) or {}).items():
            if isinstance(val, str) and not val.strip():
                warnings.append(f"{key} is empty — the #write had nothing to print")
            elif isinstance(val, str) and "i_" in val:
                warnings.append(
                    f"{key} contains FORM's imaginary unit i_, which Format "
                    f"Mathematica leaves as i_; declare a symbol I and add "
                    f"`id i_ = I;` before the #write if a Mathematica or "
                    f"Python consumer will read it"
                )
    return warnings


def _build_result_output(result: FormResult, base_directory: str = "",
                         script_label: str = "program") -> dict:
    """Build the lean JSON output dict from a FormResult.

    Shared by RunFormScript and RunFormScriptBatch.
    """
    pr = result.parsed_results or {}
    has_parsed = bool(pr.get("symbolic") or pr.get("numerical"))

    output = {
        "success": result.success,
        "script_path": result.script_path,
        "execution_time_s": round(result.execution_time_s, 2),
    }
    if result.results_path:
        output["results_path"] = result.results_path
    if pr.get("symbolic"):
        output["symbolic"] = pr["symbolic"]
    if pr.get("numerical"):
        output["numerical"] = pr["numerical"]
    if pr.get("status"):
        output["status"] = pr["status"]

    if not has_parsed or not result.success:
        output["stdout"] = result.stdout
    if result.stderr and result.stderr.strip():
        output["stderr"] = result.stderr

    if not result.success:
        if result.errors:
            output["errors"] = result.errors
            first = result.errors[0]
            output["error_hint"] = (
                f"{first['file']} line {first['line']}: {first['message']}"
            )
        elif result.stderr.strip():
            output["error_hint"] = result.stderr.strip().splitlines()[-1]
        else:
            output["error_hint"] = (
                f"form exited with code {result.return_code} and reported "
                f"no error line"
            )

    warnings = [
        f"{w['file']} line {w['line']}: {w['message']}" for w in result.warnings
    ]
    if result.success and has_parsed:
        warnings += _sanity_check_results(pr)
    if warnings:
        output["warnings"] = warnings

    if result.success and has_parsed:

        if base_directory:
            try:
                entries = [f"Program: {script_label}"]
                keys = list(pr.get("symbolic", {})) + list(pr.get("numerical", {}))
                entries.append(f"Results: {', '.join(keys)}")
                if result.results_path:
                    entries.append(f"Sidecar: {result.results_path}")
                append_finding(base_directory, f"FORM: {script_label}", entries)
            except Exception:
                pass

    return output


class RunFormScript(BaseTool):
    """
    Execute a FORM program (symbolic manipulation: Dirac traces, index
    contraction, large polynomial expressions, series, code optimisation).

    General-purpose: runs whatever FORM you supply. Saves the program as a
    standalone .frm file for reproducibility and returns stdout together with
    any structured results. A missing final `.end` is appended.

    Structured output is opt-in — write markers with #write and they come
    back as parsed fields plus a _results.json sidecar next to the program:
        Format Mathematica;
        Format 255;
        #write "SYMBOLIC_RESULT[name]: %E", name
        #write "NUMERICAL_RESULT[name]: %E", name
        #write "STATUS: complete"
    #write is a preprocessor instruction: put it after the `.sort` that
    finishes computing the expression. `Format Mathematica;` prints f(x) as
    f[x] so results feed straight into Mathematica-syntax consumers; dot
    products still print as (p1.p2) and the imaginary unit as i_, so rewrite
    them first (e.g. `CFunction SP(symmetric); id p1?.p2? = SP(p1,p2);`).
    `Off statistics;` as the first line keeps stdout to what you print.

    On failure the response lists FORM's error lines with their line numbers.

    Inputs (runtime):
        code: FORM program text
        script_path: Path to an existing .frm file to execute instead
        script_name: Optional name for the saved .frm file
        defines: Preprocessor variables, passed as -D name=value
        workers: Threads; more than 1 runs tform
        timeout: Timeout in seconds (default: 120)

    Returns:
        JSON with: success, script_path, results_path, symbolic, numerical,
        status, stdout/stderr as needed, errors and error_hint on failure,
        and warnings.
    """

    # --- Runtime fields (from LLM at call time) ---
    code: Optional[str] = RuntimeField(
        default=None,
        description="FORM program text. Provide this OR script_path, not both."
    )
    script_path: Optional[str] = RuntimeField(
        default=None,
        description="Path to an existing .frm file to execute. Provide this OR code, not both."
    )
    script_name: Optional[str] = RuntimeField(
        default=None,
        description="Name for the saved .frm file (without extension)"
    )
    defines: Optional[Dict[str, str]] = RuntimeField(
        default=None,
        description="Preprocessor variables passed as -D name=value; read in the program as `name'"
    )
    workers: int = RuntimeField(
        default=1,
        description="Worker threads. 1 runs form; more than 1 runs tform -wN"
    )
    timeout: int = RuntimeField(
        default=120,
        description="Timeout in seconds"
    )

    # --- State fields (configured at tool creation) ---
    base_directory: str = StateField(
        description="Working directory for program output"
    )
    form_path: Optional[str] = StateField(
        default=None,
        description="Path to the form executable, or the directory holding form and tform"
    )

    def _run(self) -> str:
        """Execute a FORM program from a string or an existing .frm file."""
        has_code = bool(self.code and self.code.strip())
        has_path = bool(self.script_path and self.script_path.strip())

        if has_code == has_path:
            return self.format_error(
                error="Missing Parameter" if not has_code else "Conflicting Parameters",
                reason="Provide exactly one of 'code' (inline FORM) or 'script_path' (path to a .frm file)"
            )

        runner = FormRunner(
            form_path=self.form_path,
            timeout_sec=self.timeout,
            workers=self.workers,
        )

        if has_path:
            path = Path(self.script_path)
            if not path.is_absolute():
                path = Path(self.base_directory) / path
            result = runner.run_script(str(path), defines=self.defines)
            label = path.name
        else:
            save_path = None
            if self.script_name:
                name = self.script_name
                if not name.endswith(".frm"):
                    name += ".frm"
                save_path = str(Path(self.base_directory) / "scripts" / name)
            result = runner.run_code(
                code=self.code,
                save_path=save_path,
                working_dir=self.base_directory,
                defines=self.defines,
            )
            label = self.script_name or Path(result.script_path).name

        output = _build_result_output(
            result, base_directory=self.base_directory, script_label=label
        )
        return json.dumps(output, indent=2)


class RunFormScriptBatch(BaseTool):
    """
    Execute several FORM programs concurrently.

    Runs all programs in parallel via a thread pool and returns all results
    in a single response. Use this instead of several sequential
    RunFormScript calls for systematic sweeps; `defines` is applied to every
    program, so one program can also be swept by writing small wrappers that
    #include it with different #define values.

    Inputs (runtime):
        script_paths: List of .frm files to execute
        defines: Preprocessor variables applied to every program
        max_concurrent: Maximum concurrent form processes (default: 4)
        timeout: Timeout in seconds per program (default: 120)

    Returns:
        JSON with: total_scripts, succeeded, failed, total_time_s, and a
        results list (one entry per program, in input order).
    """

    # --- Runtime fields ---
    script_paths: List[str] = RuntimeField(
        description="List of paths to .frm files to execute concurrently"
    )
    defines: Optional[Dict[str, str]] = RuntimeField(
        default=None,
        description="Preprocessor variables passed to every program as -D name=value"
    )
    max_concurrent: int = RuntimeField(
        default=4,
        description="Maximum number of concurrent form processes"
    )
    timeout: int = RuntimeField(
        default=120,
        description="Timeout in seconds per program"
    )

    # --- State fields ---
    base_directory: str = StateField(
        description="Working directory for program output"
    )
    form_path: Optional[str] = StateField(
        default=None,
        description="Path to the form executable, or the directory holding form and tform"
    )

    def _run(self) -> str:
        """Execute several programs concurrently."""
        if not self.script_paths:
            return self.format_error(
                error="Missing Parameter",
                reason="Provide 'script_paths' with at least one .frm path"
            )

        paths = []
        for p in self.script_paths:
            path = Path(p)
            if not path.is_absolute():
                path = Path(self.base_directory) / path
            paths.append(str(path))

        t0 = time.monotonic()
        results_by_index: Dict[int, FormResult] = {}

        def _run_one(idx: int, path: str):
            runner = FormRunner(form_path=self.form_path, timeout_sec=self.timeout)
            return idx, runner.run_script(path, defines=self.defines)

        with ThreadPoolExecutor(max_workers=max(1, self.max_concurrent)) as pool:
            futures = [pool.submit(_run_one, i, p) for i, p in enumerate(paths)]
            for future in as_completed(futures):
                idx, result = future.result()
                results_by_index[idx] = result

        result_list = []
        succeeded = 0
        for i, path in enumerate(paths):
            result = results_by_index[i]
            result_list.append(_build_result_output(
                result,
                base_directory=self.base_directory,
                script_label=Path(path).name,
            ))
            succeeded += int(result.success)

        output = {
            "total_scripts": len(paths),
            "succeeded": succeeded,
            "failed": len(paths) - succeeded,
            "total_time_s": round(time.monotonic() - t0, 1),
            "results": result_list,
        }
        return json.dumps(output, indent=2)
