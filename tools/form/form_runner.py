"""
# form_runner.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Subprocess manager for FORM execution.

Runs FORM programs via the ``form`` (or multithreaded ``tform``) binary,
captures output, saves each program as a standalone .frm file for
reproducibility, and parses the optional structured-result markers a program
may write.

Domain-neutral by construction: nothing here assumes what a program computes.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class FormResult:
    """Result from a FORM execution."""
    success: bool
    return_code: int
    stdout: str
    stderr: str
    execution_time_s: float
    script_path: str
    parsed_results: Dict[str, Any] = field(default_factory=dict)
    results_path: Optional[str] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)


# Markers a program writes with #write for structured output. The value runs
# to the end of the line plus any continuation lines (see _join_record).
RESULT_MARKERS = {
    "SYMBOLIC_RESULT": re.compile(r"SYMBOLIC_RESULT\[(.+?)\]:\s*(.*)"),
    "NUMERICAL_RESULT": re.compile(r"NUMERICAL_RESULT\[(.+?)\]:\s*(.*)"),
    "STATUS": re.compile(r"STATUS:\s*(.+)"),
}

# FORM reports compile and runtime errors on stdout, as
#   prog.frm Line 3 --> Illegal name: '=x'
#   prog.frm Line 9 ==> Illegal parameter in #StartFloat: 64
# followed by a "Program terminating at ..." line and a "Terminate called
# from <source>.c:<n>" line, both of which only restate where it stopped.
# An error raised while a #write is half done lands mid-line, after the
# text already written ("R: prog.frm Line 6 ==> G is not an expression"),
# so the pattern is searched for, not anchored.
_ERROR_LINE = re.compile(r"(?P<file>\S+) Line (?P<line>\d+) (?:-->|==>) ?(?P<message>.*)$")
_TERMINATING = re.compile(r"^Program terminating")


def _join_record(first: str, following: List[str]) -> tuple:
    """Join a marker value with the continuation lines FORM wrapped it onto.

    FORM wraps output at its line size (at most 255 columns, ``Format 255;``)
    and indents every continuation line. A number too long for one line is
    split with a trailing backslash. So a record is its first line plus every
    following line that starts with whitespace, ending at the first blank or
    unindented line. FORM's statistics block cannot be swallowed: it always
    opens with an unindented ``Time =`` line.

    Returns:
        (joined_value, number_of_continuation_lines_consumed)
    """
    parts = [first.rstrip()]
    consumed = 0
    for line in following:
        if not line.strip() or not line[0].isspace():
            break
        parts.append(line.strip())
        consumed += 1

    value = ""
    for part in parts:
        if value.endswith("\\"):
            value = value[:-1] + part
        else:
            value += part
    return value, consumed


def _to_float(raw: str):
    """Parse a NUMERICAL_RESULT value, returning the string if it is not a
    number. FORM's floats print as ``1.234e-05``; rationals as ``3/7``."""
    text = raw.strip().rstrip(";").strip()
    try:
        return float(text)
    except ValueError:
        pass
    m = re.fullmatch(r"([+-]?\d+)/(\d+)", text)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2))
    return text


def _parse_structured_output(stdout: str) -> Dict[str, Any]:
    """Extract structured results from FORM stdout.

    A program opts in by writing markers with the #write instruction:
        #write "SYMBOLIC_RESULT[amp2]: %E", amp2
        #write "NUMERICAL_RESULT[cf]: %E", cf
        #write "STATUS: complete"

    A trailing ``;`` on a value is dropped, so ``%E;`` is accepted too.
    Markers are optional; without them the caller still gets raw stdout.
    """
    parsed = {"symbolic": {}, "numerical": {}, "status": None}
    lines = stdout.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1

        for key, category in (("SYMBOLIC_RESULT", "symbolic"),
                              ("NUMERICAL_RESULT", "numerical")):
            m = RESULT_MARKERS[key].match(line)
            if m:
                value, consumed = _join_record(m.group(2), lines[i:])
                i += consumed
                value = value.rstrip().rstrip(";").rstrip()
                parsed[category][m.group(1)] = (
                    _to_float(value) if category == "numerical" else value
                )
                break
        else:
            m = RESULT_MARKERS["STATUS"].match(line)
            if m:
                parsed["status"] = m.group(1).strip()

    return parsed


def _parse_diagnostics(stdout: str) -> tuple:
    """Collect FORM's errors and warnings as {file, line, message} records.

    Compile errors carry their own location ("prog.frm Line 3 --> ...").
    Runtime errors raised while a module executes do not -- "Gamma5 not
    allowed in n-trace" is the whole line -- and the location comes only
    from the "Program terminating at prog.frm Line 9" line after it. For
    those, the message is the last line FORM printed before terminating,
    placed at the module that was running.

    Warnings use the same located format with a "Warning: " message, and
    do not stop the program, so they are kept apart from errors.

    The "Terminate called from <source>.c" line is dropped: it names
    FORM's own source, not the program.

    Returns:
        (errors, warnings)
    """
    errors, warnings = [], []
    previous = None
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("Terminate called from"):
            continue
        if _TERMINATING.match(line):
            m = _ERROR_LINE.search(line)
            if not errors and m and previous:
                errors.append({
                    "file": m.group("file"),
                    "line": int(m.group("line")),
                    "message": previous,
                })
            continue
        m = _ERROR_LINE.search(line)
        if m and m.group("message").strip():
            record = {
                "file": m.group("file"),
                "line": int(m.group("line")),
                "message": m.group("message").strip(),
            }
            if record["message"].startswith("Warning"):
                warnings.append(record)
                continue
            errors.append(record)
        previous = line
    return errors, warnings


def _parse_errors(stdout: str) -> List[Dict[str, Any]]:
    """The errors alone; see :func:`_parse_diagnostics`."""
    return _parse_diagnostics(stdout)[0]


def _save_results_sidecar(script_path: str, parsed: Dict[str, Any]) -> Optional[str]:
    """Save parsed results as ``{stem}_results.json`` next to the program.

    The layout matches the sidecar other runners in this toolkit write
    ({"symbolic": {...}, "numerical": {...}, "status", "script_path"}), so a
    downstream tool that reads results by (script_path, result_name) can read
    these too. Returns the sidecar path, or None on failure.
    """
    try:
        sp = Path(script_path)
        sidecar = sp.parent / f"{sp.stem}_results.json"
        data = {}
        for key in ("symbolic", "numerical"):
            if parsed.get(key):
                data[key] = parsed[key]
        if parsed.get("status"):
            data["status"] = parsed["status"]
        data["script_path"] = str(sp)
        sidecar.write_text(json.dumps(data, indent=2))
        return str(sidecar)
    except Exception:
        return None


# The path config.example.py ships with. It means "not configured yet".
_PLACEHOLDER_PATHS = {"/path/to/form", "path/to/form"}


def _is_placeholder(cand: Optional[str]) -> bool:
    if not cand or not str(cand).strip():
        return True
    return str(cand).strip() in _PLACEHOLDER_PATHS


def resolve_form(explicit: Optional[str] = None) -> str:
    """Best-effort location of the ``form`` executable.

    Resolution order, first hit wins:

      1. ``explicit``, verbatim, when it is set and not the placeholder.
      2. ``form_path`` through config_resolve: $FORM_PATH, config.py, then
         toolbase config.
      3. ``form`` on PATH.
      4. ``"form"``, so the caller still gets a subprocess-level error
         naming what was looked for.

    ``form_path`` may name the ``form`` binary or the directory holding it.
    A real path is returned without an existence test: a wrong path should
    fail loudly rather than be silently swapped for another install.
    """
    cand = None
    if not _is_placeholder(explicit):
        cand = str(explicit).strip()
    else:
        try:
            from config_resolve import resolve_path
            configured = resolve_path("form_path")
            if not _is_placeholder(configured):
                cand = str(configured).strip()
        except ImportError:
            pass

    if cand:
        if os.path.isdir(cand):
            return os.path.join(cand, "form")
        return cand

    return shutil.which("form") or "form"


def tform_for(form_bin: str) -> str:
    """The multithreaded ``tform`` that ships beside a ``form`` binary.

    FORM installs both into the same bin directory. Falls back to ``tform``
    on PATH when the sibling is missing.
    """
    sibling = Path(form_bin).with_name("tform")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which("tform") or "tform"


_DEFINE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


class FormRunner:
    """Runs FORM programs via a ``form`` / ``tform`` subprocess.

    Knows nothing about what the programs compute: it writes code to a
    ``.frm`` file, runs it, and parses any structured markers the program
    chose to write, plus FORM's own error lines.
    """

    def __init__(
        self,
        form_path: Optional[str] = None,
        timeout_sec: int = 120,
        workers: int = 1,
    ):
        self.form_path = resolve_form(form_path)
        self.timeout_sec = timeout_sec
        self.workers = max(1, int(workers or 1))

    def check_available(self) -> tuple:
        """Verify FORM runs, and report its version line.

        Returns:
            (available: bool, message: str)
        """
        try:
            proc = subprocess.run(
                [self.form_path, "-v"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
                text=True,
            )
        except FileNotFoundError:
            return (False, f"form not found at: {self.form_path}")
        except subprocess.TimeoutExpired:
            return (False, "form timed out on version check")

        banner = (proc.stdout or proc.stderr or "").strip().splitlines()
        if not banner or not banner[0].startswith("FORM"):
            return (False, f"form did not report a version: {proc.stderr.strip()}")
        return (True, banner[0])

    def _command(
        self,
        script_path: str,
        defines: Optional[Dict[str, Any]],
        include_dirs: Optional[List[str]],
    ) -> List[str]:
        if self.workers > 1:
            cmd = [tform_for(self.form_path), f"-w{self.workers}"]
        else:
            cmd = [self.form_path]
        cmd.append("-q")
        for name, value in (defines or {}).items():
            if not _DEFINE_NAME.match(str(name)):
                raise ValueError(
                    f"Illegal preprocessor variable name {name!r}: FORM "
                    f"names are a letter followed by letters or digits"
                )
            cmd += ["-D", f"{name}={value}"]
        if include_dirs:
            cmd += ["-p", os.pathsep.join(str(Path(d).resolve()) for d in include_dirs)]
        cmd.append(Path(script_path).name)
        return cmd

    def run_script(
        self,
        script_path: str,
        defines: Optional[Dict[str, Any]] = None,
        include_dirs: Optional[List[str]] = None,
    ) -> FormResult:
        """Run a .frm program.

        FORM runs in the program's own directory, which is where it puts its
        scratch files and where ``#include`` finds a neighbouring file. It is
        handed the bare filename: FORM wraps its error messages at 80
        columns, and an absolute path in every message would split them.

        Args:
            script_path: Path to the .frm file.
            defines: Preprocessor variables, passed as ``-D name=value`` and
                read in the program as `name'.
            include_dirs: Extra directories searched by #include / #call.

        Returns:
            FormResult with execution details.
        """
        script_path = str(Path(script_path).resolve())
        if not Path(script_path).exists():
            return FormResult(
                success=False,
                return_code=-1,
                stdout="",
                stderr=f"Program not found: {script_path}",
                execution_time_s=0.0,
                script_path=script_path,
            )

        try:
            cmd = self._command(script_path, defines, include_dirs)
        except ValueError as e:
            return FormResult(
                success=False,
                return_code=-1,
                stdout="",
                stderr=str(e),
                execution_time_s=0.0,
                script_path=script_path,
            )

        cwd = str(Path(script_path).parent)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                timeout=self.timeout_sec,
                check=False,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return FormResult(
                success=False,
                return_code=-1,
                stdout="",
                stderr=f"Timeout after {self.timeout_sec}s",
                execution_time_s=time.monotonic() - t0,
                script_path=script_path,
            )
        except FileNotFoundError:
            return FormResult(
                success=False,
                return_code=-1,
                stdout="",
                stderr=f"form not found: {cmd[0]}",
                execution_time_s=time.monotonic() - t0,
                script_path=script_path,
            )

        elapsed = time.monotonic() - t0
        stdout = proc.stdout or ""
        parsed = _parse_structured_output(stdout)
        errors, warnings = _parse_diagnostics(stdout)

        # FORM exits nonzero on every error seen so far; an error line is
        # still treated as failure on its own, so a nonfatal report can never
        # pass a half-computed result off as a success.
        success = proc.returncode == 0 and not errors

        results_path = None
        if success and (parsed["symbolic"] or parsed["numerical"]):
            results_path = _save_results_sidecar(script_path, parsed)

        return FormResult(
            success=success,
            return_code=proc.returncode,
            stdout=stdout,
            stderr=proc.stderr or "",
            execution_time_s=elapsed,
            script_path=script_path,
            parsed_results=parsed,
            results_path=results_path,
            errors=errors,
            warnings=warnings,
        )

    def run_code(
        self,
        code: str,
        save_path: Optional[str] = None,
        working_dir: Optional[str] = None,
        defines: Optional[Dict[str, Any]] = None,
        include_dirs: Optional[List[str]] = None,
    ) -> FormResult:
        """Write code to a .frm file and run it.

        Args:
            code: FORM program text. A missing final ``.end`` is appended.
            save_path: Where to save the .frm file. If None, auto-generates
                a path in working_dir/scripts/.
            working_dir: Base directory for the auto-generated save path.
            defines, include_dirs: As for :meth:`run_script`.
        """
        if not re.search(r"^\s*\.end\b", code, re.MULTILINE):
            code = code.rstrip() + "\n.end\n"

        if save_path is None:
            scripts_dir = Path(working_dir or ".") / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            code_hash = hashlib.md5(code.encode()).hexdigest()[:8]
            save_path = str(scripts_dir / f"form_{int(time.time())}_{code_hash}.frm")

        save_path = str(Path(save_path).resolve())
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_path).write_text(code)

        return self.run_script(
            save_path,
            defines=defines,
            include_dirs=include_dirs,
        )
