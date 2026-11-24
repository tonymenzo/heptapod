"""
# run_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
RunMartin and CompareMartinResults -- MaRTIn run on a problem, and two
results compared exactly.
"""

import json
import re
import os
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .compare import CompareError, compare
from .run import MartinRunError, MartinRunner, Problem, hint, print_result


def _configured(value: Optional[str], key: str) -> Optional[str]:
    if value:
        return value
    from config_resolve import resolve_path
    return resolve_path(key)


def _form(value: Optional[str]) -> str:
    from tools.form.form_runner import resolve_form
    return resolve_form(value)


def _truncate(text: str, limit: int) -> Dict[str, object]:
    if len(text) <= limit:
        return {"expression": text, "truncated": False}
    return {"expression": text[:limit], "truncated": True, "characters": len(text)}


class RunMartin(BaseTool):
    """
    Compute a one- or two-loop amplitude with MaRTIn (QGRAF + FORM) and
    return the summed result.

    The model must already exist in models_dir (models_dir/form/model_<model>,
    models_dir/qgraf/<qgraf_model>.prop.lag and .vrtx.lag), e.g. written by
    WriteMartinModel. Legs are the model's QGRAF field names, e.g. ft, fg,
    fWp for the model WriteMartinModel writes from MadGraph's sm; give
    momenta as 'ft[q1]' or let them be assigned (q1, q2, ...; a two-point
    function's legs share q1).

    MaRTIn computes vacuum integrals only; quantity chooses how a diagram
    becomes one:
      - "uv": infrared rearrangement. The 1/ep poles of one-loop diagrams,
        exact. order defaults to the superficial degree of divergence.
      - "expansion": Taylor expansion of every propagator in the external
        momenta, keeping finite parts (eplim 0). With only heavy lines in
        the loop it is the whole amplitude for small external momenta;
        with light or massless lines too it is the hard region -- the
        matching coefficient when a heavy particle is integrated out --
        and IR divergences appear as 1/ep poles. order defaults to 2.
    order is the number of powers of external momenta kept. loops = 0
    computes the tree level (quantity "expansion"): matching a heavy
    exchange onto a local operator, or the tree structure of an operator
    for RenormaliseMartin.

    Four-fermion operators (a model written from a UFO with four-fermion
    vertices: auxiliary fields aux1, aux2, ...): insertions is the number
    of operator insertions, 0 by default. With operators in the model,
    onepi -- which would reject a 1PI diagram whose operator contact is a
    bridge -- is replaced by a filter forbidding bridges of physical
    fields; the default uv order adds 2 per insertion (dimension six).

    scheme: the Dirac-algebra scheme. NDR stops on a gamma5 in a closed
    fermion loop; use sNDR (or HV, LARIN) whenever a W or Z couples to a
    fermion loop or line.

    folds adds FORM code to the problem's folds (USERDEF for declarations,
    FOLD1 after the Feynman rules are inserted, ..., FOLD5 at the end):
    e.g. {"FOLD5": "id nc = 3;"}. FOLD1 already includes docolour, MaRTIn's
    colour reduction; "PRECOLOUR" code goes before it. docolour stops on a
    colour trace with open adjoint indices (a quark loop with three
    external gluons): project such colour structures in PRECOLOUR, where
    colour functions still carry leg numbers, external legs negative --
    e.g. relabel external gluons -1,-2,-3 to 18,19,20 in Fcol/Tcol and
    multiply Fcol(18,19,20), which docolour then sums.
    defines adds #define lines to MAIN; qgraf_extra adds QGRAF statements
    such as "true = iprop[fg, 0, 0];".

    A failed run returns status "failed" with each failing diagram's
    message and, where recognised, a hint. Results are in
    runs_dir/<name>/results; the FORM file is what CompareMartinResults
    reads.

    Output: {"status", "diagrams", "order", "eplim", "result": {"form",
    "mathematica", "expression", "truncated"}, "problem_file", "log"}.
    """

    name: str = RuntimeField(description="Run name: a letter, then letters, digits, _")
    model: str = RuntimeField(description="FORM model name, models_dir/form/model_<model>")
    incoming: List[str] = RuntimeField(description="Incoming legs, QGRAF field names, e.g. ['ft'] or ['ft[q1]', 'fg[q2]']")
    outgoing: List[str] = RuntimeField(description="Outgoing legs, QGRAF field names")
    qgraf_model: Optional[str] = RuntimeField(
        default=None, description="QGRAF model stem; default: model in lower case")
    loops: int = RuntimeField(default=1, description="Number of loops: 0 (tree), 1 or 2")
    quantity: str = RuntimeField(default="uv", description="'uv' (poles, IRA) or 'expansion' (small external momenta)")
    order: Optional[int] = RuntimeField(default=None, description="Powers of external momenta kept")
    eplim: Optional[int] = RuntimeField(
        default=None, description="Highest power of ep kept; default -1 for uv, 0 for expansion")
    scheme: str = RuntimeField(default="NDR", description="NDR, sNDR, HV, JEMhv, NDRmisiak or LARIN")
    qgraf_options: Optional[str] = RuntimeField(
        default=None, description="QGRAF options; default onepi (none at tree level, a bridge filter "
                                  "with four-fermion operators)")
    insertions: int = RuntimeField(default=0, description="Four-fermion operator insertions")
    qgraf_extra: str = RuntimeField(default="", description="Extra QGRAF statements")
    defines: Optional[Dict[str, str]] = RuntimeField(default=None, description="Extra #define NAME \"value\" in MAIN")
    folds: Optional[Dict[str, str]] = RuntimeField(
        default=None, description="FORM code added to USERDEF, TEST, FOLD1..FOLD5, or PRECOLOUR (before docolour)")
    models_dir: str = RuntimeField(default="martin_models", description="Directory with form/ and qgraf/")
    runs_dir: str = RuntimeField(default="martin_runs", description="Directory for runs, relative to base_directory")
    jobs: int = RuntimeField(default=4, description="Diagrams computed in parallel")
    timeout: int = RuntimeField(default=1800, description="Seconds before MaRTIn is stopped")
    overwrite: bool = RuntimeField(default=False, description="Replace an existing run of this name")
    max_chars: int = RuntimeField(default=6000, description="Longest result expression returned inline")

    base_directory: str = StateField(description="Working directory")
    martin_path: Optional[str] = StateField(default=None, description="MaRTIn checkout (martin.py)")
    qgraf_path: Optional[str] = StateField(default=None, description="QGRAF executable")
    form_path: Optional[str] = StateField(default=None, description="FORM executable")

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_directory, path)

    def _run(self) -> str:
        martin = _configured(self.martin_path, "martin_path")
        qgraf = _configured(self.qgraf_path, "qgraf_path")
        if not martin or not qgraf:
            return self.format_error(error="Not Configured",
                                     reason="martin_path and qgraf_path must be set")
        try:
            problem = Problem(self.model, self.incoming, self.outgoing,
                              qgraf_model=self.qgraf_model, loops=self.loops,
                              quantity=self.quantity, order=self.order, eplim=self.eplim,
                              scheme=self.scheme, qgraf_options=self.qgraf_options,
                              qgraf_extra=self.qgraf_extra, insertions=self.insertions,
                              defines=self.defines or {},
                              folds=self.folds or {})
            runner = MartinRunner(martin, qgraf, _form(self.form_path))
            out = runner.run(problem, os.path.join(self._resolve(self.runs_dir), self.name),
                             self._resolve(self.models_dir), jobs=self.jobs,
                             timeout=self.timeout, overwrite=self.overwrite)
        except MartinRunError as exc:
            return self.format_error(error="MaRTIn Error", reason=str(exc))

        report = {"status": out.status, "diagrams": out.diagrams, "order": out.order,
                  "eplim": out.eplim, "scheme": problem.scheme,
                  "problem_file": out.problem, "log": out.log}
        if out.status != "ok":
            report["message"] = out.message
            report["failures"] = [{"diagram": f.diagram, "message": f.message,
                                   **({"hint": hint(f.message)} if hint(f.message) else {})}
                                  for f in out.failures]
            if not out.failures and hint(out.message):
                report["hint"] = hint(out.message)
            return json.dumps(report, indent=2)
        try:
            text = print_result(runner.form, out.form_result)
        except MartinRunError as exc:
            text = str(exc)
        report["result"] = {"form": out.form_result, "mathematica": out.math_result,
                            **_truncate(text, self.max_chars)}
        if _is_zero(text):
            report["result"]["expression"] = "0"
        if _is_zero(text) and out.diagrams:
            report["hint"] = (
                f"the result is exactly 0 from {out.diagrams} diagram(s). For an expansion this means "
                f"zero through order {out.order} in the external momenta, not zero: an amplitude with "
                "external gauge bosons starts at the order its gauge-invariant structure needs (S -> "
                "gamma gamma: k1.k2 g^{mu nu} - k2^mu k1^nu is O(p^2), so order >= 2), and a dipole at "
                "O(p). Raise order. For uv: no UV pole (a finite quantity), which is itself a check.")
        return json.dumps(report, indent=2)


def _is_zero(text: str) -> bool:
    """FORM's printout of a vanishing expression, e.g. 'diasum = 0;' or '0'."""
    body = re.sub(r"\s+", "", str(text).replace("FORM could not print the result:", ""))
    return bool(re.fullmatch(r"(?:\w+=)?0;?", body))


class CompareMartinResults(BaseTool):
    """
    Compare two MaRTIn results exactly, in FORM, after mapping each onto
    common names and values. Use it to check a model against another
    (a generated model against a hand-written one), or two schemes or
    gauges against each other.

    left and right are run names from RunMartin (runs_dir/<name>) or paths
    to saved FORM expressions (.sav; the expression is diasum unless
    given).

    Rules are {name: expression}: each name -- a coupling, a parameter, a
    field name inside polarisation and spinor functions -- is replaced in
    every power, also negative ones, at the top level and inside function
    arguments. left_rules and right_rules map each side onto common names
    (e.g. MaRTIn's SM {"el": "e", "wp": "fWp"}); common_rules then set
    values on both. Give masses distinct rational values
    ({"MW": "4", "MZ": "5"}): MaRTIn's 1/(M1^2 - M2^2) do not otherwise
    cancel against the other side's -1/(M2^2 - M1^2). A value should be a
    monomial or a number. Rules apply in order, each to what the previous
    left: put {"vev": "2*MW*sw/ee"} before {"ee": "e"}. *_statements are FORM code for anything else
    (id CKM(i?,j?) = delta_(i-j);), each run as its own module, so they
    may start with declarations of names neither file contains.

    sqrt_(2) and a symbol sqrt2 are identified.

    Output: {"verdict": "equal" | "opposite_sign" | "different",
    "terms": {"left", "right", "difference"}, "difference", "note"}.
    """

    left: str = RuntimeField(description="Run name or .sav path")
    right: str = RuntimeField(description="Run name or .sav path")
    left_expression: str = RuntimeField(default="diasum", description="Expression in the left file")
    right_expression: str = RuntimeField(default="diasum", description="Expression in the right file")
    left_rules: Optional[Dict[str, str]] = RuntimeField(default=None, description="name -> expression, left only")
    right_rules: Optional[Dict[str, str]] = RuntimeField(default=None, description="name -> expression, right only")
    common_rules: Optional[Dict[str, str]] = RuntimeField(default=None, description="name -> value, both sides, after")
    left_statements: str = RuntimeField(default="", description="FORM statements, left only")
    right_statements: str = RuntimeField(default="", description="FORM statements, right only")
    common_statements: str = RuntimeField(default="", description="FORM statements, both sides")
    runs_dir: str = RuntimeField(default="martin_runs", description="Where RunMartin's runs are")
    max_chars: int = RuntimeField(default=4000, description="Longest difference returned inline")

    base_directory: str = StateField(description="Working directory")
    form_path: Optional[str] = StateField(default=None, description="FORM executable")

    def _file(self, ref: str) -> str:
        if ref.endswith(".sav"):
            return ref if os.path.isabs(ref) else os.path.join(self.base_directory, ref)
        runs = self.runs_dir if os.path.isabs(self.runs_dir) else os.path.join(self.base_directory, self.runs_dir)
        return os.path.join(runs, ref, "results", f"form.{ref}", "diasum.sav")

    def _run(self) -> str:
        left, right = self._file(self.left), self._file(self.right)
        missing = [p for p in (left, right) if not os.path.isfile(p)]
        if missing:
            return self.format_error(error="File Not Found", reason=", ".join(missing))
        try:
            c = compare(_form(self.form_path), left, right,
                        left_expression=self.left_expression,
                        right_expression=self.right_expression,
                        left_rules=self.left_rules, right_rules=self.right_rules,
                        common_rules=self.common_rules,
                        left_statements=self.left_statements,
                        right_statements=self.right_statements,
                        common_statements=self.common_statements)
        except CompareError as exc:
            return self.format_error(error="FORM Error", reason=str(exc))
        report = {"status": "ok", "verdict": c.verdict,
                  "terms": {"left": c.left_terms, "right": c.right_terms,
                            "difference": c.difference_terms},
                  "files": {"left": left, "right": right}}
        if c.difference:
            report["difference"] = _truncate(c.difference, self.max_chars)
        if c.note:
            report["note"] = c.note
        return json.dumps(report, indent=2)
