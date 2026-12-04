"""
# renormalise_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
DecomposeMartinResult and RenormaliseMartin -- MaRTIn results written in
a basis of structures, and MS-bar counterterms and one-loop running read
off their poles.
"""

import json
import os
from typing import Any, Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .project import ProjectionError, decompose, read_saved
from .renormalise import beta, operator_mixing, two_point, vertex
from .run_tool import _form


def _saved(base: str, runs_dir: str, ref: str) -> str:
    """A RunMartin run name, or a .sav path, as the path of its sum."""
    if ref.endswith(".sav"):
        return ref if os.path.isabs(ref) else os.path.join(base, ref)
    runs = runs_dir if os.path.isabs(runs_dir) else os.path.join(base, runs_dir)
    return os.path.join(runs, ref, "results", f"form.{ref}", "diasum.sav")


def _missing(*paths: str) -> Optional[str]:
    gone = [p for p in paths if not os.path.isfile(p)]
    return ", ".join(gone) if gone else None


class DecomposeMartinResult(BaseTool):
    """
    Write a MaRTIn result as a combination of basis structures -- other
    MaRTIn results, typically tree-level runs (loops = 0) -- in four
    dimensions, and say whether anything is left over.

    Use it to read off a matching coefficient (a heavy exchange at low
    momentum against the operators it matches onto) or any one-loop
    result in terms of tree structures. Dirac strings are compared by
    traces leg by leg, so structures related by Fierz identities -- for
    identical fermions, a colour octet in one pairing of the legs and a
    singlet in the other -- are recognised; evanescent structures (zero
    in four dimensions) project to zero.

    basis: {name: {"result": run name or .sav, "statements": FORM code}},
    statements typically setting the model's coefficients so that the
    basis element is one operator with coefficient 1 ("id C1 = 1; id C2
    = 0;"). ep_power picks the coefficient of ep^n (e.g. -1 for the
    pole); omit it for a tree-level result.

    complete is false when the result has structures outside the basis;
    residual then shows their projections.

    Output: {"coefficients": {name: expression}, "complete": bool,
    "residual": {...}}.
    """

    result: str = RuntimeField(description="Run name or .sav path")
    basis: Dict[str, Dict[str, str]] = RuntimeField(
        description='{name: {"result": run or .sav, "statements": FORM code}}')
    ep_power: Optional[int] = RuntimeField(default=None, description="Coefficient of ep^n only")
    statements: str = RuntimeField(default="", description="FORM statements applied to the result first")
    runs_dir: str = RuntimeField(default="martin_runs", description="Where RunMartin's runs are")

    base_directory: str = StateField(description="Working directory")
    form_path: Optional[str] = StateField(default=None, description="FORM executable")

    def _run(self) -> str:
        form = _form(self.form_path)
        path = _saved(self.base_directory, self.runs_dir, self.result)
        bpaths = {n: _saved(self.base_directory, self.runs_dir, b.get("result", ""))
                  for n, b in self.basis.items()}
        gone = _missing(path, *bpaths.values())
        if gone:
            return self.format_error(error="File Not Found", reason=gone)
        try:
            terms = read_saved(form, path, ep_power=self.ep_power, statements=self.statements)
            basis = {n: read_saved(form, bpaths[n], statements=b.get("statements", ""))
                     for n, b in self.basis.items()}
            d = decompose(form, terms, basis)
        except ProjectionError as exc:
            return self.format_error(error="Projection Error", reason=str(exc))
        return json.dumps({"status": "ok", "coefficients": d.coefficients,
                           "complete": d.complete, "residual": d.residual}, indent=2)


class RenormaliseMartin(BaseTool):
    """
    MS-bar counterterms and one-loop running from MaRTIn's UV poles (runs
    with quantity "uv"), in the conventions of the model's own Feynman
    rules, each pinned by a textbook check (QCD's beta_0 = 11 - 2 n_f/3,
    the quark counterterms, the current-current and Delta S = 2
    anomalous dimensions).

    mode "field": a self-energy -> field and mass counterterms.
      kind "fermion": dZ_L, dZ_R, dM_L, dM_R (dZ, dM when equal; for a
      Dirac mass dM = m dZ + dm). kind "vector": dZ (transverse) and dM2;
      a note if the pole is not transverse. kind "scalar": dZ, dM2.
      IRA's mIRA terms are dropped (they are cancelled by IRA's own
      counterterms).
    mode "vertex": a vertex's pole and its tree level (tree: a loops = 0
      run with the same legs) -> dV, the counterterm as a multiple of the
      tree vertex. With coupling and the legs' field dZ (legs, or
      legs_dZ), also dZ_g = dV - legs_dZ and beta(coupling).
    mode "mixing": the pole of an operator insertion (insertions = 1),
      with every operator's coefficient symbolic, and a tree-level run of
      the same (tree) -> the one-loop matrix M, Z = 1 + M + legs_dZ and
      gamma (mu dC/dmu = gamma^T C). operators maps each operator's name
      to its coefficient symbol in the model.

    The legs: pass legs, one entry per kind of external field, as
    {"dZ": its field-mode dZ, "n": how many legs carry it}; the tool forms
    legs_dZ = 1/2 x sum n dZ and returns it. E.g. phi psibar psi:
    [{"dZ": dZ_phi, "n": 1}, {"dZ": dZ_psi, "n": 2}]. legs_dZ is the same
    thing written out by hand.

    All values are residues of 1/ep. Running uses beta_x = x sum_y k_y y
    da/dy and gamma = -sum_y k_y y da/dy, with k = 1 for every coupling
    unless weights says otherwise (2 for a quartic).

    Output: {"values": {...}} (field, vertex) or {"M", "Z", "gamma"}
    (mixing), "complete" (false if the pole has structures outside the
    basis), "notes".
    """

    mode: str = RuntimeField(description="field, vertex or mixing")
    result: str = RuntimeField(description="Run name or .sav path of the uv run")
    kind: Optional[str] = RuntimeField(default=None, description="field: fermion, vector or scalar")
    tree: Optional[str] = RuntimeField(default=None, description="vertex, mixing: the loops = 0 run")
    operators: Optional[Dict[str, str]] = RuntimeField(
        default=None, description="mixing: operator name -> its coefficient symbol")
    coupling: Optional[str] = RuntimeField(default=None, description="vertex: the coupling whose beta to give")
    legs: Optional[List[Dict[str, Any]]] = RuntimeField(
        default=None, description='vertex, mixing: [{"dZ": a field dZ, "n": legs carrying it}]; '
                                  'the tool takes 1/2 x sum n dZ')
    legs_dZ: Optional[str] = RuntimeField(
        default=None, description="Instead of legs: 1/2 x sum of the external legs' field dZ, "
                                  "written out, e.g. 2*(dZq) for four quark legs")
    weights: Optional[Dict[str, int]] = RuntimeField(
        default=None, description="Loop weights k of couplings (default 1; 2 for a quartic)")
    statements: str = RuntimeField(default="", description="FORM statements applied to the result")
    runs_dir: str = RuntimeField(default="martin_runs", description="Where RunMartin's runs are")

    base_directory: str = StateField(description="Working directory")
    form_path: Optional[str] = StateField(default=None, description="FORM executable")

    def _legs_dZ(self) -> Optional[str]:
        """legs_dZ from legs (1/2 x sum n dZ), or as given."""
        if not self.legs:
            return self.legs_dZ
        terms = []
        for leg in self.legs:
            dz, n = leg.get("dZ"), leg.get("n", 1)
            if not dz or not isinstance(n, int) or n < 1:
                raise ValueError(f'each leg is {{"dZ": expression, "n": positive integer}}, got {leg}')
            terms.append(f"{n}*({dz})")
        return "(" + " + ".join(terms) + ")/2"

    def _run(self) -> str:
        if self.legs and self.legs_dZ:
            return self.format_error(error="Invalid Parameter",
                                     reason="give legs or legs_dZ, not both")
        try:
            legs_dZ = self._legs_dZ()
        except ValueError as exc:
            return self.format_error(error="Invalid Parameter", reason=str(exc))
        form = _form(self.form_path)
        path = _saved(self.base_directory, self.runs_dir, self.result)
        tree = _saved(self.base_directory, self.runs_dir, self.tree) if self.tree else None
        gone = _missing(path, *([tree] if tree else []))
        if gone:
            return self.format_error(error="File Not Found", reason=gone)
        try:
            if self.mode == "field":
                if self.kind not in ("fermion", "vector", "scalar"):
                    return self.format_error(error="Missing Parameter",
                                             reason="kind: fermion, vector or scalar")
                ct = two_point(form, path, self.kind, self.statements)
                return json.dumps({"status": "ok", "values": ct.values,
                                   "complete": ct.decomposition.complete,
                                   "residual": ct.decomposition.residual, "notes": ct.notes}, indent=2)
            if self.mode == "vertex":
                if not tree:
                    return self.format_error(error="Missing Parameter", reason="tree: the loops = 0 run")
                ct = vertex(form, path, tree, self.statements)
                values = dict(ct.values)
                if self.coupling and legs_dZ:
                    a = f"({values['dV']}) - ({legs_dZ})"
                    values["legs_dZ"] = legs_dZ
                    values["dZ_g"] = a
                    values["beta"] = beta(self.coupling, a, self.weights)
                return json.dumps({"status": "ok", "values": values,
                                   "complete": ct.decomposition.complete,
                                   "residual": ct.decomposition.residual, "notes": ct.notes}, indent=2)
            if self.mode == "mixing":
                if not tree or not self.operators:
                    return self.format_error(error="Missing Parameter",
                                             reason="tree and operators are needed")
                trees = {}
                for name, coeff in self.operators.items():
                    st = "\n".join(f"id {c} = {1 if c == coeff else 0};" for c in self.operators.values())
                    trees[name] = read_saved(form, tree, statements=st)
                m = operator_mixing(form, path, trees, self.operators, legs_dZ or "0",
                                    self.weights, self.statements)
                notes = list(m.notes)
                if not legs_dZ:
                    notes.append("legs not given: Z and gamma lack the field renormalisation")
                return json.dumps({"status": "ok", "M": m.M, "Z": m.Z, "gamma": m.gamma,
                                   "complete": m.decomposition.complete,
                                   "residual": m.decomposition.residual, "notes": notes}, indent=2)
        except ProjectionError as exc:
            return self.format_error(error="Projection Error", reason=str(exc))
        return self.format_error(error="Invalid Parameter", reason="mode: field, vertex or mixing")
