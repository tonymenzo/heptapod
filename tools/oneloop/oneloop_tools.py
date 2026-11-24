"""
# oneloop_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
The oneloop bundle: OneLoopAmplitude, ProjectFormFactors, EvaluateOneLoop,
CheckOneLoop and ExportExpression.
"""

import json
import math
import os
import random
import re
from collections import Counter
from typing import Dict, List, Optional, Union

import sympy as sp
from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .loopfunctions import latex as _latex
from .amplitude import (NOTATION, AmplitudeError, AmplitudeSpec, build_amplitude_script, check_invariants,
                        eliminated_momentum, mathematica_errors, parse_process, read_structured,
                        readable_structure, readable_structures, resolve_model, run_wl, to_pvexpr, tool_versions)
from .pvexpr import (CONVENTIONS, Delta, PVEvalError, PVExpr, PVExprError, PointValue, derivative,
                     evaluate_closed_form, from_mathematica, jsonable_point, point_values, substitute, text)

_CLASSES = {1: "tadpole", 2: "bubble", 3: "triangle", 4: "box", 5: "pentagon"}


def _check_index_names(spec) -> None:
    """A model symbol (a coupling, a mass) or an invariant named like one of the
    amplitude's Lorentz indices (default mu, nu, ...) would be read as that
    index: refused, with the fix. (A trilinear coupling is often called mu.)"""
    names = set()
    mod = spec.model.model + ".mod"
    if os.path.isfile(mod):
        from tools.feynrules.feynarts_model import parse_couplings
        for c in parse_couplings(mod):
            names |= set(re.findall(r"(?<![\w`$])([A-Za-z][A-Za-z0-9]*)(?![\w`$\[])", c.value))
    for v in spec.invariants.values():
        names |= set(re.findall(r"(?<![\w`$])([A-Za-z][A-Za-z0-9]*)(?![\w`$\[])", str(v)))
    clash = sorted(names & set(spec.indices))
    if clash:
        free = [n for n in ("al", "be", "ga", "de", "rh", "si") if n not in names][:len(spec.indices)]
        raise AmplitudeError(f"the model or the invariants use {clash} as a symbol, which is also one of this "
                             f"amplitude's Lorentz index names {spec.indices}: pass indices={free} (and the "
                             "same names to ProjectFormFactors)")


def _sm_fields(model, loop_particles: str) -> List[str]:
    """FeynArts patterns of a model's SM.fr classes, for loop_particles='new'."""
    if loop_particles == "all":
        return []
    if loop_particles != "new":
        raise AmplitudeError("loop_particles is 'all' or 'new'")
    if not model.manifest:
        raise AmplitudeError("loop_particles='new' needs a WriteFeynArtsModel model (its manifest names "
                             "the classes); for a built-in model use exclude_particles")
    from tools.feynrules.feynarts_model import _SM_FR_CLASSES
    return [f["field"] for f in model.manifest.get("fields", []) if f.get("name") in _SM_FR_CLASSES]


def _vertex_hint(spec, fields) -> str:
    """The model's couplings of each external field, for a 'no diagrams'
    error: a field in no coupling with the loop's particles has no diagram."""
    mod = spec.model.model + ".mod"
    if not os.path.isfile(mod):
        return ""
    from tools.feynrules.feynarts_model import parse_couplings
    names = {v: k for k, v in spec.model.names().items()}
    couplings = parse_couplings(mod)
    lines = []
    for f in dict.fromkeys(x.lstrip("-") for x in fields):
        cls = re.sub(r",.*\]", "]", f)
        with_f = [" ".join(("-" if a else "") + names.get(c, c) for a, c, _ in cp.fields)
                  for cp in couplings if any(c == cls for _, c, _ in cp.fields)]
        lines.append(f"{names.get(cls, cls)} ({cls}) is in {len(with_f)} coupling(s)"
                     + (f": {with_f[:8]}" if with_f else ""))
    return (". The model's couplings of the external fields -- " + "; ".join(lines)
            + ". A loop needs each external field coupled to the loop's particles (a charged "
              "field's photon vertex comes from its kinetic term with DC)")


def _clip(s: str, limit: int) -> Dict[str, object]:
    return {"text": s} if len(s) <= limit else {"text": s[:limit], "truncated": True, "characters": len(s)}


def _point_entry(point, v) -> Dict[str, object]:
    """One numeric point: its value, and what the engine said about it."""
    from .looptools import precision
    entry: Dict[str, object] = {"point": point, "value": v.as_dict(), "precision": precision(v)}
    if v.fallback:
        entry["engine_fallback"] = v.fallback
    if v.unreliable:
        entry["unreliable"] = v.unreliable
    if v.warnings:
        entry["warnings"] = v.warnings
    return entry


def _numeric_report(engine: str, results: List[Dict[str, object]]) -> Dict[str, object]:
    """status "ok", or "unreliable" when a point holds a value no engine could
    vouch for (or one its PV terms cancel too far for); a fallback to mpmath
    is reported, with a warning, but is ok."""
    out: Dict[str, object] = {"status": "unreliable" if any("unreliable" in r for r in results) else "ok",
                              "engine": engine, "points": results}
    warnings = []
    if any("engine_fallback" in r for r in results):
        warnings.append("some integrals were integrated over Feynman parameters (mpmath) instead of taken "
                        "from LoopTools: tensor coefficients with an ill-conditioned Gram determinant "
                        "(small or vanishing, e.g. q^2 = 0 or a light external mass), where LoopTools' "
                        "reduction is not trusted, or values LoopTools had no finite number for. See "
                        "each point's engine_fallback")
    if out["status"] == "unreliable":
        warnings.append("some values are NOT reliable (see each point's unreliable): an ill-conditioned "
                        "Gram determinant or mass hierarchy where the Feynman-parameter integral cannot "
                        "stand in, or PV terms that cancel too many digits. Use EvaluateOneLoop mode "
                        "analytic (with series in the small invariant)")
    if warnings:
        out["warnings"] = warnings
    return out


#: What the dipole preset's form factors are; also in VerifyResult's output.
DIPOLE_CONVENTIONS = {
    "amplitude": "f_in(p1) -> f_out(p2) V(q), q = p1 - p2 (outgoing), polarisation amputated; M as "
                 "OneLoopAmplitude's (iM = sum of diagrams), couplings (e, gs) included",
    "sigma": "M^mu = ubar_out [ i sigma^{mu nu} q_nu (sigmaL P_L + sigmaR P_R) + gamma^mu, q^mu terms ] u_in "
             "x colour (T^a_(out,in) for a gluon, delta for a photon; stripped). sigma^{mu nu} = (i/2)[g^mu, "
             "g^nu], P_L,R = (1 -+ gamma5)/2. Exact in the masses",
    "lagrangian": "L_eff = c_R fbar_out sigma^{mu nu} P_R f_in F_{mu nu} + c_L fbar_out sigma^{mu nu} P_L f_in "
                  "F_{mu nu} (+ h.c. when out != in; T^a G^a_{mu nu} for a gluon) gives c_R,L = -sigmaR,L/2",
    "wilson": "H_eff = -L_eff = C_R N fbar_out sigma P_R f_in F + ... (N your normalisation, e.g. e m_b/(16 pi^2) "
              "for C7, gs m_b/(16 pi^2) for C8): C_R = sigmaR/(2N), C_L = sigmaL/(2N)",
    "diagonal": "f_out = f_in: Gamma^mu = T [gamma^mu F1 + i sigma^{mu nu} q'_nu/(2m) (F2 + F2g5 gamma5)], q' = "
                "p2 - p1, T the tree's ubar gamma^mu u coefficient: F2 = -m (sigmaL + sigmaR)/T (= a for a photon), "
                "F2g5 = -m (sigmaR - sigmaL)/T; the EDM (H = -d sigma.E) d = -i e Q F2g5/(2m) = i (sigmaR - sigmaL)/2 "
                "(edm, in FeynRules' convention, where T = e Q). a and d are physical: no convention changes them",
    "gauge_sign": "FeynRules' D = d - i e Q A - i gs T^a G^a (every WriteFeynArtsModel model); with D = d + i e Q A "
                  "every sigma, c and C flips sign (a, d and F2 do not)",
}


#: How the four_fermion coefficients map onto Wilson coefficients.
FOUR_FERMION_MATCHING = {
    "amplitude": "M = sum_k C_k S_k + remainder (four dimensions), M as OneLoopAmplitude's: iM = sum of "
                 "diagrams. C_k multiplies S_k exactly as displayed (P_L = GA[7] = (1 - gamma5)/2)",
    "lagrangian": "L_eff = c_O O gives, at tree level, M = c_O <f|O|i>. O = (fbar_a G f_b)(fbar_c G' f_d) with "
                  "two DIFFERENT bilinears: <f|O|i> is the one structure pairing O's bilinears with the legs, "
                  "c_O = C_S. Two IDENTICAL bilinears, e.g. (sbar g^mu P_L d)(sbar g_mu P_L d): <f|O|i> = "
                  "2 (S_direct - S_crossed), so c_O = C_direct/2 = -C_crossed/2 (the factor 1/2 is the two "
                  "Wick contractions)",
    "hamiltonian": "H_eff = -L_eff: a Hamiltonian's coefficient is C_H = -c_O. Check the overall sign: it is "
                   "the convention most often lost",
    "validated": "for 'd s~ > s d~' (process order: f, conjugate of g -> g, conjugate of f) against "
                 "Dorsner et al., Phys. Rept. 641 (2016) 1: C_H = -C_direct/2 with S_direct = "
                 "[ubar(k1) gamma^mu P_L u(p1)] [vbar(p2) gamma^mu P_L v(k2)] delta(c1,c3) delta(c2,c4) "
                 "(tools/oneloop/tests, test_box_matching_four_fermion)",
}


def project_per_diagram(saved: str, amp: PVExpr, preset: str, params: Dict[str, object], tags: List[str],
                        workdir: str, stem: str, wolframscript: Optional[str], timeout: int,
                        subst: Optional[Dict[str, object]] = None) -> List[Dict[str, object]]:
    """Each diagram's form factors (the same projection, one diagram at a
    time): [{"diagram", "class", "loop_masses", "loop_particles"?, "form_factors": {tag: file}}].
    Not separately gauge invariant; what a missing diagram is found by."""
    from .projections import build_project_script
    code = build_project_script(saved, amp.meta.get("invariants", {}), preset, params, per_diagram=True)
    script, res = run_wl(code, workdir, stem + "_diagrams", wolframscript, timeout)
    if res.parsed_results.get("status") != "complete":
        raise AmplitudeError(f"{res.parsed_results.get('status') or 'no status'}: "
                             f"{mathematica_errors(res.stdout + res.stderr)} (script: {script})")
    nd = int(res.parsed_results.get("numerical", {}).get("ndiagrams", 0) or 0)
    if nd == 0:
        raise AmplitudeError("the saved amplitude has no per-diagram parts (an older OneLoopAmplitude file: "
                             "rerun OneLoopAmplitude)")
    info = {d.get("diagram"): d for d in amp.meta.get("diagrams") or []}
    out = []
    for k in range(1, nd + 1):
        entry = {k_: v for k_, v in info.get(k, {"diagram": k}).items()}
        entry["form_factors"] = {}
        for tag in tags:
            t = f"{tag}_d{k}"
            if f"{t}_nstruct" not in res.parsed_results.get("numerical", {}):
                continue
            pv = to_pvexpr(read_structured(res.parsed_results, t), meta={
                "source": "ProjectFormFactors", "preset": preset, "form_factor": tag, "diagram": k,
                "amplitude": amp.meta.get("saved"), "invariants": amp.meta.get("invariants", {})})
            if subst:
                pv = substitute(pv, subst)
            entry["form_factors"][tag] = pv.write(os.path.join(workdir, f"{stem}_{tag}_d{k}.pvexpr.json"))
        out.append(entry)
    return out


def _dipole_legs(fields: Dict[str, List[str]], boson: str = "V") -> Optional[Dict[str, object]]:
    """The fermion legs of a f -> f V (boson "V") or f -> f S (boson "S")
    amplitude: colour-index numbers (FeynArts numbers legs incoming first) and
    whether it is diagonal."""
    ins, outs = list(fields.get("in") or []), list(fields.get("out") or [])
    legs = ins + outs
    ferm = [(k + 1, f) for k, f in enumerate(legs) if str(f).lstrip("-").startswith("F")]
    vec = [f for f in legs if str(f).lstrip("-").startswith(boson)]
    if len(ferm) != 2 or len(vec) != 1 or len(legs) != 3 or not ins or ferm[0][0] > len(ins) or ferm[1][0] <= len(ins):
        return None
    (ki, fi), (ko, fo) = ferm
    return {"col_in": ki, "col_out": ko, "diagonal": fi == fo, "in": fi, "out": fo}


def _diagram_list(text_in: str, props: List[str], manifest: Optional[dict]) -> List[Dict[str, object]]:
    """Each diagram's class and the masses (and, with a manifest, particles) on its loop."""
    by_mass: Dict[str, List[str]] = {}
    for f in (manifest or {}).get("fields", []):
        if f.get("mass") and f.get("mass") != "0":
            by_mass.setdefault(str(f["mass"]), []).append(str(f.get("name")))
    groups = re.findall(r"\{([^{}]*)\}", text_in or "")
    out = []
    for k, g in enumerate(groups):
        masses = [m.strip() for m in g.split(",") if m.strip()]
        entry: Dict[str, object] = {"diagram": k + 1, "loop_masses": masses}
        if k < len(props):
            entry["class"] = _CLASSES.get(int(props[k]), f"{props[k]}-point")
        if by_mass:
            entry["loop_particles"] = ["/".join(by_mass.get(m, [m])) if m != "0" else "massless" for m in masses]
        out.append(entry)
    return out


class _OneLoopBase(BaseTool):
    """Paths shared by the oneloop tools."""

    base_directory: str = StateField(description="Working directory")
    wolframscript_path: Optional[str] = StateField(default=None, description="wolframscript")

    def _abs(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_directory, path)

    def _check_name(self, name: str) -> Optional[str]:
        if not re.fullmatch(r"[A-Za-z][\w-]*", name):
            return self.format_error(error="Invalid Input", reason="name: letters, digits, _ and -")
        return None

    def _read_pvexpr(self, path: str) -> PVExpr:
        p = self._abs(path)
        if not os.path.isfile(p):
            raise PVExprError(f"no such file: {p}")
        return PVExpr.read(p)


class OneLoopAmplitude(_OneLoopBase):
    """
    One-loop amplitude of a process from a FeynArts model, reduced to
    Passarino-Veltman functions: FeynArts (topologies, insertions,
    amplitudes) -> FeynCalc (Dirac and colour algebra, tensor reduction).

    model: a WriteFeynArtsModel result (its .manifest.json, or the model
    directory) or a FeynArts built-in: SM, SMQCD, QED.
    process: FeynArts fields, "S[1] -> V[1], V[1]", "F[2, {1}] -> F[2, {1}], V[1]";
    with a WriteFeynArtsModel model, also its particle names, "h > a a"
    (the manifest lists them). Momenta: incoming p1, p2, ..., outgoing k1,
    k2, ... unless given; momentum conservation eliminates the LAST
    outgoing momentum. invariants: scalar products of the remaining momenta,
    {"p1.p1": "mH^2", "p1.k1": "mH^2/2", "k1.k1": "0"}, in the MODEL'S
    symbols (FeynArts' SM: mH, mW, mt, e, sinW, ...).

    Normalisation: the pvexpr holds M (<f|S-1|i> = i (2 pi)^4 delta M) in
    LoopTools-normalised PV functions -- int d^4q/(2 pi)^4 = i/(16 pi^2) x
    [PV] -- with the UV pole as Delta. External vector polarisations are
    amputated: their Lorentz indices (indices, default mu, nu, ...) stay free;
    spinors stay. The amplitude is a sum of STRUCTURES (free indices, spinor
    chains, colour) times scalar coefficients; each structure is a symbol
    struct1, struct2, ... and "structures" gives its FeynCalc form. Closed
    quark loops carry their colour factor.

    Filters, mirroring RunMartin's: exclude_topologies (FeynArts classes,
    default Tadpoles and WFCorrections; add Reducible for 1PI only),
    exclude_particles (FeynArts patterns, "S[_]", "V[2]", "F[3, {1|2}]").
    loop_particles: "all" (default) or "new" -- only the model's own fields
    in the loop, every SM.fr field (photon, W, Z, gluon, ghosts, Goldstones,
    Higgs, SM fermions) kept out: the new-physics part of an SM process, e.g.
    an oblique parameter's W and Z self-energies. External legs are not
    affected. Needs a WriteFeynArtsModel model.
    gamma5: NDR (default) or BMHV; gamma5.ambiguous_traces counts the closed
    traces with an ODD number of gamma5 (chiral projectors written out) and
    four or more other gammas -- in NDR those are ambiguous, rerun in BMHV.
    An even number of gamma5 is unambiguous, and BMHV counts nothing.
    reduce: pave (tensor coefficients C1, C12, ...) or tid (scalar A0 ... D0).
    zero_momenta: every external momentum set to zero in the loop (propagators
    and vertices; spinors keep them as labels) -- matching onto local
    operators, e.g. a four-fermion Wilson coefficient; no invariants needed.
    amputate_spinors: the external spinors removed, so the result is the
    Dirac matrix between them -- an off-shell fermion self-energy, with no
    Dirac equation applied.

    The tree-level amplitude, when there is one, is kept for normalising
    form factors (ProjectFormFactors' dipole preset).

    Output: {"status", "diagrams", "classes" (bubble/triangle/box counts),
    "functions", "uv_pole" (exact, in struct symbols), "structures",
    "structures_readable" (spinor chains in P_L/P_R notation; FeynCalc's
    GA[7] is P_L = (1 - gamma5)/2), "diagram_list" (each diagram's class
    and loop particles), "symbols", "gamma5", "files": {"pvexpr",
    "mathematica", "script"}}
    """

    model: str = RuntimeField(description="WriteFeynArtsModel manifest/directory, or SM, SMQCD, QED")
    process: str = RuntimeField(description="'S[1] -> V[1], V[1]' or, with a manifest, 'h > a a'")
    invariants: Optional[Dict[str, Union[str, float, int]]] = RuntimeField(default=None, description='{"p1.p1": "mH^2", ...}')
    incoming_momenta: Optional[List[str]] = RuntimeField(default=None, description="Default p1, p2, ...")
    outgoing_momenta: Optional[List[str]] = RuntimeField(default=None, description="Default k1, k2, ...")
    indices: Optional[List[str]] = RuntimeField(default=None, description="Lorentz indices of external vectors")
    exclude_topologies: Optional[List[str]] = RuntimeField(
        default=None, description="FeynArts topology classes; default ['Tadpoles', 'WFCorrections']")
    exclude_particles: Optional[List[str]] = RuntimeField(default=None, description="FeynArts field patterns")
    loop_particles: str = RuntimeField(default="all", description="'all' or 'new' (no SM.fr field in the loop)")
    gamma5: str = RuntimeField(default="NDR", description="NDR or BMHV")
    reduce: str = RuntimeField(default="pave", description="pave or tid")
    zero_momenta: bool = RuntimeField(default=False, description="External momenta set to zero (matching)")
    amputate_spinors: bool = RuntimeField(default=False, description="Drop external spinors: a Dirac matrix")
    name: str = RuntimeField(default="amplitude", description="Name for the files")
    output_dir: str = RuntimeField(default="oneloop", description="Directory, relative to base_directory")
    timeout: int = RuntimeField(default=1800, description="Seconds before Mathematica is stopped")
    max_chars: int = RuntimeField(default=4000, description="Longest expression returned inline")

    def _run(self) -> str:
        err = self._check_name(self.name)
        if err:
            return err
        try:
            model = resolve_model(self.model, self.base_directory)
            ins, outs = parse_process(self.process, model)
            nv = sum(1 for f in ins + outs if f.lstrip("-").startswith("V"))
            spec = AmplitudeSpec(
                model, ins, outs,
                self.incoming_momenta or [f"p{i + 1}" for i in range(len(ins))],
                self.outgoing_momenta or [f"k{i + 1}" for i in range(len(outs))],
                self.indices or ["mu", "nu", "rho", "sigma", "alpha", "beta"][:nv],
                dict(self.invariants or {}),
                exclude_topologies=list(self.exclude_topologies) if self.exclude_topologies is not None
                else ["Tadpoles", "WFCorrections"],
                exclude_particles=list(self.exclude_particles or []) + _sm_fields(model, self.loop_particles),
                gamma5=self.gamma5, reduce=self.reduce, zero_momenta=self.zero_momenta,
                amputate_spinors=self.amputate_spinors)
            if len(spec.in_momenta) != len(ins) or len(spec.out_momenta) != len(outs):
                raise AmplitudeError("give one momentum per incoming and per outgoing particle")
            check_invariants(spec)
            _check_index_names(spec)
            workdir = self._abs(self.output_dir)
            os.makedirs(workdir, exist_ok=True)
            saved = os.path.join(workdir, f"{self.name}.m")
            script, res = run_wl(build_amplitude_script(spec, saved), workdir, self.name,
                                 self.wolframscript_path, self.timeout)
        except AmplitudeError as exc:
            return self.format_error(error="Invalid Input", reason=str(exc))
        status = res.parsed_results.get("status")
        num = res.parsed_results.get("numerical", {})
        if status == "no diagrams":
            return self.format_error(error="No Diagrams", reason=(
                "FeynArts found no one-loop diagrams: check the process's fields and the "
                "exclude_particles / exclude_topologies filters" + _vertex_hint(spec, ins + outs)))
        if status != "complete":
            return self.format_error(error="Mathematica Error", reason=(
                f"{status or 'no status'}: {mathematica_errors(res.stdout + res.stderr)} (script: {script})"))
        try:
            pv = to_pvexpr(read_structured(res.parsed_results, "amp"), meta={
                "source": "OneLoopAmplitude", "model": spec.model.model, "process": self.process,
                "fields": {"in": ins, "out": outs}, "momenta": {
                    "in": spec.in_momenta, "out": spec.out_momenta,
                    **({"eliminated": dict(zip(("name", "as"), eliminated_momentum(spec)))}
                       if eliminated_momentum(spec) else {})},
                "indices": spec.indices, "invariants": spec.invariants, "saved": saved,
                "gamma5": self.gamma5, "versions": tool_versions(res.parsed_results)})
            tree = read_structured(res.parsed_results, "tree")
        except AmplitudeError as exc:
            return self.format_error(error="Conversion Error", reason=str(exc))
        props = re.findall(r"\d+", res.parsed_results.get("symbolic", {}).get("propagators", ""))
        classes = Counter(_CLASSES.get(int(n), f"{n}-point") for n in props)
        diagram_list = _diagram_list(res.parsed_results.get("symbolic", {}).get("loop_masses", ""), props,
                                     spec.model.manifest)
        pv.meta["diagrams"] = diagram_list
        pv_file = pv.write(os.path.join(workdir, f"{self.name}.pvexpr.json"))
        out = {
            "status": "ok", "conventions": CONVENTIONS,
            "diagrams": int(num.get("diagrams", 0)), "classes": dict(classes),
            "functions": pv.functions_present(),
            "uv_pole": _clip(text(pv.uv_pole()), self.max_chars),
            "structures": pv.meta.get("structures", {}),
            **({"structures_readable": readable} if (readable := readable_structures(pv.meta.get("structures", {})))
               else {}),
            "diagram_list": diagram_list,
            "versions": pv.meta.get("versions"),
            "symbols": pv.free_symbols(),
            "tree_level": bool(tree.structures),
            "gamma5": {"scheme": self.gamma5, "ambiguous_traces": int(num.get("gamma5_traces", 0))},
            "files": {"pvexpr": pv_file, "mathematica": saved, "script": script},
        }
        warnings = []
        if self.gamma5 == "NDR" and out["gamma5"]["ambiguous_traces"]:
            warnings.append("fermion traces with an odd number of gamma5 and four or more other gammas "
                            "appear; NDR is "
                            "ambiguous there. ProjectFormFactors takes them in four dimensions after "
                            "projection, right for a UV-finite form factor; otherwise rerun with "
                            "gamma5='BMHV'")
        left = sorted(set(re.findall(r"SPD?\(\s*\w+\s*,\s*\w+\s*\)", text(pv.to_sympy()))))
        if left:
            out["unset_invariants"] = left
            warnings.append(f"scalar products without values remain: {left}. Numbers need them: give "
                            "every scalar product of the independent momenta in invariants "
                            "(keys like 'p1.k1'), in the model's symbols")
        if eliminated_momentum(spec):
            out["momenta"] = {"in": spec.in_momenta, "out": spec.out_momenta,
                              "eliminated": f"{eliminated_momentum(spec)[0]} = {eliminated_momentum(spec)[1]}"}
        if warnings:
            out["warnings"] = warnings
        return json.dumps(out, indent=2)


class ProjectFormFactors(_OneLoopBase):
    """
    Project a OneLoopAmplitude result onto form factors, each written as its
    own pvexpr file (then EvaluateOneLoop / CheckOneLoop on it).

    amplitude: the pvexpr file OneLoopAmplitude wrote (it knows the saved
    FeynCalc amplitude and the invariants). preset and params:

      scalar_to_two_photons  {"k1", "k2", "mu", "nu"}: photons' momenta (k2 may
          be a sum, e.g. "p1 - k1" when conservation eliminated it) and
          indices. A in M = [A (k1.k2 g^{mu nu} - k2^mu k1^nu) + A5 eps^{mu nu
          rho sigma} k1_rho k2_sigma] eps1* eps2* (A5: a CP-odd, pseudoscalar
          coupling); Gamma(S -> gamma gamma) = (|A|^2 + |A5|^2) mS^3/(64 pi),
          for two photons only (identical particles: the 1/2). S -> Z gamma
          (a warning names a non-photon leg): A and A5 hold when the
          photon's Ward identity does, and Gamma = (|A|^2 + |A5|^2) mS^3
          (1 - mZ^2/mS^2)^3/(32 pi).
      dipole  {"p1", "p2", "mu"} (+ "mass", "tree_coupling" for f -> f): the
          incoming and outgoing fermion's momenta and the boson's index, for
          f_in -> f_out + photon or gluon at q^2 = 0 (p1.p1 = m_in^2, p2.p2 =
          m_out^2, p1.p2 = (m_in^2 + m_out^2)/2), any masses. sigmaL, sigmaR:
          M^mu = ubar_out [i sigma^{mu nu} q_nu (sigmaL P_L + sigmaR P_R) + ...] u_in,
          q = p1 - p2, couplings included, the colour T^a_(out,in) or delta
          stripped ("colour" says which). L_eff = c fbar_out sigma^{mu nu} P_R f_in
          F_{mu nu} gives c = -sigmaR/2; H_eff = -L_eff = C N O gives C = sigmaR/(2N)
          (C7: N = e m_b/(16 pi^2); C8 the same with gs, T^a G^a_{mu nu}) --
          "dipole_conventions" spells it out. f_in = f_out with "mass": also F2(0)
          (= a, the anomalous magnetic moment, normalised by the TREE-level
          vertex), F2g5 (F3, same normalisation) and edm, the EDM d (H = -d
          sigma.E) = i (sigmaR - sigmaL)/2 in FeynRules' D = d - i e Q A; a neutral
          fermion's F2 needs tree_coupling (T, the coefficient of ubar gamma^mu u in
          the tree M). A transition (f_in != f_out) has no tree vertex: no F2, and
          tree_coupling is refused.
      fermion_vector_vertex  {"p1", "p2", "mu", "m1", "m2"}: the whole
          on-shell f_in(p1) -> f_out(p2) V vertex at any q^2 (p1.p1 = m1^2,
          p2.p2 = m2^2, p1.p2 = (m1^2 + m2^2 - q^2)/2), in the complete basis
          M^mu = ubar_out [gamma^mu (FL P_L + FR P_R) + i sigma^{mu nu} q_nu
          (sigmaL P_L + sigmaR P_R) + q^mu (SL P_L + SR P_R)] u_in, q = p1 - p2,
          colour stripped as for dipole. sigmaL, sigmaR are the dipole preset's;
          FL, FR the charge (vector and axial: F_V = (FL + FR)/2, F_A = (FR - FL)/2)
          and, for f_in = f_out, the anapole in F_A; SL, SR the q^mu terms,
          which a photon's Ward identity ties to FL, FR and the self-energies.
          Compute the amplitude with exclude_topologies ["WFCorrections"] for
          the one-particle-irreducible vertex.
      fermion_scalar_vertex  {"p1", "p2"}: the incoming and outgoing
          fermion's momenta, for the on-shell f_in(p1) -> f_out(p2) S vertex at
          any q^2 = (p1 - p2)^2 (p1.p1 = m1^2, p2.p2 = m2^2): M = ubar_out
          (GL P_L + GR P_R) u_in, the whole on-shell vertex, colour stripped as
          for dipole; "tree" is the tree's {GL, GR}. Scalar and pseudoscalar
          parts: G_S = (GL + GR)/2, G_P = (GR - GL)/2 (G_S + G_P gamma5). For
          L = S fbar_out (y_L P_L + y_R P_R) f_in + h.c. the tree is GL = y_L,
          GR = y_R. Compute the amplitude with exclude_topologies
          ["WFCorrections"] for the one-particle-irreducible vertex.
      vector_vector_vector_vertex  {"p1", "p2", "alpha", "beta", "mu", "M1", "M2"}: V1(p1, alpha)
          -> V2(p2, beta) V3(q, mu), q = p1 - p2, V1 and V2 on shell (masses M1, M2,
          transverse polarisations), V3 at any q^2, colourless: M = g^{alpha beta}(F1 K + F1q q)^mu
          + p2^alpha p1^beta (F2 K + F2q q)^mu + F3 (q^alpha g^{beta mu} - q^beta g^{alpha mu})
          + F4 (q^alpha g^{beta mu} + q^beta g^{alpha mu}) + F5 eps^{alpha beta mu K}
          + F6 eps^{alpha beta mu q} + (F7 K + F7q q)^mu eps^{alpha beta q K}, K = p1 + p2.
          For W(p - Q) -> W(p + Q) photon(-2Q) in the static basis of Hagiwara et al.
          (Delta kappa, Delta Q): F1 = A, F3 = 2 A + Delta kappa, F2 = -Delta Q/(2 M_W^2), with A
          the charge form factor (A = F1_tree at tree level). "tree" is the tree's {F1, F3};
          odd_left what the epsilon projection leaves over (0 when the basis is complete).
          Compute the amplitude with exclude_topologies ["WFCorrections"].
      scalar_scalar_vector_vertex  {"p1", "p2", "mu"}: S_in(p1) -> S_out(p2) V
          at any virtualities (p1.p1, p2.p2 and p1.p2 free), colourless scalars:
          M^mu = F (p1 + p2)^mu + Fq q^mu, q = p1 - p2, the whole vertex (a
          scalar vertex has no other vector); "tree" is the tree's F. For a
          vector coupled to a conserved charge, the Ward identity with the
          scalar self-energy Sigma of the same loop (scalar_self_energy) is
          (p1^2 - p2^2) F + q^2 Fq = F_tree [Sigma(p1^2) - Sigma(p2^2)].
          p1 and p2 must be momenta the amplitude keeps (the outgoing
scalar's, k1, when the vector is the last outgoing leg). Compute the
          amplitude with exclude_topologies ["WFCorrections"].
      vector_self_energy  {"p", "mu", "nu"}: Pi_T (g^{mu nu} part) and
          Pi_L; with derivative "pp" (the symbol of p.p), also Pi_T'.
          Normalisation: M of V -> V is Pi^{mu nu} itself, so a mass shifts
          as M^2 -> M^2 + Pi_T(M^2); QED's photon gives Peskin's
          Pi^{mu nu} = (q^2 g - q q) Pi(q^2). Denner's (0709.1075, eq. 3.6)
          Sigma_T = -Pi_T, Sigma_L = -Pi_L.
      fermion_self_energy  {"p"}: the fermion's momentum, on an amplitude
          computed with amputate_spinors (f -> f, a Dirac matrix).
          Sigma(p) = pslash (SigmaL P_L + SigmaR P_R) + SigmaSL P_L + SigmaSR P_R;
          M = Sigma is Denner's Sigma (Gamma = i(pslash - m) + i Sigma), whose
          Sigma^S is m_f Sigma^S here (SigmaSL = SigmaSR = m_f Sigma^S_Denner for
          a vector-like fermion).
      scalar_self_energy  {}: Sigma(p^2) = M of S -> S, Denner's Sigma (Gamma =
          i(p^2 - M^2) + i Sigma): the pole moves to M^2 - Sigma(M^2).
      four_fermion  {"structures": [...]}: FeynCalc products of the
          amplitude's own spinor chains; coefficients in four dimensions
          (DiracReduce), and the remainder outside the basis ("complete").
          Compute the amplitude at zero external momenta for matching.
          structures may also be the amplitude's own names (struct1, ...).
          Each is shown in P_L/P_R notation (FeynCalc's GA[7] IS P_L =
          (1 - gamma5)/2, GA[6] P_R; "notation"). The C_k are coefficients of the
          AMPLITUDE, of the structures as displayed; "matching" states how they
          become Wilson coefficients: an operator made of two identical
          bilinears, e.g. (sbar g^mu P_L d)(sbar g_mu P_L d), has two Wick
          contractions, so L_eff's c_O = C_direct/2, and H_eff = -L_eff flips
          the sign.
          {"operators": "chiral" | "delta_f2"} instead of structures: the
          Wilson coefficients themselves, L_eff = sum_O c_O O, by the
          four-dimensional Fierz identities (fierz.py, checked at random
          spinors), for colourless external fermions:
            chiral    'x y~ > z w~', O = (zbar G x)(ybar G' w): SLL, SLR, SRL,
                      SRR (P_X x P_Y), VLL, VLR, VRL, VRR (gamma^mu P_X x
                      gamma_mu P_Y), TLL, TRR (sigma^{mu nu} P_X x sigma_{mu nu} P_X);
            delta_f2  'a b~ > b a~', O = (bbar G a)(bbar G' a): VLL, VRR, SLL,
                      SRR, SLR (VLR = -2 SLR, TLL = -12 SLL are not independent).
          For delta_f2 the amplitude must be Fierz consistent (its
          direct and crossed pairings one operator's two contractions):
          "fierz_outside" lists what the operators leave over, refused when
          not zero.

    substitute: symbol values applied to the form factors (e.g. {"pp": 0}).
    per_diagram (every preset but four_fermion): also each diagram's form
    factors, with the particles on its loop -- not separately gauge
    invariant, but what finds a missing diagram, or splits a self-energy
    into its bubbles and seagulls.

    Output: {"status", "form_factors": {name: {"file", "uv_pole",
    "functions"}}, "complete", "remainder", "structures", "matching",
    "colour", "dipole_conventions", "tree", "diagrams"?, "warnings"?}
    """

    amplitude: str = RuntimeField(description="pvexpr file written by OneLoopAmplitude")
    preset: str = RuntimeField(description="scalar_to_two_photons, dipole (sigma_L/R, any masses; F2, EDM for f -> f), fermion_vector_vertex (the full on-shell basis, any q^2), fermion_scalar_vertex (GL, GR, any q^2), scalar_scalar_vector_vertex (F, Fq, any virtualities), vector_vector_vector_vertex (F1 ... F7q, two vectors on shell), vector_self_energy, fermion_self_energy, scalar_self_energy, four_fermion")
    params: Dict[str, object] = RuntimeField(description="Preset parameters (see the description); four_fermion: structures, or operators 'chiral' / 'delta_f2'")
    derivative: Optional[str] = RuntimeField(default=None, description="vector_self_energy: d/d(symbol)")
    substitute: Optional[Dict[str, Union[str, float, int]]] = RuntimeField(default=None, description="Symbol values afterwards")
    per_diagram: bool = RuntimeField(default=False, description="every preset but four_fermion: also each diagram's form factors")
    name: Optional[str] = RuntimeField(default=None, description="File stem; default <amplitude>_<preset>")
    timeout: int = RuntimeField(default=900, description="Seconds before Mathematica is stopped")

    def _run(self) -> str:
        from .projections import build_project_script
        try:
            amp = self._read_pvexpr(self.amplitude)
        except PVExprError as exc:
            return self.format_error(error="Invalid pvexpr", reason=str(exc))
        saved = amp.meta.get("saved")
        if not saved or not os.path.isfile(saved):
            return self.format_error(error="Invalid Input", reason=(
                "amplitude must be a pvexpr whose meta.saved names the saved FeynCalc amplitude "
                "({amps, M, tree}, as OneLoopAmplitude writes it): that is what is projected"
                + (f"; {saved} does not exist" if saved else "")))
        legs = (amp.meta.get("fields") or {})
        legs = [str(f).lstrip("-") for f in (legs.get("in") or []) + (legs.get("out") or [])]
        need = {"scalar_to_two_photons": ("V", 2, "a scalar decaying to two photons, e.g. 'S > a a'"),
                "dipole": ("V", 1, "the fermion-photon vertex, e.g. 'f- > f- a' (not the self-energy "
                                   "'f- > f-')"),
                "fermion_vector_vertex": ("V", 1, "a fermion-vector vertex, e.g. 'f1 > f2 a'"),
                "fermion_scalar_vertex": ("S", 1, "a fermion-scalar vertex, e.g. 'f1 > f2 h'"),
                "scalar_scalar_vector_vertex": ("S", 2, "a scalar-scalar-vector vertex, e.g. 'S1 > S2 a'"),
                "vector_vector_vector_vertex": ("V", 3, "a three-vector vertex, e.g. 'W+ > W+ a'"),
                "vector_self_energy": ("V", 2, "a vector two-point function, e.g. 'Z > Z' or 'Z > a'"),
                "fermion_self_energy": ("F", 2, "a fermion two-point function, e.g. 'e- > e-', with "
                                               "amputate_spinors"),
                "scalar_self_energy": ("S", 2, "a scalar two-point function, e.g. 'h > h'")}
        if legs and self.preset in need:
            kind, n, what = need[self.preset]
            if sum(1 for f in legs if f.startswith(kind)) != n:
                return self.format_error(error="Invalid Input", reason=(
                    f"preset {self.preset} projects {what}; this amplitude's legs are {legs}. "
                    "Compute that amplitude with OneLoopAmplitude first"))
        stem = self.name or (os.path.basename(self.amplitude).replace(".pvexpr.json", "") + "_" + self.preset)
        err = self._check_name(stem)
        if err:
            return err
        workdir = os.path.dirname(saved)
        if self.preset == "four_fermion" and dict(self.params).get("operators") is not None:
            return self._operators(amp, str(dict(self.params)["operators"]), workdir, stem)
        try:
            params, notes = {k: v for k, v in dict(self.params).items() if not str(k).startswith("_")}, []
            if self.preset in ("dipole", "fermion_vector_vertex", "fermion_scalar_vertex"):
                scalar = self.preset == "fermion_scalar_vertex"
                info = _dipole_legs(amp.meta.get("fields") or {}, "S" if scalar else "V")
                if info is None:
                    return self.format_error(error="Invalid Input", reason=(
                        f"preset {self.preset} needs one incoming and one outgoing fermion and a "
                        + ("scalar, e.g. 'tq > cq h'" if scalar else "vector, e.g. 'bq- > sq- a'")))
                params.update(_col_in=info["col_in"], _col_out=info["col_out"], _diagonal=info["diagonal"])
            if self.preset == "dipole":
                if not info["diagonal"] and params.get("tree_coupling") is not None:
                    return self.format_error(error="Invalid Input", reason=(
                        f"tree_coupling normalises F2 by a tree vertex of one fermion; {info['in']} -> "
                        f"{info['out']} is a transition, which has no tree vertex and no F2. Leave "
                        "tree_coupling out: the preset gives sigma_L and sigma_R, the coefficients of "
                        "ubar_out i sigma^{mu nu} q_nu (sigma_L P_L + sigma_R P_R) u_in in M, at any masses; "
                        "a Wilson coefficient follows from them (see dipole_conventions), or let "
                        "VerifyResult do it"))
                if not info["diagonal"] and params.get("mass") is not None:
                    notes.append("mass is not used for a transition (no F2): sigma_L and sigma_R need no mass")
            # four_fermion: the amplitude's own structure names (struct1, ...)
            # stand for the FeynCalc forms OneLoopAmplitude listed
            if self.preset == "four_fermion" and isinstance(params.get("structures"), list):
                known = amp.meta.get("structures") or {}
                params["structures"] = [known.get(s, s) if isinstance(s, str) and re.fullmatch(r"struct\d+", s.strip())
                                        else s for s in params["structures"]]
                unknown = [s for s in params["structures"] if isinstance(s, str) and re.fullmatch(r"struct\d+", s)]
                if unknown:
                    return self.format_error(error="Invalid Input", reason=(
                        f"{unknown}: not structures of this amplitude, which has {sorted(known)}"))
            gone = (amp.meta.get("momenta") or {}).get("eliminated")
            if gone and self.preset == "vector_vector_vector_vertex":
                params["_gone"] = gone
            if gone:
                for key in ("k1", "k2", "p", "p1", "p2"):
                    if str(params.get(key, "")).strip() == gone["name"]:
                        params[key] = f"({gone['as']})"
                        notes.append(f"{key}: {gone['name']} is eliminated in this amplitude by momentum "
                                     f"conservation; used {gone['name']} = {gone['as']}")
            code = build_project_script(saved, amp.meta.get("invariants", {}), self.preset, params)
            script, res = run_wl(code, workdir, stem, self.wolframscript_path, self.timeout)
        except AmplitudeError as exc:
            return self.format_error(error="Invalid Input", reason=str(exc))
        if res.parsed_results.get("status") != "complete":
            sym = res.parsed_results.get("symbolic", {})
            return self.format_error(error="Projection Failed", reason=(
                f"{res.parsed_results.get('status') or 'no status'}: "
                f"{mathematica_errors(res.stdout + res.stderr)}"
                + (f"; left over: {sym['left'][:1500]}" if "left" in sym else "") + f" (script: {script})"))
        num_tags = res.parsed_results.get("numerical", {})
        tags = {"scalar_to_two_photons": ["A", "A5"],
                "dipole": [t for t in ("sigmaL", "sigmaR", "F2", "F2g5", "edm") if f"{t}_nstruct" in num_tags],
                "fermion_vector_vertex": ["FL", "FR", "sigmaL", "sigmaR", "SL", "SR"],
                "fermion_scalar_vertex": ["GL", "GR"],
                "scalar_scalar_vector_vertex": ["F", "Fq"],
                "vector_vector_vector_vertex": ["F1", "F1q", "F2", "F2q", "F3", "F4", "F5", "F6", "F7", "F7q"],
                "vector_self_energy": ["piT", "piL"],
                "fermion_self_energy": ["SigmaL", "SigmaR", "SigmaSL", "SigmaSR"],
                "scalar_self_energy": ["Sigma"],
                "four_fermion": [f"C{k + 1}" for k in range(len(self.params.get("structures") or []))]}[self.preset]
        out: Dict[str, object] = {"status": "ok", "preset": self.preset, "form_factors": {}}
        if notes:
            out["notes"] = notes
        for tag in tags:
            try:
                pv = to_pvexpr(read_structured(res.parsed_results, tag), meta={
                    "source": "ProjectFormFactors", "preset": self.preset, "form_factor": tag,
                    "amplitude": self._abs(self.amplitude), "invariants": amp.meta.get("invariants", {}),
                    "versions": amp.meta.get("versions")})
                if self.substitute:
                    pv = substitute(pv, self.substitute)
                ff = {tag: pv}
                if self.preset == "vector_self_energy" and self.derivative and tag == "piT":
                    ff[tag + "_prime"] = derivative(pv, self.derivative)
            except (AmplitudeError, PVExprError) as exc:
                return self.format_error(error="Conversion Error", reason=f"{tag}: {exc}")
            for k, v in ff.items():
                f = v.write(os.path.join(workdir, f"{stem}_{k}.pvexpr.json"))
                out["form_factors"][k] = {"file": f, "uv_pole": text(v.uv_pole()),
                                          "functions": v.functions_present()}
        sym = res.parsed_results.get("symbolic", {})
        g5 = int(res.parsed_results.get("numerical", {}).get("gamma5_traces_in_4d", 0) or 0)
        if g5:
            out["gamma5_traces_in_4d"] = {
                "count": g5, "note": "traces of gamma5 with four matrices, taken in four dimensions "
                "after projection: right when that form factor is UV finite (check uv_pole); "
                "otherwise rerun OneLoopAmplitude with gamma5='BMHV'"}
        if self.preset == "scalar_to_two_photons":
            # V[1] is the photon in FeynArts' SM and in every FeynRules model
            # (SM.fr's and the toy models' A); anything else is not.
            other = [f for f in legs if f.startswith("V") and f != "V[1]"]
            if other:
                out["warnings"] = [
                    f"vector legs {other} are not the photon (V[1]). The projector assumes k1^2 = k2^2 = 0; "
                    "with one massive vector (S -> Z gamma) A and A5 are still right when the photon's Ward "
                    "identity holds (check it: CheckOneLoop ward on the photon's index). The width "
                    "Gamma = (|A|^2 + |A5|^2) mS^3/(64 pi) is for gamma gamma ONLY: for Z gamma it is "
                    "(|A|^2 + |A5|^2) mS^3 (1 - mZ^2/mS^2)^3/(32 pi) -- distinct particles, no 1/2 -- and "
                    "gluons add their colour sum"]
        if self.preset in ("fermion_vector_vertex", "fermion_scalar_vertex"):
            out["colour"] = sym.get("colour", "none")
        if self.preset == "dipole":
            out["colour"] = sym.get("colour", "none")
            out["dipole_conventions"] = DIPOLE_CONVENTIONS
            if info["diagonal"] and self.params.get("mass") is None:
                out.setdefault("notes", []).append("no mass given: F2 and F2g5 (normalised as m/T) not computed")
            elif info["diagonal"] and "no_tree" in sym:
                out.setdefault("notes", []).append(
                    "no tree-level f f V vertex to normalise F2 by (a neutral fermion, or a kinetic term "
                    "without DC): F2 not computed. sigma_L, sigma_R and edm need none; for F2 pass "
                    "tree_coupling: T, the coefficient of ubar gamma^mu u in the tree amplitude M "
                    "(e Q for a charge Q in FeynRules' D = d - i e Q A)")
        if self.preset == "four_fermion":
            out["complete"] = sym.get("basis") == "complete" and sym.get("remainder", "0").strip() == "0"
            out["remainder"] = _clip(sym.get("remainder", ""), 3000)
            out["structures"] = {f"C{k + 1}": {"feyncalc": st, "readable": readable_structure(st) or st}
                                 for k, st in enumerate(params.get("structures") or [])}
            out["notation"] = NOTATION
            out["matching"] = FOUR_FERMION_MATCHING
        if "tree" in sym:
            out["tree"] = sym["tree"]
        if "odd_left" in sym:
            out["odd_left"] = sym["odd_left"]
        out["script"] = script
        if self.per_diagram:
            if self.preset == "four_fermion":
                out.setdefault("notes", []).append("per_diagram is for every preset but four_fermion")
            else:
                try:
                    out["diagrams"] = project_per_diagram(
                        saved, amp, self.preset, params, tags, workdir, stem, self.wolframscript_path,
                        self.timeout, self.substitute)
                except (AmplitudeError, PVExprError) as exc:
                    out.setdefault("notes", []).append(f"per-diagram projection failed: {exc}")
        return json.dumps(out, indent=2)


    def _operators(self, amp: PVExpr, basis: str, workdir: str, stem: str) -> str:
        """four_fermion with an operator basis: the Wilson coefficients by Fierz."""
        from . import fierz
        structures = amp.meta.get("structures") or {}
        if not structures:
            return self.format_error(error="Invalid Input", reason=(
                "the amplitude lists no spinor-chain structures (meta.structures): compute it with "
                "OneLoopAmplitude, two fermions in and two out, zero_momenta for matching"))
        if any("SDF" in v or "SUNT" in v for v in structures.values()):
            return self.format_error(error="Invalid Input", reason=(
                "operators handles colourless external fermions; this amplitude's structures carry colour. "
                "Give structures instead (the Dirac and colour products to project onto)"))
        try:
            red = fierz.coefficients(amp.to_sympy(), structures, basis)
        except fierz.FierzError as exc:
            return self.format_error(error="Projection Failed", reason=str(exc))
        outside = {k: text(v) for k, v in (red.get("outside") or {}).items() if v != 0}
        if outside:
            return self.format_error(error="Projection Failed", reason=(
                f"the amplitude is not a combination of the {basis} operators' matrix elements (its direct and "
                f"crossed pairings are not one operator's two contractions); left over in the chiral basis: "
                f"{outside}. Use operators 'chiral' for distinct flavours"))
        out: Dict[str, object] = {"status": "ok", "preset": self.preset, "operators": basis,
                                  "form_factors": {}, "definitions": fierz.DEFINITIONS[basis],
                                  "fierz": {"residual": red["residual"], "tolerance": fierz.FIERZ_TOLERANCE,
                                            "structures": {k: {o: str(f) for o, f in v.items()}
                                                           for k, v in red["structures"].items()},
                                            "readable": {k: readable_structure(v) or v
                                                         for k, v in structures.items()}},
                                  "matching": "M = sum_O c_O <O>: L_eff = sum_O c_O O at tree level; "
                                              "H_eff = -L_eff (C_H = -c_O)",
                                  "complete": red["remainder"] == 0}
        if red["remainder"] != 0:
            out["remainder"] = _clip(text(red["remainder"]), 3000)
        if basis == "delta_f2":
            out["fierz"]["operators_in_chiral"] = {o: {c: str(f) for c, f in v.items()}
                                                   for o, v in red["operators_in_chiral"].items()}
            out["fierz"]["relations"] = {k: v for k, v in fierz.fierz_relations().items()}
        long_chains = any(sum(1 for kind, _ in el if kind == "index") >= 3
                          for v in structures.values() for _, el, _ in fierz.parse_structure(v))
        if long_chains and amp.uv_pole() != 0:
            out.setdefault("notes", []).append(
                "chains with three or more gamma matrices are reduced in four dimensions; for a UV-divergent "
                "amplitude that fixes the scheme (evanescent operators are not tracked)")
        for o, expr in red["coefficients"].items():
            pv = PVExpr.from_sympy(expr, symbols={k: v for k, v in amp.symbols.items() if k not in structures},
                                   meta={"source": "ProjectFormFactors", "preset": "four_fermion",
                                         "form_factor": o, "operators": basis,
                                         "amplitude": self._abs(self.amplitude),
                                         "invariants": amp.meta.get("invariants", {}),
                                         "versions": amp.meta.get("versions")})
            if self.substitute:
                pv = substitute(pv, self.substitute)
            f = pv.write(os.path.join(workdir, f"{stem}_{o}.pvexpr.json"))
            out["form_factors"][o] = {"file": f, "uv_pole": text(pv.uv_pole()), "functions": pv.functions_present()}
        return json.dumps(out, indent=2, default=str)


class EvaluateOneLoop(_OneLoopBase):
    """
    Evaluate a pvexpr (OneLoopAmplitude, ProjectFormFactors,
    ComputeLoopIntegral): in closed form with Package-X, or as numbers with
    LoopTools.

    mode "analytic": LoopRefine on every PV function (packagex_path); the
      result's logarithms, DiscB, dilogarithms and C0/D0 as sympy, Mathematica
      and LaTeX, with its 1/Eps (= Delta) and 1/Eps^2 coefficients. series
      {"variable", "point", "order"} gives LoopRefineSeries' Taylor series
      instead (point may be "Infinity"; logarithmic limits fail); series
      {"scale": [symbols], "order"} expands in several small scales at once:
      each x -> lambda x, the series in lambda at 0 to that order, then
      lambda = 1 (a heavy-loop expansion in m_in and m_out together). A
      closed form already computed for the same input is reused ("cached").
      expand_c0
      writes ScalarC0/ScalarD0 in logs and dilogs. With points, the finite
      part's value at each (mpmath, the precision raised until it is
      stable), its digits_cancelled (log10 of the largest term over the
      result -- what float64 would lose) and a warning above 8: an EDM's
      closed form at m_mu cancels 17 digits and flips sign in float64.
    mode "numeric": every point ({symbol: value}) with LoopTools
      (looptools_path), the finite (MS-bar), 1/eps and 1/eps^2 parts; engine
      "mpmath" integrates Feynman parameters instead (below thresholds, and
      at q^2 = 0 dipole kinematics, where LoopTools has no number).
      A C or D tensor coefficient with an ill-conditioned Gram determinant
      (|det G|/scale^n < 1e-5: q^2 = 0, a light external mass, e.g. b -> s
      gamma at physical m_b, where LoopTools is 64% off with no message) is
      integrated with mpmath instead and listed in the point's
      engine_fallback, as is any integral LoopTools returns no finite
      number for, and any C or D function whose external invariants are
      below 1e-4 of its largest squared mass (C0 with m_mu^2 against TeV
      masses, 2e-7 off in LoopTools), and any C function at invariants no
      real momenta have (f1 -> f2 V at (m1 - m2)^2 < q^2 < (m1 + m2)^2).
      Where that cannot be done the value is
      listed under unreliable and status is "unreliable", not "ok" (or,
      with no number at all, an error). Each point's "precision" gives the
      digits the PV terms cancel (digits_cancelled) and what is left of
      float64's 15 (digits_left); above 7 cancelled the point is unreliable.
    Structure symbols (struct1, ...) may be given values in points, or left
    out to be set to 1.

    Output (analytic): {"closed_form": {"sympy", "mathematica", "latex"},
    "poles": {"eps^-1", "eps^-2"}, "finite", "file"}; (numeric): {"status"
    ("ok" or "unreliable"), "points": [{"point", "value", "precision",
    "engine_fallback"?, "unreliable"?, "warnings"?}], "warnings"?}
    """

    pvexpr_file: str = RuntimeField(description="pvexpr-1.0 file")
    mode: str = RuntimeField(default="analytic", description="analytic or numeric")
    points: Optional[List[Dict[str, PointValue]]] = RuntimeField(
        default=None, description="numeric: points; analytic: points to evaluate the closed form at "
                                  "(a complex coupling as [re, im])")
    series: Optional[Dict[str, object]] = RuntimeField(default=None, description="analytic: series")
    expand_c0: bool = RuntimeField(default=False, description="analytic: C0/D0 in logs and dilogs")
    mu2: float = RuntimeField(default=1.0, description="mu^2 for numbers")
    engine: str = RuntimeField(default="looptools", description="numeric: looptools or mpmath")
    name: Optional[str] = RuntimeField(default=None, description="File stem for the closed form")
    timeout: int = RuntimeField(default=900, description="Seconds before Mathematica is stopped")
    max_chars: int = RuntimeField(default=6000, description="Longest expression returned inline")

    packagex_path: Optional[str] = StateField(default=None, description="Directory with OneLoop.m")
    looptools_path: Optional[str] = StateField(default=None, description="LoopTools install prefix")

    def _run(self) -> str:
        try:
            pv = self._read_pvexpr(self.pvexpr_file)
        except PVExprError as exc:
            return self.format_error(error="Invalid pvexpr", reason=str(exc))
        if self.mode == "numeric":
            return self._numeric(pv)
        if self.mode != "analytic":
            return self.format_error(error="Invalid Input", reason="mode must be analytic or numeric")
        from . import analytic
        from .packagex import PackageXError
        path = self._abs(self.pvexpr_file)
        stem = self.name or os.path.basename(path).replace(".pvexpr.json", "") + "_closed"
        err = self._check_name(stem)
        if err:
            return err
        series, lam = self.series, None
        if series and "scale" in series:
            names = series.get("scale")
            if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
                return self.format_error(error="Invalid Input", reason="series scale is a list of symbol names")
            unknown = [n for n in names if n not in pv.free_symbols()]
            if unknown:
                return self.format_error(error="Invalid Input", reason=(
                    f"series scale: {unknown} are not symbols of this pvexpr ({pv.free_symbols()})"))
            lam = "hplam"
            pv = substitute(pv, {n: f"{lam}*{n}" for n in names})
            series = {"variable": lam, "point": 0, "order": int(series.get("order", 1))}
        try:
            cf = analytic.run(pv, self.packagex_path, os.path.dirname(path), stem, series,
                              self.expand_c0, self.wolframscript_path, self.timeout)
            closed = from_mathematica(cf.closed)
            if lam:
                one = {sp.Symbol(lam): 1}
                closed = closed.subs(one)
                cf.eps1, cf.eps2 = (text(from_mathematica(x).subs(one)) for x in (cf.eps1, cf.eps2))
                cf.latex = _latex(closed)
        except (AmplitudeError, PackageXError, PVExprError, ValueError) as exc:
            return self.format_error(error="Package-X Error", reason=str(exc))
        finite = sp.expand(closed, log=False, power_base=False, power_exp=False).coeff(Delta, 0)
        full = {"closed_form": {"sympy": text(closed), "mathematica": cf.closed, "latex": cf.latex},
                "finite": text(finite), "eps^-1": cf.eps1, "eps^-2": cf.eps2, "conventions": CONVENTIONS}
        values, warnings = [], []
        if self.points:
            from .pvexpr import evaluate_closed_form_checked
            structs = list(pv.meta.get("structures", {}))
            for p in self.points:
                try:
                    pt = {"mu2": self.mu2, **{s_: 1.0 for s_ in structs}, **point_values(p)}
                    cv = evaluate_closed_form_checked(finite, pt)
                except (PVEvalError, ValueError, TypeError) as exc:
                    return self.format_error(error="Evaluation Error", reason=f"point {p}: {exc}")
                values.append({"point": p, "finite": [cv.value.real, cv.value.imag], "dps": cv.dps,
                               "digits_cancelled": round(cv.digits_cancelled, 1),
                               **({"warnings": cv.warnings} if cv.warnings else {})})
                warnings += [w for w in cv.warnings if w not in warnings]
            full["values"] = values
        f = os.path.join(os.path.dirname(path), f"{stem}.json")
        with open(f, "w") as fh:
            json.dump(full, fh, indent=2)
        out = {"status": "ok", "closed_form": {"sympy": _clip(text(closed), self.max_chars),
                                               "latex": _clip(cf.latex, self.max_chars)},
               "poles": {"eps^-1": cf.eps1, "eps^-2": cf.eps2},
               "finite": _clip(text(finite), self.max_chars),
               "series": self.series, "file": f, "script": cf.script, "cached": cf.cached,
               "numerics": ("closed forms cancel between their terms (badly in light-mass limits: a "
                            "dipole at m_mu loses 17 digits); evaluate with points here (mpmath, the "
                            "precision raised until stable) or ExportExpression python (mpmath, 50 "
                            "digits), never by lambdifying the sympy text in float64")}
        if values:
            out["values"] = values
        if warnings:
            out["warnings"] = warnings
        return json.dumps(out, indent=2)

    def _numeric(self, pv: PVExpr) -> str:
        if not self.points:
            return self.format_error(error="Missing Parameter", reason="numeric mode needs points")
        structs = list(pv.meta.get("structures", {}))
        results = []
        try:
            if self.engine == "looptools":
                from .looptools import LoopTools, Settings
                lt = LoopTools.from_config(self.looptools_path)
            for p in self.points:
                pt = {s: 1.0 for s in structs}
                pt.update(point_values(p))
                missing = [s for s in pv.free_symbols() if s not in pt]
                if missing:
                    raise PVEvalError(f"no value for {', '.join(missing)}")
                if self.engine == "looptools":
                    v = lt.evaluate(pv, pt, Settings(mudim=self.mu2))
                else:
                    from .pvexpr import evaluate, pv_mpmath
                    v = evaluate(pv, pt, lambda n, a: pv_mpmath(n, a, mu2_value=self.mu2))
                results.append(_point_entry(p, v))
        except Exception as exc:  # LoopToolsError, PVEvalError, ...
            return self.format_error(error="Evaluation Error", reason=str(exc))
        return json.dumps(_numeric_report(self.engine, results), indent=2)


class CheckOneLoop(_OneLoopBase):
    """
    Consistency checks of a one-loop result, each "ok", "failed" (with the
    residual), "error" (could not run, with the reason) or "not_applicable"
    (with the reason):

      uv_finite            the exact UV pole vanishes (expected for a finite
                           amplitude, e.g. S -> gamma gamma, or g-2).
      ward                 OneLoopAmplitude results only. ward: {"index": "mu",
                           "momentum": "k1", "replace": {"p1": "k1 + k2"},
                           "drop": [["k2", "nu"]], "invariants": {...}}: the
                           photon's polarisation replaced by its momentum, the
                           momenta rewritten, the other legs' gauge terms
                           (own momentum on own index) dropped; fermion traces
                           (gamma5 ones too) simplified and evaluated, as
                           ProjectFormFactors does; what is left must vanish
                           at the points (LoopTools).
      analytic_vs_numeric  Package-X's closed form against LoopTools at the points.
      mu_independence      the finite part at mu^2 and 10^4 mu^2 (LoopTools): equal
                           for a UV-finite result; for a result with a UV pole (not
                           renormalised) it must move by exactly d/d ln mu^2 = + the
                           1/eps coefficient (the UV pole when IR finite), and
                           fails only on a mismatch.
      gauge_independence   not_applicable (needs the model in a second gauge,
                           not produced automatically).

    points: [{symbol: value}], needed by ward, analytic_vs_numeric and
    mu_independence; struct symbols not given are set to random O(1) values.

    status sums the verdicts: "failed" when any check failed, else "error"
    when any could not run, else "ok" (not_applicable counts as ok). Read
    each check's verdict too: "ok" is only ever all of them passing.

    Output: {"status", "checks": {name: {"verdict", ...}}, "not_ok" (the
    failed and errored checks, when there are any)}
    """

    amplitude: str = RuntimeField(description="pvexpr file (amplitude or form factor)")
    checks: List[str] = RuntimeField(
        default=["uv_finite"], description="uv_finite, ward, analytic_vs_numeric, mu_independence, gauge_independence")
    points: Optional[List[Dict[str, PointValue]]] = RuntimeField(
        default=None, description="Parameter points (a complex coupling as [re, im])")
    ward: Optional[Dict[str, object]] = RuntimeField(default=None, description="Ward identity specification")
    tolerance: float = RuntimeField(default=1e-8, description="Relative tolerance for numerical checks")
    timeout: int = RuntimeField(default=900, description="Seconds before Mathematica is stopped")

    packagex_path: Optional[str] = StateField(default=None, description="Directory with OneLoop.m")
    looptools_path: Optional[str] = StateField(default=None, description="LoopTools install prefix")

    def _points(self, pv: PVExpr) -> List[Dict[str, float]]:
        rng = random.Random(20261009)
        out = []
        for p in self.points or []:
            q = {s: rng.uniform(0.5, 1.5) for s in pv.meta.get("structures", {})}
            q.update(point_values(p))
            out.append(q)
        return out

    def _run(self) -> str:
        known = {"uv_finite", "ward", "analytic_vs_numeric", "mu_independence", "gauge_independence"}
        bad = [c for c in self.checks if c not in known]
        if bad:
            return self.format_error(error="Invalid Input", reason=f"unknown checks {bad}; known: {sorted(known)}")
        try:
            pv = self._read_pvexpr(self.amplitude)
        except PVExprError as exc:
            return self.format_error(error="Invalid pvexpr", reason=str(exc))
        results: Dict[str, object] = {}
        for c in self.checks:
            try:
                results[c] = getattr(self, f"_check_{c}")(pv)
            except Exception as exc:  # each check reports its own failure to run
                results[c] = {"verdict": "error", "reason": str(exc)}
        verdicts = [r.get("verdict") for r in results.values()]
        status = "failed" if "failed" in verdicts else "error" if "error" in verdicts else "ok"
        out: Dict[str, object] = {"status": status, "checks": results}
        if status != "ok":
            out["not_ok"] = {c: r.get("verdict") for c, r in results.items()
                             if r.get("verdict") in ("failed", "error")}
        return json.dumps(out, indent=2)

    def _needs_points(self):
        if not self.points:
            raise ValueError("this check needs points")

    def _lt(self):
        from .looptools import LoopTools
        return LoopTools.from_config(self.looptools_path)

    def _check_uv_finite(self, pv):
        pole = sp.simplify(pv.uv_pole())
        return {"verdict": "ok" if pole == 0 else "failed", "uv_pole": text(pole)}

    def _check_gauge_independence(self, pv):
        return {"verdict": "not_applicable",
                "reason": "a second gauge needs the model generated in it (WriteFeynArtsModel "
                          "feynman_gauge=false) and a rerun; compare the two results with EvaluateOneLoop"}

    def _check_mu_independence(self, pv):
        """A UV-finite result: the finite part is the same at mu^2 and 10^4 mu^2.
        A result with a UV pole (not renormalised) runs: the whole result goes
        as (mu^2)^eps, so d(finite)/d ln mu^2 is the 1/eps coefficient -- with
        Delta's sign, B0 = Delta - log(m^2/mu^2) + ..., + the UV pole -- and
        the check is that the finite part moves by exactly that (plus an IR
        pole's share, which LoopTools' eps^-1 and eps^-2 parts carry)."""
        self._needs_points()
        from .looptools import Settings
        pole = sp.simplify(pv.uv_pole())
        lt = self._lt()
        factor = 1e4
        L = math.log(factor)
        rows, ok = [], True
        for p in self._points(pv):
            base = lt.evaluate(pv, p, Settings(lam=0.0))
            moved = lt.evaluate(pv, p, Settings(lam=0.0, mudim=factor))
            d = moved.finite - base.finite
            # UV finite: no running at all (as before). With a pole: the 1/eps parts' share.
            expected = 0j if pole == 0 else base.eps1 * L + base.eps2 * L * L / 2
            scale = max(abs(base.finite), abs(moved.finite), abs(expected), 1e-300)
            good = abs(d - expected) <= self.tolerance * scale
            row = {"point": jsonable_point(p), "mu2": [1.0, factor], "finite_difference": [d.real, d.imag],
                   "expected": [expected.real, expected.imag], "value": [base.finite.real, base.finite.imag]}
            if pole != 0:
                exact = complex(evaluate_closed_form(pole, p))
                row["d_finite_d_log_mu2"] = [(d / L).real, (d / L).imag]
                row["uv_pole_at_point"] = [exact.real, exact.imag]
                # the numerical 1/eps coefficient is the exact UV pole unless IR poles add to it
                if abs(base.eps2) <= 1e-9 * scale and abs(base.eps1 - exact) > 1e-7 * max(abs(exact), 1e-300):
                    good = False
                    row["problem"] = "LoopTools' 1/eps coefficient differs from the exact UV pole"
            ok = ok and good
            rows.append(row)
        out = {"verdict": "ok" if ok else "failed", "uv_pole": text(pole), "points": rows}
        if pole != 0:
            out["note"] = ("the result has a UV pole (not renormalised): checked that its finite part runs "
                           "as d(finite)/d ln mu^2 = + (the 1/eps coefficient), i.e. the UV pole for an "
                           "IR-finite result; a renormalised (counterterm-added) result must not run")
        return out

    def _check_analytic_vs_numeric(self, pv):
        self._needs_points()
        from . import analytic
        path = self._abs(self.amplitude)
        stem = os.path.basename(path).replace(".pvexpr.json", "") + "_check"
        cf = analytic.run(pv, self.packagex_path, os.path.dirname(path), stem,
                          wolframscript=self.wolframscript_path, timeout=self.timeout)
        closed = from_mathematica(cf.closed)
        fin = sp.expand(closed, log=False, power_base=False, power_exp=False).coeff(Delta, 0)
        lt = self._lt()
        worst, rows = 0.0, []
        from .pvexpr import evaluate_closed_form_checked
        for p in self._points(pv):
            cv = evaluate_closed_form_checked(fin, {**p, "mu2": 1.0})
            a = cv.value
            nv = lt.evaluate(pv, p)
            b = nv.finite
            rel = abs(a - b) / max(abs(b), 1e-300)
            worst = max(worst, rel)
            row = {"point": jsonable_point(p), "analytic": [a.real, a.imag], "numeric": [b.real, b.imag], "rel": rel,
                   "analytic_dps": cv.dps, "digits_cancelled": round(cv.digits_cancelled, 1)}
            if nv.fallback:
                row["engine_fallback"] = nv.fallback
            if nv.unreliable:
                row["unreliable"] = nv.unreliable
            rows.append(row)
        return {"verdict": "ok" if worst <= self.tolerance else "failed", "max_rel": worst, "points": rows}

    def _check_ward(self, pv):
        from .checks import build_ward_script
        if pv.meta.get("source") != "OneLoopAmplitude":
            return {"verdict": "not_applicable", "reason": "needs a OneLoopAmplitude result (before projection)"}
        if not self.ward:
            raise ValueError('ward needs {"index", "momentum", "replace", "drop", "invariants"}')
        self._needs_points()
        inv = dict(pv.meta.get("invariants", {}))
        inv.update(self.ward.get("invariants") or {})
        code = build_ward_script(pv.meta["saved"], inv, str(self.ward["index"]), str(self.ward["momentum"]),
                                 dict(self.ward.get("replace") or {}), list(self.ward.get("drop") or []))
        path = self._abs(self.amplitude)
        script, res = run_wl(code, os.path.dirname(path), os.path.basename(path).replace(".pvexpr.json", "")
                             + "_ward", self.wolframscript_path, self.timeout)
        if res.parsed_results.get("status") != "complete":
            raise ValueError(mathematica_errors(res.stdout + res.stderr))
        sr = read_structured(res.parsed_results, "W")
        lt = self._lt()
        rows, ok = [], True
        for p in self._points(pv):
            scale = max(abs(lt.evaluate(pv, p).finite), 1e-300)
            for s, c in zip(sr.structures, sr.coefficients):
                w = PVExpr.from_sympy(from_mathematica(c))
                v = lt.evaluate(w, p).finite if w.terms or w.rational != 0 else 0j
                rel = abs(v) / scale
                ok = ok and rel <= self.tolerance
                rows.append({"structure": s, "point": jsonable_point(p), "value": [complex(v).real, complex(v).imag],
                             "relative_to_amplitude": rel})
        out = {"verdict": "ok" if ok else "failed", "residual_structures": len(sr.structures),
               "rows": rows, "script": script}
        g5 = int(res.parsed_results.get("numerical", {}).get("gamma5_traces_in_4d", 0) or 0)
        if g5:
            out["gamma5_traces_in_4d"] = g5
        return out


class ExportExpression(_OneLoopBase):
    """
    Export a pvexpr, or a closed form (EvaluateOneLoop's or
    ComputeLoopIntegral's result file), as LaTeX, Python, Fortran or
    Mathematica.

      latex        the expression (PV functions as B_0(...), C_{12}(...)).
      python       a module with a function of the expression's symbols;
                   closed forms run on mpmath alone (DiscB, KallenLambda,
                   Ln, DiLog defined inline); PV functions call heptapod's
                   LoopTools engine (tools.oneloop.looptools).
      fortran      sympy's Fortran 77; PV functions as LoopTools' Fortran
                   calls (B0, C0i(cc12, ...), ...).
      mathematica  InputForm; PV functions as FeynCalc PaVe.

    named_functions (latex, python): first the expression in the named loop
    functions (tools/oneloop/loopfunctions.py, each with its literature
    equation): a pvexpr's A0, B0, B1, B00, B11, B0' under their names, A0
    terms absorbed into B1 where they combine; a closed form's DiscB as
    Lambda, log^2 threshold terms as f(tau) and the S -> gamma gamma
    combinations as A^H_{1/2}, A^H_1, A^H_0, A^A_{1/2}. Each rewrite is kept
    only when the rewritten form agrees with the original at random points
    ("rewrites" gives each, with its max_rel). latex then also gives
    latex_macro (\\lfBone{..}{..}{..}), the preamble of \\newcommand's, each
    function's definition and source, and round_trip: latex_macro read back
    (sympy parse_latex) and evaluated against the expression. python gives a
    module evaluating the named form in mpmath. symbols_tex maps symbols to
    their LaTeX (MFL -> M_F).

    Output: {"status", "target", "code", "file", and with named_functions
    "rewrites", "functions", "latex_macro", "preamble", "definitions",
    "round_trip"}
    """

    source: str = RuntimeField(description="pvexpr file, or a .json with closed_form.sympy")
    target: str = RuntimeField(default="latex", description="latex, python, fortran, mathematica")
    function_name: str = RuntimeField(default="value", description="Name of the exported function")
    output: Optional[str] = RuntimeField(default=None, description="File to write, relative to base_directory")
    finite_only: bool = RuntimeField(default=True, description="Closed forms: set Delta = 0 (MS-bar)")
    max_chars: int = RuntimeField(default=8000, description="Longest code returned inline")
    named_functions: bool = RuntimeField(default=False, description="latex, python: in the named loop functions")
    symbols_tex: Optional[Dict[str, str]] = RuntimeField(default=None, description="Symbol -> LaTeX, e.g. {'MFL': 'M_F'}")

    def _run(self) -> str:
        from .export import export, export_named
        path = self._abs(self.source)
        if not os.path.isfile(path):
            return self.format_error(error="File Not Found", reason=path)
        if not re.fullmatch(r"[A-Za-z_]\w*", self.function_name):
            return self.format_error(error="Invalid Input", reason="function_name must be an identifier")
        extra = {}
        try:
            if self.named_functions:
                extra = export_named(path, self.target, self.function_name, self.finite_only, self.symbols_tex)
                code = extra.pop("code")
            else:
                code = export(path, self.target, self.function_name, self.finite_only)
        except (PVExprError, ValueError, KeyError) as exc:
            return self.format_error(error="Export Error", reason=str(exc))
        out = {"status": "ok", "target": self.target, "code": _clip(code, self.max_chars), **extra}
        if extra.get("round_trip", {}).get("verdict") == "failed":
            out["status"] = "failed"
            out["warnings"] = ["the macro LaTeX does not read back to the expression (round_trip): do not "
                               "publish it"]
        if self.output:
            f = self._abs(self.output)
            os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
            with open(f, "w") as fh:
                fh.write(code)
            out["file"] = f
        return json.dumps(out, indent=2)
