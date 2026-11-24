"""
# verify.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
VerifyResult: a result derived by hand, checked in one call by the toolkit's
own calculation of the same quantity.

A one-loop answer derived by hand, with the toolkit used for a fragment at
most, easily loses a sign, a factor 2, a colour factor or a convention on
the way. This tool takes the
model, the process, the quantity and the claimed value (a number or a
closed-form expression), runs the pipeline (WriteFeynArtsModel ->
OneLoopAmplitude -> ProjectFormFactors -> LoopTools, with checks) on its
own, and compares. It fails closed: "agree" only when every claim agrees
with a value the toolkit could vouch for, "cannot_verify" (with the reason)
when it could not compute one.

Quantities:
  dipole        f_in -> f_out + photon or gluon: sigma_L/R, c_L/R, a Wilson
                coefficient C_L/R, C7, C8 in a stated normalisation; for
                f_in = f_out also a (F2) and the EDM d.
  scalar_to_vv  S -> gamma gamma, S -> Z gamma: A, A5, the width.
  four_fermion  the Wilson coefficient of a stated four-fermion operator,
                matched at zero external momenta.
One-loop beta functions are not among them: MaRTIn's RenormaliseMartin
computes them.
"""

import cmath
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import sympy as sp
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .amplitude import AmplitudeError, parse_process, readable_structure, resolve_model
from .oneloop_tools import (DIPOLE_CONVENTIONS, FOUR_FERMION_MATCHING, CheckOneLoop, OneLoopAmplitude,
                            ProjectFormFactors, _OneLoopBase)
from .pvexpr import (PointValue, PVEvalError, PVExpr, PVExprError, evaluate, evaluate_closed_form,
                     jsonable_point, point_value, point_values, pv_mpmath)

QUANTITIES = ("dipole", "scalar_to_vv", "four_fermion")

#: Simple factors a wrong answer is often off by, with what they usually mean.
_FACTORS = [
    (-1, "overall sign (a convention: L vs H = -L, D = d -+ i e Q A, the order of the fermions, "
         "the sign of a charge)"),
    (2, "factor 2 (an identical-particle or Wick factor, sigma vs F_{mu nu} normalisation, P_L vs 1 - gamma5)"),
    (0.5, "factor 1/2 (an identical-particle or Wick factor, sigma vs F_{mu nu} normalisation)"),
    (-2, "factor -2"), (-0.5, "factor -1/2"),
    (4, "factor 4 (P_L = (1 - gamma5)/2 taken as 1 - gamma5 in two bilinears?)"),
    (0.25, "factor 1/4"), (-4, "factor -4"), (-0.25, "factor -1/4"),
    (3, "factor 3 (a colour factor N_c?)"), (1 / 3, "factor 1/3 (a colour factor 1/N_c?)"),
    (-3, "factor -3"), (-1 / 3, "factor -1/3"),
    (4 / 3, "factor 4/3 (C_F?)"), (3 / 4, "factor 3/4 (1/C_F?)"),
    (1j, "factor i (a phase convention: i M vs M, or an i in the operator)"),
    (-1j, "factor -i (a phase convention: i M vs M, or an i in the operator)"),
]


def _c(z) -> List[float]:
    z = complex(z)
    return [z.real, z.imag]


def _close(x: complex, y: complex, tol: float, scale: float) -> bool:
    return abs(x - y) <= tol * max(scale, 1e-300)


def diagnose(claimed: complex, value: complex, tol: float, alternatives: Optional[Dict[str, complex]] = None,
             per_diagram: Optional[List[Tuple[str, complex]]] = None) -> Dict[str, object]:
    """Compare a claim with the toolkit's value; for a disagreement, name the
    common patterns it matches: a simple factor (sign, 2, 1/2, 4, colour, i),
    complex conjugation, an alternative the caller supplies (L and R
    swapped), a diagram missing, alone, or with its sign flipped."""
    out: Dict[str, object] = {"claimed": _c(claimed), "toolkit": _c(value)}
    scale = max(abs(value), abs(claimed))
    if scale == 0 or _close(claimed, value, tol, abs(value) if abs(value) else scale):
        out["verdict"] = "agree"
        out["rel_diff"] = 0.0 if scale == 0 else abs(claimed - value) / max(abs(value), 1e-300)
        return out
    out["verdict"] = "disagree"
    if abs(value) == 0:
        out["diagnosis"] = ["the toolkit's value is zero (exactly, at this point): the claimed one is not"]
        return out
    r = claimed / value
    out["ratio"] = _c(r)
    out["rel_diff"] = abs(claimed - value) / abs(value)
    ptol = max(tol, 1e-2)
    found = []
    for f, what in _FACTORS:
        if abs(r - f) <= ptol * abs(f):
            found.append((abs(r - f) / abs(f), f"claimed = ({f if isinstance(f, complex) else round(f, 6)}) x "
                                               f"toolkit: {what}"))
    if abs(value.imag) > ptol * abs(value):
        for s, what in ((1, "complex conjugation (a coupling conjugated: L <-> L*, or the h.c. term "
                            "taken for the process)"), (-1, "complex conjugation and a sign")):
            if _close(claimed, s * value.conjugate(), ptol, abs(value)):
                found.append((abs(claimed - s * value.conjugate()) / abs(value), f"claimed = "
                              f"{'-' if s < 0 else ''}conj(toolkit): {what}"))
    for label, alt in (alternatives or {}).items():
        for s, sign in ((1, ""), (-1, "minus ")):
            if alt != 0 and _close(claimed, s * alt, ptol, abs(alt)):
                found.append((abs(claimed - s * alt) / abs(alt), f"claimed = {sign}{label}"))
    many = len(per_diagram or []) > 2       # with two, "one alone" is "the other missing"
    for label, part in per_diagram or []:
        for cand, what in ((value - part, f"the toolkit's value without {label}: that diagram is missing"),
                           (part if many else 0, f"{label} alone: the other diagrams are missing"),
                           (value - 2 * part, f"{label} with the wrong sign (e.g. the charge of the particle "
                                              "the boson attaches to taken with the wrong sign, or a "
                                              "particle's charge used where its antiparticle's is meant)")):
            if cand != 0 and _close(claimed, cand, ptol, abs(value)):
                found.append((abs(claimed - cand) / abs(value), f"claimed = {what}"))
    found.sort(key=lambda t: t[0])
    diag = [f"{text} (to {rel:.1e})" for rel, text in found]
    if not diag:
        if abs(r - 1) < 1e-2:
            diag.append(f"close but not equal (rel. diff. {abs(r - 1):.1e}): an approximation in the claim "
                        "(dropped m^2/M^2 terms?), rounded inputs, or a different parameter point; raise "
                        "tolerance only if that approximation is intended")
        else:
            diag.append(f"no common pattern: claimed/toolkit = {r.real:.6g}{r.imag:+.6g}i")
    out["diagnosis"] = diag
    return out


def _claim_value(name: str, v, point: Dict[str, object]) -> complex:
    """A claim: a number ([re, im] for complex) or a sympy expression in the point's symbols."""
    if isinstance(v, str):
        try:
            return complex(point_value(name, v))
        except PVEvalError:
            pass
        loc = {k: sp.Symbol(k) for k in point}
        loc.update({"pi": sp.pi, "I": sp.I, "E": sp.E})
        try:
            expr = sp.sympify(v.replace("^", "**"), locals=loc)
        except (sp.SympifyError, SyntaxError, TypeError) as exc:
            raise PVEvalError(f"claim {name}: cannot read {v!r} as a sympy expression: {exc}") from None
        return complex(evaluate_closed_form(expr, point, dps=40))
    return complex(point_value(name, v))


class VerifyResult(_OneLoopBase):
    """
    Check a result you derived (a number or a closed-form expression)
    against the toolkit's own calculation, in one call -- the cheap last
    step of a hand derivation. Gives a verdict, the toolkit's value, and for
    a disagreement a diagnosis: overall sign, factor 2, 1/2, 4, a colour
    factor, i, complex conjugation, L and R swapped, a diagram missing or
    with its sign flipped (from the per-diagram breakdown).

    model: a LagrangianToFeynRules spec (dict; the model is built) or a
    WriteFeynArtsModel manifest. process: the model's particle names.
    quantity and claims ({name: value}, a value a number, [re, im], or a
    sympy expression in the point's symbols; "C7:formula", "C7:number" for
    several claims of one quantity), e.g. {"a": 1.2e-9, "d:formula":
    "e*mF*im(yL*conjugate(yR))/(16*pi**2*mX**2)*f(...)"}:

      dipole  process "f_in > f_out V", V a photon or a gluon. Claims:
          sigma_L, sigma_R (M^mu = ubar_out i sigma^{mu nu} q_nu (sigma_L P_L +
          sigma_R P_R) u_in, q = p_in - p_out, couplings and colour factors
          included, T^a stripped), c_L, c_R (L_eff = c_R fbar_out sigma^{mu nu}
          P_R f_in F_{mu nu} + c_L (P_L)), C_L, C_R, C7 (photon), C8 (gluon):
          H_eff = -L_eff = C N fbar_out sigma^{mu nu} P_R f_in F_{mu nu}
          (conventions normalisation N, default "e*m_in/(16*pi^2)" or
          "gs*m_in/(16*pi^2)" with m_in the incoming mass symbol;
          chirality "R" (default) or "L" picks C7/C8; hamiltonian false for
          L_eff = +C N O). f_in = f_out: also a (= F2(0)) and d (the EDM,
          H = -d sigma.E; d = -i e Q F3/(2m) for the vertex e Q [gamma F1 +
          i sigma q/(2m) (F2 + F3 gamma5)]) -- a and d are physical, no
          convention changes them; e is included in d (d/e in GeV^-1 times e).
      scalar_to_vv  process "S > a a" or "S > Z a". Claims: A, A5 of
          M = [A (k1.k2 g^{mu nu} - k2^mu k1^nu) + A5 eps^{mu nu rho sigma}
          k1_rho k2_sigma] eps1* eps2*, abs_A, abs_A5, width.
      four_fermion  process "x y~ > z w~" (in that orientation), operator
          O = (zbar G1 x)(ybar G2 w), conventions {"dirac": "VLL" | "VRR" |
          "VLR" | "VRL" | "SLL" | "SRR" | "SLR" | "SRL", "hamiltonian": true}
          (V: gamma^mu P_X x gamma_mu P_Y; S: P_X x P_Y; colour within each
          bilinear). Claim C: H_eff = C O (L_eff = -C O), or L_eff = C O with
          hamiltonian false; two identical bilinears (z = y, x = w) count
          their two Wick contractions.

    point: a value for every symbol of the model the quantity depends on
    (masses, couplings, e or gs -- LagrangianToFeynRules's e is 0.30282212 and gs
    1.2177157847767195 unless you changed them; a complex coupling as [re,
    im]) and for every other symbol in the claimed expressions. conventions:
    gauge_sign "minus" (FeynRules' D = d - i e Q A - i gs T^a G^a, default)
    or "plus" (D = d + i e Q A: every dipole sigma, c and C flips sign; a, d do not).
    tolerance: relative (default 1e-4; m^2/M^2 approximations in a claim
    need more).

    What is validated: the model lint (WriteFeynArtsModel), UV finiteness of
    the projected quantity, the photon's Ward identity (scalar_to_vv),
    completeness of the four-fermion projection, and LoopTools against
    Feynman-parameter integrals (mpmath) at the point. Any failure ->
    "cannot_verify".

    Output: {"verdict": "agree" | "disagree" | "cannot_verify", "claims":
    {name: {"verdict", "claimed", "toolkit", "ratio", "rel_diff",
    "diagnosis"}}, "toolkit" (every quantity it computed), "per_diagram",
    "validated", "conventions", "reason" (cannot_verify), "files"}
    """

    model: Union[str, Dict[str, Any]] = RuntimeField(
        description="LagrangianToFeynRules spec (dict) or WriteFeynArtsModel manifest path")
    quantity: str = RuntimeField(description="dipole, scalar_to_vv or four_fermion")
    process: str = RuntimeField(description="In the model's particle names, e.g. 'mu- > mu- a', 'bq > sq g'")
    claims: Dict[str, Any] = RuntimeField(description="{name: number | [re, im] | sympy expression}")
    point: Dict[str, PointValue] = RuntimeField(description="Values of the model's symbols (and the claims')")
    conventions: Optional[Dict[str, Any]] = RuntimeField(
        default=None, description="gauge_sign, normalisation, chirality, hamiltonian, dirac (see description)")
    exclude_particles: Optional[List[str]] = RuntimeField(
        default=None, description="FeynArts patterns kept out of the loop; default the photon and gluon")
    loop_particles: Optional[str] = RuntimeField(
        default=None, description="'all' or 'new' (no SM.fr field in the loop); default 'new' on SM.fr")
    tolerance: float = RuntimeField(default=1e-4, description="Relative tolerance for agreement")
    name: str = RuntimeField(default="verify", description="Name for the files")
    output_dir: str = RuntimeField(default="verify", description="Directory, relative to base_directory")
    timeout: int = RuntimeField(default=1800, description="Seconds per Mathematica run")

    feynrules_path: Optional[str] = StateField(default=None, description="FeynRules installation root")
    looptools_path: Optional[str] = StateField(default=None, description="LoopTools install prefix")

    # ── plumbing ─────────────────────────────────────────────────────────

    def _call(self, tool, **kw) -> Dict[str, object]:
        raw = tool(base_directory=self.base_directory, wolframscript_path=self.wolframscript_path, **kw)._run()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise _CannotVerify(f"{tool.__name__}: {raw.strip()[:1500]}") from None

    def _model(self) -> str:
        spec = self.model
        if isinstance(spec, str) and spec.strip().startswith("{"):
            try:
                spec = json.loads(spec)
            except json.JSONDecodeError as exc:
                raise _CannotVerify(f"model is not a JSON spec: {exc}") from None
        if isinstance(spec, dict):
            from config_resolve import resolve_path
            from tools.feynrules import WriteFeynArtsModel
            fr = self.feynrules_path or resolve_path("feynrules_path")
            name = re.sub(r"\W", "", str(spec.get("name") or "VerifyModel")) or "VerifyModel"
            out_dir = os.path.join(self.output_dir, "models")
            os.makedirs(self._abs(out_dir), exist_ok=True)
            res = self._call(WriteFeynArtsModel, feynrules_path=fr, lagrangian_spec=spec, name=name, output_dir=out_dir)
            if res.get("status") != "ok":
                bad = {k: v.get("problems") or v.get("messages") or v.get("verdict")
                       for k, v in (res.get("lint") or {}).items() if v.get("verdict") not in ("ok", "not_applicable")}
                raise _CannotVerify(f"the model does not build cleanly (WriteFeynArtsModel {res.get('status')}): "
                                    f"{bad}")
            self._validated["model_lint"] = "ok"
            return res["manifest_file"]
        path = self._abs(str(spec))
        try:
            lint = json.loads(open(path).read()).get("lint") or {} if path.endswith(".json") else {}
        except (OSError, ValueError):
            lint = {}
        bad = {k: v.get("verdict") for k, v in lint.items() if v.get("verdict") not in ("ok", "not_applicable")}
        if bad:
            raise _CannotVerify(f"the model's WriteFeynArtsModel lint failed ({bad}): its vertices are not "
                                "trustworthy")
        self._validated["model_lint"] = "ok (the manifest's)" if lint else "not available (no manifest lint)"
        return str(spec)

    def _evaluate(self, files: Dict[str, str], point: Dict[str, object]) -> Dict[str, complex]:
        """Each pvexpr at the point with LoopTools, cross-checked against
        Feynman-parameter integrals (mpmath); unreliable or disagreeing
        values make the result unverifiable."""
        from .looptools import LoopTools
        lt = LoopTools.from_config(self.looptools_path)
        vals = {}
        eng = self.__dict__["_engines"]
        for k, f in files.items():
            pv = PVExpr.read(f)
            missing = [s for s in pv.free_symbols() if s not in point and not s.startswith("struct")]
            if missing:
                raise _CannotVerify(f"the point has no value for {missing} (the toolkit's {k} depends on them; "
                                    "LagrangianToFeynRules's e is 0.30282212, gs 1.2177157847767195; FeynCalc renames "
                                    "mass symbols that are FeynArts SM names -- MS, MT, MH, MW, ... become ms, mt, "
                                    "mH, ... -- so give the name the result uses, or choose other mass symbols)")
            pt = {s: 1.0 for s in pv.meta.get("structures", {})}
            pt.update(point)
            try:
                v = lt.evaluate(pv, pt)
            except Exception as exc:            # LoopToolsError, PVEvalError: no number to vouch for
                raise _CannotVerify(f"{k}: no reliable number at this point: {exc}") from None
            if v.unreliable:
                raise _CannotVerify(f"{k}: LoopTools' value is not reliable at this point ({v.unreliable})")
            try:
                w = evaluate(pv, pt, lambda n, a: pv_mpmath(n, a, mu2_value=1.0, dps=25))
            except Exception as exc:
                # above a threshold the parameter integral has no number; LoopTools
                # alone is trusted there only when it needed no Gram fallback
                if v.fallback:
                    raise _CannotVerify(f"{k}: no cross-check at this point ({exc}), and LoopTools' value "
                                        f"needed a fallback ({v.fallback})") from None
                eng["alone"].append(k)
                vals[k] = complex(v.finite)
                continue
            a, b = complex(v.finite), complex(w.finite)
            rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
            if max(abs(a), abs(b)) > 0 and rel > 1e-6:
                raise _CannotVerify(f"{k}: LoopTools ({a}) and the Feynman-parameter integrals ({b}) disagree "
                                    f"(rel. {rel:.1e}) at this point")
            eng["worst"] = max(eng["worst"], rel if max(abs(a), abs(b)) > 0 else 0.0)
            vals[k] = a
        self._validated["engines"] = (f"LoopTools against Feynman-parameter integrals (mpmath): agree to "
                                      f"{eng['worst']:.1e} or better" + (
                                          f"; {sorted(set(eng['alone']))}: LoopTools alone (above a threshold "
                                          "the parameter integrals have no number; no Gram-determinant "
                                          "fallback was needed)" if eng["alone"] else ""))
        return vals

    def _norm(self, default: str, point: Dict[str, object]) -> Tuple[complex, str]:
        text = str((self.conventions or {}).get("normalisation") or default)
        return _claim_value("normalisation", text, point), text

    # ── the tool ─────────────────────────────────────────────────────────

    def _run(self) -> str:
        err = self._check_name(self.name)
        if err:
            return err
        if self.quantity not in QUANTITIES:
            return self.format_error(error="Invalid Input", reason=f"quantity is one of {', '.join(QUANTITIES)} "
                                     "(one-loop beta functions: MaRTIn's RenormaliseMartin)")
        if not self.claims:
            return self.format_error(error="Invalid Input", reason="claims: {name: value or expression}")
        self._validated: Dict[str, object] = {}
        self.__dict__["_engines"] = {"worst": 0.0, "alone": []}
        try:
            point = point_values(self.point or {})
        except PVEvalError as exc:
            return self.format_error(error="Invalid Input", reason=str(exc))
        os.makedirs(self._abs(self.output_dir), exist_ok=True)
        try:
            manifest = self._model()
            values, per_diagram, alternatives, conventions, files = getattr(self, f"_{self.quantity}")(
                manifest, point)
        except _CannotVerify as exc:
            return json.dumps({"verdict": "cannot_verify", "reason": str(exc), "quantity": self.quantity,
                               "validated": self._validated}, indent=2)
        except (AmplitudeError, PVExprError, PVEvalError) as exc:
            return json.dumps({"verdict": "cannot_verify", "reason": str(exc), "quantity": self.quantity,
                               "validated": self._validated}, indent=2)
        results, verdicts = {}, []
        for name, claim in self.claims.items():
            key = str(name).split(":", 1)[0].strip()     # "C7:my_formula" -- several claims of one quantity
            if key not in values:
                results[name] = {"verdict": "cannot_verify",
                                 "reason": f"not a {self.quantity} quantity here; known: {sorted(values)}"}
                verdicts.append("cannot_verify")
                continue
            try:
                x = _claim_value(name, claim, point)
            except PVEvalError as exc:
                results[name] = {"verdict": "cannot_verify", "reason": str(exc)}
                verdicts.append("cannot_verify")
                continue
            pd = [(f"diagram {d['diagram']} (loop {', '.join(d.get('loop_particles') or d.get('loop_masses') or [])})",
                   d["values"][key]) for d in per_diagram if key in d.get("values", {})]
            alts = {k: v for k, v in alternatives.get(key, {}).items()}
            results[name] = diagnose(x, values[key], self.tolerance, alts, pd if len(pd) > 1 else None)
            verdicts.append(results[name]["verdict"])
        claimed = {str(n).split(":", 1)[0].strip() for n in self.claims}
        verdict = ("disagree" if "disagree" in verdicts else "cannot_verify" if "cannot_verify" in verdicts
                   else "agree")
        out = {"verdict": verdict, "quantity": self.quantity, "process": self.process, "claims": results,
               "toolkit": {k: _c(v) for k, v in values.items()},
               "per_diagram": [{k: v for k, v in d.items() if k != "values"} | {"values": {
                   k: _c(v) for k, v in d["values"].items() if k in claimed}} for d in per_diagram],
               "validated": self._validated, "conventions": conventions,
               "point": jsonable_point(point), "files": files}
        if verdict == "cannot_verify":
            out["reason"] = "; ".join(f"{k}: {r['reason']}" for k, r in results.items() if "reason" in r)
        return json.dumps(out, indent=2)

    # ── dipole ───────────────────────────────────────────────────────────

    def _fields(self, manifest: str):
        model = resolve_model(manifest, self.base_directory)
        ins, outs = parse_process(self.process, model)
        info = {}
        for f in (model.manifest or {}).get("fields", []):
            info[f["field"]] = f
        # the loops: the new physics by default -- the photon and gluon (QED and
        # QCD corrections, IR divergent pieces) and, on SM.fr, the SM fields kept out
        on_sm = any(f.get("name") in ("W", "Z", "H") for f in info.values())
        self._loop = self.loop_particles or ("new" if on_sm else "all")
        if self.exclude_particles is None:
            self._exclude = [k for k, f in info.items() if f.get("name") in ("A", "G")]
        else:
            self._exclude = list(self.exclude_particles)
        self._validated["loops"] = (f"loop_particles {self._loop}; excluded {self._exclude or 'nothing'}"
                                    + (" (the photon and gluon, by default: pass exclude_particles [] to keep "
                                       "them)" if self.exclude_particles is None and self._exclude else ""))
        return model, ins, outs, info

    @staticmethod
    def _cls(field: str) -> str:
        return re.sub(r",.*\]", "]", field.lstrip("-"))

    def _dipole(self, manifest: str, point):
        model, ins, outs, info = self._fields(manifest)
        ferm_out = [f for f in outs if f.lstrip("-").startswith("F")]
        vec = [f for f in outs if f.lstrip("-").startswith("V")]
        if len(ins) != 1 or not ins[0].lstrip("-").startswith("F") or len(ferm_out) != 1 or len(vec) != 1:
            raise _CannotVerify("a dipole process is 'f_in > f_out V' (one fermion in, a fermion and a photon "
                                f"or gluon out); got {self.process!r}")
        fi, fo, v = ins[0], ferm_out[0], vec[0]
        vname = (info.get(self._cls(v)) or {}).get("name")
        boson = {"A": "photon", "G": "gluon"}.get(vname)
        if boson is None:
            raise _CannotVerify(f"the vector {v} ({vname}) is not the photon A or the gluon G")
        m_in = str((info.get(self._cls(fi)) or {}).get("mass", "0"))
        m_out = str((info.get(self._cls(fo)) or {}).get("mass", "0"))
        diagonal = fi == fo
        inv = {"p1.p1": f"({m_in})^2", "p2.p2": f"({m_out})^2", "p1.p2": f"(({m_in})^2 + ({m_out})^2)/2"}
        amp = self._call(OneLoopAmplitude, model=manifest, process=f"{fi} -> {fo}, {v}", incoming_momenta=["p1"],
                         outgoing_momenta=["p2", "q"], indices=["mu"], invariants=inv,
                         exclude_particles=self._exclude, loop_particles=self._loop,
                         name=f"{self.name}_amp", output_dir=self.output_dir, timeout=self.timeout)
        if amp.get("status") != "ok":
            raise _CannotVerify(f"OneLoopAmplitude: {amp}")
        params = {"p1": "p1", "p2": "p2", "mu": "mu"}
        if diagonal and m_in != "0":
            params["mass"] = m_in
        ff = self._call(ProjectFormFactors, amplitude=amp["files"]["pvexpr"], preset="dipole", params=params,
                        per_diagram=True, name=f"{self.name}_dipole", timeout=self.timeout)
        if ff.get("status") != "ok":
            raise _CannotVerify(f"ProjectFormFactors: {ff}")
        forms = ff["form_factors"]
        for k in ("sigmaL", "sigmaR"):
            if forms[k]["uv_pole"] != "0":
                raise _CannotVerify(f"{k} has a UV pole ({forms[k]['uv_pole']}): a dipole is UV finite, so the "
                                    "model or the process is not what it should be")
        self._validated["uv_finite"] = "sigma_L, sigma_R: no UV pole"
        files = {k: v["file"] for k, v in forms.items()}
        raw = self._evaluate(files, point)
        g = -1.0 if str((self.conventions or {}).get("gauge_sign", "minus")).lower() in ("plus", "+") else 1.0
        coupling = "e" if boson == "photon" else "gs"
        N, ntext = self._norm(f"{coupling}*{m_in}/(16*pi^2)", point)
        ham = bool((self.conventions or {}).get("hamiltonian", True))
        chir = str((self.conventions or {}).get("chirality", "R")).upper()
        if chir not in ("L", "R"):
            raise _CannotVerify("conventions chirality is 'R' or 'L'")

        def quantities(r: Dict[str, complex]) -> Dict[str, complex]:
            sL, sR = g * r["sigmaL"], g * r["sigmaR"]
            q = {"sigma_L": sL, "sigma_R": sR, "c_L": -sL / 2, "c_R": -sR / 2}
            if N != 0:
                q["C_L"] = (1 if ham else -1) * sL / (2 * N)
                q["C_R"] = (1 if ham else -1) * sR / (2 * N)
                q["C7" if boson == "photon" else "C8"] = q[f"C_{chir}"]
            if diagonal:
                # physical (H = -d sigma.E), from the model's own FeynRules-convention sigmas
                q["d"] = r.get("edm", 1j * (r["sigmaR"] - r["sigmaL"]) / 2)
                if "F2" in r:
                    q["a"] = q["F2"] = r["F2"]
                    q["F2g5"] = r["F2g5"]
            return q

        values = quantities(raw)
        per = []
        for d in ff.get("diagrams") or []:
            try:
                dv = self._evaluate(d["form_factors"], point)
            except _CannotVerify:
                continue
            per.append({k: v for k, v in d.items() if k != "form_factors"} | {"values": quantities(dv)})
        alternatives = {}
        for a, b in (("sigma_L", "sigma_R"), ("c_L", "c_R"), ("C_L", "C_R")):
            if a in values:
                alternatives[a] = {f"the toolkit's {b} (L and R swapped)": values[b]}
                alternatives[b] = {f"the toolkit's {a} (L and R swapped)": values[a]}
        for c78 in ("C7", "C8"):
            if c78 in values:
                other = "C_L" if chir == "R" else "C_R"
                alternatives[c78] = {f"the toolkit's {other} (L and R swapped)": values[other]}
        conventions = dict(DIPOLE_CONVENTIONS)
        conventions["used"] = {"normalisation N": ntext, "N at the point": _c(N), "hamiltonian": ham,
                               "chirality of C7/C8": chir, "gauge_sign": "plus" if g < 0 else "minus",
                               "boson": boson, "m_in": m_in, "m_out": m_out, "colour": ff.get("colour")}
        return values, per, alternatives, conventions, {"amplitude": amp["files"]["pvexpr"], **files}

    # ── scalar -> V V ────────────────────────────────────────────────────

    def _scalar_to_vv(self, manifest: str, point):
        model, ins, outs, info = self._fields(manifest)
        if len(ins) != 1 or not ins[0].lstrip("-").startswith("S") or len(outs) != 2 or \
                not all(o.lstrip("-").startswith("V") for o in outs):
            raise _CannotVerify(f"scalar_to_vv is 'S > a a' or 'S > Z a'; got {self.process!r}")
        names = [(info.get(self._cls(o)) or {}).get("name") for o in outs]
        if "A" not in names:
            raise _CannotVerify("one of the vectors must be the photon (class A)")
        other = outs[names.index("A") ^ 1] if names.count("A") == 1 else outs[0]
        photon = outs[names.index("A")] if names.count("A") == 1 else outs[1]
        s = ins[0]
        mS = str((info.get(self._cls(s)) or {}).get("mass", "0"))
        mV = str((info.get(self._cls(other)) or {}).get("mass", "0"))
        two_photons = names.count("A") == 2
        inv = {"p.p": f"({mS})^2", "k1.k1": f"({mV})^2" if not two_photons else "0",
               "p.k1": f"(({mS})^2 + ({mV})^2)/2" if not two_photons else f"({mS})^2/2"}
        amp = self._call(OneLoopAmplitude, model=manifest, process=f"{s} -> {other}, {photon}",
                         incoming_momenta=["p"], outgoing_momenta=["k1", "k2"], indices=["mu", "nu"],
                         invariants=inv, exclude_particles=self._exclude,
                         loop_particles=self._loop, name=f"{self.name}_amp", output_dir=self.output_dir,
                         timeout=self.timeout)
        if amp.get("status") != "ok":
            raise _CannotVerify(f"OneLoopAmplitude: {amp}")
        ff = self._call(ProjectFormFactors, amplitude=amp["files"]["pvexpr"], preset="scalar_to_two_photons",
                        params={"k1": "k1", "k2": "k2", "mu": "mu", "nu": "nu"}, per_diagram=True,
                        name=f"{self.name}_svv", timeout=self.timeout)
        if ff.get("status") != "ok":
            raise _CannotVerify(f"ProjectFormFactors: {ff}")
        forms = ff["form_factors"]
        for k in ("A", "A5"):
            if forms[k]["uv_pole"] != "0":
                raise _CannotVerify(f"{k} has a UV pole ({forms[k]['uv_pole']}): S -> V gamma is UV finite at one "
                                    "loop, so the model or the process is not what it should be")
        self._validated["uv_finite"] = "A, A5: no UV pole"
        files = {k: v["file"] for k, v in forms.items()}
        # the photon's Ward identity: its polarisation replaced by its momentum
        chk = self._call(CheckOneLoop, amplitude=amp["files"]["pvexpr"], checks=["ward"], points=[jsonable_point(point)],
                         looptools_path=self.looptools_path, timeout=self.timeout,
                         ward={"index": "nu", "momentum": "k2", "replace": {"p": "k1 + k2"}, "drop": [["k1", "mu"]],
                               "invariants": {"k1.k1": inv["k1.k1"], "k2.k2": "0",
                                              "k1.k2": f"(({mS})^2 - ({mV})^2)/2" if not two_photons
                                              else f"({mS})^2/2"}})
        ward = (chk.get("checks") or {}).get("ward", {})
        if ward.get("verdict") != "ok":
            raise _CannotVerify(f"the photon's Ward identity does not hold for this amplitude "
                                f"({ward.get('verdict')}: {ward.get('reason') or 'residual nonzero'}): A and A5 "
                                "would not be its form factors")
        self._validated["ward"] = "the photon's Ward identity holds at the point"
        raw = self._evaluate(files, point)
        mSv = _claim_value("mS", mS, point).real
        mVv = 0.0 if two_photons else _claim_value("mV", mV, point).real

        def quantities(r):
            q = {"A": r["A"], "A5": r["A5"], "abs_A": abs(r["A"]), "abs_A5": abs(r["A5"])}
            w = (abs(r["A"]) ** 2 + abs(r["A5"]) ** 2) * mSv ** 3
            q["width"] = w / (64 * math.pi) if two_photons else w * (1 - mVv ** 2 / mSv ** 2) ** 3 / (32 * math.pi)
            return q

        values = quantities(raw)
        per = []
        for d in ff.get("diagrams") or []:
            try:
                dv = self._evaluate(d["form_factors"], point)
            except _CannotVerify:
                continue
            per.append({k: v for k, v in d.items() if k != "form_factors"} | {"values": {
                k: v for k, v in quantities(dv).items() if k in ("A", "A5")}})
        alternatives = {"A": {"the toolkit's A5 (CP-even and CP-odd swapped)": values["A5"]},
                        "A5": {"the toolkit's A (CP-even and CP-odd swapped)": values["A"]},
                        "width": {"the width with the other final state's normalisation (gamma gamma: 1/(64 pi), "
                                  "Z gamma: (1 - mZ^2/mS^2)^3/(32 pi))":
                                  values["width"] * (2 if two_photons else 0.5) *
                                  (1 if two_photons else (1 - mVv ** 2 / mSv ** 2) ** -3)}}
        conventions = {
            "amplitude": "M = [A (k1.k2 g^{mu nu} - k2^mu k1^nu) + A5 eps^{mu nu rho sigma} k1_rho k2_sigma] "
                         "eps1*_mu eps2*_nu, M as OneLoopAmplitude's (iM = sum of diagrams); A5 with FeynCalc's "
                         "eps convention (|A5| is convention free)",
            "width": "gamma gamma: (|A|^2 + |A5|^2) mS^3/(64 pi) (identical photons); Z gamma: (|A|^2 + |A5|^2) "
                     "mS^3 (1 - mZ^2/mS^2)^3/(32 pi)",
            "used": {"mS": mS, "mV": mV if not two_photons else "0", "final state": "gamma gamma" if two_photons
                     else "V gamma"}}
        return values, per, alternatives, conventions, {"amplitude": amp["files"]["pvexpr"], **files}

    # ── four-fermion ─────────────────────────────────────────────────────

    def _four_fermion(self, manifest: str, point):
        model, ins, outs, info = self._fields(manifest)
        if len(ins) != 2 or len(outs) != 2 or not all(f.lstrip("-").startswith("F") for f in ins + outs):
            raise _CannotVerify("four_fermion is 'x y~ > z w~' (two fermions in, two out)")
        x, yb, z, wb = ins[0], ins[1], outs[0], outs[1]
        if x.startswith("-") or not yb.startswith("-") or z.startswith("-") or not wb.startswith("-"):
            raise _CannotVerify("four_fermion takes the process in the orientation 'x y~ > z w~' (a particle and "
                                "an antiparticle in, a particle and an antiparticle out), which fixes the operator "
                                "O = (zbar G1 x)(ybar G2 w); e.g. 'dq sq~ > sq dq~' for (sbar G d)(sbar G d)")
        conv = self.conventions or {}
        dirac = str(conv.get("dirac", "")).upper()
        if not re.fullmatch(r"[VS][LR][LR]", dirac):
            raise _CannotVerify("conventions dirac is the operator's Dirac structure: VLL, VRR, VLR, VRL "
                                "(gamma^mu P_X x gamma_mu P_Y) or SLL, SRR, SLR, SRL (P_X x P_Y)")
        ham = bool(conv.get("hamiltonian", True))
        identical = yb.lstrip("-") == z and wb.lstrip("-") == x
        amp = self._call(OneLoopAmplitude, model=manifest, process=f"{x}, {yb} -> {z}, {wb}",
                         zero_momenta=True, exclude_particles=self._exclude,
                         loop_particles=self._loop, name=f"{self.name}_amp", output_dir=self.output_dir,
                         timeout=self.timeout)
        if amp.get("status") != "ok":
            raise _CannotVerify(f"OneLoopAmplitude: {amp}")
        spinors = {}
        for st in (amp.get("structures") or {}).values():
            for m in re.finditer(r"Spinor\[(-?)Momentum\[(\w+)(?:,\s*D)?\],\s*([^,\[\]]+(?:\[[^\]]*\])?),\s*1\]", st):
                spinors.setdefault(m.group(2), m.group(0))
        missing = [k for k in ("p1", "p2", "k1", "k2") if k not in spinors]
        if missing:
            raise _CannotVerify(f"the amplitude has no spinor chains with {missing} (no four-fermion structure?)")
        coloured = "SDF[" in json.dumps(amp.get("structures"))
        proj = {"L": "GA[7]", "R": "GA[6]"}

        def chain(a, b, X, mu):
            g = f"GA[{mu}] . {proj[X]}" if mu else proj[X]
            return f"{spinors[a]} . {g} . {spinors[b]}"

        basis, labels = [], []
        for kind in ("V", "S", "T"):
            for X in "LR":
                for Y in "LR":
                    for pairing in ("direct", "crossed"):
                        for col in (("follow", "swap") if coloured else ("none",)):
                            if kind == "V":
                                c1 = chain("k1", "p1" if pairing == "direct" else "k2", X, "mu")
                                c2 = chain("p2", "k2" if pairing == "direct" else "p1", Y, "mu")
                            elif kind == "S":
                                c1 = chain("k1", "p1" if pairing == "direct" else "k2", X, None)
                                c2 = chain("p2", "k2" if pairing == "direct" else "p1", Y, None)
                            else:
                                c1 = (f"{spinors['k1']} . GA[mu] . GA[nu] . {proj[X]} . "
                                      f"{spinors['p1' if pairing == 'direct' else 'k2']}")
                                c2 = (f"{spinors['p2']} . GA[mu] . GA[nu] . {proj[Y]} . "
                                      f"{spinors['k2' if pairing == 'direct' else 'p1']}")
                            if col == "none":
                                cs = ""
                            else:
                                same = (pairing == "direct") == (col == "follow")
                                cs = " SDF[Col1, Col3] SDF[Col2, Col4]" if same else " SDF[Col1, Col2] SDF[Col3, Col4]"
                            basis.append(f"{c1} {c2}{cs}")
                            labels.append((kind + X + Y, pairing, col))
        ff = self._call(ProjectFormFactors, amplitude=amp["files"]["pvexpr"], preset="four_fermion",
                        params={"structures": basis}, name=f"{self.name}_4f", timeout=self.timeout)
        if ff.get("status") != "ok":
            raise _CannotVerify(f"ProjectFormFactors: {ff}")
        rem = (ff.get("remainder") or {}).get("text", "")
        if not ff.get("complete") or rem.strip() not in ("0", ""):
            raise _CannotVerify(f"the amplitude is not fully decomposed onto the scalar/vector/tensor basis "
                                f"(remainder {rem[:300]!r})")
        self._validated["projection"] = "complete: no remainder outside the S, V, T basis"
        want = (dirac, "direct", "follow" if coloured else "none")
        crossed = (dirac, "crossed", "follow" if coloured else "none")
        files = {}
        for k, lab in enumerate(labels):
            if lab in (want, crossed):
                files["direct" if lab == want else "crossed"] = ff["form_factors"][f"C{k + 1}"]["file"]
        for k in files:
            pole = PVExpr.read(files[k]).uv_pole()
            if sp.simplify(pole) != 0:
                raise _CannotVerify(f"the {k} coefficient has a UV pole: not a finite matching (a box at zero "
                                    "momenta is finite; a pole means other diagrams contribute)")
        self._validated["uv_finite"] = "the operator's coefficients: no UV pole"
        raw = self._evaluate(files, point)
        cd, cc = raw["direct"], raw["crossed"]
        if identical:
            if not _close(cc, -cd, 1e-8, max(abs(cd), abs(cc))):
                raise _CannotVerify(f"identical bilinears, but the crossed structure's coefficient ({cc}) is not "
                                    f"minus the direct one's ({cd}): the Wick-contraction reading does not apply")
            self._validated["fermi"] = "crossed = -direct (Fermi antisymmetry of the identical bilinears)"
            c_l = cd / 2
        else:
            c_l = cd
        values = {"C": -c_l if ham else c_l, "c_lagrangian": c_l}
        alternatives = {"C": {"the coefficient without the identical-bilinear 1/2": values["C"] * 2} if identical
                        else {}}
        conventions = dict(FOUR_FERMION_MATCHING)
        nm = {v_: k_ for k_, v_ in model.names().items()}
        pn = {f: nm.get(f, f) for f in (x, yb.lstrip("-"), z, wb.lstrip("-"))}
        conventions["used"] = {"operator": f"({pn[z]}bar G1 {pn[x]})({pn[yb.lstrip('-')]}bar G2 "
                                           f"{pn[wb.lstrip('-')]}), {dirac}",
                               "structure": readable_structure(basis[labels.index(want)]),
                               "identical_bilinears": identical, "hamiltonian": ham,
                               "C": "H_eff = C O" if ham else "L_eff = C O"}
        return values, [], alternatives, conventions, {"amplitude": amp["files"]["pvexpr"], **files}


class _CannotVerify(Exception):
    """The toolkit could not compute the quantity reliably: the reason."""
