"""
# amplitude.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
One-loop amplitudes: FeynArts diagrams, FeynCalc algebra, PV functions.

The Wolfram Language programs built here run in one kernel each:

  amplitude   CreateTopologies -> InsertFields -> CreateFeynAmp (PreFactor 1,
              so each amplitude is i M with the measure d^Dq/(2 pi)^D) ->
              FCFAConvert -> Dirac/colour simplification -> TID to PaVe.
              FeynCalc's TID writes int d^Dq as i pi^2 times PaVe functions
              with FeynCalc's (2 pi mu)^(4-D) normalisation, so
                  M = TID / (16 i pi^4)
              holds M in PaVe functions normalised as LoopTools' (pvexpr's),
              exactly. External polarisation vectors are amputated (their
              Lorentz indices stay free); spinors stay.
  project     a saved amplitude onto form factors (presets below).

Output is a sum over STRUCTURES (free Lorentz indices, spinor chains,
colour) times scalar coefficients in PaVe functions. Each structure becomes
a symbol struct1, struct2, ... in the pvexpr, with its FeynCalc text in
meta["structures"], so the pvexpr stays a scalar expression the numerical
tools can evaluate structure by structure.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .pvexpr import PVExpr, PVExprError, from_mathematica

#: FeynArts' own models, patched for FeynCalc in its FeynArts directory.
BUILTIN_MODELS = {"SM", "SMQCD", "QED", "SMNLG"}

_FIELD = re.compile(r"-?[FSVUT]\[\d+(?:\s*,\s*\{[^}]*\})?\]")
_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


class AmplitudeError(ValueError):
    """Bad input, or a failed Mathematica run, with the reason."""


# ── the model ────────────────────────────────────────────────────────────

@dataclass
class ModelRef:
    """A FeynArts model as FeynCalc's FeynArts loads it."""
    model: str                         # "SM" or an absolute path without extension
    generic: str                       # "Lorentz" or an absolute path without extension
    manifest: Optional[dict] = None    # WriteFeynArtsModel's manifest, when there is one

    def names(self) -> Dict[str, str]:
        """Particle name -> FeynArts field (with sign and class index)."""
        out: Dict[str, str] = {}
        if not self.manifest:
            return out
        for f in self.manifest.get("fields", []):
            fld = f["field"]
            names, anti = f.get("names", []), f.get("antinames", [])
            multi = len(names) > 1
            for k, (n, a) in enumerate(zip(names, anti)):
                base = f"{fld[:-1]}, {{{k + 1}}}]" if multi else fld
                out.setdefault(n, base)
                if a != n:
                    out.setdefault(a, "-" + base)
        return out


def resolve_model(model: str, base_directory: str) -> ModelRef:
    """A built-in name (SM, SMQCD, QED), or a WriteFeynArtsModel output:
    its manifest (.manifest.json), its directory, or the .mod file. The
    FeynCalc-patched copy (<name>_FeynCalc) is the one loaded."""
    if model in BUILTIN_MODELS:
        return ModelRef(model, "Lorentz")
    p = Path(model if os.path.isabs(model) else os.path.join(base_directory, model))
    manifest = None
    if p.suffix == ".json" and p.is_file():
        data = json.loads(p.read_text())
        manifest = data.get("manifest")
        info = data.get("model", {})
        p = Path(info.get("feyncalc_dir") or info.get("dir", ""))
        name = info.get("name")
    else:
        if p.suffix == ".mod":
            p = p.parent
        name = p.name[:-len("_FeynCalc")] if p.name.endswith("_FeynCalc") else p.name
        cand = p.parent / f"{name}.manifest.json"
        if cand.is_file():
            data = json.loads(cand.read_text())
            manifest = data.get("manifest")
        fc = p.parent / f"{name}_FeynCalc"
        if fc.is_dir():
            p = fc
    if not name or not (p / f"{name}.mod").is_file():
        raise AmplitudeError(
            f"no FeynArts model at {model!r}: give a built-in name ({', '.join(sorted(BUILTIN_MODELS))}) "
            "or the output of WriteFeynArtsModel (its manifest, or the model directory)")
    if not p.name.endswith("_FeynCalc"):
        raise AmplitudeError(f"{p} has not been patched for FeynCalc; use WriteFeynArtsModel's "
                             f"<name>_FeynCalc copy")
    gen = p / f"{name}.gen"
    return ModelRef(str(p / name), str(p / name) if gen.is_file() else "Lorentz", manifest)


def parse_process(process: str, model: ModelRef) -> Tuple[List[str], List[str]]:
    """'S[1] -> V[1], V[1]' or, with a manifest, particle names 'h > a a'."""
    parts = re.split(r"->|>", process)
    if len(parts) != 2:
        raise AmplitudeError(f"process {process!r}: write it as 'in -> out', e.g. 'S[1] -> V[1], V[1]'")
    names = model.names()

    def side(text: str) -> List[str]:
        text = text.strip().strip("{}")
        fields = _FIELD.findall(text)
        if fields:
            rest = _FIELD.sub("", text).replace(",", " ").strip()
            if rest:
                raise AmplitudeError(f"cannot read {rest!r} in the process")
            return [f.replace(" ", "") for f in fields]
        out = []
        for tok in text.replace(",", " ").split():
            if tok not in names:
                known = ", ".join(sorted(names)) or "(none: built-in models need FeynArts fields, e.g. S[1])"
                raise AmplitudeError(f"unknown particle {tok!r}; this model's names: {known}")
            out.append(names[tok])
        return out

    ins, outs = side(parts[0]), side(parts[1])
    if not ins or not outs:
        raise AmplitudeError("the process needs at least one incoming and one outgoing particle")
    return ins, outs


# ── the programs ─────────────────────────────────────────────────────────

PREAMBLE = r'''$FeynCalcStartupMessages = False; $FAPatch = False; $LoadAddOns = {"FeynArts"};
Needs["FeynCalc`"];
$FAVerbose = 0;
(* Tr[g^a g^b g^c g^d g5] = -4 I eps^abcd, eps^0123 = +1: pvexpr's levi_civita *)
$LeviCivitaSign = -1;
Print["SYMBOLIC_RESULT[versions]: ", ToString[{$VersionNumber, FeynCalc`$FeynCalcVersion,
  If[ValueQ[FeynArts`$FeynArtsVersion], FeynArts`$FeynArtsVersion, "unknown"]}, InputForm]];
'''


def tool_versions(parsed: Dict[str, Dict[str, str]]) -> Dict[str, Optional[str]]:
    """The versions a run used: Mathematica, FeynCalc and FeynArts (from the
    script's own report) and this heptapod checkout's commit."""
    out: Dict[str, Optional[str]] = {"mathematica": None, "feyncalc": None, "feynarts": None,
                                     "heptapod": heptapod_revision()}
    raw = parsed.get("symbolic", {}).get("versions", "")
    vals = re.findall(r'"([^"]*)"|([\d.]+)', raw)
    vals = [a or b for a, b in vals]
    for key, v in zip(("mathematica", "feyncalc", "feynarts"), vals):
        out[key] = v
    return out


def heptapod_revision() -> Optional[str]:
    """git commit of the checkout this module runs from (with "-dirty" for
    uncommitted changes), or None outside a git checkout."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10)
        if rev.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, timeout=10)
        return rev.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None

#: Mathematica that turns a reduced amplitude r into structure / coefficient markers.
STRUCTURES = r'''
heptapodClean[x_] := x /. {SMP[s_String] :> Symbol[StringReplace[s, {"_" -> "", "^" -> ""}]],
    (* FeynCalc's complex SM parameters, the CKM entries: SMP["V_cb", I] and its conjugate *)
    SMP[s_String, I] :> Symbol[StringReplace[s, {"_" -> "", "^" -> ""}]],
    SMP[s_String, -I] :> Conjugate[Symbol[StringReplace[s, {"_" -> "", "^" -> ""}]]],
    FCGV[s_String] :> Symbol[s],
    (* SU(3)'s Casimirs as numbers: SUNSimplify writes C_A, C_F *)
    FeynCalc`CA -> 3, FeynCalc`CF -> 4/3, FeynCalc`SUNN -> 3} /. (h : PaVe | B0 | B1 | B00 | B11 | C0 | D0 | A0 | A00)[a___,
    (PaVeAutoOrder | PaVeAutoReduce) -> _, b___] :> h[a, b] /. (h : PaVe | B0 | B1 | B00 | B11 | C0 | D0 | A0 | A00)[a___,
    (PaVeAutoOrder | PaVeAutoReduce) -> _, b___] :> h[a, b];
(* A SumOver whose index occurs nowhere else in its amplitude is a bare
   multiplicity -- the colours of a closed quark loop -- and becomes its
   range; otherwise FeynCalc's implicit summation over repeated colour and
   Lorentz indices does the sum. Dropping SumOver wholesale (DropSumOver ->
   True) loses the N_c of every closed quark loop. *)
(* Colour c-numbers out of a Dirac trace (a closed quark loop with gluons):
   SUNSimplify does not reach inside DiracTrace. *)
heptapodTrCol[a_Plus] := heptapodTrCol /@ a;
heptapodTrCol[a_Times] := Module[{c = Select[a, !FreeQ[#, SUNTF | SUNT | SUNF] && FreeQ[#, DiracGamma] &]},
    c DiracTrace[a/c]];
heptapodTrCol[a_] := DiracTrace[a];
heptapodColourOut[x_] := If[FreeQ[Cases[x, _Dot, Infinity], SUNTF | SUNT | SUNF], x, DotSimplify[x]] /.
    DiracTrace[t_] /; !FreeQ[t, SUNTF | SUNT | SUNF] :> heptapodTrCol[Expand[t]];
heptapodSums[as_List] := Map[Function[a, a /. SumOver[i_, n_, ___] :> If[Count[a, i, Infinity] <= 1, n, 1]], as];
heptapodIsStruct[f_] := !FreeQ[f, LorentzIndex | Spinor | DiracGamma | Eps | SUNIndex | SUNFIndex |
    DiracTrace | SUNT | SUNF | SUND | Polarization];
heptapodEmit[r_, tag_String] := Module[{terms, split, assoc = <||>, k = 0},
  (* Each diagram brings its own dummy indices ($AL[$89], ...); canonical names
     make equal structures equal. *)
  terms = If[Head[#] === Plus, List @@ #, {#}] &[Expand[FCCanonicalizeDummyIndices[FCI[r],
     LorentzIndexNames -> Table[Symbol["i" <> ToString[j]], {j, 9}]]]];
  Do[With[{fs = If[Head[heptapodT] === Times, List @@ heptapodT, {heptapodT}]},
      With[{s = Times @@ Select[fs, heptapodIsStruct], c = Times @@ Select[fs, ! heptapodIsStruct[#] &]},
        assoc[s] = Lookup[assoc, s, 0] + c]], {heptapodT, terms}];
  assoc = Select[assoc, Simplify[#] =!= 0 &];
  KeyValueMap[(k++;
      Print["SYMBOLIC_RESULT[", tag, "_struct", k, "]: ", ToString[FCE[#1], InputForm]];
      Print["SYMBOLIC_RESULT[", tag, "_coef", k, "]: ", ToString[heptapodClean[FCE[Together[#2]]], InputForm]]) &, assoc];
  Print["NUMERICAL_RESULT[", tag, "_nstruct]: ", k]];
'''


@dataclass
class AmplitudeSpec:
    model: ModelRef
    incoming: List[str]
    outgoing: List[str]
    in_momenta: List[str]
    out_momenta: List[str]
    indices: List[str]
    invariants: Dict[str, str] = field(default_factory=dict)
    exclude_topologies: List[str] = field(default_factory=lambda: ["Tadpoles", "WFCorrections"])
    exclude_particles: List[str] = field(default_factory=list)
    gamma5: str = "NDR"
    reduce: str = "pave"
    conserve: bool = True
    tree: bool = True
    zero_momenta: bool = False
    amputate_spinors: bool = False


def _check_name(n: str, what: str) -> str:
    if not _IDENT.match(n):
        raise AmplitudeError(f"{what} {n!r}: letters and digits only")
    return n


def _wl_value(value) -> str:
    """A value as Wolfram Language text: numbers (JSON gives them) included,
    Python's 1e-05 written 1*^-05 and its x**2 written x^2."""
    if isinstance(value, bool):
        raise AmplitudeError(f"a value must be a number or an expression, not {value!r}")
    text = repr(value) if isinstance(value, float) else str(value)
    text = text.replace("**", "^")          # Python's power; ** is NonCommutativeMultiply
    return re.sub(r"(?<![\w.])(\d+\.?\d*|\.\d+)[eE]([+-]?\d+)", r"\1*^\2", text)


def _scalar_products(invariants: Dict[str, object]) -> str:
    lines = ["FCClearScalarProducts[];"]
    for key, value in invariants.items():
        value = _wl_value(value)
        m = re.fullmatch(r"\s*(\w+)\s*\.\s*(\w+)\s*", key)
        if not m:
            raise AmplitudeError(f"invariant keys are 'a.b' scalar products, not {key!r}")
        a, b = m.groups()
        lines.append(f"SPD[{a}, {b}] = {value}; SP[{a}, {b}] = {value};")
    return "\n".join(lines)


def eliminated_momentum(spec: AmplitudeSpec) -> Optional[Tuple[str, str]]:
    """(name, its expression) of the momentum momentum conservation removes."""
    if not spec.conserve or spec.zero_momenta:
        return None
    last = spec.out_momenta[-1]
    if last in spec.in_momenta:      # a two-point function written p -> p
        return None
    return last, " + ".join(spec.in_momenta) + "".join(f" - {k}" for k in spec.out_momenta[:-1])


def check_invariants(spec: AmplitudeSpec) -> None:
    """Invariant keys name this amplitude's own momenta, not the eliminated one."""
    names = spec.in_momenta + spec.out_momenta
    gone = eliminated_momentum(spec)
    for key in spec.invariants:
        m = re.fullmatch(r"\s*(\w+)\s*\.\s*(\w+)\s*", key)
        if not m:
            raise AmplitudeError(f"invariant keys are 'a.b' scalar products, not {key!r}")
        unknown = [x for x in m.groups() if x not in names]
        if unknown:
            raise AmplitudeError(
                f"invariants name momenta {unknown} that this amplitude does not have: its momenta are "
                f"incoming {spec.in_momenta}, outgoing {spec.out_momenta}. Name them with "
                f"incoming_momenta / outgoing_momenta (e.g. incoming_momenta=['p']), or use these names")
        if gone and gone[0] in m.groups():
            raise AmplitudeError(
                f"invariant {key!r} uses {gone[0]}, which momentum conservation eliminates "
                f"({gone[0]} = {gone[1]}): give the scalar products of {[x for x in names if x != gone[0]]}")


def build_amplitude_script(spec: AmplitudeSpec, save: str) -> str:
    nin, nout = len(spec.incoming), len(spec.outgoing)
    for n in spec.in_momenta + spec.out_momenta:
        _check_name(n, "momentum")
    for n in spec.indices:
        _check_name(n, "Lorentz index name")
    if spec.gamma5 not in ("NDR", "BMHV"):
        raise AmplitudeError("gamma5 must be NDR or BMHV")
    if spec.reduce not in ("pave", "tid"):
        raise AmplitudeError("reduce must be 'pave' (tensor coefficients) or 'tid' (scalar functions)")
    for t in spec.exclude_topologies:
        if not _IDENT.match(t):
            raise AmplitudeError(f"exclude_topologies: {t!r} is not a FeynArts topology class")
    for f in spec.exclude_particles:
        if not re.fullmatch(r"-?[FSVUT]\[[\d_|]+(?:,\s*\{[^}]*\})?\]", f.replace(" ", "")):
            raise AmplitudeError(f"exclude_particles: {f!r} is not a FeynArts field pattern like S[_] or V[2]")
    conserve = ""
    if spec.conserve:
        # The last outgoing momentum is the others' balance.
        last = spec.out_momenta[-1]
        balance = " + ".join(spec.in_momenta) + "".join(f" - {k}" for k in spec.out_momenta[:-1])
        conserve = f"heptapodAmps = FCReplaceMomenta[heptapodAmps, {{{last} -> {balance}}}] // ExpandScalarProduct;"
    common = (f"IncomingMomenta -> {{{', '.join(spec.in_momenta)}}}, "
              f"OutgoingMomenta -> {{{', '.join(spec.out_momenta)}}}, "
              f"LorentzIndexNames -> {{{', '.join(spec.indices)}}}, UndoChiralSplittings -> True, "
              f"List -> True, SMP -> True, DropSumOver -> False")
    zero = ""
    if spec.zero_momenta:
        # Matching at zero external momenta: the momenta leave the propagators
        # and the vertices; spinors keep them, as labels.
        moms = " | ".join(spec.in_momenta + spec.out_momenta)
        zero = (f"heptapodAmps = heptapodAmps /. Spinor[x_, r___] :> heptapodSp[x /. Momentum -> heptapodMom, r];\n"
                f"heptapodAmps = MomentumExpand[heptapodAmps] /. Momentum[{moms}, ___] :> 0;\n"
                f"heptapodAmps = heptapodAmps /. heptapodSp[x_, r___] :> Spinor[x /. heptapodMom -> Momentum, r];")
        conserve = ""
    # The external spinors removed: the amplitude is the Dirac matrix between
    # them, e.g. a fermion self-energy off shell, with no Dirac equation
    # applied (FeynCalc applies it to on-shell spinors).
    amputate = ("heptapodAmps = heptapodAmps /. Dot[Spinor[___], x___, Spinor[___]] :> "
                "Dot[x];") if spec.amputate_spinors else ""
    excl_t = ", ".join(spec.exclude_topologies)
    excl_p = ", ".join(spec.exclude_particles)
    # A vertex whose colour factor sits inside its Dirac structure (a Yukawa
    # with T^a_ij, (aL P_L + aR P_R) T^a) leaves SUNTF inside the Dot chain,
    # where SUNSimplify cannot isolate it and aborts; DotSimplify pulls these
    # c-numbers out first (only where needed: other amplitudes are untouched).
    simplify = ("DiracSimplify[SUNSimplify[heptapodColourOut[Contract[#]]], FCE -> False] &")
    tidopts = "ToPaVe -> True, UsePaVeBasis -> True" if spec.reduce == "pave" else "ToPaVe -> True"
    tree_code = ""
    if spec.tree:
        tree_code = f'''
heptapodTreeIns = InsertFields[CreateTopologies[0, {nin} -> {nout}], {{{", ".join(spec.incoming)}}} -> {{{", ".join(spec.outgoing)}}},
  InsertionLevel -> {{Particles}}, Model -> heptapodModel, GenericModel -> heptapodGeneric];
heptapodTreeAmps = If[heptapodTreeIns === {{}} || Length[Flatten[heptapodTreeIns[[All, 2]]]] === 0, {{}},
  FCFAConvert[CreateFeynAmp[heptapodTreeIns, PreFactor -> 1], {common}, ChangeDimension -> 4]];
heptapodTreeAmps = heptapodSums[heptapodTreeAmps /. Pair[Momentum[Polarization[___], ___], ___] :> 1];
heptapodTree = Total[DiracSimplify[SUNSimplify[heptapodColourOut[Contract[#]]]] & /@ heptapodTreeAmps] / I;
heptapodEmit[heptapodTree, "tree"];
'''
    return PREAMBLE + f'''FCSetDiracGammaScheme["{spec.gamma5}"];
heptapodModel = "{spec.model.model}"; heptapodGeneric = "{spec.model.generic}";
{STRUCTURES}
{_scalar_products(spec.invariants)}
heptapodTops = CreateTopologies[1, {nin} -> {nout}{", ExcludeTopologies -> {" + excl_t + "}" if excl_t else ""}];
heptapodIns = InsertFields[heptapodTops, {{{", ".join(spec.incoming)}}} -> {{{", ".join(spec.outgoing)}}}, InsertionLevel -> {{Particles}},
  Model -> heptapodModel, GenericModel -> heptapodGeneric{", ExcludeParticles -> {" + excl_p + "}" if excl_p else ""}];
heptapodNdiag = Length[Flatten[heptapodIns[[All, 2]]]];
If[heptapodNdiag == 0, Print["STATUS: no diagrams"]; Exit[0]];
heptapodAmps = FCFAConvert[CreateFeynAmp[heptapodIns, PreFactor -> 1], {common}, LoopMomenta -> {{heptapodQ}}, ChangeDimension -> D];
heptapodAmps = heptapodSums[heptapodAmps /. Pair[Momentum[Polarization[___], ___], ___] :> 1];
Print["NUMERICAL_RESULT[diagrams]: ", Length[heptapodAmps]];
{conserve}
{zero}
{amputate}
heptapodProps = Map[Length[Cases[#, PropagatorDenominator[x_, ___] /; !FreeQ[x, heptapodQ], Infinity]] &, heptapodAmps];
Print["SYMBOLIC_RESULT[propagators]: ", ToString[heptapodProps, InputForm]];
(* the masses on each diagram's loop: which particles it holds *)
Print["SYMBOLIC_RESULT[loop_masses]: ", ToString[heptapodClean[FCE[Map[Cases[#, PropagatorDenominator[x_, m_] /;
    !FreeQ[x, heptapodQ] :> m, Infinity] &, heptapodAmps]]], InputForm]];
(* NDR is ambiguous only for a closed trace with an ODD number of gamma5 and
   four or more other gammas: an even number anticommutes away. Chiral
   projectors are written out (P_R,L = (1 +- gamma5)/2) and each term is
   counted on its own. BMHV is consistent: nothing is counted there. *)
heptapodOddG5[t_] := Module[{{heptapodE, heptapodTs}},
  heptapodE = Expand[DotSimplify[t /. {{DiracGamma[6] -> (1 + DiracGamma[5])/2, DiracGamma[7] -> (1 - DiracGamma[5])/2}}]];
  heptapodTs = If[Head[heptapodE] === Plus, List @@ heptapodE, {{heptapodE}}];
  AnyTrue[heptapodTs, OddQ[Count[#, DiracGamma[5], Infinity]] &&
    Length[Cases[#, DiracGamma[LorentzIndex[__] | Momentum[__], ___], Infinity]] >= 4 &]];
heptapodG5 = If["{spec.gamma5}" === "BMHV", {{0}},
  Map[Length[Cases[# /. DiracTrace[t_] :> heptapodTr[t], heptapodTr[t_] /; heptapodOddG5[t], Infinity]] &, heptapodAmps]];
Print["NUMERICAL_RESULT[gamma5_traces]: ", Total[heptapodG5]];
heptapodRed = Map[TID[{simplify}[#], heptapodQ, {tidopts}] &, heptapodAmps];
heptapodRed = Map[DiracSimplify[SUNSimplify[heptapodColourOut[Contract[#]]]] &, heptapodRed];
(* Propagators outside the loop (the heptapodTree-level s-, t-, u-channel lines of
   reducible diagrams) carry no heptapodQ: written out as 1/(p^2 - m^2) in the
   invariants. Only a denominator with heptapodQ left over is an unreduced integral. *)
heptapodRed = heptapodRed /. FeynAmpDenominator[x__] /; FreeQ[{{x}}, heptapodQ] :>
    Times @@ Map[1/(ExpandScalarProduct[Pair[#[[1]], #[[1]]]] - #[[2]]^2) &, {{x}}];
If[!FreeQ[heptapodRed, FeynAmpDenominator], Print["STATUS: reduction incomplete"]; Exit[1]];
heptapodRed = heptapodRed / (16 I Pi^4);
heptapodR = Total[heptapodRed];
heptapodTree = 0;
heptapodEmit[heptapodR, "amp"];
{tree_code}
Put[{{heptapodAmps, heptapodR, heptapodTree, heptapodRed}}, "{save}"];
Print["STATUS: complete"];
'''


# ── running and reading ──────────────────────────────────────────────────

@dataclass
class StructuredResult:
    structures: List[str]              # FeynCalc text of each structure
    coefficients: List[str]            # Mathematica text of each coefficient
    pvexpr: Optional[PVExpr] = None


def run_wl(code: str, workdir: str, name: str, wolframscript: Optional[str], timeout: int):
    from tools.wolfram.wolfram_runner import WolframRunner
    os.makedirs(workdir, exist_ok=True)
    script = os.path.join(workdir, f"{name}.wl")
    Path(script).write_text(code)
    if wolframscript is None:
        from config_resolve import resolve_path
        wolframscript = resolve_path("wolframscript_path")
    res = WolframRunner(wolframscript, timeout_sec=timeout).run_script(script, working_dir=workdir)
    return script, res


def mathematica_errors(text: str, limit: int = 2000) -> str:
    msgs = [ln.strip() for ln in text.splitlines() if re.match(r"\s*[\w`$]+::\w+:", ln)]
    out = "\n".join(dict.fromkeys(msgs)) if msgs else text.strip()[-limit:]
    return out[:limit]


def read_structured(parsed: Dict[str, Dict[str, str]], tag: str) -> StructuredResult:
    sym, num = parsed.get("symbolic", {}), parsed.get("numerical", {})
    n = int(num.get(f"{tag}_nstruct", 0) or 0)
    structs = [sym[f"{tag}_struct{k}"] for k in range(1, n + 1)]
    coefs = [sym[f"{tag}_coef{k}"] for k in range(1, n + 1)]
    return StructuredResult(structs, coefs)


def to_pvexpr(sr: StructuredResult, meta: Optional[dict] = None) -> PVExpr:
    """sum_k struct_k * coef_k as a pvexpr; struct_k are symbols."""
    total = sp.Integer(0)
    table = {}
    for k, (s, c) in enumerate(zip(sr.structures, sr.coefficients), 1):
        sym = sp.Symbol(f"struct{k}") if s.strip() != "1" else sp.Integer(1)
        if s.strip() != "1":
            table[f"struct{k}"] = s
        try:
            total += sym * from_mathematica(c)
        except PVExprError as exc:
            raise AmplitudeError(f"cannot read coefficient {k}: {exc}") from None
    m = dict(meta or {})
    m["structures"] = table
    return PVExpr.from_sympy(total, meta=m)


# ── structures in P_L / P_R notation ─────────────────────────────────────

#: What the readable structures mean; given with every readable structure.
NOTATION = ("P_L = (1 - gamma5)/2 is FeynCalc's GA[7] and P_R = (1 + gamma5)/2 its GA[6]: projectors "
            "(GA[7].GA[7] = GA[7]), not 1 -+ gamma5. ubar(k)/u(p) are particles, vbar(p)/v(k) antiparticles; "
            "delta(c1,c3) ties leg 1's and leg 3's colour, T^g3_(c2,c1) is (T^a)_{c2 c1} with a = leg 3's "
            "gluon index; a repeated Lorentz index is summed. A coefficient multiplies the structure exactly as displayed")

_SPINOR = re.compile(r"Spinor\[(-?)Momentum\[(\w+)(?:,\s*D)?\],\s*[^,\[\]]+(?:\[[^\]]*\])?,\s*1\]")
_GAMMA = {"5": "gamma5", "6": "P_R", "7": "P_L"}


def _readable_chain(chain: str) -> Optional[str]:
    parts = [p.strip() for p in chain.split(" . ")]
    if len(parts) < 2:
        return None
    first, last = _SPINOR.fullmatch(parts[0]), _SPINOR.fullmatch(parts[-1])
    if not (first and last):
        return None
    words = [("vbar" if first.group(1) else "ubar") + f"({first.group(2)})"]
    for g in parts[1:-1]:
        m = re.fullmatch(r"GAD?\[(\w+)\]", g)
        ms = re.fullmatch(r"GSD?\[(\w+)\]", g)
        if m:
            words.append(_GAMMA.get(m.group(1), f"gamma^{m.group(1)}"))
        elif ms:
            words.append(f"slash({ms.group(1)})")
        else:
            return None
    words.append(("v" if last.group(1) else "u") + f"({last.group(2)})")
    return "[" + " ".join(words) + "]"


def readable_structure(text_in: str) -> Optional[str]:
    """A FeynCalc structure (spinor chains, colour, momenta) in P_L/P_R
    notation, or None when it holds something this does not translate."""
    s = text_in
    chain = re.compile(r"Spinor\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\](?:\s*\.\s*[A-Za-z]+\[[^\[\]]*\])*"
                       r"\s*\.\s*Spinor\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]")
    out, pos = [], 0
    for m in chain.finditer(s):
        r = _readable_chain(re.sub(r"\s*\.\s*", " . ", m.group(0)))
        if r is None:
            return None
        out.append(s[pos:m.start()])
        out.append(r)
        pos = m.end()
    out.append(s[pos:])
    s = "".join(out)
    s = re.sub(r"FVD?\[(\w+),\s*(\w+)\]", r"\1^\2", s)
    s = re.sub(r"MTD?\[(\w+),\s*(\w+)\]", r"g^(\1 \2)", s)
    s = re.sub(r"SPD?\[(\w+),\s*(\w+)\]", r"(\1.\2)", s)
    s = re.sub(r"SDF\[Col(\d+),\s*Col(\d+)\]", r"delta(c\1,c\2)", s)
    s = re.sub(r"SD\[Glu(\d+),\s*Glu(\d+)\]", r"delta(g\1,g\2)", s)
    s = re.sub(r"SUNTF\[\{Glu(\d+)\},\s*Col(\d+),\s*Col(\d+)\]", r"T^g\1_(c\2,c\3)", s)
    s = re.sub(r"LCD?\[(\w+),\s*(\w+)\]\[(\w+),\s*(\w+)\]", r"eps^(\1 \2)(\3 \4)", s)
    s = s.replace("*", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if re.search(r"Spinor|GA|GS|Momentum|Pair|SUN|Dirac", s):
        return None
    return s


def readable_structures(structures: Dict[str, str]) -> Dict[str, str]:
    """{struct_k: readable} for those with spinor chains or colour; {} when none."""
    out = {}
    for k, v in (structures or {}).items():
        if "Spinor" not in v and "SUN" not in v and "SDF" not in v:
            continue
        r = readable_structure(v)
        out[k] = r if r is not None else v
    if out:
        out["notation"] = NOTATION
    return out
