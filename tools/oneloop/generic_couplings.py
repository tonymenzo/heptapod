"""
# generic_couplings.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
GeneraliseCouplings: a FeynArts model whose couplings are free symbols.

Every vertex among the chosen field classes (default S, V, U: scalars,
vectors, ghosts) keeps its field content and FeynArts' generic Lorentz
structure (Lorentz.gen, or the model's own .gen), and each nonzero tree-level
component of its coupling vector becomes its own symbol,

    C[S[1], -V[3], V[3]] == {{I EL MW/SW, ...}}  ->  {{I gS1bV3V3c1, 0}},

named g + the fields (b for an antifield) + c + the component. The vertex
is i g times the generic structure, so g is the coupling of the canonical
Lagrangian term (symmetry factors of identical fields included). Counterterm
columns are zero. FeynArts adds each non-self-conjugate vertex's conjugate
with the conjugate coupling, so Conjugate[g...] appears there. Vertices with
any other field (fermions, by default) keep the model's couplings.

The model's own values come back as the coupling dictionary, in the names
FeynCalc gives the amplitudes (e, sinW, cosW, mW, mZ, mH, ...): substituting
them in an amplitude of the generalised model gives the amplitude of the
original model. The generalised model is a FeynCalc-ready FeynArts model
directory (<name>_FeynCalc/<name>.mod) for OneLoopAmplitude's model.
"""

import json
import os
import re
from typing import Dict, List, Optional

import sympy as sp

from orchestral.tools.base.field_utils import RuntimeField

from .amplitude import PREAMBLE, AmplitudeError, mathematica_errors, resolve_model, run_wl
from .oneloop_tools import _OneLoopBase
from .pvexpr import PVExprError, from_mathematica

CLASSES = ("S", "V", "U")

#: FeynArts' SM gauge-sector parameters as FeynCalc names them in amplitudes (FCPrepareFAAmp).
FEYNCALC_NAMES = {"EL": "e", "CW": "cosW", "SW": "sinW", "MH": "mH", "MW": "mW", "MZ": "mZ"}


def generalise_script(source_mod: str, generic: Optional[str], out_dir: str, name: str,
                      classes: List[str], families: Optional[List[str]] = None) -> str:
    """The Mathematica program: load the model's couplings, write the
    generalised .mod and the dictionary (JSON)."""
    mod = os.path.join(out_dir, f"{name}_FeynCalc", f"{name}.mod")
    dic = os.path.join(out_dir, f"{name}.couplings.json")
    src = "FileNameJoin[{$FeynArtsDir, \"Models\", \"" + source_mod + ".mod\"}]" \
        if "/" not in source_mod else f'"{source_mod}.mod"'
    cls = ", ".join(classes)
    return PREAMBLE + f'''
heptapodSrc = {src};
If[!FileExistsQ[heptapodSrc], Print["STATUS: no model file ", heptapodSrc]; Exit[1]];
Get[heptapodSrc];
heptapodBase[f_] := If[MatchQ[f, Times[-1, _]], -f, f];
heptapodLabel[f_] := If[MatchQ[f, Times[-1, _]], "b", ""] <> ToString[Head[heptapodBase[f]]] <>
    StringJoin[ToString /@ (List @@ heptapodBase[f])];
heptapodFamily[fs_List] := StringJoin[Sort[ToString[Head[heptapodBase[#]]] & /@ fs]];
heptapodWanted[fs_List] := AllTrue[fs, MemberQ[{{{cls}}}, Head[heptapodBase[#]]] && Length[heptapodBase[#]] == 1 &] &&
  {'True' if not families else 'MemberQ[{' + ', '.join(f'"{"".join(sorted(x))}"' for x in families) + '}, heptapodFamily[fs]]'};
heptapodText[x_] := ToString[x /. {{FCGV[s_String] :> Symbol[s], (h_Symbol)[a_] /; StringEndsQ[SymbolName[h], "GaugeXi"] :>
    Symbol["GaugeXi" <> StringReplace[ToString[a, InputForm], Except[WordCharacter] -> ""]]}}, InputForm];
heptapodDict = {{}};
heptapodNew = Function[r, Module[{{fs = List @@ r[[1]], rows = r[[2]], lab}},
  If[!heptapodWanted[fs] || !ListQ[rows], r,
    lab = StringJoin[heptapodLabel /@ fs];
    Equal[r[[1]], MapIndexed[Function[{{row, k}}, If[Expand[row[[1]]] === 0, 0 row,
      With[{{g = Symbol["g" <> lab <> "c" <> ToString[k[[1]]]]}},
        AppendTo[heptapodDict, <|"symbol" -> ToString[g], "fields" -> (ToString[#, InputForm] & /@ fs),
          "component" -> k[[1]], "value" -> heptapodText[Expand[-I row[[1]]]]|>];
        Prepend[ConstantArray[0, Length[row] - 1], I g]]]], rows]]]]] /@ M$CouplingMatrices;
CreateDirectory["{os.path.dirname(mod)}", CreateIntermediateDirectories -> True];
Export["{mod}", Import[heptapodSrc, "Text"] <>
  "\\n\\n(* heptapod GeneraliseCouplings: the tree-level couplings of the vertices among {cls} are symbols *)\\n" <>
  "M$CouplingMatrices = " <> ToString[heptapodNew, InputForm] <> ";\\n", "Text"];
{'' if not generic else f'CopyFile["{generic}.gen", "{os.path.join(out_dir, f"{name}_FeynCalc", f"{name}.gen")}", OverwriteTarget -> True];'}
Export["{dic}", heptapodDict, "RawJSON"];
Print["NUMERICAL_RESULT[couplings]: ", Length[heptapodDict]];
Print["STATUS: complete"];
'''


def symbol_latex(symbol: str, fields: List[str], component: int, ncomp: int) -> str:
    """g_{S_1 \\bar V_3 V_3}, with ^{(k)} when the vertex has several components."""
    parts = []
    for f in fields:
        m = re.fullmatch(r"(-?)([A-Z])\[(\d+)\]", f.replace(" ", ""))
        if not m:
            return sp.latex(sp.Symbol(symbol))
        bar, h, n = m.groups()
        parts.append((r"\bar " if bar else "") + f"{h}_{{{n}}}")
    sup = f"^{{({component})}}" if ncomp > 1 else ""
    return "g_{" + " ".join(parts) + "}" + sup


def read_dictionary(path: str) -> List[dict]:
    rows = json.loads(open(path).read())
    count: Dict[str, int] = {}
    for r in rows:
        key = ",".join(r["fields"])
        count[key] = count.get(key, 0) + 1
    out = []
    for r in rows:
        try:
            val = from_mathematica(r["value"])
            val = val.subs({sp.Symbol(k): sp.Symbol(v) for k, v in FEYNCALC_NAMES.items()})
        except PVExprError as exc:
            raise AmplitudeError(f"cannot read the value of {r['symbol']}: {exc}") from None
        feyn = val.subs({s: 1 for s in val.free_symbols if s.name.startswith("GaugeXi")})
        out.append({"symbol": r["symbol"], "vertex": "C[" + ", ".join(r["fields"]) + "]",
                    "component": r["component"], "value": str(val), "value_feynman_gauge": str(feyn),
                    "latex": symbol_latex(r["symbol"], r["fields"], r["component"],
                                          count[",".join(r["fields"])])})
    return out


def substitution(couplings: List[dict], feynman_gauge: bool = True) -> Dict[sp.Expr, sp.Expr]:
    """{g: value, conjugate(g): conjugate(value)} from a GeneraliseCouplings
    dictionary: substituted in an amplitude of the generalised model, the
    original model's amplitude."""
    key = "value_feynman_gauge" if feynman_gauge else "value"
    names = set().union(*[set(re.findall(r"[A-Za-z_]\w*", c[key])) for c in couplings]) - {"I"}
    loc = {n: sp.Symbol(n) for n in names}
    out: Dict[sp.Expr, sp.Expr] = {}
    for c in couplings:
        v = sp.sympify(c[key], locals=loc)
        out[sp.Symbol(c["symbol"])] = v
        out[sp.conjugate(sp.Symbol(c["symbol"]))] = sp.conjugate(v)
    return out


class GeneraliseCouplings(_OneLoopBase):
    """
    A FeynArts model with free couplings: every vertex among the chosen field
    classes (default S, V, U) keeps its fields and generic Lorentz
    structure, and each tree-level component of its coupling becomes a
    symbol g<fields>c<k> (b marks an antifield), e.g. gS1bV3V3c1 for
    C[S[1], -V[3], V[3]]. Other vertices keep the model's couplings.

    model: SM, SMQCD, SMNLG, QED, or a WriteFeynArtsModel output.
    Output: {"status", "model" (the directory to give OneLoopAmplitude),
    "couplings": [{"symbol", "vertex", "component", "value",
    "value_feynman_gauge", "latex"}], "files"}. The vertex is i g times the
    generic structure; "value" is the original model's g: substituting the dictionary in an amplitude of the
    generalised model gives the original model's amplitude.
    """

    model: str = RuntimeField(description="SM, SMQCD, SMNLG, QED, or a WriteFeynArtsModel manifest/directory")
    classes: Optional[List[str]] = RuntimeField(default=None, description="Field classes; default S, V, U")
    families: Optional[List[str]] = RuntimeField(default=None, description=(
        "Only these vertex families, e.g. ['SSV', 'SVV', 'UUV']; default every vertex among the classes"))
    name: str = RuntimeField(default="generic", description="Name of the generalised model")
    output_dir: str = RuntimeField(default="oneloop", description="Directory, relative to base_directory")
    timeout: int = RuntimeField(default=600, description="Seconds before Mathematica is stopped")

    def _run(self) -> str:
        err = self._check_name(self.name)
        if err:
            return err
        classes = list(self.classes or CLASSES)
        bad = [c for c in classes if c not in ("S", "V", "U", "F", "T")]
        if bad:
            return self.format_error(error="Invalid Input", reason=f"field classes are S, V, U, F, T: not {bad}")
        try:
            ref = resolve_model(self.model, self.base_directory)
        except AmplitudeError as exc:
            return self.format_error(error="Invalid Input", reason=str(exc))
        generic = ref.generic if ref.generic != "Lorentz" else None
        workdir = self._abs(self.output_dir)
        os.makedirs(workdir, exist_ok=True)
        script, res = run_wl(generalise_script(ref.model, generic, workdir, self.name, classes, self.families), workdir,
                             f"{self.name}_generalise", self.wolframscript_path, self.timeout)
        if res.parsed_results.get("status") != "complete":
            return self.format_error(error="Mathematica Error", reason=(
                f"{res.parsed_results.get('status') or 'no status'}: "
                f"{mathematica_errors(res.stdout + res.stderr)} (script: {script})"))
        dic_path = os.path.join(workdir, f"{self.name}.couplings.json")
        try:
            couplings = read_dictionary(dic_path)
        except (AmplitudeError, OSError, ValueError) as exc:
            return self.format_error(error="Read Error", reason=str(exc))
        if not couplings:
            return self.format_error(error="No Couplings", reason=(
                f"no vertex of {ref.model} has only fields of the classes {classes}"))
        out_json = os.path.join(workdir, f"{self.name}.generic.json")
        result = {"status": "ok", "model": os.path.join(workdir, f"{self.name}_FeynCalc"),
                  "source_model": self.model, "classes": classes, "couplings": couplings,
                  "files": {"mod": os.path.join(workdir, f"{self.name}_FeynCalc", f"{self.name}.mod"),
                            "dictionary": out_json, "script": script}}
        with open(out_json, "w") as fh:
            json.dump(result, fh, indent=1)
        return json.dumps(result, indent=2)
