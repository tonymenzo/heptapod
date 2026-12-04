"""
# color_factor_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
ComputeColorFactor — exact SU(N) color factors via FORM.
"""

import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.form import FormRunner
from tools.logging.findings import append_finding

from .color import ColorSyntaxError, build_program, parse_structure, rename_result

_RATIONAL = re.compile(r"^[+-]?\d+(/\d+)?$")


def _exact(value: str) -> Optional[Fraction]:
    """A FORM rational ("- 2/3") as a Fraction, or None if it is not one."""
    text = value.replace(" ", "")
    return Fraction(text) if _RATIONAL.match(text) else None


class ComputeColorFactor(BaseTool):
    """
    Exact SU(N) color factor of a color structure, or of a color-summed
    product of two, computed with FORM. Use it for the color part of a
    squared amplitude or an interference term, or to simplify a color
    structure with open indices.

    Write the structure with these functions (repeated index = summed):
        T(a,i,j)        generator (T^a)_ij   a adjoint; i, j fundamental
        f(a,b,c)        structure constant f^abc
        d(a,b,c)        symmetric invariant d^abc
        delta(i,j)      fundamental delta
        delta_adj(a,b)  adjoint delta
    combined with + - * /, parentheses, integers, I and NC. Index names
    are free-form; the position fixes the representation.

    Examples:
        q qbar -> g g, t-channel squared:  color_structure "T(a,i,k)*T(b,k,j)"
        its interference with the u-channel:
            color_structure "T(a,i,k)*T(b,k,j)",
            interfere_with  "T(b,i,k)*T(a,k,j)"
        the s-channel (three-gluon) structure:  "I*f(a,b,c)*T(c,i,j)"
        a Casimir with open indices: "T(a,i,k)*T(a,k,j)", square=false

    With square=true (default) the result is the sum over ALL color indices
    of C1 * conj(C2), where C2 is interfere_with or C1 itself; both must
    carry the same free indices, which are the external legs' colors. No
    averaging over initial-state colors is applied: divide by NC per
    incoming quark and NC^2-1 per incoming gluon yourself.

    Conventions: Tr(T^a T^b) = TF delta^ab with TF = 1/2 unless `tf` says
    otherwise; [T^a,T^b] = i f^abc T^c; d^abc = Tr({T^a,T^b} T^c) / TF.

    Inputs (runtime):
        color_structure: the color structure C1
        interfere_with: optional C2 for an interference term
        square: sum C1 conj(C2) over colors (true) or simplify C1 (false)
        nc: NC for the numeric value (default 3; null for symbolic only)
        tf: generator normalisation, a rational or "TF" (default "1/2")

    Output (JSON):
        {
          "status": "ok",
          "color_factor": "1/4*NC^(-1) - 1/4*NC",   # Mathematica syntax
          "numeric": {"nc": 3, "exact": "-2/3", "value": -0.6667},
          "free_indices": {...},                   # open results only
          "conventions": "...",
          "script_path": "...frm", "results_path": "..._results.json"
        }
    """

    color_structure: str = RuntimeField(
        description="Color structure, e.g. 'T(a,i,k)*T(b,k,j)' or 'I*f(a,b,c)*T(c,i,j)'. "
                    "Functions: T(adj,fund,fund), f(adj,adj,adj), d(adj,adj,adj), "
                    "delta(fund,fund), delta_adj(adj,adj)."
    )
    interfere_with: Optional[str] = RuntimeField(
        default=None,
        description="Second structure C2 for the interference sum C1*conj(C2). "
                    "Omit for |C1|^2. Must have the same free indices as C1."
    )
    square: bool = RuntimeField(
        default=True,
        description="true: sum C1*conj(C2) over all colors. false: simplify C1 alone, keeping free indices."
    )
    nc: Optional[int] = RuntimeField(
        default=3,
        description="Number of colors for the numeric value; null for the symbolic result only"
    )
    tf: str = RuntimeField(
        default="1/2",
        description="Generator normalisation Tr(T^a T^b) = TF delta^ab: a rational like '1/2' or '1', or 'TF' to keep it symbolic"
    )
    script_name: Optional[str] = RuntimeField(
        default=None,
        description="Name for the saved .frm program (without extension)"
    )

    base_directory: str = StateField(
        description="Working directory for program output"
    )
    form_path: Optional[str] = StateField(
        default=None,
        description="Path to the form executable, or the directory holding it"
    )

    def _run(self) -> str:
        tf = (self.tf or "1/2").strip()
        if tf != "TF" and not _RATIONAL.match(tf.replace(" ", "")):
            return self.format_error(
                error="Invalid Parameter",
                reason=f"tf must be a rational such as '1/2' or '1', or 'TF'; got {self.tf!r}",
            )
        if self.nc is not None and self.nc < 2:
            return self.format_error(
                error="Invalid Parameter",
                reason=f"nc must be at least 2 for SU(N); got {self.nc}",
            )

        try:
            c1 = parse_structure(self.color_structure)
            c2 = parse_structure(self.interfere_with) if self.interfere_with else None
            program = build_program(c1, c2, square=self.square, tf=tf, nc=self.nc)
        except ColorSyntaxError as e:
            return self.format_error(
                error="Invalid Color Structure",
                reason=str(e),
                suggestion="Example: 'T(a,i,k)*T(b,k,j)' -- T(adjoint,fundamental,fundamental), "
                           "repeated indices summed.",
            )

        save_path = None
        if self.script_name:
            name = self.script_name if self.script_name.endswith(".frm") else self.script_name + ".frm"
            save_path = str(Path(self.base_directory) / "scripts" / name)

        result = FormRunner(form_path=self.form_path).run_code(
            program.code, save_path=save_path, working_dir=self.base_directory,
        )
        if not result.success:
            hint = result.errors[0]["message"] if result.errors else (result.stderr or result.stdout)
            return self.format_error(
                error="FORM Error",
                reason=hint.strip(),
                context=f"Generated program: {result.script_path}",
            )

        symbolic = result.parsed_results.get("symbolic", {})
        if "color_factor" not in symbolic:
            return self.format_error(
                error="FORM Error",
                reason="FORM ran but wrote no color_factor result",
                context=f"Generated program: {result.script_path}\n{result.stdout[-2000:]}",
            )

        output = {
            "status": "ok",
            "color_factor": rename_result(symbolic["color_factor"], program),
        }
        warnings = []

        if program.numeric and "color_factor_numeric" in symbolic:
            raw = symbolic["color_factor_numeric"]
            exact = _exact(raw)
            if exact is not None:
                output["numeric"] = {
                    "nc": self.nc,
                    "exact": str(exact),
                    "value": float(exact),
                }
                if self.square and not self.interfere_with and exact < 0:
                    warnings.append(
                        f"A color-summed |C|^2 must be non-negative, got {exact}; "
                        f"check the structure for a sign or index error"
                    )
            else:
                # Complex, e.g. an interference of structures with relative
                # phase I. Reported as written.
                output["numeric"] = {"nc": self.nc, "exact": raw.replace(" ", "")}
                if self.square and not self.interfere_with:
                    warnings.append(
                        f"A color-summed |C|^2 must be real, got {raw}; "
                        f"check the structure for a stray I"
                    )

        if program.free:
            output["free_indices"] = program.free
        output["conventions"] = (
            f"Tr(T^a T^b) = {tf} delta^ab; [T^a,T^b] = I f^abc T^c; "
            f"d^abc = Tr({{T^a,T^b}} T^c)/TF; "
            + ("sum over all color indices of C1*conj(C2), no initial-state averaging"
               if self.square else "C1 reduced, free indices open")
        )
        if warnings:
            output["warnings"] = warnings
        output["script_path"] = result.script_path
        if result.results_path:
            output["results_path"] = result.results_path

        try:
            append_finding(self.base_directory, "FORM: color factor", [
                f"C1: {self.color_structure}",
                *([f"C2: {self.interfere_with}"] if self.interfere_with else []),
                f"Result: {output['color_factor']}",
                *([f"At NC={self.nc}: {output['numeric']['exact']}"] if "numeric" in output else []),
            ])
        except Exception:
            pass

        return json.dumps(output, indent=2)
