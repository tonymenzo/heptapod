"""
# dirac_trace_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
ComputeDiracTrace — exact Dirac traces via FORM.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.form import FormRunner
from tools.logging.findings import append_finding

from .dirac import DiracSyntaxError, build_program, rename_result


class ComputeDiracTrace(BaseTool):
    """
    Exact product of Dirac traces, contracted, computed with FORM. Use it
    for the spin-summed |M|^2 of a fermion process once the spin sums are
    written in: each closed fermion line becomes one trace.

    Write each spin line as a product of
        gamma(mu)     gamma^mu
        slash(p)      p-slash; slash(p1 - p2), slash(2*k) also work
        g5, PL, PR    gamma_5, (1-gamma_5)/2, (1+gamma_5)/2
    and scalars (numbers, symbols such as m or g, I). A spin sum is a
    parenthesised factor: (slash(p) + m) for u ubar, (slash(p) - m) for
    v vbar. Lorentz indices repeated across the whole input are contracted.

    Example, e+ e- -> mu+ mu- through a photon, massless:
        spin_lines: ["slash(p2)*gamma(mu)*slash(p1)*gamma(nu)",
                     "slash(k1)*gamma(mu)*slash(k2)*gamma(nu)"]
        -> 32*SP[k1,p1]*SP[k2,p2] + 32*SP[k1,p2]*SP[k2,p1]

    factor (optional) multiplies the traces with non-Dirac Lorentz objects:
    metric(mu,nu), dot(p,q), p(mu) for a component, eps(a,b,c,d). Use it
    for a polarisation sum, e.g. "-metric(mu,nu) + k(mu)*k(nu)/MV^2".

    substitutions (optional) apply kinematics after contraction, keyed by a
    dot product or a symbol: {"p1.p1": "0", "p1.p2": "s/2"}.

    dimension: "4" (default; gamma_5 allowed) or "D" (tracen in D
    dimensions; gamma_5, PL, PR and eps are refused there, because they
    need a scheme choice this tool does not make).

    Output names follow FeynCalc: SP[p,q] = p.q, FV[p,mu] = p^mu,
    MT[mu,nu] = g^{mu nu}, Eps[...] = FORM's Levi-Civita, fixed by
    Tr(g5 g^a g^b g^c g^d) = 4 Eps[a,b,c,d] and Eps.Eps = +24 (so Eps is
    i times a Minkowski epsilon; products of two Eps are convention-free).
    Tr(1) = 4. No averaging or coupling factors are added.

    Output (JSON):
        {"status": "ok", "trace": "<Mathematica syntax>",
         "free_indices": [...], "dimension": "4", "conventions": "...",
         "script_path": "...frm", "results_path": "..._results.json"}
    """

    spin_lines: List[str] = RuntimeField(
        description="One string per closed fermion line, e.g. "
                    "'(slash(p2)-m)*gamma(mu)*(slash(p1)+m)*gamma(nu)'. Each is traced."
    )
    factor: Optional[str] = RuntimeField(
        default=None,
        description="Optional non-Dirac factor multiplying the traces: metric(mu,nu), "
                    "dot(p,q), p(mu), eps(a,b,c,d) and scalars"
    )
    substitutions: Optional[Dict[str, str]] = RuntimeField(
        default=None,
        description="Kinematics applied after contraction, keyed by dot product or symbol, "
                    "e.g. {'p1.p1': 'm^2', 'p1.p2': 's/2 - m^2'}"
    )
    dimension: str = RuntimeField(
        default="4",
        description="'4' (trace4, gamma_5 allowed) or 'D' (tracen in D dimensions, no gamma_5)"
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
        try:
            program = build_program(
                self.spin_lines,
                factor=self.factor,
                dimension=self.dimension,
                substitutions=self.substitutions,
            )
        except DiracSyntaxError as e:
            return self.format_error(
                error="Invalid Spin Line",
                reason=str(e),
                suggestion="Example spin line: '(slash(p2)-m)*gamma(mu)*(slash(p1)+m)*gamma(nu)'",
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

        raw = result.parsed_results.get("symbolic", {}).get("trace")
        if raw is None:
            return self.format_error(
                error="FORM Error",
                reason="FORM ran but wrote no trace result",
                context=f"Generated program: {result.script_path}\n{result.stdout[-2000:]}",
            )

        output = {
            "status": "ok",
            "trace": rename_result(raw),
            "free_indices": program.free_indices,
            "dimension": program.dimension,
            "conventions": (
                "SP[p,q]=p.q, FV[p,mu]=p^mu, MT[mu,nu]=g^{mu nu}; Tr(1)=4; "
                "Tr(g5 g^a g^b g^c g^d) = 4 Eps[a,b,c,d], Eps.Eps = +24; "
                + ("trace4 (4 dimensions)" if program.dimension == "4"
                   else "tracen in D dimensions, MT[mu,mu] = D")
            ),
        }
        warnings = [f"FORM: {w['message']}" for w in result.warnings]
        if raw.strip() == "0":
            warnings.append(
                "The trace vanishes identically. That is right for an odd number "
                "of gamma matrices or opposite chiral projectors on one line; "
                "otherwise check the spin sums' signs and the projectors."
            )
        if warnings:
            output["warnings"] = warnings
        output["script_path"] = result.script_path
        if result.results_path:
            output["results_path"] = result.results_path

        try:
            append_finding(self.base_directory, "FORM: Dirac trace", [
                *(f"Line {n}: {line}" for n, line in enumerate(self.spin_lines, 1)),
                *([f"Factor: {self.factor}"] if self.factor else []),
                f"Result: {output['trace']}",
            ])
        except Exception:
            pass

        return json.dumps(output, indent=2)
