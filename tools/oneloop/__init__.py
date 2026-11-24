"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

One-loop amplitudes: from a FeynArts model to checked closed forms and numbers.

Tools:
    OneLoopAmplitude       FeynArts diagrams -> FeynCalc -> PV functions (pvexpr)
    GeneraliseCouplings    a FeynArts model whose bosonic couplings are free symbols,
                           with the dictionary that gives back the model
    ProjectFormFactors     presets: S -> gamma gamma, dipole, self-energy, four-fermion
    EvaluateOneLoop        closed form (Package-X) or numbers (LoopTools)
    CheckOneLoop           UV finiteness, Ward identity, analytic vs numeric, mu
    VerifyResult           a hand-derived result against the toolkit's own calculation
    ExportExpression       LaTeX, Python, Fortran, Mathematica
    ComputeLoopIntegral    one integral in closed form (packagex bundle)
    EvaluateLoopIntegrals  — PV integrals (A0 ... D3333) from LoopTools, with
                             their eps^0, eps^-1 and eps^-2 parts
    EvaluateOneLoopNumeric — a pvexpr result at parameter points, with
                             mu, lambda and UV-pole checks

Library:
    pvexpr        — the interchange format: PV functions times coefficients,
                    conventions, exact UV poles, Feynman-parameter numerics,
                    Mathematica and FeynCalc translators
    looptools     — the LoopTools driver as a subprocess, and stability checks
    amplitude     — the FeynArts/FeynCalc program, structures, pvexpr conversion
    projections   — form-factor projectors
    analytic      — a pvexpr through Package-X's LoopRefine
    checks        — the Ward-identity program
    export        — printers
    looptools_driver.c — the driver (scripts/build_looptools_driver.sh)
"""

from .pvexpr import CONVENTIONS, FORMAT, FUNCTIONS, PVEvalError, PVExpr, PVExprError, PVTerm
from .looptools_tools import EvaluateLoopIntegrals, EvaluateOneLoopNumeric

__all__ = ["CONVENTIONS", "FORMAT", "FUNCTIONS", "EvaluateLoopIntegrals",
           "EvaluateOneLoopNumeric", "PVEvalError", "PVExpr", "PVExprError", "PVTerm"]

from .packagex_tools import ComputeLoopIntegral  # noqa: E402

__all__ += ["ComputeLoopIntegral"]
from .oneloop_tools import (CheckOneLoop, EvaluateOneLoop, ExportExpression,  # noqa: E402
                            OneLoopAmplitude, ProjectFormFactors)

__all__ += ["CheckOneLoop", "EvaluateOneLoop", "ExportExpression", "OneLoopAmplitude", "ProjectFormFactors"]
from .compare_martin import CompareWithMartin  # noqa: E402

__all__ += ["CompareWithMartin"]
from .oblique import ObliqueParameters  # noqa: E402

__all__ += ["ObliqueParameters"]
from .generic_couplings import GeneraliseCouplings  # noqa: E402

__all__ += ["GeneraliseCouplings"]
from .verify import VerifyResult  # noqa: E402

__all__ += ["VerifyResult"]
