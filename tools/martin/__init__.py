"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tools for MaRTIn (https://gitlab.com/manstam/martin), the QGRAF + FORM
package for amplitudes up to two loops.

Tools:
    LintMartinModel   — consistency checks of a model's QGRAF and FORM files
    WriteMartinModel  — a MaRTIn model written from a UFO model, and linted
    RunMartin         — MaRTIn run on a problem; failures reported as such
    CompareMartinResults — two results compared exactly, after mapping names
    DecomposeMartinResult — a result in a basis of tree structures, in 4 dimensions
    RenormaliseMartin — MS-bar counterterms, beta functions and operator mixing

Library:
    model_files       — reading QGRAF model files and FORM model folds
    lint              — the checks
    from_ufo          — UFO -> MaRTIn model files
    four_fermion      — four-fermion vertices as bilinears joined by contact lines
    run               — problem files, running martin.py, reading results
    compare           — exact comparison of saved results in FORM
    project           — projection of results onto structures, in 4 dimensions
    renormalise       — counterterms and one-loop running from UV poles
"""

from .from_ufo import MartinExportError, MartinModel, martin_model
from .lint import Finding, lint_files
from .lint_tool import LintMartinModel
from .renormalise_tool import DecomposeMartinResult, RenormaliseMartin
from .run_tool import CompareMartinResults, RunMartin
from .write_tool import WriteMartinModel

__all__ = ["CompareMartinResults", "DecomposeMartinResult", "Finding", "LintMartinModel",
           "MartinExportError", "MartinModel", "RenormaliseMartin", "RunMartin",
           "WriteMartinModel", "lint_files", "martin_model"]
