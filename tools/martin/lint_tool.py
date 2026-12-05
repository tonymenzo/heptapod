"""
# lint_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
LintMartinModel — static checks of a MaRTIn model's QGRAF and FORM files.
"""

import json
import os
from typing import List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from .lint import lint_files, summarise


class LintMartinModel(BaseTool):
    """
    Check a MaRTIn model (QGRAF propagator/vertex files plus FORM model file)
    for the mistakes MaRTIn itself does not report.

    MaRTIn pairs several lists in its FORM model file by POSITION -- FF with
    VERTICES, VVACOUPV with VVACOUPL/VVACOUPR, each generic vertex class
    with its couplings -- and a misaligned pair silently substitutes the
    wrong Feynman rule. This tool checks those correspondences and the rest
    of the model's consistency without running anything:

      - every fold MaRTIn #includes is present; fields, masses, pfunct and
        vfunct, vertex and coupling symbols are declared
      - every propagator and vertex has a substitution rule
      - fermion vertices list antifermion then fermion, and are all in FF
      - FF/VERTICES and each generic class's lists have equal lengths
      - ALIGNMENT: a symbol in a vector-coupling list is paired with a
        vertex whose third leg is a vector, a scalar-coupling symbol with a
        scalar; generic bosonic classes get legs of the right spins in the
        right order (SVV scalar first, VVSS vectors first, ...)
      - AMASSES orders every mass
      - every field has an external-leg rule (warning only)

    Not detectable statically: two vertices of the same kind swapped (two
    photon couplings, say), or a wrong coupling value. Use a physics check
    for those.

    Give the files directly, or a models directory in MaRTIn's layout
    (models/qgraf/<qmodel>.prop.lag, .vrtx.lag; models/form/model_<NAME>).
    Several models loaded together can be checked together.

    Output: {"status": "ok", "errors": n, "warnings": n, "findings": [...]},
    each finding with severity, check, message, file and line.
    """

    qgraf_files: Optional[List[str]] = RuntimeField(
        default=None, description="QGRAF model files (propagators and vertices), relative to base_directory")
    form_files: Optional[List[str]] = RuntimeField(
        default=None, description="FORM model files (model_NAME), relative to base_directory")
    models_dir: Optional[str] = RuntimeField(
        default=None, description="A MaRTIn models/ directory, used with qgraf_model and form_model")
    qgraf_model: Optional[str] = RuntimeField(
        default=None, description="QGRAF model name: models/qgraf/<name>.prop.lag and .vrtx.lag")
    form_model: Optional[str] = RuntimeField(
        default=None, description="FORM model name: models/form/model_<name>")

    base_directory: str = StateField(description="Working directory")

    def _resolve(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_directory, path)

    def _run(self) -> str:
        qgraf = [self._resolve(p) for p in (self.qgraf_files or [])]
        form = [self._resolve(p) for p in (self.form_files or [])]
        if self.models_dir:
            root = self._resolve(self.models_dir)
            if self.qgraf_model:
                qgraf += [os.path.join(root, "qgraf", f"{self.qgraf_model}.prop.lag"),
                          os.path.join(root, "qgraf", f"{self.qgraf_model}.vrtx.lag")]
            if self.form_model:
                form.append(os.path.join(root, "form", f"model_{self.form_model}"))
        if not qgraf or not form:
            return self.format_error(
                error="Missing Parameter",
                reason="Give qgraf_files and form_files, or models_dir with qgraf_model and form_model")
        missing = [p for p in qgraf + form if not os.path.isfile(p)]
        if missing:
            return self.format_error(error="File Not Found", reason=", ".join(missing))

        findings = lint_files(qgraf, form)
        errors, warnings = summarise(findings)
        return json.dumps({
            "status": "ok",
            "errors": errors,
            "warnings": warnings,
            "clean": errors == 0,
            "findings": [f.as_dict() for f in findings],
            "not_checked": "two same-kind vertices swapped, coupling values -- use a physics check",
        }, indent=2)
