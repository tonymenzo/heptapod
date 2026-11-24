"""
# write_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
WriteMartinModel — MaRTIn model files from a UFO model.
"""

import json
import os
from typing import Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.ufoform.amplitude_tools import _resolve_model
from tools.ufoform.model import Model, ModelError

from .from_ufo import MartinExportError, martin_model
from .lint import lint_files, summarise


class WriteMartinModel(BaseTool):
    """
    Write a MaRTIn model -- QGRAF propagator and vertex files and the FORM
    model file -- from a UFO model, and lint the result.

    Every vertex gets an explicit Feynman rule taken from the UFO, so the
    positional lists that make hand-written MaRTIn models fragile (FF and
    VERTICES, the generic-class coupling lists) agree by construction.
    The model is in Feynman gauge with the UFO's ghosts; MaRTIn's GAUGE*
    variables have no effect on it.

    Checked: MadGraph's sm written this way gives MaRTIn results identical,
    term by term, to MaRTIn's own hand-written SM for the one-loop top,
    W and Higgs self-energies (UV poles and finite parts).

    In a problem file use  model = '<qgraf_name>.prop.lag'; model =
    '<qgraf_name>.vrtx.lag';  and  #define MODEL1 "<name>". Field names
    are the UFO names with ~ + - spelled bar p m and an f in front
    (t~ -> ftbar, W+ -> fWp); the output lists them. Run MaRTIn with
    -f <models_dir>/form -q <models_dir>/qgraf.

    Refused, with the reason: Majorana fermions, fermion-number violation,
    spin above 1, colour beyond triplets and octets. With drop_unsupported,
    vertices that violate fermion number or carry more than two fermions
    are left out instead and listed in notes as DROPPED -- only for
    calculations whose diagrams cannot contain them (a leptoquark's
    Yukawa vertex does not enter its gluon self-energy).

    Output: {"status": "ok", "files": {...}, "fields": {...}, "symbols":
    {...}, "masses": {...}, "lint": {"errors": n, "warnings": n,
    "findings": [...]}, "notes": [...]}.
    """

    model: str = RuntimeField(
        description="UFO model: a directory path, or a name in MadGraph's models/ such as 'sm'")
    name: str = RuntimeField(
        description="MaRTIn model name: model_<name>, MODEL1 in a problem file. "
                    "Alphanumeric, not 'SM' (MaRTIn's own)")
    qgraf_name: Optional[str] = RuntimeField(
        default=None, description="QGRAF file stem; default: name in lower case")
    restriction: Optional[str] = RuntimeField(
        default="default",
        description="MadGraph-style restriction: 'default' (restrict_default.dat when present), "
                    "another name, a card path, or null for the full model")
    drop_unsupported: bool = RuntimeField(
        default=False,
        description="Leave out fermion-number-violating and multi-fermion vertices instead of refusing")
    models_dir: str = RuntimeField(
        default="martin_models",
        description="Output directory, relative to base_directory; files go to its qgraf/ and form/")

    base_directory: str = StateField(description="Working directory")
    mg5_path: Optional[str] = StateField(
        default=None, description="MadGraph install, used only to resolve model names like 'sm'")

    def _run(self) -> str:
        try:
            ufo = _resolve_model(self.model, self.base_directory, self.mg5_path)
            model = Model(ufo, gauge="feynman", restriction=self.restriction, ghosts=True)
            out = martin_model(model, self.name, self.qgraf_name, self.drop_unsupported)
        except (ModelError, MartinExportError) as exc:
            return self.format_error(error="Model Error", reason=str(exc))

        root = self.models_dir
        if not os.path.isabs(root):
            root = os.path.join(self.base_directory, root)
        paths = out.write(root)
        findings = lint_files([paths["prop"], paths["vrtx"]], [paths["form"]])
        errors, warnings = summarise(findings)
        return json.dumps({
            "status": "ok",
            "files": paths,
            "martin_options": f"-f {os.path.join(root, 'form')} -q {os.path.join(root, 'qgraf')}",
            "fields": out.fields,
            "symbols": out.symbols,
            "masses": out.masses,
            "lint": {"errors": errors, "warnings": warnings,
                     "findings": [f.as_dict() for f in findings]},
            "notes": model.notes + out.notes,
        }, indent=2)
