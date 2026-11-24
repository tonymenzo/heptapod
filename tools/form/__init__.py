"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Generic FORM execution.

Runs FORM programs (https://github.com/form-dev/form) through a ``form`` or
multithreaded ``tform`` subprocess. This package is domain-neutral on
purpose: it assumes nothing about what a program computes and has no
dependency on any other tool bundle.

Tools:
    RunFormScript       — execute FORM code or a .frm file
    RunFormScriptBatch  — execute several .frm files concurrently

Library:
    FormRunner          — the subprocess manager behind both tools
    FormResult          — the result record it returns
    resolve_form        — locate a usable form executable

Structured results are opt-in. A program that writes

    #write "SYMBOLIC_RESULT[name]: %E", name
    #write "NUMERICAL_RESULT[name]: %E", name
    #write "STATUS: complete"

gets those values parsed into the tool's JSON response and written to a
`<program>_results.json` sidecar, with FORM's line wrapping undone. A program
that writes nothing recognisable still gets its raw stdout back.

Requires only the standard library and the toolkit's BaseTool.
"""

from .form_runner import FormRunner, FormResult, resolve_form
from .run_form_tool import RunFormScript, RunFormScriptBatch

__all__ = [
    "RunFormScript",
    "RunFormScriptBatch",
    "FormRunner",
    "FormResult",
    "resolve_form",
]
