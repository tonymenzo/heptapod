"""
# test_independence.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The form bundle stands alone.

The bundle declares no pip dependencies, so it must import on a bare
environment: no sympy, and nothing from the domain bundles that may come to
consume it. Both regress silently the moment someone adds a convenient
import at the top of a module.
"""

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = REPO_ROOT / "tools" / "form"

# Bundles that may consume this one. None may be imported from tools/form/.
FOREIGN_PACKAGES = ("tools.eda", "tools.nda", "tools.wolfram", "tools.feyngraph")


def test_imports_without_sympy():
    code = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def blocked(name, *a, **k):\n"
        "    if name == 'sympy' or name.startswith('sympy.'):\n"
        "        raise ImportError('sympy is blocked for this test')\n"
        "    return real_import(name, *a, **k)\n"
        "builtins.__import__ = blocked\n"
        "import tools.form as f\n"
        "assert f.RunFormScript is not None\n"
    )
    # A subprocess, so a sympy already imported by another test cannot mask it.
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT,
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_no_module_imports_another_domain_bundle():
    pattern = re.compile(
        r"^\s*(?:from|import)\s+(" + "|".join(map(re.escape, FOREIGN_PACKAGES)) + r")\b",
        re.MULTILINE,
    )
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in PKG_DIR.rglob("*.py")
        if "tests" not in p.parts and pattern.search(p.read_text())
    ]
    assert offenders == []
