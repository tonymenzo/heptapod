"""
# conftest.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Fixtures for the QGRAF and diagram tests: a UFO from the repository (the S1
leptoquark on the Standard Model), so the model and layout tests need no
external program; QGRAF, MadGraph and LaTeX, each skipped where absent.
"""

import os
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LQ_UFO = REPO_ROOT / "tools" / "mg5" / "test_files" / "models" / "S1_LQ_RR_UFO"


@pytest.fixture(scope="session")
def lq_model():
    from tools.qgraf import model
    return model.load(str(LQ_UFO))


@pytest.fixture(scope="session")
def qgraf_bin():
    from config_resolve import resolve_path
    path = resolve_path("qgraf_path") or shutil.which("qgraf")
    if not path or not os.access(path, os.X_OK):
        pytest.skip("QGRAF not configured (qgraf_path)")
    return path


@pytest.fixture(scope="session")
def mg5_dir():
    from config_resolve import resolve_path
    path = resolve_path("mg5_path")
    if not path or not os.path.isfile(os.path.join(path, "bin", "mg5_aMC")):
        pytest.skip("MadGraph not configured (mg5_path)")
    return path


@pytest.fixture(scope="session")
def latex():
    from tools.diagrams import tikz
    if not tikz.engine() or not shutil.which("pdftocairo"):
        pytest.skip("no LaTeX or no poppler")
    probe = subprocess_ok(["kpsewhich", "tikz-feynman.sty"])
    if not probe:
        pytest.skip("tikz-feynman is not installed")
    return tikz.engine()


def subprocess_ok(cmd) -> bool:
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip() != ""
    except (OSError, subprocess.TimeoutExpired):
        return False
