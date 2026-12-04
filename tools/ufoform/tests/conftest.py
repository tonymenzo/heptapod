"""
# conftest.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Shared fixtures for the ufoform tests.

The physics tests run against MadGraph's own Standard Model UFO, found
through the configured mg5_path ($MG5_PATH, config.py or toolbase), and
skip when it is not there.
"""

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def form_available():
    from tools.form import FormRunner
    ok, msg = FormRunner().check_available()
    if not ok:
        pytest.skip(f"FORM unavailable: {msg}")
    return msg


@pytest.fixture(scope="session")
def mg5_dir():
    from config_resolve import resolve_path
    path = resolve_path("mg5_path")
    if not path or not os.path.isfile(os.path.join(path, "bin", "mg5_aMC")):
        pytest.skip("MadGraph not configured (mg5_path)")
    return path


@pytest.fixture(scope="session")
def sm_ufo(mg5_dir):
    path = os.path.join(mg5_dir, "models", "sm")
    if not os.path.isfile(os.path.join(path, "particles.py")):
        pytest.skip("MadGraph's sm model not found")
    return path


@pytest.fixture(scope="session")
def sm(sm_ufo):
    from tools.ufoform.model import Model
    return Model(sm_ufo)
