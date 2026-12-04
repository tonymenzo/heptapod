"""
# conftest.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Shared fixtures for the algebra bundle tests.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def form_available():
    """Skip a test that runs FORM on a machine without it."""
    from tools.form import FormRunner
    ok, msg = FormRunner().check_available()
    if not ok:
        pytest.skip(f"FORM unavailable: {msg}")
    return msg
