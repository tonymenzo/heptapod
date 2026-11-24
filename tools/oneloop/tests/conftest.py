"""
# conftest.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Fixtures for the one-loop tests: LoopTools (looptools_path), with the
driver built into the session's temporary directory. Tests needing it skip
when it is not configured.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _configured(key, check):
    from config_resolve import resolve_path
    path = resolve_path(key)
    if not path or not check(path):
        pytest.skip(f"{key} not configured or not found")
    return path


@pytest.fixture(scope="session")
def looptools_prefix():
    return _configured("looptools_path",
                       lambda p: (Path(p) / "include" / "clooptools.h").is_file())


@pytest.fixture(scope="session")
def looptools(looptools_prefix, tmp_path_factory):
    from tools.oneloop.looptools import LoopTools, LoopToolsError, build_driver
    out = tmp_path_factory.mktemp("looptools") / "heptapod-looptools"
    try:
        return LoopTools(build_driver(looptools_prefix, str(out)))
    except LoopToolsError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="session")
def wolframscript():
    from tools.wolfram.wolfram_runner import WolframRunner
    from config_resolve import resolve_path
    runner = WolframRunner(resolve_path("wolframscript_path"))
    ok, msg = runner.check_available()
    if not ok:
        pytest.skip(f"wolframscript unavailable: {msg}")
    return runner.wolframscript_path


@pytest.fixture(scope="session")
def packagex(wolframscript):
    """(wolframscript, packagex_path) -- Package-X's OneLoop.m and Mathematica."""
    path = _configured("packagex_path",
                       lambda p: (Path(p) / "OneLoop.m").is_file() or p.endswith("OneLoop.m"))
    return wolframscript, path


@pytest.fixture(scope="session")
def martin_paths():
    """(martin_path, qgraf_path) -- MaRTIn's checkout and QGRAF; GNU awk and FORM."""
    import shutil
    martin = _configured("martin_path", lambda p: (Path(p) / "martin.py").is_file())
    qgraf = _configured("qgraf_path", lambda p: Path(p).is_file())
    if not (shutil.which("gawk") or shutil.which("awk")):
        pytest.skip("no awk")
    from tools.form.form_runner import resolve_form
    if not shutil.which(resolve_form()):
        pytest.skip("FORM not found")
    return martin, qgraf
