"""
# conftest.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Fixtures for the MaRTIn tests: MadGraph's sm UFO, shared with ufoform's
tests, loaded as MaRTIn needs it; FORM; and a MaRTIn runner, which skips
without MaRTIn (martin_path) and QGRAF (qgraf_path).
"""

import shutil
from pathlib import Path

import pytest

from tools.ufoform.tests.conftest import form_available, mg5_dir, sm_ufo  # noqa: F401


@pytest.fixture(scope="session")
def sm_loops(sm_ufo):
    from tools.ufoform.model import Model
    return Model(sm_ufo, gauge="feynman", ghosts=True)


def _configured(key, check):
    from config_resolve import resolve_path
    path = resolve_path(key)
    if not path or not check(path):
        pytest.skip(f"{key} not configured or not found")
    return path


@pytest.fixture(scope="session")
def form_bin():
    from tools.form.form_runner import resolve_form
    form = shutil.which(resolve_form())
    if not form:
        pytest.skip("FORM not found")
    return form


@pytest.fixture(scope="session")
def runner(form_bin):
    from tools.martin.run import MartinRunError, MartinRunner
    martin = _configured("martin_path", lambda p: (Path(p) / "martin.py").is_file())
    qgraf = _configured("qgraf_path", lambda p: Path(p).is_file())
    if not shutil.which("gawk") and not shutil.which("awk"):
        pytest.skip("no awk")
    try:
        return MartinRunner(martin, qgraf, form_bin)
    except MartinRunError as exc:
        pytest.skip(str(exc))


#: The S1 scalar leptoquark (3, 1, -1/3) on the SM, from FeynRules; in
#: the repository, so tests using it need no MadGraph.
LQ_UFO = Path(__file__).resolve().parents[2] / "mg5" / "test_files" / "models" / "S1_LQ_RR_UFO"


@pytest.fixture(scope="session")
def lq_loops():
    from tools.ufoform.model import Model
    return Model(str(LQ_UFO), gauge="feynman", ghosts=True)


@pytest.fixture(scope="session")
def ufosm_models(tmp_path_factory, sm_loops):
    """models/ with MadGraph's sm written as the MaRTIn model UFOSM."""
    from tools.martin.from_ufo import martin_model
    root = tmp_path_factory.mktemp("ufosm") / "models"
    martin_model(sm_loops, "UFOSM").write(str(root))
    return root


#: FeynRules models with four-fermion operators (see fixtures/four_fermion/PROVENANCE).
FOUR_FERMION = Path(__file__).parent / "fixtures" / "four_fermion"


@pytest.fixture(scope="session")
def cc4f_loops():
    """SM + the current-current operators O1, O2 of s-bar c u-bar d."""
    from tools.ufoform.model import Model
    return Model(str(FOUR_FERMION / "CC4F_UFO"), gauge="feynman", ghosts=True)


@pytest.fixture(scope="session")
def ds2_loops():
    """SM + the Delta S = 2 operator (s-bar d)(s-bar d)."""
    from tools.ufoform.model import Model
    return Model(str(FOUR_FERMION / "DS2_UFO"), gauge="feynman", ghosts=True)


def _written(tmp_path_factory, model, name):
    from tools.martin.from_ufo import martin_model
    root = tmp_path_factory.mktemp(name.lower()) / "models"
    martin_model(model, name).write(str(root))
    return root


@pytest.fixture(scope="session")
def cc4f_models(tmp_path_factory, cc4f_loops):
    return _written(tmp_path_factory, cc4f_loops, "CCF")


@pytest.fixture(scope="session")
def ds2_models(tmp_path_factory, ds2_loops):
    return _written(tmp_path_factory, ds2_loops, "DSB")
