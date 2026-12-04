"""
# test_regeneration.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

MaRTIn run on MadGraph's sm as from_ufo writes it, against MaRTIn run on
its own hand-written SM (the vendored fixture). They must agree term by
term on:

  - the one-loop top, Higgs and W self-energies, UV pole (IRA, to the
    superficial degree of divergence) and finite part (expanded to second
    order in the external momentum): QCD, the
    electroweak gauge sector with its triple and quartic couplings,
    Goldstones, ghosts, Yukawas and the Higgs self-coupling, in fermion
    loops, boson loops and seagulls;
  - the one-loop t-tbar-g and b W+ -> t vertices, UV pole to first order
    in the external momenta.

The vertices are there because the self-energies cannot see some
mistakes. A two-point function has its momentum-dependent vertices in
pairs, so reading every UFO momentum with the wrong sign leaves all six
self-energies unchanged. In the t-tbar-g vertex the
triple-gluon diagram interferes with the abelian one, and in b W -> t
the WW-photon, WWZ and Goldstone-photon diagrams with the rest; with the
momentum sign flipped both differ from MaRTIn's SM.

WHAT IS ALIGNED BETWEEN THE TWO, AND WHY

  - Light fermions are massless in both. The UFO's default restriction
    makes them so; MaRTIn's SM gives them masses, and the light-fermion
    loops of the W expanded at small momentum keep a log of that mass
    which does not vanish with it (a massless loop is scaleless and
    gives zero). The fixture's propagators are edited to M0 for this.
  - Parameters are mapped onto common symbols and exact values: MaRTIn's
    el, gs and charges; the UFO's vev, lam and Yukawas through masses as
    MadGraph's parameters.py defines them (ymt = MT and so on, CKM = 1);
    cw = 4/5, sw = 3/5, and masses MTA < MB < MW < MZ < MH < MT as in the
    SM's AMASSES, as 1, 2, 4, 5, 6, 7, so that MaRTIn's 1/(M1^2 - M2^2)
    become numbers rather than denominators FORM will not match against
    their negatives. sqrt(2) is MaRTIn's 2^(1/2) on one side and the
    UFO's symbol on the other; both become one symbol.
  - Field names: MaRTIn's wp, h, g are the written model's fWp, fH, fg.
  - The two models do not share sign conventions vertex by vertex
    (MaRTIn's photon-fermion vertex is -i e Q gamma, MadGraph's +i e Q
    gamma), but each is consistent, and every amplitude here agrees with
    the same overall sign: the verdict required is "equal", not
    "opposite_sign".
  - Processes with a gamma5 in a closed fermion trace (the W) or on an
    open line through a W vertex are computed in sNDR; MaRTIn's NDR
    refuses gamma5 in traces.

Needs MaRTIn (martin_path), QGRAF (qgraf_path), FORM, GNU awk and
MadGraph's sm; skips without them. About thirty seconds.
"""

import re
import shutil
from pathlib import Path

import pytest

from tools.martin.compare import compare
from tools.martin.run import Problem

FIXTURE = Path(__file__).parent / "fixtures" / "martin_sm"

#: External field names in each model.
FIELDS = {"SM": dict(t="ft", b="fb", g="g", Wp="wp", H="h"),
          "UFOSM": dict(t="ft", b="fb", g="fg", Wp="fWp", H="fH")}

#: (incoming, outgoing, Dirac scheme, UV order) for each process. The
#: self-energies take the default UV order, the superficial degree; the
#: vertices one power more than theirs, which is where the momentum-sign
#: mutation fails them.
PROCESSES = {
    "t": (["{t}"], ["{t}"], "NDR", None),
    "H": (["{H}"], ["{H}"], "NDR", None),
    "W": (["{Wp}"], ["{Wp}"], "sNDR", None),
    "ttg": (["{t}[q1]", "{g}[q2]"], ["{t}[q3]"], "NDR", 1),
    "tbW": (["{b}[q1]", "{Wp}[q2]"], ["{t}[q3]"], "sNDR", 1),
}

#: MaRTIn's SM onto common names: its couplings, charges and masses.
SM_RULES = dict(
    wp="fWp", wm="fWm", h="fH", g="fg", G0="fG0", Gp="fGp", Gm="fGm",
    el="ecm", gs="gcm",
    Qu="2/3", Qc="2/3", Qt="2/3", Qd="-1/3", Qs="-1/3", Qb="-1/3",
    Qe="-1", Qmu="-1", Qtau="-1",
    Mup="0", Mdown="0", Mstrange="0", Mcharm="0", Melectron="0", Mmu="0",
    Mtop="MT", Mbottom="MB", Mtau="MTA", Mhiggs="MH")
SM_STATEMENTS = """S i,j;
CF CKM,CKMs;
id CKM(i?,j?) = delta_(i-j);
id CKMs(i?,j?) = delta_(i-j);"""

#: The UFO's internal parameters through its masses, as MadGraph's
#: parameters.py defines them, CKM = 1.
UFO_RULES = dict(
    I1x33="yb", I2x33="yt", I3x33="yt", I4x33="yb",
    CKM1x1="1", CKM2x2="1", CKM3x3="1", CKM1x1c="1", CKM2x2c="1", CKM3x3c="1",
    lam="MH^2*eex^2/(8*MW^2*sw^2)",
    yt="sqrt2*MT*eex/(2*MW*sw)", yb="sqrt2*MB*eex/(2*MW*sw)",
    ytau="sqrt2*MTA*eex/(2*MW*sw)",
    vev="2*MW*sw/eex", eex="ecm", G="gcm")

#: Masses in the SM's AMASSES order, and the weak mixing angle.
VALUES = dict(MTA="1", MB="2", MW="4", MZ="5", MH="6", MT="7", cw="4/5", sw="3/5")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, ufosm_models):
    root = tmp_path_factory.mktemp("martin")
    models = root / "models"
    shutil.copytree(ufosm_models, models)
    shutil.copy(FIXTURE / "model_SM", models / "form" / "model_SM")
    shutil.copy(FIXTURE / "sm.vrtx.lag", models / "qgraf" / "sm.vrtx.lag")
    prop = (FIXTURE / "sm.prop.lag").read_text()
    prop = re.sub(r"m='(Melectron|Mmu|Mup|Mdown|Mcharm|Mstrange)'", "m='M0'", prop)
    (models / "qgraf" / "sm.prop.lag").write_text(prop)
    return root


def _run(runner, root: Path, model: str, process: str, kind: str) -> str:
    incoming, outgoing, scheme, uv_order = PROCESSES[process]
    names = FIELDS[model]
    problem = Problem(model, [leg.format(**names) for leg in incoming],
                      [leg.format(**names) for leg in outgoing], scheme=scheme,
                      quantity="uv" if kind == "uv" else "expansion",
                      order=uv_order if kind == "uv" else 2)
    out = runner.run(problem, str(root / "runs" / f"{model}_{kind}_{process}"),
                     str(root / "models"), jobs=4, timeout=900)
    assert out.status == "ok", f"MaRTIn failed for {model} {kind} {process}: {out.message} {out.failures}"
    return out.form_result


CASES = [("t", "uv"), ("t", "fin"), ("H", "uv"), ("H", "fin"), ("W", "uv"), ("W", "fin"),
         ("ttg", "uv"), ("tbW", "uv")]


@pytest.mark.parametrize("process,kind", CASES, ids=[f"{p}-{k}" for p, k in CASES])
def test_the_written_sm_reproduces_martins_sm(runner, workspace, process, kind):
    sm = _run(runner, workspace, "SM", process, kind)
    ufo = _run(runner, workspace, "UFOSM", process, kind)
    result = compare(runner.form, sm, ufo, left_rules=SM_RULES, right_rules=UFO_RULES,
                     common_rules=VALUES, left_statements=SM_STATEMENTS)
    assert result.left_terms > 0 and result.left_terms == result.right_terms, result
    assert result.verdict == "equal", result.difference[:3000]
