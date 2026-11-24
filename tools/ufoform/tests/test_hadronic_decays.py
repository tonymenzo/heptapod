"""
# test_hadronic_decays.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A light vector boson in a UFO decays to hadrons, not quarks.

The UFO is MadGraph's sm with one more vector, X, coupled to the fermions
through L = g_X X_mu fbar gamma^mu (x_f + y_f gamma5) f. Its decay table
must replace the tree-level u, d, s channels below 2 GeV by the measured
hadronic channels, with the same widths as VectorBosonDecaysFromHadronData
for the same couplings, read with their signs from the vertices.
"""

import shutil
from pathlib import Path

import pytest

from tools.form import FormRunner
from tools.hadrons import vector_widths as vw
from tools.ufo import read_slha
from tools.ufoform import Model
from tools.ufoform.decays import decay_table, light_quark_couplings, slha_block

PDG_X = 9900032
FERMIONS = {  # sm particle names: (fermion, antifermion, key in the presets)
    "e": ("e-", "e+"), "mu": ("mu-", "mu+"), "tau": ("ta-", "ta+"),
    "u": ("u", "u~"), "d": ("d", "d~"), "s": ("s", "s~"),
    "c": ("c", "c~"), "b": ("b", "b~"),
}


def _var(name: str) -> str:
    return name.replace("~", "__tilde__").replace("+", "__plus__").replace("-", "__minus__")


def add_vector(sm_ufo, dest, mass, g, vector, axial=None):
    """Copy sm to dest and add X with vector (and axial) couplings g*x_f."""
    axial = axial or {}
    ufo = Path(dest) / "sm_X"
    shutil.copytree(sm_ufo, ufo, ignore=shutil.ignore_patterns("*.pkl", "__pycache__"))
    with open(ufo / "parameters.py", "a") as fh:
        fh.write(f"""
MX = Parameter(name='MX', nature='external', type='real', value={mass!r},
               texname='M_X', lhablock='MASS', lhacode=[{PDG_X}])
WX = Parameter(name='WX', nature='external', type='real', value=0.0,
               texname='W_X', lhablock='DECAY', lhacode=[{PDG_X}])
gX = Parameter(name='gX', nature='external', type='real', value={g!r},
               texname='g_X', lhablock='XCOUP', lhacode=[1])
""")
    with open(ufo / "particles.py", "a") as fh:
        fh.write(f"""
X = Particle(pdg_code={PDG_X}, name='X', antiname='X', spin=3, color=1,
             mass=Param.MX, width=Param.WX, texname='X', antitexname='X',
             charge=0, GhostNumber=0, LeptonNumber=0, Y=0)
""")
    with open(ufo / "lorentz.py", "a") as fh:
        fh.write("\nFFVX5 = Lorentz(name='FFVX5', spins=[2, 2, 3], "
                 "structure='Gamma(3,2,-1)*Gamma5(-1,1)')\n")
    couplings, vertices = [], []
    for key, (f, fbar) in FERMIONS.items():
        terms = [(vector.get(key, 0.0), "FFV1"), (axial.get(key, 0.0), "FFVX5")]
        terms = [(x, lor) for x, lor in terms if x]
        if not terms:
            continue
        lors, coups = [], {}
        for n, (x, lor) in enumerate(terms):
            name = f"GC_X_{key}_{n}"
            couplings.append(f"{name} = Coupling(name='{name}', value='complex(0,1)*gX*({x!r})', "
                             f"order={{'QED':1}})\n")
            lors.append(f"L.{lor}")
            coups[(0, n)] = f"C.{name}"
        color = "'Identity(1,2)'" if key in ("u", "d", "s", "c", "b") else "'1'"
        vertices.append(
            f"V_X_{key} = Vertex(name='V_X_{key}', particles=[P.{_var(fbar)}, P.{_var(f)}, P.X], "
            f"color=[{color}], lorentz=[{', '.join(lors)}], "
            f"couplings={{{', '.join(f'{k}: {v}' for k, v in coups.items())}}})\n")
    with open(ufo / "couplings.py", "a") as fh:
        fh.writelines(["\n"] + couplings)
    with open(ufo / "vertices.py", "a") as fh:
        fh.writelines(["\n"] + vertices)
    return Model(str(ufo))


def _table(model, tmp_path, **kw):
    return decay_table(model, "X", FormRunner(timeout_sec=600), str(tmp_path), **kw)


def _photon(eps):
    return {k: x for k, x in vw.PRESETS["dark_photon"].items() if k in FERMIONS}, eps * vw.E_CHARGE


def test_couplings_are_read_with_their_signs(sm_ufo, tmp_path):
    x, g = _photon(1e-3)
    model = add_vector(sm_ufo, tmp_path, 0.775, g, x)
    c = light_quark_couplings(model, "X")
    for q in ("u", "d", "s"):
        assert c[q][0] == pytest.approx(g * x[q], rel=1e-12)
        assert c[q][1] == 0.0


@pytest.mark.parametrize("preset, mass", [("dark_photon", 0.775), ("dark_photon", 1.02),
                                          ("b_minus_l", 0.9)])
def test_hadronic_channels_match_the_standalone_tool(form_available, sm_ufo, tmp_path, preset, mass):
    x = {k: v for k, v in vw.PRESETS[preset].items() if k in FERMIONS}
    g = 1e-3 * (vw.E_CHARGE if preset == "dark_photon" else 1.0)
    model = add_vector(sm_ufo, tmp_path, mass, g, x)
    table = _table(model, tmp_path)
    assert table.complete
    data = {"_".join(c.daughters) if c.daughters != ("other hadrons",) else "other": c.width
            for c in table.channels if c.source == "data"}
    expected = vw.widths(mass, {k: g * v for k, v in vw.PRESETS[preset].items()})["channels"]
    assert data and all(w == pytest.approx(expected[ch], rel=1e-12) for ch, w in data.items())
    assert not any({d[0] for d in c.daughters} <= {"u", "d", "s"} for c in table.channels
                   if c.source == "tree")
    assert {tuple(sorted(c.daughters)) for c in table.replaced} >= {("u", "u~"), ("d", "d~")}
    # sm's default restriction makes the charm massless; c cbar is still closed
    assert not any("c" in c.daughters for c in table.channels)
    if preset == "b_minus_l":
        assert "pi+_pi-" not in data


def test_the_slha_block_carries_the_hadrons(form_available, sm_ufo, tmp_path):
    x, g = _photon(1e-3)
    model = add_vector(sm_ufo, tmp_path, 0.775, g, x)
    table = _table(model, tmp_path)
    block = slha_block(table, model)
    card = tmp_path / "card.dat"
    card.write_text(block + "\n")
    assert read_slha(str(card))[("DECAY", (PDG_X,))] == pytest.approx(table.total_width, rel=1e-8)
    assert "211      -211" in block and "e+e- data" in block
    brs = [float(l.split()[0]) for l in block.splitlines()[2:]]
    assert sum(brs) == pytest.approx(1.0, rel=1e-7)


def test_quarks_are_kept_above_the_data_and_on_request(form_available, sm_ufo, tmp_path):
    x, g = _photon(1e-3)
    heavy = _table(add_vector(sm_ufo, tmp_path / "a", 3.0, g, x), tmp_path)
    assert any(set(c.daughters) == {"u", "u~"} for c in heavy.channels)
    assert [set(c.daughters) for c in heavy.replaced] == [{"c", "c~"}]
    kept = _table(add_vector(sm_ufo, tmp_path / "b", 0.775, g, x), tmp_path, hadrons="quarks")
    assert all(c.source == "tree" for c in kept.channels)


def test_axial_light_quark_couplings_are_reported_not_computed(form_available, sm_ufo, tmp_path):
    x, g = _photon(1e-3)
    model = add_vector(sm_ufo, tmp_path, 0.775, g, x, axial={"u": 0.5})
    table = _table(model, tmp_path)
    assert not table.complete and "hadrons" in table.refused
    assert not any(c.source == "data" for c in table.channels)
