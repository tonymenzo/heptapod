"""
# test_fierz.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Four-fermion structures onto operator bases (fierz.py): the Clifford
algebra and the Fierz identities at random spinors, the reduction of chain
products as OneLoopAmplitude writes them, and the Fierz consistency of a
Delta F = 2 amplitude. The Fierz coefficients are those of commuting
spinors (the Fermi sign of a crossed contraction is in the amplitude).
"""

from fractions import Fraction

import pytest
import sympy as sp

from tools.oneloop import fierz as F

U = "Spinor[Momentum[k1, D], mb, 1]"
P1 = "Spinor[Momentum[p1, D], ma, 1]"
V2 = "Spinor[-Momentum[p2, D], mb, 1]"
VK = "Spinor[-Momentum[k2, D], ma, 1]"


def chains(g1, g2, crossed=False):
    a = f"{U} . {g1} . {VK if crossed else P1}"
    b = f"{V2} . {g2} . {P1 if crossed else VK}"
    return f"{a}*{b}"


def test_three_gamma_contraction():
    """gamma^mu gamma^rho gamma^nu P_L x gamma_mu gamma_rho gamma_nu P_L =
    16 gamma^mu P_L x gamma_mu P_L in four dimensions."""
    assert max(F.check_tensor_algebra()) < 1e-13


def test_delta_f2_relations():
    """For two identical bilinears, <VLR> = -2 <SLR>, <TLL> = -12 <SLL>,
    <TRR> = -12 <SRR> (two contractions with the Fermi sign)."""
    assert max(F.fierz_relations().values()) < 1e-13


def test_chiral_reduction_of_crossed_chains():
    """Direct chains map to themselves; crossed ones by the Fierz identities
    for commuting spinors: (P_R)(P_R) crossed = 1/2 S_RR + 1/8 T_RR,
    (gamma P_L)(gamma P_L) crossed = -V_LL, (gamma P_L)(gamma P_R) crossed =
    2 S_RL."""
    st = {"d1": chains("GA[6]", "GA[6]"), "d2": chains("GAD[i1] . GA[7]", "GAD[i1] . GA[6]"),
          "c1": chains("GA[6]", "GA[6]", True), "c2": chains("GAD[i1] . GA[7]", "GAD[i1] . GA[7]", True),
          "c3": chains("GAD[i1] . GA[7]", "GAD[i1] . GA[6]", True)}
    red, res = F.reduce_structures(st, "chiral")
    assert res < 1e-12
    assert red["d1"] == {"SRR": 1} and red["d2"] == {"VLR": 1}
    assert red["c1"] == {"SRR": Fraction(1, 2), "TRR": Fraction(1, 8)}
    assert red["c2"] == {"VLL": -1}
    assert red["c3"] == {"SRL": 2}


def test_delta_f2_fierz_consistency():
    """An amplitude made of one operator's two contractions is reduced to
    that operator. A direct (P_L)(P_L) pairing alone is not Fierz consistent
    (its crossed partner is not proportional to it), while a direct V_LL is:
    its crossed pairing is -V_LL."""
    s = {"sd": chains("GAD[i1] . GA[7]", "GAD[i1] . GA[7]"),
         "sc": chains("GAD[i1] . GA[7]", "GAD[i1] . GA[7]", True)}
    c = sp.Symbol("c")
    res = F.coefficients(2 * c * (sp.Symbol("sd") - sp.Symbol("sc")), s, "delta_f2")
    assert sp.simplify(res["coefficients"]["VLL"] - c) == 0
    assert all(v == 0 for v in res["outside"].values())
    assert all(sp.simplify(v) == 0 for k, v in res["coefficients"].items() if k != "VLL")
    assert all(v == 0 for v in F.coefficients(c * sp.Symbol("sd"), s, "delta_f2")["outside"].values())
    bad = F.coefficients(c * sp.Symbol("s1"), {"s1": chains("GA[7]", "GA[7]")}, "delta_f2")
    assert any(v != 0 for v in bad["outside"].values())


def test_refuses_what_it_does_not_handle():
    with pytest.raises(F.FierzError):
        F.parse_structure(f"{U} . GS[k1] . {P1}*{V2} . {VK}")
    with pytest.raises(F.FierzError):
        F.reduce_structures({"x": chains("GA[6]", "GA[6]")}, "other")
