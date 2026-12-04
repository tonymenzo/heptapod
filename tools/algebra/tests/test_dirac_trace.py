"""
# test_dirac_trace.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

ComputeDiracTrace against textbook traces (Peskin-Schroeder 5.1 and A.27,
Ellis-Stirling-Webber 2.1).

Two properties carry most of the weight:

  INDEX COUNTING PER TERM. A polarisation sum -g^{mu nu} + k^mu k^nu / M^2
  uses mu once in each term. Counting the text sees it twice there, and
  four times with the trace, and rejects a correct input.

  NO SILENT GAMMA_5 SCHEME. In D dimensions g5 needs a scheme choice; the
  tool refuses rather than letting tracen pick, and the refusal is pinned.
"""

import json

import pytest

from tools.algebra import ComputeDiracTrace
from tools.algebra.dirac import DiracSyntaxError, build_program


def _trace(tmp_path, **kw) -> dict:
    out = ComputeDiracTrace(base_directory=str(tmp_path), **kw)._run()
    assert out.lstrip().startswith("{"), out
    return json.loads(out)


# ---------------------------------------------------------------------------
# Textbook traces (FORM needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lines, factor, dimension, expected", [
    # Tr(p q) = 4 p.q
    (["slash(p)*slash(q)"], None, "4", "4*SP[p,q]"),
    # odd number of gammas
    (["slash(p)*slash(q)*slash(k)"], None, "4", "0"),
    # e+ e- -> mu+ mu-, massless (P&S 5.10)
    (["slash(p2)*gamma(mu)*slash(p1)*gamma(nu)",
      "slash(k1)*gamma(mu)*slash(k2)*gamma(nu)"], None, "4",
     "32*SP[k1,p1]*SP[k2,p2] + 32*SP[k1,p2]*SP[k2,p1]"),
    # gamma^mu p gamma_mu = -(D-2) p
    (["gamma(mu)*slash(p)*gamma(mu)*slash(q)"], None, "D",
     "8*SP[p,q] - 4*SP[p,q]*D"),
    # massive vector polarisation sum against a massless line
    (["slash(p)*gamma(mu)*slash(q)*gamma(nu)"],
     "-metric(mu,nu) + k(mu)*k(nu)/MV^2", "4",
     "- 4*SP[k,k]*SP[p,q]*MV^(-2) + 8*SP[k,p]*SP[k,q]*MV^(-2) + 8*SP[p,q]"),
])
def test_textbook_traces(form_available, tmp_path, lines, factor, dimension, expected):
    out = _trace(tmp_path, spin_lines=lines, factor=factor, dimension=dimension)
    assert out["trace"] == expected
    assert out["free_indices"] == []


def test_massive_muon_pair_with_kinematics(form_available, tmp_path):
    """e+ e- -> mu+ mu- with a muon mass M, massless electrons, in s, t, u:
    8[(t-M^2)^2 + (u-M^2)^2 + 2 M^2 s]."""
    out = _trace(
        tmp_path,
        spin_lines=["slash(p2)*gamma(mu)*slash(p1)*gamma(nu)",
                    "(slash(k1)+M)*gamma(mu)*(slash(k2)-M)*gamma(nu)"],
        substitutions={
            "p1.p2": "s/2", "k1.k2": "s/2 - M^2",
            "p1.k1": "-(t-M^2)/2", "p2.k2": "-(t-M^2)/2",
            "p1.k2": "-(u-M^2)/2", "p2.k1": "-(u-M^2)/2",
        },
    )
    assert out["trace"] == (
        "8*u^2 + 8*t^2 - 16*M^2*u - 16*M^2*t + 16*M^2*s + 16*M^4"
    )


def test_a_mass_term_without_gamma_matrices_is_traced_with_the_identity(form_available, tmp_path):
    """A scalar coupling to a massive fermion pair: Tr[(p1 + m)(p2 - m)] = 4 p1.p2 - 4 m^2.
    The m^2 term carries no gamma matrix, and must still be traced as m^2 times the
    identity (trace 4), not left as m^2."""
    out = _trace(tmp_path, spin_lines=["(slash(p1)+m)*(slash(p2)-m)"])
    assert out["trace"] == "- 4*m^2 + 4*SP[p1,p2]"
    # With g5 at the vertices: Tr[(p1 + m) g5 (p2 - m) g5] = -4 p1.p2 - 4 m^2.
    out = _trace(tmp_path, spin_lines=["(slash(p1)+m)*g5*(slash(p2)-m)*g5"])
    assert out["trace"] == "- 4*m^2 - 4*SP[p1,p2]"


def test_chiral_projector_and_open_indices(form_available, tmp_path):
    # Tr(p gamma^mu PL q gamma^nu): half the vector trace plus the Eps term.
    out = _trace(tmp_path, spin_lines=["slash(p)*gamma(mu)*PL*slash(q)*gamma(nu)"])
    assert out["trace"] == (
        "2*Eps[p,q,mu,nu] - 2*SP[p,q]*MT[mu,nu] + 2*FV[p,mu]*FV[q,nu] "
        "+ 2*FV[p,nu]*FV[q,mu]"
    )
    assert out["free_indices"] == ["mu", "nu"]


def test_the_eps_convention_is_what_the_docs_say(form_available, tmp_path):
    out = _trace(tmp_path, spin_lines=["g5*gamma(a)*gamma(b)*gamma(c)*gamma(d)"])
    assert out["trace"] == "4*Eps[a,b,c,d]"
    squared = _trace(tmp_path, spin_lines=["g5*gamma(a)*gamma(b)*gamma(c)*gamma(d)"],
                     factor="eps(a,b,c,d)")
    # e_ e_ contracts to +24 in FORM; 4 * 24.
    assert squared["trace"] == "96"


def test_momentum_combinations_in_slash(form_available, tmp_path):
    # Tr((p1-p2)(p1+p2)) = 4 (p1^2 - p2^2), zero for equal masses.
    out = _trace(tmp_path, spin_lines=["slash(p1-p2)*slash(p1+p2)"],
                 substitutions={"p1.p1": "m^2", "dot(p2,p2)": "m^2"})
    assert out["trace"] == "0"
    assert any("vanishes" in w for w in out["warnings"])


# ---------------------------------------------------------------------------
# Validation (no FORM needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lines, factor, dimension, fragment", [
    (["gamma(mu)*gamma(mu)*gamma(mu)"], None, "4", "more than twice"),
    (["gamma(mu)"], "metric(mu,nu) + k(mu)", "4", "different free Lorentz indices"),
    (["g5*gamma(mu)*gamma(mu)"], None, "D", "scheme"),
    (["PL*slash(p)*slash(q)"], None, "D", "scheme"),
    (["slash(p)*gamma(p)"], None, "4", "both as a momentum and as a Lorentz index"),
    (["slash(p)*slash(q)"], "gamma(mu)", "4", "belongs in a spin line"),
    (["slash(p)*slash(q)"], None, "5", "dimension"),
    (["slash(p)*slash(q)*SP"], None, "4", "reserved"),
    (["slash(p_1)*slash(q)"], None, "4", "underscore"),
    (["(k(mu))^2*slash(p)*slash(q)"], None, "4", "power"),
    ([""], None, "4", "empty"),
])
def test_malformed_input_is_named(lines, factor, dimension, fragment):
    with pytest.raises(DiracSyntaxError, match=fragment):
        build_program(lines, factor=factor, dimension=dimension)


def test_a_substitution_must_name_a_momentum_in_use():
    with pytest.raises(DiracSyntaxError, match="not a momentum"):
        build_program(["slash(p)*slash(q)"], substitutions={"p.r": "0"})


def test_an_error_reaches_the_agent_as_a_message(tmp_path):
    out = ComputeDiracTrace(
        base_directory=str(tmp_path), spin_lines=["g5*gamma(mu)*gamma(mu)"],
        dimension="D",
    )._run()
    assert out.startswith("Error: Invalid Spin Line")
