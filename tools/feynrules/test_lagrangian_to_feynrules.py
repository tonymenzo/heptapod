"""
# test_lagrangian_to_feynrules.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

LagrangianToFeynRules's generator, without Mathematica. The physics of what it writes
is tested in tools/oneloop/tests/test_oneloop.py (test_lagrangian_to_feynrules_*).
"""

import json

import pytest

from tools.feynrules.feynarts_model import fr_syntax_problems
from tools.feynrules.lagrangian_to_feynrules import LagrangianSpecError, LagrangianToFeynRules, lagrangian_to_feynrules


def _spec(**kw):
    s = {"name": "T", "gauge": "qed",
         "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True},
                    {"name": "Fq", "spin": "1/2", "charge": "2/3", "colour": 3},
                    {"name": "ph", "spin": 0, "charge": 1}],
         "parameters": {"y": 0.8, "muS": 300},
         "interactions": ["-y Sz Fqbar.Fq", "-muS Sz ph^dag ph"]}
    s.update(kw)
    return s


def test_generated_text():
    out = lagrangian_to_feynrules(_spec())
    fr = out["fr"]
    assert fr_syntax_problems(fr, False) == []
    assert "V[1] == { ClassName -> A" in fr and "U1QED" in fr
    assert "S[1] == { ClassName -> Sz" in fr and "F[1] == { ClassName -> Fq" in fr
    assert "Indices -> {Index[Colour]}" in fr and "IndexRange[Index[Colour]]" in fr
    assert "I Fqbar.Ga[mu].DC[Fq, mu] - MFq Fqbar.Fq" in fr
    assert "-muS Sz phbar ph" in fr
    assert out["lagrangian"] == "LToy" and not out["load_sm"]
    assert out["particle_names"]["ph"] == ["ph+", "ph-"]
    # no line starts with "+": Mathematica's Get would end the statement before it
    assert not any(ln.lstrip().startswith("+") for ln in fr.splitlines())


def test_conveniences():
    s = _spec(fields=[{"name": "X", "spin": 0, "self_conjugate": True},
                      {"name": "Lv", "spin": "1/2", "charge": -1},
                      {"name": "lf", "spin": "1/2", "charge": -1},
                      {"name": "Sq", "spin": 0, "charge": "2/3", "colour": 3}],
              parameters={"cL": 1, "cR": 2, "k": 3, "yP": 1},
              interactions=["X Lvbar.(cL PL + cR PR).lf + h.c.", "-k X Sq^dag Sq", "-I yP X Lvbar.g5.Lv"])
    fr = lagrangian_to_feynrules(s)["fr"]
    assert "(X Lvbar.(cL ProjM + cR ProjP).lf) + HC[X Lvbar.(cL ProjM + cR ProjP).lf]" in fr
    assert "-k X Sqbar[cc] Sq[cc]" in fr
    assert "Lvbar.Ga[5].Lv" in fr
    assert "DC[Sqbar[cc], mu] DC[Sq[cc], mu]" in fr


@pytest.mark.parametrize("change, match", [
    ({"fields": [{"name": "S", "spin": 0, "self_conjugate": True}]}, "taken"),
    ({"fields": [{"name": "E", "spin": "1/2"}]}, "taken"),
    ({"gauge": "none"}, "charged fields"),
    ({"interactions": ["-y Sz Fqbar.Fq Fqbar.Fq Sq Sq"],
      "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True},
                 {"name": "Fq", "spin": "1/2", "colour": 3, "charge": 1},
                 {"name": "Sq", "spin": 0, "colour": 3, "charge": 1}]}, "colour indices out"),
    ({"fields": [{"name": "Ph", "doublet": ["a", "b"], "hypercharge": "1/2"}]}, "needs gauge 'sm'"),
    ({"fields": [{"name": "Sx", "spin": 0, "self_conjugate": True, "mass": "MS"}]}, "FeynArts' SM masses"),
    ({"fields": [{"name": "Sx", "spin": 0, "charge": "QP", "mass": "MSx"}], "gauge": "qed"}, "FeynCalc shorthand"),
    ({"fields": [{"name": "Sx", "spin": 0, "self_conjugate": True, "mass": "GP"}]}, "FeynCalc shorthand"),
    ({"parameters": {"CA": 1.0}}, "FeynCalc shorthand"),
])
def test_refused_with_reasons(change, match):
    with pytest.raises(LagrangianSpecError, match=match):
        lagrangian_to_feynrules(_spec(**change))


def test_sm_addon_numbers_classes_past_sm_fr():
    s = {"name": "I", "gauge": "sm",
         "fields": [{"name": "H0", "spin": 0, "self_conjugate": True},
                    {"name": "Hc", "spin": 0, "charge": 1},
                    {"name": "Phi2", "doublet": ["Hc", "H0/Sqrt[2]"], "hypercharge": "1/2"}]}
    out = lagrangian_to_feynrules(s)
    assert "S[4] == { ClassName -> H0" in out["fr"] and "S[5] == { ClassName -> Hc" in out["fr"]
    assert "S[6] == { ClassName -> Phi2, Unphysical -> True" in out["fr"]
    assert out["load_sm"] and out["lagrangian"] == "LSM + LToy"
    assert fr_syntax_problems(out["fr"], True) == []
    with pytest.raises(LagrangianSpecError, match="taken"):
        lagrangian_to_feynrules({"name": "I", "gauge": "sm", "fields": [{"name": "Phi", "spin": 0}]})


def test_the_tool_writes_the_file(tmp_path):
    out = json.loads(LagrangianToFeynRules(base_directory=str(tmp_path), spec=json.dumps(_spec()))._run())
    assert out["status"] == "ok" and (tmp_path / "T.fr").is_file()
    assert out["next"]["WriteFeynArtsModel"]["lagrangian"] == "LToy"
    bad = LagrangianToFeynRules(base_directory=str(tmp_path), spec={"name": "T", "fields": []})._run()
    assert "Invalid Model Spec" in bad and "no fields" in bad


def test_toy_spec_goes_straight_to_the_compilers(tmp_path):
    """WriteFeynArtsModel and FeynRulesToUFO take lagrangian_spec in place of a .fr:
    the file is written and model_path, lagrangian and load_sm are set."""
    from tools.feynrules.lagrangian_to_feynrules import apply_lagrangian_spec

    class Holder:
        model_path = lagrangian = load_sm = None
    h = Holder()
    assert apply_lagrangian_spec(h, _spec(), str(tmp_path), "T") is None
    assert h.model_path.endswith("T.fr") and h.lagrangian == "LToy" and h.load_sm is False
    assert "no fields" in apply_lagrangian_spec(h, {"name": "T", "fields": []}, str(tmp_path), "T")


def _sm_singlets(**lx):
    return {"name": "SZA", "gauge": "sm",
            "fields": [{"name": "Sz", "spin": 0, "self_conjugate": True},
                       {"name": "Lx", "spin": "1/2", "charge": -1, **lx},
                       {"name": "ph", "spin": 0, "charge": 1}],
            "parameters": {"yS": 1.0}, "interactions": ["-yS Sz Lxbar.Lx"]}


def test_sm_singlet_hypercharge_defaults_to_the_charge():
    """Under gauge 'sm' a charged singlet written with Q only gets no photon
    or Z vertex from FeynRules. A singlet has T3 = 0, so Y = Q: defaulted, and
    said so."""
    out = lagrangian_to_feynrules(_sm_singlets())
    assert "QuantumNumbers -> {Q -> -1, Y -> -1}" in out["fr"]
    assert "QuantumNumbers -> {Q -> 1, Y -> 1}" in out["fr"]
    assert len(out["notes"]) == 2 and "Y = Q" in out["notes"][0]
    assert lagrangian_to_feynrules(_sm_singlets(hypercharge=-1))["notes"] == [out["notes"][1]]
    res = json.loads(LagrangianToFeynRules(base_directory="/tmp", output_path="/dev/null", spec=_sm_singlets())._run())
    assert res["status"] == "ok" and len(res["notes"]) == 2


def test_sm_singlet_hypercharge_contradicting_the_charge_is_refused():
    with pytest.raises(LagrangianSpecError, match="ambiguous"):
        lagrangian_to_feynrules(_sm_singlets(hypercharge="-1/2"))
    # a doublet's components take the doublet's hypercharge: not touched
    s = {"name": "I", "gauge": "sm",
         "fields": [{"name": "H0", "spin": 0, "self_conjugate": True},
                    {"name": "Hc", "spin": 0, "charge": 1},
                    {"name": "Phi2", "doublet": ["Hc", "H0/Sqrt[2]"], "hypercharge": "1/2"}]}
    out = lagrangian_to_feynrules(s)
    assert out["notes"] == [] and "QuantumNumbers -> {Q -> 1}," in out["fr"]


# ── coloured fermion bilinears, octets, QCD, complex couplings ──

#: A leptoquark-like toy: a lepton, a triplet fermion and a triplet scalar.
def _lq(**kw):
    s = {"name": "LQ", "gauge": "qed",
         "fields": [{"name": "lep", "spin": "1/2", "charge": -1},
                    {"name": "Tq", "spin": "1/2", "charge": "5/3", "colour": 3},
                    {"name": "Sc", "spin": 0, "charge": "8/3", "colour": 3}],
         "parameters": {"yL": 0.4, "yR": 0.1},
         "interactions": ["-Sc Tqbar.(yL PL + yR PR).lep + h.c."]}
    s.update(kw)
    return s


EXPLICIT = "-Sc[cc] Tqbar[sp1, cc] (yL ProjM[sp1, sp2] + yR ProjP[sp1, sp2]) lep[sp2]"


def test_coloured_fermion_bilinear_gets_explicit_spinor_indices():
    """FeynRules silently drops the Yukawa vertex of a dot chain such as
    '-Scbar[cc] Tqbar[cc].(lL ProjM + lR ProjP).muon'. A bilinear with a
    coloured fermion is written with explicit spinor indices, the form
    FeynRules reads, from the dot chain with or without the colour index
    written."""
    fr = lagrangian_to_feynrules(_lq())["fr"]
    assert f"({EXPLICIT}) + HC[{EXPLICIT}]" in fr
    assert fr_syntax_problems(fr, False) == []
    written = lagrangian_to_feynrules(_lq(interactions=["-Sc[cc] Tqbar[cc].(yL PL + yR PR).lep + h.c."]))["fr"]
    assert f"({EXPLICIT}) + HC[{EXPLICIT}]" in written
    # written out by hand: left as it is
    by_hand = lagrangian_to_feynrules(_lq(interactions=[EXPLICIT + " + h.c."]))["fr"]
    assert f"({EXPLICIT}) + HC[{EXPLICIT}]" in by_hand
    # a single-colour bilinear with nothing else coloured stays a dot chain (FeynRules contracts it)
    plain = lagrangian_to_feynrules(_spec())["fr"]
    assert "(-y Sz Fqbar.Fq)" in plain
    # a combination with a bare coefficient: the identity carries the spinor indices
    mixed = lagrangian_to_feynrules(_lq(interactions=["-Sc Tqbar.(yL + yR g5).lep"]))["fr"]
    assert "(yL) IndexDelta[sp1, sp2] + yR Ga[5, sp1, sp2]" in mixed


def test_colour_conjugates_under_qcd():
    """With a photon only, two anti-triplets tied by a delta count N_c right
    (said in notes); under SU(3) that is not invariant and is refused."""
    flipped = [{"name": "lep", "spin": "1/2", "charge": -1},
               {"name": "Tq", "spin": "1/2", "charge": "5/3", "colour": 3},
               {"name": "Sc", "spin": 0, "charge": "-8/3", "colour": 3}]
    out = lagrangian_to_feynrules(_lq(fields=flipped, interactions=["-Scbar Tqbar.(yL PL + yR PR).lep + h.c."]))
    assert "Scbar[cc] Tqbar[sp1, cc]" in out["fr"] and "photon only" in out["notes"][0]
    with pytest.raises(LagrangianSpecError, match="not SU\\(3\\) invariant"):
        lagrangian_to_feynrules(_lq(gauge="qed+qcd", fields=flipped, interactions=["-Scbar Tqbar.(yL PL + yR PR).lep + h.c."]))


def test_the_error_hint_shows_a_form_that_works():
    with pytest.raises(LagrangianSpecError) as exc:
        lagrangian_to_feynrules(_lq(interactions=["-Sc Sc Tqbar.(yL PL).lep"]))
    assert "Tqbar[sp1, cc] (lL ProjM[sp1, sp2]" in str(exc.value) and "Tqbar[cc]." not in str(exc.value)


def _octet(**kw):
    s = {"name": "Oct", "gauge": "qed+qcd",
         "fields": [{"name": "Chi", "spin": "1/2", "charge": -1, "colour": 8},
                    {"name": "Phi", "spin": 0, "charge": "2/3", "colour": 3},
                    {"name": "bq", "spin": "1/2", "charge": "-1/3", "colour": 3}],
         "parameters": {"aL": 0.5, "aR": [0.01, -0.02]},
         "interactions": ["-Phibar Chibar.(aL PL + aR PR).bq + h.c."]}
    s.update(kw)
    return s


def test_octet_with_a_triplet_pair_gets_T():
    """An octet fermion with a triplet scalar and a quark: Phibar_i Chibar^a T^a_ij bq_j,
    with the SU(3) group, gluon, ghost and gs of gauge qed+qcd."""
    out = lagrangian_to_feynrules(_octet())
    fr = out["fr"]
    assert fr_syntax_problems(fr, False) == []
    assert ("Phibar[ci1] Chibar[sp1, ca1] (aL ProjM[sp1, sp2] + aR ProjP[sp1, sp2]) bq[sp2, ci2] "
            "T[ca1, ci1, ci2]") in fr
    assert "SU3C == { Abelian -> False, CouplingConstant -> gs, GaugeBoson -> G" in fr
    assert "ClassName -> G, SelfConjugate -> True, Indices -> {Index[Gluon]}" in fr
    assert "ClassName -> ghG" in fr and "-ghGbar[aa].del[DC[ghG[aa], mu], mu]" in fr
    assert "ClassName -> Chi, SelfConjugate -> False, Indices -> {Index[Gluon]}" in fr
    assert "IndexRange[Index[Gluon]] = NoUnfold[Range[8]]" in fr
    assert out["gluon"] == "g" and out["photon"] == "a"
    assert "T^a_ij" in out["notes"][0]
    qcd = lagrangian_to_feynrules(_octet(gauge="qcd", fields=[{"name": "Chi", "spin": "1/2", "colour": 8},
                                                {"name": "Phi", "spin": 0, "colour": 3},
                                                {"name": "bq", "spin": "1/2", "colour": 3}]))
    assert qcd["photon"] is None and "U1QED" not in qcd["fr"] and "SU3C" in qcd["fr"]


@pytest.mark.parametrize("change, match", [
    ({"gauge": "qed"}, "octet needs SU\\(3\\)"),
    ({"gauge": "qcd"}, "charged fields need"),
    ({"fields": [{"name": "Chi", "spin": "1/2", "colour": 7}]}, "colour is 1"),
    ({"fields": [{"name": "g", "spin": 0}]}, "taken"),
])
def test_octets_and_qcd_refused_with_reasons(change, match):
    with pytest.raises(LagrangianSpecError, match=match):
        lagrangian_to_feynrules(_octet(**change))


def test_complex_parameter():
    """[re, im]: a complex FeynRules parameter built from real external parts
    (UFO inputs must be real), so HC conjugates it."""
    out = lagrangian_to_feynrules(_octet())
    fr = out["fr"]
    assert "aRre == { ParameterType -> External, Value -> 0.01 }" in fr
    assert "aRim == { ParameterType -> External, Value -> -0.02 }" in fr
    assert ("aR == { ParameterType -> Internal, ComplexParameter -> True, Value -> aRre + I*aRim, "
            "InteractionOrder -> {NP, 1} }") in fr
    assert out["complex_parameters"] == {"aR": [0.01, -0.02]}
    for v in ("0.01-0.02j", {"re": 0.01, "im": -0.02}, "0.01 - 0.02*I"):
        assert lagrangian_to_feynrules(_octet(parameters={"aL": 0.5, "aR": v}))["complex_parameters"] == {"aR": [0.01, -0.02]}
    with pytest.raises(LagrangianSpecError, match="not a number"):
        lagrangian_to_feynrules(_octet(parameters={"aL": 0.5, "aR": "abc"}))


def test_generic_and_interaction_lints(tmp_path):
    """A model whose .gen has a generic S coupling with an empty list
    ({, , , }) and no vertex with the Yukawa couplings passes the other lints.
    Both are failures."""
    from tools.feynrules.feynarts_model import Coupling, generic_check, interaction_check
    gen = tmp_path / "M.gen"
    gen.write_text("M$GenericCouplings = {\n AnalyticalCoupling[s1 F[j1, mom1], s2 F[j2, mom2], s3 V[j3, mom3, {li3}] ] ==\n"
                   "G[-1][s1 F[j1], s2 F[j2], s3 V[j3]].{NonCommutative[DiracMatrix[li3], ChiralityProjector[-1] ]},\n"
                   " AnalyticalCoupling[s1 S[j1, mom1] ] ==\nG[+1][s1 S[j1]].{, , , }\n}\n")
    bad = generic_check(str(gen))
    assert bad["verdict"] == "failed" and "generic S coupling" in bad["problems"][0]
    gen.write_text(gen.read_text().replace(" AnalyticalCoupling[s1 S[j1, mom1] ] ==\nG[+1][s1 S[j1]].{, , , }\n", ""))
    assert generic_check(str(gen))["verdict"] == "ok"
    fr = lagrangian_to_feynrules(_lq())["fr"]
    gauge_only = [Coupling((("-", "F[1]", ""), ("", "F[1]", ""), ("", "V[1]", "")), "{{(-I)*EL, 0}}")]
    res = interaction_check(fr, gauge_only)
    assert res["verdict"] == "failed" and len(res["problems"]) == 2 and "yL" in res["problems"][0]
    yuk = gauge_only + [Coupling((), "{{(-I)*yL, 0}, {(-I)*Conjugate[yR], 0}}")]
    assert interaction_check(fr, yuk)["verdict"] == "ok"
    assert interaction_check("M$ModelName = \"X\";", gauge_only)["verdict"] == "not_applicable"


def test_symbolic_charges():
    """A charge may be a symbol or an expression in symbols: each is an
    external parameter without an interaction order (valued from parameters,
    else 1, with a note), and the class carries the expression."""
    s = _spec(fields=[{"name": "Fi", "spin": "1/2", "charge": "QF + QS"},
                      {"name": "FL", "spin": "1/2", "charge": "QF"},
                      {"name": "Sx", "spin": 0, "charge": "QS"}],
              parameters={"aL": 0.4, "QF": -0.37},
              interactions=["Sx^dag FLbar.(aL PL).Fi + h.c."])
    out = lagrangian_to_feynrules(s)
    fr = out["fr"]
    assert fr_syntax_problems(fr, False) == []
    assert "QF == { ParameterType -> External, Value -> -0.37 }" in fr
    assert "QS == { ParameterType -> External, Value -> 1.0 }" in fr
    assert "QuantumNumbers -> {Q -> (QF + QS)}" in fr and "QuantumNumbers -> {Q -> (QS)}" in fr
    assert "QF == { ParameterType -> External, Value -> -0.37, InteractionOrder" not in fr
    assert out["charges"] == {"Fi": "QF + QS", "FL": "QF", "Sx": "QS"}
    assert out["particle_names"]["Sx"] == ["Sx", "Sx~"]
    assert any("QS: a symbolic charge" in n for n in out["notes"])
    assert lagrangian_to_feynrules(_spec())["charges"] == {}


@pytest.mark.parametrize("charge, gauge, match", [
    ("QF; Get", "qed", "charge symbols"),
    ("QF", "sm", "symbolic charges need gauge"),
    ("Sz", "qed", "not usable"),
    ("QF", "none", "charged fields"),
])
def test_symbolic_charges_refused_with_reasons(charge, gauge, match):
    s = _spec(gauge=gauge, fields=[{"name": "Sz", "spin": 0, "self_conjugate": True},
                                   {"name": "Fq", "spin": "1/2", "charge": charge}],
              interactions=["-y Sz Fqbar.Fq"], parameters={"y": 0.8})
    with pytest.raises(LagrangianSpecError, match=match):
        lagrangian_to_feynrules(s)


def test_massive_vector():
    """spin 1: a real, neutral Proca field, its kinetic and mass terms
    generated; its interactions written with its Lorentz index."""
    s = _spec(gauge="none", fields=[{"name": "fl", "spin": "1/2"}, {"name": "FH", "spin": "1/2", "mass": "MFH"},
                                    {"name": "Vx", "spin": 1, "mass": "MVx", "mass_value": 500}],
              parameters={"gL": 0.3}, interactions=["Vx[mu] FHbar.Ga[mu].(gL PL).fl + h.c."])
    out = lagrangian_to_feynrules(s)
    assert "V[1] == { ClassName -> Vx, SelfConjugate -> True, Mass -> {MVx, 500.0}" in out["fr"]
    assert "-1/4 FS[Vx, mu, nu] FS[Vx, mu, nu] + 1/2 MVx^2 Vx[mu] Vx[mu]" in out["fr"]
    assert fr_syntax_problems(out["fr"], False) == [] and out["particle_names"]["Vx"] == ["Vx"]
    for bad in ({"self_conjugate": False}, {"self_conjugate": True, "charge": 1}, {"colour": 3}):
        with pytest.raises(LagrangianSpecError, match="colourless massive field"):
            lagrangian_to_feynrules(_spec(gauge="qed", fields=[{"name": "Vx", "spin": 1, **bad}], interactions=[]))


def test_charged_vector_with_goldstone():
    """A charged vector: complex class, -1/2 |D W - D W|^2 + M^2 |W|^2 and the
    magnetic term (kappa = 1: the Yang-Mills A W W* vertex); its Goldstone
    with the vector's charge and mass, the A W* phi mixing, and for each
    W[mu] Fbar.Ga[mu].(gL PL + gR PR).f + h.c. its Goldstone Yukawa
    ([Lavoura] eq. 49)."""
    s = _spec(gauge="qed", fields=[{"name": "nl", "spin": "1/2", "mass": "mnl"},
                                   {"name": "lp", "spin": "1/2", "mass": "ml", "charge": -1},
                                   {"name": "Wp", "spin": 1, "charge": 1, "mass": "MWp", "mass_value": 800,
                                    "goldstone": "Gp"}],
              parameters={"gL": 0.3}, interactions=["Wp[mu] nlbar.Ga[mu].(gL PL).lp + h.c."])
    out = lagrangian_to_feynrules(s)
    fr = out["fr"]
    assert fr_syntax_problems(fr, False) == []
    assert "V[2] == { ClassName -> Wp, SelfConjugate -> False, Mass -> {MWp, 800.0}" in fr
    assert "S[1] == { ClassName -> Gp, SelfConjugate -> False, Mass -> {MWp, 800.0}" in fr
    assert "FmnWp[mu_, nu_] := DC[Wp[nu], mu] - DC[Wp[mu], nu];" in fr
    assert "-1/2 FmnWpbar[mu, nu] FmnWp[mu, nu] + MWp^2 Wpbar[mu] Wp[mu] - (1) I ee 1 FS[A, mu, nu]" in fr
    assert "DC[Gpbar, mu] DC[Gp, mu] - MWp^2 Gpbar Gp" in fr
    assert "(-I) ee 1 MWp A[mu] Wpbar[mu] Gp" in fr
    assert "I/MWp Gp nlbar.((0 ml - (gL) mnl) ProjM + ((gL) ml - 0 mnl) ProjP).lp" in fr
    assert out["particle_names"]["Wp"] == ["Wp+", "Wp-"]
    k = lagrangian_to_feynrules(dict(s, fields=[dict(f, kappa="kW") if f["name"] == "Wp" else f
                                                for f in s["fields"]], parameters={"gL": 0.3, "kW": 1.2}))
    assert "- (kW) I ee 1 FS[A, mu, nu] Wpbar[mu] Wp[nu]" in k["fr"]
    odd = lagrangian_to_feynrules(dict(s, interactions=["Wp[mu] nlbar.Ga[mu].Ga[5].lp + h.c."]))
    assert any("no Goldstone coupling generated" in n for n in odd["notes"])


@pytest.mark.parametrize("change, match", [
    ({"gauge": "none"}, "charged fields need gauge|charged vector needs gauge"),
    ({"goldstone_on_fermion": True}, "goldstone and kappa belong to a charged vector"),
    ({"goldstone_taken": True}, "is declared as a field"),
])
def test_charged_vector_refused_with_reasons(change, match):
    fields = [{"name": "lp", "spin": "1/2", "charge": -1, "mass": "ml"},
              {"name": "Wp", "spin": 1, "charge": 1, "mass": "MWp", "goldstone": "Gp"}]
    if change.pop("goldstone_on_fermion", False):
        fields[0]["goldstone"] = "Gq"
    if change.pop("goldstone_taken", False):
        fields.append({"name": "Gp", "spin": 0, "charge": 1})
    with pytest.raises(LagrangianSpecError, match=match):
        lagrangian_to_feynrules(_spec(**{"gauge": "qed", "fields": fields, "interactions": [], **change}))


def test_massless_fermion_and_scalar():
    """"mass": 0 gives Mass -> 0 (no mass parameter, no mass term's
    coefficient), and a Goldstone Yukawa with that fermion's mass 0; a
    vector cannot be massless here."""
    s = _spec(gauge="qed", fields=[{"name": "nl", "spin": "1/2", "mass": 0},
                                   {"name": "lp", "spin": "1/2", "mass": "ml", "charge": -1},
                                   {"name": "sz", "spin": 0, "mass": 0, "self_conjugate": True},
                                   {"name": "Wp", "spin": 1, "charge": 1, "mass": "MWp", "goldstone": "Gp"}],
              parameters={"gL": 0.3, "y": 0.1}, interactions=["Wp[mu] nlbar.Ga[mu].(gL PL).lp + h.c.",
                                                               "y sz lpbar.lp"])
    fr = lagrangian_to_feynrules(s)["fr"]
    assert fr_syntax_problems(fr, False) == []
    assert "ClassName -> nl, SelfConjugate -> False, Mass -> 0, Width -> 0" in fr
    assert "ClassName -> sz, SelfConjugate -> True, Mass -> 0, Width -> 0" in fr
    assert "I/MWp Gp nlbar.((0 ml - (gL) 0) ProjM + ((gL) ml - 0 0) ProjP).lp" in fr
    with pytest.raises(LagrangianSpecError):
        lagrangian_to_feynrules(_spec(fields=[{"name": "Vx", "spin": 1, "mass": 0}]))
