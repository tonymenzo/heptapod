"""An immediate assignment that applies a replacement to the SM Lagrangian at load time.

A Codex trial rotated the Higgs into a singlet with
`LBase = (LSM /. MR$Definitions) /. H -> (cNP H - tNP Sx);`. Evaluated while the
.fr file is read, before FeynRules declares the classes, the rule matches nothing,
and the model fails kinetic_diagonal and mass_diagonal; `:=` makes it pass.
"""
from tools.feynrules.lagrangian_checks import delayed_definitions_check, immediate_definitions

ROTATED = """M$ModelName = "HiggsExotic";
FeynmanGauge = False;
(* LOld = LSM /. H -> 0; a comment is not code *)
LBase = (LSM /. MR$Definitions) /. H -> (cNP H-tNP Sx);
VBase = -MH^2/4 (vev+cNP H-tNP Sx)^2;
LNP = LBase + VBase + 1/2 del[tNP H+cNP Sx,mu] del[tNP H+cNP Sx,mu];
"""


def test_an_immediate_replacement_on_the_sm_lagrangian_is_found_with_its_line():
    assert immediate_definitions(ROTATED) == [
        {"line": 4, "name": "LBase", "uses": ["LSM", "MR$Definitions"]}]
    check = delayed_definitions_check(ROTATED)
    assert check["verdict"] == "fail" and check["name"] == "delayed_definitions"
    assert "line 4: LBase" in check["message"] and ":=" in check["message"]


def test_the_delayed_form_and_an_immediate_expression_without_a_replacement_pass():
    assert immediate_definitions(ROTATED.replace("LBase = ", "LBase := ")) == []
    # FeynRules' S1_LQ_RR example: early evaluation without a replacement stays unevaluated and works.
    lq = "LkinS1 = Block[{mu,aa}, ExpandIndices[DC[S1bar[aa],mu] DC[S1[aa],mu] - MS1^2 HC[S1].S1]];"
    assert immediate_definitions(lq) == []
    assert delayed_definitions_check(lq)["passed"]


def test_settings_parameters_and_comparisons_are_not_assignments_of_a_lagrangian():
    text = ('M$Parameters = {x == {Value -> 1}};\nIndexRange[Index[Gen]] = Range[3];\n'
            'X == LSM /. H -> 0;\nL := ExpandIndices[LSM] /. H -> c H;\n"L = LSM /. H -> 0";\n')
    assert immediate_definitions(text) == []
