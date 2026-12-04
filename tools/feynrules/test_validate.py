#!/usr/bin/env python3
"""
# test_validate.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.

Tests for the model validation tool.

Offline tests cover the deterministic checks (UFO file presence, particle
presence, expected-name extraction) and the tool's control flow with a mocked
FeynRulesToUFOTool (success and failure). A gated live test compiles a generated
.fr to a UFO and validates it when FeynRules + wolframscript are configured.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve()
TOOL_DIR = SCRIPT_PATH.parent
REPO_ROOT = TOOL_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import tools.feynrules.validate_tool as VT
from tools.feynrules.validate_tool import (
    ValidateUFOModelTool,
    check_particles_present,
    check_ufo_files,
    _expected_particle_names,
)

# Scratch root, wiped by cleanup_test_files(). Deliberately NOT "test_files",
# which in this package holds the tracked S1_LQ_RR fixtures these tests read.
TEST_DIR = TOOL_DIR / "test_output_validate"


def _make_fake_ufo(ufo_dir: Path, particle_names=("S1",)) -> None:
    ufo_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("__init__.py", "particles.py", "parameters.py", "vertices.py", "couplings.py"):
        (ufo_dir / fname).write_text("# ufo\n")
    body = "\n".join(f"{n} = Particle(pdg_code=100, name='{n}')" for n in particle_names)
    (ufo_dir / "particles.py").write_text(body + "\n")
    cited = ", ".join(f"P.{n}" for n in particle_names)
    (ufo_dir / "vertices.py").write_text(f"V_1 = Vertex(name='V_1', particles=[{cited}])\n")


def _write_dummy_fr(rel="models/x.fr") -> str:
    p = TEST_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('M$ModelName = "X";\n')
    return rel


def test_check_ufo_files() -> bool:
    print(">> Testing UFO file presence checks...\n")
    ufo = TEST_DIR / "ufo_a"
    ufo.mkdir(parents=True, exist_ok=True)
    (ufo / "particles.py").write_text("x")  # only one present
    checks = check_ufo_files(str(ufo))
    by = {c["name"]: c["passed"] for c in checks}
    assert by["ufo_file:particles.py"] is True, by
    assert by["ufo_file:vertices.py"] is False, by
    print("[✓] UFO file-check test passed\n")
    return True


def test_check_particles_present() -> bool:
    print(">> Testing particle-presence checks...\n")
    ufo = TEST_DIR / "ufo_b"
    _make_fake_ufo(ufo, particle_names=("S1",))
    checks = check_particles_present(str(ufo), ["S1", "Zprime"])
    by = {c["name"]: c["passed"] for c in checks}
    assert by["particle_in_ufo:S1"] is True, by
    assert by["particle_in_ufo:Zprime"] is False, by
    print("[✓] Particle-presence test passed\n")
    return True


def test_expected_particle_names() -> bool:
    print(">> Testing expected-name extraction (skips unphysical)...\n")
    model = {
        "particles": [
            {"class_name": "S1", "particle_name": "S1", "unphysical": False},
            {"class_name": "Phi", "unphysical": True, "definitions": ["Phi[1] -> 0"]},
        ]
    }
    names = _expected_particle_names(json.dumps(model))
    assert names == ["S1"], names
    assert _expected_particle_names(None) == []
    print("[✓] Expected-name extraction test passed\n")
    return True


def test_validate_missing_model() -> bool:
    print(">> Testing missing model handling...\n")
    tool = ValidateUFOModelTool(
        model_path="models/nope.fr",
        base_directory=str(TEST_DIR),
        feynrules_path="/fr",
        wolframscript_path="wolframscript",
    )
    result = tool._run()
    assert "not found" in result.lower() or "error" in result.lower(), result
    print("[✓] Missing-model test passed\n")
    return True


def test_validate_success_mocked() -> bool:
    print(">> Testing validation success path (mocked UFO tool)...\n")
    rel = _write_dummy_fr()
    ufo_dir = TEST_DIR / "UFO_ok"
    _make_fake_ufo(ufo_dir, particle_names=("S1",))
    model_json = json.dumps({"particles": [{"class_name": "S1", "unphysical": False}]})

    inst = mock.Mock()
    inst._run.return_value = json.dumps({"ok": True, "output_dir": str(ufo_dir)})
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            feynrules_model_json=model_json,
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        result = json.loads(tool._run())

    assert result["passed"] is True, result
    names = {c["name"]: c["passed"] for c in result["checks"]}
    assert names["ufo_generation"] is True, result
    assert names["particle_in_ufo:S1"] is True, result
    print("[✓] Validation success (mocked) test passed\n")
    return True


def test_validate_failure_mocked() -> bool:
    print(">> Testing validation failure path (mocked UFO tool error)...\n")
    rel = _write_dummy_fr()
    inst = mock.Mock()
    # FeynRulesToUFOTool returns a plain-string format_error on failure.
    inst._run.return_value = "Error: UFO Generation Failed\n- Reason: LoadModel::NoClasses"
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        result = json.loads(tool._run())

    assert result["passed"] is False, result
    gen = [c for c in result["checks"] if c["name"] == "ufo_generation"][0]
    assert gen["passed"] is False, result
    assert "feynrules_log" in result, result
    print("[✓] Validation failure (mocked) test passed\n")
    return True


_UFO_FIXTURE = REPO_ROOT / "tools" / "feynrules" / "test_files" / "models" / "S1_LQ_RR_UFO"
_CHECKS_LOG = REPO_ROOT / "tools" / "feynrules" / "test_files" / "logs" / "checks_stdout_S1.log"

_S1_MODEL = {
    "particles": [
        {
            "spin_type": "S",
            "class_index": 100,
            "class_name": "S1",
            "particle_name": "S1",
            "self_conjugate": False,
            "indices": ["Colour"],
            "pdg": 9000005,
            "quantum_numbers": {"Q": "-1/3"},
        }
    ]
}


def test_parse_particles_returns_antiparticles() -> bool:
    """Antiparticles must come back, not just Particle(...) declarations.

    A UFO declares W__minus__, e__plus__ and b__tilde__ as `X = Y.anti()`.
    parse_particles collected those and then returned only the constructor
    calls, so roughly a third of a model's states were missing and anything
    joining vertices to particles by name failed on every vertex containing
    one.
    """
    print(">> Testing parse_particles returns antiparticles...")
    from tools.ufo import parse_particles
    parts = parse_particles(str(_UFO_FIXTURE / "particles.py"))
    by_var = {p["var"]: p for p in parts}
    antis = [p for p in parts if p.get("anti_of")]
    ok = bool(antis)
    # An antiparticle carries the negated code of the state it is the anti of.
    for a in antis[:5]:
        parent = by_var.get(a["anti_of"])
        if parent and isinstance(a.get("pdg_code"), int):
            ok = ok and a["pdg_code"] == -parent["pdg_code"]
    print(f"[\u2713] antiparticle test passed ({len(antis)} of {len(parts)} are antis)")
    return ok


def test_vertex_inventory_classification() -> bool:
    """New-physics vertices are counted by PDG, not by particle name.

    Models name their states differently -- the S1 fixture's UFO and a
    reference implementation need not agree -- and antiparticles appear under
    a different variable than the state they negate. Classifying by name read
    98 of a 104-vertex reference as new physics; by PDG it reads 43.
    """
    print(">> Testing vertex inventory classification...")
    from tools.feynrules.feynrules import _vertex_inventory
    inv = _vertex_inventory(str(_UFO_FIXTURE), "new_physics")
    ok = inv is not None and inv["total"] > 0
    # The S1 leptoquark is one new state on top of the SM, so the vast
    # majority of its vertices are Standard Model ones.
    ok = ok and inv["sm_only"] > inv["new_physics"]
    ok = ok and len(inv["vertices"]) == inv["new_physics"]
    ok = ok and _vertex_inventory(str(_UFO_FIXTURE), "none") is None
    full = _vertex_inventory(str(_UFO_FIXTURE), "full")
    ok = ok and len(full["vertices"]) == full["total"]
    print(f"[\u2713] inventory test passed "
          f"(total={inv['total']} sm={inv['sm_only']} new={inv['new_physics']})")
    return ok


def test_ufo_parser_particles() -> bool:
    print(">> Testing UFO particles.py AST parsing...\n")
    from fractions import Fraction

    from tools.ufo import parse_particles

    parts = parse_particles(str(_UFO_FIXTURE / "particles.py"))
    by_name = {p.get("name"): p for p in parts}
    assert len(parts) >= 20, len(parts)  # full SM + S1
    s1 = by_name["S1"]
    assert s1["pdg_code"] == 9000005, s1
    assert s1["spin"] == 1 and s1["color"] == 3, s1
    assert s1["charge"] == Fraction(-1, 3), s1["charge"]
    # photon: spin 3 (2s+1), charge 0.
    assert by_name["a"]["charge"] == Fraction(0), by_name["a"]
    print("[✓] UFO particles parse test passed\n")
    return True


def test_check_particle_properties() -> bool:
    print(">> Testing particle-property checks (spin/color/charge)...\n")
    from tools.ufo import check_particle_properties

    good = {c["name"]: c["passed"] for c in check_particle_properties(str(_UFO_FIXTURE), _S1_MODEL)}
    assert good.get("particle_props:S1") is True, good

    bad_model = json.loads(json.dumps(_S1_MODEL))
    bad_model["particles"][0]["quantum_numbers"]["Q"] = "2/3"  # wrong charge
    bad = {c["name"]: (c["passed"], c["detail"]) for c in check_particle_properties(str(_UFO_FIXTURE), bad_model)}
    assert bad["particle_props:S1"][0] is False and "charge" in bad["particle_props:S1"][1], bad
    print("[✓] Particle-property check test passed\n")
    return True


def test_width_gate_s1() -> bool:
    print(">> Testing analytic width gate on the S1 fixture...\n")
    from tools.ufo import (
        analytic_scalar_lq_width,
        compare_width,
        find_partial_width,
        parse_decays,
        parse_external_params,
        safe_eval_width,
    )

    params = parse_external_params(str(_UFO_FIXTURE))
    assert abs(params["MS1"] - 1500.0) < 1e-9 and abs(params["yRR11"] - 0.5) < 1e-9, params

    decays = parse_decays(str(_UFO_FIXTURE))
    expr = find_partial_width(decays, "S1", ("e__minus__", "u"))
    assert expr is not None, "S1 -> e u partial width not found"

    ufo_width = safe_eval_width(expr, params)
    analytic = analytic_scalar_lq_width(params["MS1"], params["yRR11"])
    cmp = compare_width(analytic, ufo_width, rel_tol=0.02)
    assert cmp["passed"], cmp
    assert 7.0 < analytic < 8.0, analytic  # |y|^2 m/16pi = 0.25*1500/16pi ~ 7.46

    # Safe-eval rejects anything outside the whitelist.
    for bad in ("__import__('os').system('x')", "MS1.__class__", "open('x')"):
        try:
            safe_eval_width(bad, params)
            raise AssertionError(f"should have rejected: {bad}")
        except ValueError:
            pass
    print(f"[✓] Width gate passed (analytic {analytic:.4f} vs UFO {ufo_width:.4f} GeV)\n")
    return True


def _form_available() -> bool:
    from tools.form import FormRunner
    return FormRunner().check_available()[0]


def _validate_with_decay_crosscheck(ufo_dir, particles):
    rel = _write_dummy_fr()
    inst = mock.Mock()
    inst._run.return_value = json.dumps({"ok": True, "output_dir": str(ufo_dir)})
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            decay_crosscheck=particles,
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        return json.loads(tool._run())


def test_validate_decay_crosscheck() -> bool:
    """FeynRules' decays.py against widths recomputed with FORM.

    Z, t and S1 have channels computed on both sides and must agree. S1's
    only channel, S1 > e- u, goes through a fermion-number-violating vertex
    and needs charge-conjugate fermion flow.
    """
    print(">> Testing ValidateUFOModelTool decay cross-check (S1 fixture)...\n")
    if not _form_available():
        print("[–] SKIP: FORM unavailable\n")
        return True
    result = _validate_with_decay_crosscheck(_UFO_FIXTURE, ["Z", "t", "S1"])
    checks = {c["name"]: c for c in result["checks"] if c["name"].startswith("decay_crosscheck")}
    assert set(checks) == {"decay_crosscheck:Z", "decay_crosscheck:t", "decay_crosscheck:S1"}, checks
    assert all(c["passed"] for c in checks.values()), checks
    assert "11/11 channels agree" in checks["decay_crosscheck:Z"]["detail"], checks
    assert "1/1 channels agree" in checks["decay_crosscheck:S1"]["detail"], checks
    assert result["interaction_content_checked"] is False
    assert "not a correct Lagrangian" in result["what_was_checked"]
    print("[✓] Decay cross-check passed\n")
    return True


def test_validate_decay_crosscheck_catches_a_wrong_width() -> bool:
    """A decays.py width doubled by hand must fail the check, naming it."""
    import shutil
    import tempfile
    print(">> Testing that the decay cross-check catches a wrong width...\n")
    if not _form_available():
        print("[–] SKIP: FORM unavailable\n")
        return True
    with tempfile.TemporaryDirectory() as tmp:
        ufo = Path(tmp) / "UFO"
        shutil.copytree(_UFO_FIXTURE, ufo)
        text = (ufo / "decays.py").read_text()
        # Double the Z -> e- e+ width, inside the Z's own Decay block (the
        # Higgs block lists the same final state first).
        start = text.index("Decay_Z = Decay(")
        key = "(P.e__minus__,P.e__plus__):'"
        at = text.index(key, start) + len(key)
        text = text[:at] + "2*" + text[at:]
        (ufo / "decays.py").write_text(text)
        result = _validate_with_decay_crosscheck(ufo, ["Z"])
    check = next(c for c in result["checks"] if c["name"] == "decay_crosscheck:Z")
    assert check["passed"] is False, check
    assert "DISAGREE" in check["detail"] and "e+ e-" in check["detail"], check
    print("[✓] Wrong width caught\n")
    return True


def test_validate_width_gate_wired() -> bool:
    print(">> Testing ValidateUFOModelTool width-gate wiring (S1 fixture, mocked UFO)...\n")
    rel = _write_dummy_fr()
    gate = json.dumps(
        {
            "particle": "S1",
            "finals": ["e__minus__", "u"],
            "formula": "scalar_lq",
            "mass_param": "MS1",
            "coupling_param": "yRR11",
            "rel_tol": 0.02,
        }
    )
    inst = mock.Mock()
    inst._run.return_value = json.dumps({"ok": True, "output_dir": str(_UFO_FIXTURE)})
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            feynrules_model_json=json.dumps(_S1_MODEL),
            width_gate=gate,
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        result = json.loads(tool._run())

    gate_checks = [c for c in result["checks"] if c["name"].startswith("width_gate")]
    assert gate_checks, result
    assert gate_checks[0]["passed"] is True, gate_checks
    assert "GeV" in gate_checks[0]["detail"], gate_checks

    # A channel that isn't in the UFO must fail (not error out the whole run).
    bad_gate = json.loads(gate)
    bad_gate["finals"] = ["mu__minus__", "c"]
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            feynrules_model_json=json.dumps(_S1_MODEL),
            width_gate=json.dumps(bad_gate),
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        bad_result = json.loads(tool._run())
    bad_check = [c for c in bad_result["checks"] if c["name"].startswith("width_gate")][0]
    assert bad_check["passed"] is False, bad_check
    assert bad_result["passed"] is False, bad_result
    print("[✓] Width-gate wiring test passed\n")
    return True


def test_validate_physics_checks_merged_mocked() -> bool:
    print(">> Testing ValidateUFOModelTool merges wl:* + particle_props (mocked UFO)...\n")
    rel = _write_dummy_fr()
    inst = mock.Mock()
    inst._run.return_value = json.dumps(
        {
            "ok": True,
            "output_dir": str(_UFO_FIXTURE),
            "checks": [
                {"name": "hermiticity", "passed": True, "detail": "hermitian"},
                {"name": "mass_spectrum", "passed": True, "detail": "ok"},
            ],
        }
    )
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path=rel,
            feynrules_model_json=json.dumps(_S1_MODEL),
            base_directory=str(TEST_DIR),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        result = json.loads(tool._run())
    names = {c["name"]: c["passed"] for c in result["checks"]}
    assert names.get("wl:hermiticity") is True, names
    assert names.get("particle_props:S1") is True, names
    assert result["passed"] is True, result
    print("[✓] Physics-checks merge test passed\n")
    return True


_INERT_PARTICLES = """\
e__minus__ = Particle(pdg_code=11, name='e-', antiname='e+', spin=2, color=1, charge=-1)
e__plus__ = e__minus__.anti()
W__plus__ = Particle(pdg_code=24, name='W+', antiname='W-', spin=3, color=1, charge=1)
W__minus__ = W__plus__.anti()
a = Particle(pdg_code=22, name='a', antiname='a', spin=3, color=1, charge=0)
G0 = Particle(pdg_code=250, name='G0', antiname='G0', spin=1, color=1, charge=0, goldstone=True)
ghA = Particle(pdg_code=9000001, name='ghA', antiname='ghA~', spin=-1, color=1, charge=0)
N = Particle(pdg_code=9000011, name='N', antiname='N~', spin=2, color=1, charge=0)
N__tilde__ = N.anti()
"""

# N's only vertex has a Goldstone in it, which is not a physical interaction.
_INERT_VERTICES = """\
V_1 = Vertex(name='V_1', particles=[P.e__plus__, P.e__minus__, P.a])
V_2 = Vertex(name='V_2', particles=[P.N__tilde__, P.N, P.G0])
"""


def _validate_fixture_ufo(vertices: str, particles: str = _INERT_PARTICLES) -> dict:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ufo = Path(tmp)
        for fname in ("__init__.py", "parameters.py", "couplings.py"):
            (ufo / fname).write_text("# ufo\n")
        (ufo / "particles.py").write_text(particles)
        (ufo / "vertices.py").write_text(vertices)
        inst = mock.Mock()
        inst._run.return_value = json.dumps({"ok": True, "output_dir": str(ufo)})
        with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
            tool = ValidateUFOModelTool(
                model_path=_write_dummy_fr(),
                lagrangian="LSM + LN",
                base_directory=str(TEST_DIR),
                feynrules_path="/fr",
                wolframscript_path="wolframscript",
            )
            return json.loads(tool._run())


def test_new_particle_without_vertex_fails() -> bool:
    print(">> Testing that a new particle in no physical vertex fails validation...\n")
    result = _validate_fixture_ufo(_INERT_VERTICES)
    check = next(c for c in result["checks"] if c["name"] == "new_particles_interact")
    assert check["passed"] is False, check
    assert "['N']" in check["detail"] and "'LSM + LN'" in check["detail"], check
    assert "ghA" not in check["detail"] and "G0" not in check["detail"], check
    assert result["passed"] is False and result["structure_ok"] is False, result
    print("[✓] Inert new particle caught\n")
    return True


def test_new_particle_with_vertex_passes() -> bool:
    print(">> Testing that a new particle in a physical vertex passes...\n")
    # Only the antiparticle is cited; that is enough.
    vertices = _INERT_VERTICES + (
        "V_3 = Vertex(name='V_3', particles=[P.N__tilde__, P.e__minus__, P.W__plus__])\n")
    result = _validate_fixture_ufo(vertices)
    check = next(c for c in result["checks"] if c["name"] == "new_particles_interact")
    assert check["passed"] is True, check
    assert result["passed"] is True, result
    print("[✓] Interacting new particle passes\n")
    return True


def test_goldstone_flagged_goldstoneboson_is_not_new() -> bool:
    print(">> Testing that a Goldstone flagged goldstoneboson=True is not a new particle...\n")
    # MadGraph's own models flag Goldstones this way, under names like phi0.
    particles = _INERT_PARTICLES + (
        "phi0 = Particle(pdg_code=250, name='phi0', antiname='phi0', spin=1, color=1, "
        "charge=0, goldstoneboson=True)\n")
    vertices = _INERT_VERTICES + (
        "V_3 = Vertex(name='V_3', particles=[P.N__tilde__, P.e__minus__, P.W__plus__])\n")
    result = _validate_fixture_ufo(vertices, particles)
    check = next(c for c in result["checks"] if c["name"] == "new_particles_interact")
    assert check["passed"] is True, check
    print("[✓] goldstoneboson=True Goldstone not counted as new\n")
    return True


_DUP_FR = """\
M$Parameters = {
  (*
  MX == { ParameterType -> External, Value -> 1 },
  *)
  MX == {
    ParameterType -> External,
    Value -> 1000
  },
  gX == {
    ParameterType -> External,
    Value -> 0.1
  }
};
M$ClassesDescription = {
  S[100] == {
    ClassName -> X,
    Mass -> {MX, 1000},
    Width -> {WX, 1}
  }
};
"""


def _param(var: str, value: str) -> str:
    return (f"{var} = Parameter(name = '{var}',\n"
            f"                nature = 'external',\n"
            f"                type = 'real',\n"
            f"                value = {value})\n\n")


def _write_import_ufo(ufo_dir: Path, parameters: str, order: str = "{'NP':1}") -> None:
    _make_fake_ufo(ufo_dir, particle_names=("X",))
    (ufo_dir / "parameters.py").write_text(parameters)
    (ufo_dir / "couplings.py").write_text(
        "GC_1 = Coupling(name = 'GC_1',\n"
        "                value = 'complex(0,1)*gX',\n"
        f"                order = {order})\n")


def test_validate_names_fr_lines_of_duplicate_parameter() -> bool:
    print(">> Testing ufo:parameter_names names the .fr declarations...\n")
    base = Path(tempfile.mkdtemp(prefix="validate_dup_"))
    (base / "dup.fr").write_text(_DUP_FR)
    ufo_dir = base / "UFO"
    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("gX", "0.1") + _param("MX", "1000."))
    inst = mock.Mock()
    inst._run.return_value = json.dumps({"ok": True, "output_dir": str(ufo_dir)})
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst):
        tool = ValidateUFOModelTool(
            model_path="dup.fr",
            base_directory=str(base),
            feynrules_path="/fr",
            wolframscript_path="wolframscript",
        )
        result = json.loads(tool._run())
    check = [c for c in result["checks"] if c["name"] == "ufo:parameter_names"][0]
    assert check["passed"] is False and result["structure_ok"] is False, check
    assert [x["ufo_line"] for x in check["locations"]] == [1], check
    assert "MX (parameters.py lines 1, 11;" in check["detail"], check
    fr = check["locations"][0]["fr_lines"]
    assert [x["line"] for x in fr] == [5, 17], fr
    assert "Value -> 1000" in fr[0]["text"], fr

    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("gX", "0.1"))
    assert VT.check_parameter_names(str(ufo_dir), _DUP_FR)["passed"] is True
    shutil.rmtree(base)
    print("[✓] Duplicate-parameter test passed\n")
    return True


def test_coupling_orders_names_fr_parameters() -> bool:
    print(">> Testing ufo:coupling_orders names the parameters behind a '1' order...\n")
    ufo_dir = Path(tempfile.mkdtemp(prefix="validate_order_"))
    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("gX", "0.1"), order="{'1':1}")
    check = VT.check_coupling_orders(str(ufo_dir), _DUP_FR)
    assert check["passed"] is False, check
    loc = check["locations"][0]
    assert (loc["ufo_file"], loc["ufo_object"]) == ("couplings.py", "GC_1"), loc
    assert [(x["line"], x["symbol"]) for x in loc["fr_lines"]] == [(9, "gX")], loc
    shutil.rmtree(ufo_dir)
    print("[✓] Coupling-order test passed\n")
    return True


def test_fr_lines_give_the_whole_declaration() -> bool:
    print(">> Testing fr_lines carries a long .fr declaration to its closing brace...\n")
    ufo_dir = Path(tempfile.mkdtemp(prefix="validate_long_"))
    _write_import_ufo(ufo_dir, _param("gX", "0.1"), order="{'1':1}")
    fr = ("M$Parameters = {\n  gX == {\n    ParameterType -> External,\n"
          + "".join(f"    Description -> \"line {k}\",\n" for k in range(25))
          + "    InteractionOrder -> {NP, 1}\n  }\n};\n")
    loc = VT.check_coupling_orders(str(ufo_dir), fr)["locations"][0]
    assert loc["fr_lines"][0]["text"].endswith("InteractionOrder -> {NP, 1}\n  }"), loc
    shutil.rmtree(ufo_dir)
    print("[✓] Long-declaration test passed\n")
    return True


def test_fr_lines_ignore_braces_in_strings() -> bool:
    print(">> Testing a quoted brace does not end or extend a .fr declaration...\n")
    ufo_dir = Path(tempfile.mkdtemp(prefix="validate_brace_"))
    _write_import_ufo(ufo_dir, _param("gX", "0.1"), order="{'1':1}")
    fr = ("M$Parameters = {\n  gX == {\n    Description -> \"a brace\n } on line two\",\n    TeX -> \"{\",\n"
          "    Value -> 0.1\n  },\n  hX == {\n    Value -> 0.2\n  }\n};\n")
    loc = VT.check_coupling_orders(str(ufo_dir), fr)["locations"][0]
    assert loc["fr_lines"][0]["text"].endswith("Value -> 0.1\n  },"), loc
    shutil.rmtree(ufo_dir)
    print("[✓] Quoted-brace test passed\n")
    return True


def test_validate_trace_leaves_out_what_a_check_lists() -> bool:
    print(">> Testing the MadGraph trace leaves out objects a ufo:* check lists...\n")
    base = Path(tempfile.mkdtemp(prefix="validate_located_"))
    (base / "dup.fr").write_text(_DUP_FR)
    mg5 = base / "mg5" / "bin" / "mg5_aMC"
    mg5.parent.mkdir(parents=True)
    mg5.write_text("")
    ufo_dir = base / "UFO"
    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("gX", "0.1") + _param("MX", "1000."))
    inst = mock.Mock()
    inst._run.return_value = json.dumps({"ok": True, "output_dir": str(ufo_dir)})
    rejected = mock.Mock(stdout="InvalidModel: name MX define multiple time. "
                                "Please correct the UFO model!\n", stderr="")
    with mock.patch.object(VT, "FeynRulesToUFOTool", return_value=inst), \
            mock.patch("subprocess.run", return_value=rejected):
        result = json.loads(ValidateUFOModelTool(
            model_path="dup.fr", base_directory=str(base), feynrules_path="/fr",
            wolframscript_path="wolframscript", madgraph_check=True,
            mg5_path=str(base / "mg5"))._run())
    by = {c["name"]: c for c in result["checks"]}
    assert by["ufo:parameter_names"]["locations"][0]["ufo_object"] == "MX", by
    assert by["madgraph:import"]["passed"] is False, by
    assert by["madgraph:import"]["trace"] == [], by
    shutil.rmtree(base)
    print("[✓] Located-trace test passed\n")
    return True


def test_import_trace_from_mg5_debug() -> bool:
    print(">> Testing the MadGraph import trace (fake MG5_debug)...\n")
    ufo_dir = Path(tempfile.mkdtemp(prefix="validate_trace_"))
    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("gX", "1/Sqrt(3)"))
    probe = "/tmp/mg5imp_abc/UFO_trace"
    log = (
        "Traceback (most recent call last):\n"
        '  File "/opt/MG5_aMC/models/__init__.py", line 99, in load_model\n'
        f'  File "{probe}/__init__.py", line 2, in <module>\n'
        f'  File "{probe}/parameters.py", line 9, in <module>\n'
        "    value = 1/Sqrt(3))\n"
        f'  File "{probe}/object_library.py", line 268, in __init__\n'
        "NameError: name 'Sqrt' is not defined\n"
        "Traceback (most recent call last):\n"
        '  File "/opt/MG5_aMC/models/__init__.py", line 101, in load_model\n'
        "models.UFOError: invalid syntax (object_library.py, line 268)\n"
    )
    trace = VT._import_trace(str(ufo_dir), probe, log,
                             "name 'Sqrt' is not defined", _DUP_FR)
    assert [(t["ufo_file"], t["ufo_line"], t["ufo_object"]) for t in trace] == [
        ("parameters.py", 9, "gX")], trace
    assert [x["line"] for x in trace[0]["fr_lines"]] == [9], trace
    # A traceback frame stays even when a ufo:* check lists its object.
    trace = VT._import_trace(str(ufo_dir), probe, log, "name 'Sqrt' is not defined",
                             _DUP_FR, located={("parameters.py", "gX")})
    assert [t["ufo_object"] for t in trace] == ["gX"], trace

    _write_import_ufo(ufo_dir, _param("MX", "1000.") + _param("MX", "1000."))
    trace = VT._import_trace(str(ufo_dir), probe, "",
                             "name MX define multiple time. Please correct the UFO model!",
                             _DUP_FR)
    assert [(t["ufo_line"], t["ufo_object"]) for t in trace] == [(1, "MX"), (6, "MX")], trace
    assert ["text" in x for t in trace for x in t["fr_lines"]] == [True, True, False, False], trace

    mg5_frames_only = ("Traceback (most recent call last):\n"
                       '  File "/opt/MG5_aMC/models/import_ufo.py", line 1840, in add_interaction\n')
    trace = VT._import_trace(str(ufo_dir), probe, mg5_frames_only,
                             "Odd number of fermion in vertex: [11, 2]", _DUP_FR)
    assert trace == [], trace
    shutil.rmtree(ufo_dir)
    print("[✓] Import-trace test passed\n")
    return True


try:
    import pytest

    @pytest.fixture(autouse=True, scope="module")
    def _fresh_test_dir():
        """Under pytest, start from and leave behind an empty TEST_DIR."""
        shutil.rmtree(TEST_DIR, ignore_errors=True)
        yield
        shutil.rmtree(TEST_DIR, ignore_errors=True)
except ImportError:  # run as a script
    pass


def cleanup_test_files() -> None:
    print("\n>> Cleaning up test files...\n")
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
        print(f"[✓] Removed: {TEST_DIR.name}\n")
    else:
        print("[i] No test files to clean up\n")


TESTS = [
    test_check_ufo_files,
    test_check_particles_present,
    test_expected_particle_names,
    test_validate_missing_model,
    test_validate_success_mocked,
    test_validate_failure_mocked,
    test_parse_particles_returns_antiparticles,
    test_vertex_inventory_classification,
    test_ufo_parser_particles,
    test_check_particle_properties,
    test_width_gate_s1,
    test_validate_width_gate_wired,
    test_validate_decay_crosscheck,
    test_validate_decay_crosscheck_catches_a_wrong_width,
    test_validate_physics_checks_merged_mocked,
    test_new_particle_without_vertex_fails,
    test_new_particle_with_vertex_passes,
    test_goldstone_flagged_goldstoneboson_is_not_new,
    test_validate_names_fr_lines_of_duplicate_parameter,
    test_coupling_orders_names_fr_parameters,
    test_fr_lines_give_the_whole_declaration,
    test_fr_lines_ignore_braces_in_strings,
    test_import_trace_from_mg5_debug,
    test_validate_trace_leaves_out_what_a_check_lists,
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run tests for the validate toolkit")
    parser.add_argument("--keep-files", action="store_true", help="Keep test-generated files")
    args = parser.parse_args()

    all_passed = True
    for test in TESTS:
        try:
            if not test():
                all_passed = False
        except Exception as e:  # noqa: BLE001
            print(f"[✗] {test.__name__} failed: {e}\n")
            all_passed = False

    if not args.keep_files:
        cleanup_test_files()
    else:
        print("\n[i] Keeping test files (--keep-files set)\n")

    if all_passed:
        print("[✓] All tests passed!\n")
        sys.exit(0)
    print("[✗] Some tests failed!\n")
    sys.exit(1)
