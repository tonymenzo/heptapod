"""
# validate_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Validate a generated FeynRules .fr model.

Compiles the .fr to a UFO via the existing FeynRulesToUFOTool (the deterministic
verifier), then runs structural checks: UFO generation succeeded, the expected
UFO Python files exist, and every declared new particle actually appears in the
UFO. A "failed" validation is a normal structured result (passed=False), not a
tool error — the driving agent uses it to run its repair loop. Deeper physics
checks (cross sections/widths) are left to MadGraph via the workflow.

This is the UFO-side half of model validation: it runs after WriteUFO and
inspects what was produced. The Lagrangian-side half -- hermiticity, diagonal
kinetic and mass terms, the mass spectrum -- runs before any UFO exists and
lives in ValidateLagrangianTool and lagrangian_checks.py.
"""

import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.feynrules import FeynRulesToUFOTool
from tools.feynrules.feynrules import (
    _new_particles_without_vertex,
    _no_vertex_message,
    _vertex_inventory,
)
from tools.ufo import check_particle_properties
from tools.ufo import (
    analytic_scalar_lq_width,
    compare_width,
    duplicate_parameters,
    find_partial_width,
    object_at,
    parse_decays,
    parse_external_params,
    safe_eval_width,
    ufo_objects,
    unordered_couplings,
)

SCHEMA_VERSION = "model-validation-1.3"

EXPECTED_UFO_FILES = [
    "__init__.py",
    "particles.py",
    "parameters.py",
    "vertices.py",
    "couplings.py",
]

# UFO files scanned for particle-name presence.
_SCAN_FILES = ["particles.py", "parameters.py", "vertices.py", "couplings.py"]


def _safe_join(base_directory: str, rel_or_abs: str) -> Optional[str]:
    if not rel_or_abs:
        return None
    base = os.path.realpath(base_directory)
    full = os.path.realpath(os.path.join(base, rel_or_abs))
    if full != base and not full.startswith(base + os.sep):
        return None
    return full


def check_ufo_files(ufo_dir: str) -> List[dict]:
    """One check per expected UFO file: present or not."""
    return [
        {
            "name": f"ufo_file:{fname}",
            "passed": os.path.isfile(os.path.join(ufo_dir, fname)),
            "detail": fname,
        }
        for fname in EXPECTED_UFO_FILES
    ]


def _scan_ufo_text(ufo_dir: str) -> str:
    parts: List[str] = []
    for fname in _SCAN_FILES:
        path = os.path.join(ufo_dir, fname)
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    parts.append(fh.read())
            except OSError:
                continue
    return "\n".join(parts)


def check_particles_present(ufo_dir: str, names: List[str]) -> List[dict]:
    """One check per name: does it appear anywhere in the UFO python files."""
    text = _scan_ufo_text(ufo_dir)
    checks: List[dict] = []
    for name in names:
        if not name:
            continue
        checks.append(
            {
                "name": f"particle_in_ufo:{name}",
                "passed": name in text,
                "detail": f"expected '{name}' in UFO output",
            }
        )
    return checks


def _expected_particle_names(feynrules_model_json: Optional[str]) -> List[str]:
    """Physical (non-unphysical) particle names to look for in the UFO."""
    if not feynrules_model_json:
        return []
    data = json.loads(feynrules_model_json)
    names: List[str] = []
    for p in data.get("particles", []):
        if p.get("unphysical"):
            continue
        # ClassName is the FeynRules symbol; particle_name is the MG5 label.
        for key in ("class_name", "particle_name"):
            v = p.get(key)
            if isinstance(v, str) and v:
                names.append(v)
                break
    return names


_FR_COMMENT = re.compile(r"\(\*.*?\*\)", re.S)
_FR_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
_FR_DECLARING_KEYS = ("ClassName", "ClassMembers", "Mass", "Width",
                      "ParticleName", "AntiParticleName")
# A tensor parameter reaches the UFO one component at a time: yRR1x2 is yRR.
_COMPONENT = re.compile(r"^([A-Za-z]\w*?[A-Za-z_])\d+(?:x\d+)*$")
# Frames that every UFO import passes through, whatever broke.
_UFO_WRAPPER_FILES = {"__init__.py", "object_library.py", "function_library.py"}


def _fr_lines(fr_text: str, symbols: List[str], uses: List[str] = ()) -> List[dict]:
    """.fr lines that declare each symbol, and the lines that mention each of `uses`.

    A ``symbol == {`` declaration is returned with its whole block, since the
    option that matters (Value, InteractionOrder, BlockName) is on a later line.
    """
    def blank(m):
        return re.sub(r"[^\n]", " ", m.group())

    code = _FR_COMMENT.sub(blank, fr_text)
    # Braces are counted with strings blanked too; a string can span lines.
    raw, lines, bare = (fr_text.splitlines(), code.splitlines(),
                        _FR_STRING.sub(blank, code).splitlines())
    found: Dict[int, dict] = {}

    def word(s):
        return rf"(?<![\w$]){re.escape(s)}(?![\w$])"

    def declarations(s):
        head = re.compile(rf"^\s*{re.escape(s)}\s*==\s*\{{")
        keyed = re.compile(rf"\b(?:{'|'.join(_FR_DECLARING_KEYS)})\s*->.*{word(s)}")
        return [i for i, ln in enumerate(lines) if head.match(ln) or keyed.search(ln)]

    def add(i, s):
        text, depth = [], 0
        if re.match(rf"^\s*{re.escape(s)}\s*==", lines[i]):
            for j in range(i, len(lines)):
                text.append(raw[j].rstrip())
                depth += bare[j].count("{") - bare[j].count("}")
                if depth <= 0:
                    break
        else:
            text = [raw[i].strip()]
        found.setdefault(i, {"line": i + 1, "symbol": s, "text": "\n".join(text)})

    for s in dict.fromkeys(symbols):
        hits = declarations(s)
        base = _COMPONENT.match(s)
        if not hits and base:
            s, hits = base.group(1), declarations(base.group(1))
        for i in hits:
            add(i, s)
    for s in dict.fromkeys(uses):
        for i in [i for i, ln in enumerate(lines) if re.search(word(s), ln)][:3]:
            add(i, s)
    return [found[i] for i in sorted(found)]


def _locate(ufo_dir: str, obj: Optional[dict], fr_text: str, file: str = "",
            line: int = 0, uses: List[str] = ()) -> dict:
    """A UFO location with its object, and the .fr lines behind it.

    The .fr is searched for the object's own name and for every parameter its
    text mentions, so a coupling leads to the parameters it is built from and a
    particle to its mass and width.
    """
    params = {p["var"] for p in ufo_objects(ufo_dir, "parameters.py")}
    symbols: List[str] = []
    if obj:
        symbols = [obj["var"], obj["name"].replace("~", "")]
        symbols += [w for w in re.findall(r"[A-Za-z_]\w*", obj["text"]) if w in params]
    return {
        "ufo_file": obj["file"] if obj else file,
        "ufo_line": line or (obj["line"] if obj else 0),
        "ufo_object": obj["var"] if obj else None,
        "ufo_text": (obj["text"] if obj else "")[:800],
        "fr_lines": _fr_lines(fr_text, symbols, uses) if fr_text else [],
    }


def _fr_text_once(locations: List[dict]) -> List[dict]:
    """Keep the text of each .fr line in the first location that shows it only."""
    shown = set()
    for loc in locations:
        for fr in loc["fr_lines"]:
            if fr["line"] in shown:
                fr.pop("text")
            shown.add(fr["line"])
    return locations


def _fr_where(loc: dict) -> str:
    lines = [str(x["line"]) for x in loc["fr_lines"]]
    return f".fr line {', '.join(lines)}" if lines else "no .fr declaration found"


def check_parameter_names(ufo_dir: str, fr_text: str = "") -> dict:
    """ufo:parameter_names -- fails when parameters.py defines a name twice,
    which MadGraph rejects ("name X define multiple time"). One location per
    repeated name, at its first definition; detail lists every definition."""
    dups = duplicate_parameters(ufo_dir)
    if not dups:
        return {"name": "ufo:parameter_names", "passed": True,
                "detail": "every parameter name in parameters.py is defined once",
                "locations": []}
    locations, parts = [], []
    for name, objs in dups.items():
        loc = _locate(ufo_dir, objs[0], fr_text)
        locations.append(loc)
        parts.append(f"{name} (parameters.py lines "
                     f"{', '.join(str(o['line']) for o in objs)}; {_fr_where(loc)})")
    return {
        "name": "ufo:parameter_names",
        "passed": False,
        "detail": ("MadGraph will reject parameters defined more than once: "
                   + "; ".join(parts) + ". Declare each name once across the "
                   "loaded .fr files: a mass or width set by Mass -> {M, value} "
                   "or Width -> {W, value} in a particle class must not also be "
                   "in M$Parameters, and an SM parameter must not be declared "
                   "again. locations lists the .fr lines."),
        "locations": _fr_text_once(locations),
    }


def check_coupling_orders(ufo_dir: str, fr_text: str = "") -> dict:
    """ufo:coupling_orders -- fails on a coupling whose order is {'1': n},
    which MadGraph rejects ("Some couplings have '1' order")."""
    bad = unordered_couplings(ufo_dir)
    if not bad:
        return {"name": "ufo:coupling_orders", "passed": True,
                "detail": "no coupling in couplings.py has the placeholder order '1'",
                "locations": []}
    parts = [f"{c['var']} order {c['order']} from {', '.join(c['parameters']) or 'no parameter'}"
             for c in bad]
    return {
        "name": "ufo:coupling_orders",
        "passed": False,
        "detail": ("MadGraph will reject couplings with the placeholder order '1': "
                   + "; ".join(parts) + ". FeynRules writes order {'1': 1} when "
                   "the InteractionOrders of a coupling's parameters multiply "
                   "to 1: none of them has one, or they cancel, e.g. {NP, -1} "
                   "times {NP, 1}. Give the parameters InteractionOrders so that "
                   "each coupling has a positive total, e.g. {NP, 1} with NP in "
                   "M$InteractionOrderHierarchy. locations lists the .fr "
                   "declarations of those parameters."),
        "locations": _fr_text_once([_locate(ufo_dir, c, fr_text) for c in bad]),
    }


def _import_trace(ufo_dir: str, probe: str, log: str, message: str,
                  fr_text: str, located: Set[Tuple[str, str]] = frozenset()) -> List[dict]:
    """Where in the UFO a failed MadGraph import broke, and the .fr lines behind it.

    `log` is MG5_debug and the console output of the import of `probe`, a copy
    of `ufo_dir`. Locations come from the deepest traceback frame inside the
    UFO, from UFO objects that `message` names, and, for a '1' order, from the
    couplings that carry it. Objects in `located`, as (file, var), are left
    out of the message-named ones: a failed ufo:* check already lists them.
    A traceback frame is kept, since neither ufo:* defect raises inside the
    UFO's own files.
    """
    undefined = re.findall(r"name '(\w+)' is not defined", message)
    trace: List[dict] = []
    seen = set()
    frame = re.compile(rf'File "{re.escape(probe)}/(\w+\.py)", line (\d+)')
    for chunk in log.split("Traceback (most recent call last)"):
        frames = [(f, int(n)) for f, n in frame.findall(chunk)
                  if f not in _UFO_WRAPPER_FILES]
        if frames:
            f, n = frames[-1]
            obj = object_at(ufo_dir, f, n)
            seen.add((f, obj["line"] if obj else n))
            trace.append(_locate(ufo_dir, obj, fr_text, file=f, line=n, uses=undefined))
            break

    objects = [o for f in ("parameters.py", "particles.py", "couplings.py")
               for o in ufo_objects(ufo_dir, f)]
    # A one-letter word is a particle (a, g, t) as often as it is English.
    words = {w for w in re.findall(r"[A-Za-z_][\w~+-]*", message) if len(w) > 1}
    named = [o for o in objects if o["var"] in words or o["name"] in words]
    if "'1' order" in message:
        named += unordered_couplings(ufo_dir)
    for o in named:
        if (o["file"], o["line"]) not in seen and (o["file"], o["var"]) not in located:
            seen.add((o["file"], o["line"]))
            trace.append(_locate(ufo_dir, o, fr_text))
    return _fr_text_once(trace)


class ValidateUFOModelTool(BaseTool):
    """
    Validate a FeynRules .fr model by compiling it to a UFO and checking it.

    Runs take minutes (Wolfram compile; MadGraph import when enabled). If
    submitjob and jobstatus are also served (heptapod's `jobs` bundle, which a
    loadout may well exclude), prefer submitjob(tool_name="validateufomodel",
    ...) and poll jobstatus so the channel is never blocked. Calling this tool
    directly is correct whenever they are not there -- check the tools you have
    rather than taking this sentence as a promise that they exist.

    Runs FeynRulesToUFOTool on the .fr, then reports structured pass/fail checks:
      - ufo_generation: did the .fr compile to a UFO (Mathematica/FeynRules)?
      - ufo_file:<name>: are the expected UFO python files present?
      - particle_in_ufo:<name>: does each declared new particle appear in the UFO
        (when feynrules_model_json is provided)?
      - new_particles_interact: is every new particle (not a Standard Model
        state, ghost or Goldstone) in at least one physical vertex? An
        interaction term left out of the total, or one that expands to zero,
        is lost without a message, and the first passes every other check.
      - ufo:parameter_names: is each parameter name defined once? MadGraph
        rejects a repeat ("name X define multiple time"); the usual cause is a
        mass declared both in its particle class and in M$Parameters.
      - ufo:coupling_orders: does any coupling have the placeholder order '1'?
        MadGraph rejects order {'1': 1}, which FeynRules writes when the
        InteractionOrders of the coupling's parameters are missing or cancel.
      - madgraph:import (when madgraph_check is set): does the UFO load? On a
        failure its "trace" lists where it broke: the traceback frame, and
        the objects the error names, less those a failed ufo:* check lists.
    The two ufo:* checks run whether or not MadGraph does. Each carries
    "locations": the UFO file, line and object, and "fr_lines", the lines of
    model_path that declare that object or the parameters it is built from.

    Input:
        model_path: Path to the .fr file, relative to base_directory.
        output_dir: UFO output dir, relative to base_directory (default "UFO_validate").
        feynrules_model_json: Optional FeynRulesModel JSON (or the generator's
            output) used to cross-check that declared particles reached the UFO.
        timeout_sec: Walltime for the Mathematica run (default 1800).

    State:
        base_directory, feynrules_path, wolframscript_path.

    Returns JSON:
        {"status": "ok", "schema": "model-validation-1.3", "passed": bool,
         "checks": [{"name","passed","detail"}, ...], "ufo_dir": "...",
         "feynrules_log": "<stderr tail on failure>"}
    ufo:* checks add "locations" and a failed madgraph:import adds "trace",
    both lists of {"ufo_file", "ufo_line", "ufo_object", "ufo_text",
    "fr_lines": [{"line", "symbol", "text"}]}. A .fr line has "text" only in
    the first entry of its list that shows it.
    On a genuine tool error (e.g. model file missing) returns a formatted error.
    """

    # ======================== Runtime fields ======================== #
    vertex_inventory: Optional[str] = RuntimeField(
        default="new_physics",
        description=(
            "Return the compiled model's interactions: 'new_physics' (default), "
            "'full' or 'none'. This tool's own checks are existence checks; the "
            "inventory is where the model's actual content shows up"))
    lagrangian: Optional[str] = RuntimeField(
        default=None,
        description=(
            "Total Lagrangian expression for the model, e.g. 'LSM + LBSM'. "
            "Passed through to FeynRulesToUFOTool, which will not guess it; "
            "omit only to have the compile report the model's own symbols"))
    load_sm: Optional[bool] = RuntimeField(
        default=None,
        description=(
            "Load FeynRules' SM.fr alongside the model file (default true). "
            "Set false for a model that does not extend the SM"))
    model_path: str = RuntimeField(
        description="Path to the .fr model file, relative to base_directory"
    )
    output_dir: Optional[str] = RuntimeField(
        default="UFO_validate", description="UFO output dir relative to base_directory"
    )
    feynrules_model_json: Optional[str] = RuntimeField(
        default=None,
        description="Optional FeynRulesModel JSON to cross-check particle content",
    )
    timeout_sec: Optional[int] = RuntimeField(
        default=1800, description="Timeout for the Mathematica run (seconds)"
    )
    decay_crosscheck: Optional[List[str]] = RuntimeField(
        default=None,
        description="Particles whose FeynRules partial widths (decays.py) to recompute "
        "independently with FORM from the UFO's vertices, e.g. ['S1'], or ['all'] for "
        "every particle decays.py lists. Each becomes a decay_crosscheck:<particle> "
        "check that fails on any disagreement. This checks that the UFO was exported "
        "and reads consistently; it does not validate the Lagrangian. Needs FORM",
    )
    symmetry_checks: Optional[bool] = RuntimeField(
        default=True,
        description="Run FeynRules' consistency checks (hermiticity, diagonal "
        "kinetic and mass terms, mass spectrum) during UFO generation and "
        "surface them as wl:* checks. These are Lagrangian-level checks; they "
        "do not inspect interaction content, which is what vertex_inventory is "
        "for",
    )
    physics_checks: Optional[bool] = RuntimeField(
        default=None,
        description="Deprecated alias for symmetry_checks. The old name read as "
        "a claim that the tool verified the model's physics, which it does not "
        "and which the payload denied in the same breath",
    )
    width_gate: Optional[str] = RuntimeField(
        default=None,
        description="Optional JSON spec for an analytic decay-width cross-check, "
        'e.g. {"particle":"S1","finals":["e__minus__","u"],"formula":"scalar_lq",'
        '"mass_param":"MS1","coupling_param":"yRR11","rel_tol":0.02}. When set and '
        "the UFO built, compares the UFO partial width to the closed form and "
        "reports it as a width_gate:* check.",
    )
    madgraph_check: Optional[bool] = RuntimeField(
        default=False,
        description="Import the generated UFO into MadGraph5 (import model) and "
        "report whether it loads, as a madgraph:import check. Surfaces the real "
        "MadGraph error (undefined symbol, duplicate name, bad syntax) so an agent "
        "can repair the model. Runs against a temporary copy, so the UFO you "
        "asked for is left untouched -- MadGraph otherwise rewrites it to "
        "Python 3 in place and leaves __pycache__/ and py3_model.pkl in it. "
        "Requires mg5_path to be configured.",
    )
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(description="Base sandbox directory")
    feynrules_path: str = StateField(description="Path to FeynRules installation root")
    wolframscript_path: str = StateField(description="Command/path to wolframscript")
    mg5_path: Optional[str] = StateField(
        default="", description="MG5_aMC install dir (for the optional MadGraph check)"
    )
    form_path: Optional[str] = StateField(
        default=None, description="FORM executable (for the optional decay cross-check)"
    )
    # ================================================================ #

    def _run(self) -> str:
        src = _safe_join(self.base_directory, self.model_path)
        if src is None:
            return self.format_error(
                error="Access Denied",
                reason="model_path escapes base_directory",
                context=self.model_path,
            )
        if not os.path.exists(src):
            return self.format_error(
                error="File Not Found",
                reason=".fr model file does not exist",
                context=self.model_path,
            )

        # Optional content cross-check names (parse early so bad JSON surfaces).
        try:
            expected_names = _expected_particle_names(self.feynrules_model_json)
        except (json.JSONDecodeError, AttributeError) as e:
            return self.format_error(
                error="Invalid Input",
                reason=f"feynrules_model_json is not valid: {e}",
            )

        # Compile .fr -> UFO via the existing tool (the real verifier).
        ufo_tool = FeynRulesToUFOTool(
            base_directory=self.base_directory,
            feynrules_path=self.feynrules_path,
            wolframscript_path=self.wolframscript_path,
            model_path=self.model_path,
            output_dir=self.output_dir or "UFO_validate",
            timeout_sec=self.timeout_sec or 1800,
            run_checks=bool(self.symmetry_checks
                            if self.physics_checks is None
                            else self.physics_checks),
            lagrangian=self.lagrangian,
            load_sm=self.load_sm,
        )
        raw = ufo_tool._run()

        checks: List[dict] = []
        ufo_dir: Optional[str] = None
        compile_checks: List[dict] = []
        compile_warnings: List[str] = []
        log_tail = ""
        try:
            ufo_res = json.loads(raw)
            ufo_ok = bool(ufo_res.get("ok"))
            ufo_dir = ufo_res.get("output_dir")
            compile_warnings = ufo_res.get("warnings") or []
            compile_checks = ufo_res.get("checks") or []
        except json.JSONDecodeError:
            # FeynRulesToUFOTool returns a plain-string format_error on failure.
            ufo_ok = False
            log_tail = raw.strip().splitlines()[0] if raw.strip() else ""

        checks.append(
            {
                "name": "ufo_generation",
                "passed": ufo_ok,
                "detail": "compiled .fr -> UFO" if ufo_ok else (log_tail or "failed"),
            }
        )

        decay_notes: List[str] = []
        if ufo_ok and ufo_dir and os.path.isdir(ufo_dir):
            checks.extend(check_ufo_files(ufo_dir))
            inert = _new_particles_without_vertex(ufo_dir)
            checks.append({
                "name": "new_particles_interact",
                "passed": not inert,
                "detail": (_no_vertex_message(inert, self.lagrangian) if inert
                           else "every new particle is in a physical vertex"),
            })
            with open(src, "r", encoding="utf-8", errors="replace") as fh:
                fr_text = fh.read()
            checks.append(check_parameter_names(ufo_dir, fr_text))
            checks.append(check_coupling_orders(ufo_dir, fr_text))
            if expected_names:
                checks.extend(check_particles_present(ufo_dir, expected_names))
            # Deep, property-level particle checks (spin/color/charge) from the
            # generated UFO vs the declared FeynRulesModel.
            if self.feynrules_model_json:
                try:
                    checks.extend(
                        check_particle_properties(
                            ufo_dir, json.loads(self.feynrules_model_json)
                        )
                    )
                except (json.JSONDecodeError, OSError):
                    pass
            # Analytic decay-width gate (opt-in via width_gate spec): compare a
            # UFO partial width to a textbook closed form to catch sign/norm errors.
            if self.width_gate:
                checks.append(self._width_gate_check(ufo_dir))
            # Full-chain: does the UFO actually load in MadGraph? (opt-in)
            if self.madgraph_check and self.mg5_path:
                located = {(loc["ufo_file"], loc["ufo_object"]) for c in checks
                           if c["name"].startswith("ufo:") for loc in c["locations"]}
                checks.append(self._madgraph_import_check(ufo_dir, fr_text, located))
            # FeynRules' widths recomputed from the vertices with FORM (opt-in).
            if self.decay_crosscheck:
                decay_checks, decay_notes = self._decay_crosscheck(ufo_dir)
                checks.extend(decay_checks)

        # Merge FeynRules symmetry checks (gauge invariance / Hermiticity) parsed
        # from the Mathematica run into named wl:* checks.
        for c in compile_checks:
            checks.append(
                {
                    "name": f"wl:{c.get('name', 'check')}",
                    "passed": bool(c.get("passed")),
                    "detail": c.get("detail", ""),
                }
            )

        passed = all(c["passed"] for c in checks) and ufo_ok

        # `structure_ok`, not `passed`. Every check above asks whether
        # something EXISTS -- the file is there, the particle name appears, the
        # model imports into MadGraph. None asks whether the physics is right.
        # `passed: true` next to "UFO loaded in MadGraph (19 particles)" reads
        # like a physics endorsement of a model whose interaction content was
        # never examined. The name says what is tested, and vertex_inventory
        # carries the content so the caller can check the part this tool does
        # not.
        result = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "structure_ok": passed,
            "interaction_content_checked": False,
            # Retained so existing callers keep working; prefer
            # interaction_content_checked, which says which physics.
            "physics_checked": False,
            "what_was_checked": (
                "Existence and structure only: expected UFO files present, "
                "declared particles reached the UFO with the right quantum "
                "numbers, every new particle is in at least one physical vertex, and "
                "(when enabled) the model imports into MadGraph. Which "
                "interactions those are, and their couplings, is not verified "
                "-- see vertex_inventory for what the model actually couples."
            ),
            # Retained so existing callers keep working; prefer structure_ok.
            "passed": passed,
            "checks": checks,
            "vertex_inventory": (
                _vertex_inventory(ufo_dir, self.vertex_inventory or "new_physics")
                if ufo_dir and os.path.isdir(ufo_dir) else None
            ),
            "ufo_dir": (
                os.path.relpath(ufo_dir, os.path.realpath(self.base_directory))
                if ufo_dir and os.path.isdir(ufo_dir)
                else None
            ),
        }
        if self.decay_crosscheck and ufo_ok:
            result["what_was_checked"] += (
                " decay_crosscheck:* recompute FeynRules' two-body widths from the "
                "UFO vertices with FORM: agreement shows a consistent export, not a "
                "correct Lagrangian."
            )
            if decay_notes:
                result["decay_crosscheck_notes"] = decay_notes
        if compile_warnings:
            result["warnings"] = compile_warnings
        if not ufo_ok and log_tail:
            result["feynrules_log"] = log_tail
        return json.dumps(result, indent=2)

    def _decay_crosscheck(self, ufo_dir: str):
        """FeynRules' decays.py against widths recomputed with FORM.

        Returns (checks, notes). A particle with at least one channel computed
        on both sides becomes a check that fails on any disagreement; one with
        nothing comparable (every channel refused, or no decays.py entry) is a
        note, never a pass, since nothing was verified.
        """
        from tools.form import FormRunner
        from tools.ufo.width_gate import parse_decays
        from tools.ufoform.decays import compare_with_ufo_decays, decay_table
        from tools.ufoform.model import Model, ModelError
        from tools.ufoform.amplitude import AmplitudeError

        checks, notes = [], []
        runner = FormRunner(form_path=self.form_path, timeout_sec=1800)
        ok, msg = runner.check_available()
        if not ok:
            return [], [f"decay cross-check skipped: {msg}"]
        try:
            model = Model(ufo_dir, restriction=None)
        except ModelError as exc:
            return [], [f"decay cross-check skipped: {exc}"]

        wanted = list(self.decay_crosscheck)
        if [w.lower() for w in wanted] == ["all"]:
            wanted = sorted({model._by_var.get(d["particle"], d["particle"])
                             for d in parse_decays(ufo_dir)})
        workdir = os.path.join(self.base_directory, "scripts", "decay_crosscheck")
        os.makedirs(workdir, exist_ok=True)
        for name in wanted:
            label = f"decay_crosscheck:{name}"
            try:
                particle = model.particle(name)
                if not particle.mass:
                    continue
                table = decay_table(model, particle.name, runner, workdir,
                                    stem="dc_" + "".join(c if c.isalnum() else "_" for c in particle.name))
            except (ModelError, AmplitudeError) as exc:
                notes.append(f"{name}: {exc}")
                continue
            comparison = compare_with_ufo_decays(model, table)
            compared = [c for c in comparison if c.status in ("agree", "disagree")]
            unchecked = [" ".join(c.daughters) for c in comparison if c.status == "unchecked"]
            if not compared:
                notes.append(f"{name}: no channel computed on both sides"
                             + (f" (unchecked: {', '.join(unchecked)})" if unchecked else ""))
                continue
            bad = [c for c in compared if c.status == "disagree"]
            detail = (f"{len(compared) - len(bad)}/{len(compared)} channels agree with decays.py")
            if bad:
                detail += "; DISAGREE: " + ", ".join(
                    f"{' '.join(c.daughters)} FORM {c.ours:.6g} vs FeynRules {c.feynrules:.6g} GeV"
                    for c in bad)
            if unchecked:
                detail += f"; unchecked: {', '.join(unchecked)}"
            checks.append({"name": label, "passed": not bad, "detail": detail})
        return checks, notes

    def _width_gate_check(self, ufo_dir: str) -> dict:
        """Compare a UFO partial width to a textbook closed form (opt-in).

        Returns a single {name, passed, detail} check. Any spec/parse/eval
        problem is reported as a failed check rather than raised, so a bad gate
        request never turns the validation into a tool error.
        """
        analytic_formulas = {"scalar_lq": analytic_scalar_lq_width}
        try:
            spec = json.loads(self.width_gate)
        except json.JSONDecodeError as e:
            return {"name": "width_gate", "passed": False,
                    "detail": f"invalid width_gate JSON: {e}"}

        particle = spec.get("particle")
        finals = tuple(spec.get("finals") or ())
        formula = analytic_formulas.get(spec.get("formula"))
        label = (
            f"width_gate:{particle}->{'+'.join(finals)}" if particle and finals
            else "width_gate"
        )
        if not (particle and finals and formula):
            return {"name": label, "passed": False,
                    "detail": "spec needs particle, finals, and a known formula "
                    f"(one of {sorted(analytic_formulas)})"}
        try:
            params = parse_external_params(ufo_dir)
            decays = parse_decays(ufo_dir)
            expr = find_partial_width(decays, particle, finals)
            if expr is None:
                return {"name": label, "passed": False,
                        "detail": f"no UFO partial width for {particle} -> {finals}"}
            reference = safe_eval_width(expr, params)
            m_val = params[spec["mass_param"]]
            y_val = params[spec["coupling_param"]]
            analytic = formula(m_val, y_val)
            cmp = compare_width(analytic, reference, float(spec.get("rel_tol", 0.02)))
        except (KeyError, OSError, ValueError, ZeroDivisionError) as e:
            return {"name": label, "passed": False,
                    "detail": f"width gate error: {e}"}
        return {
            "name": label,
            "passed": bool(cmp["passed"]),
            "detail": (
                f"analytic {cmp['analytic']:.4g} vs UFO {cmp['reference']:.4g} GeV "
                f"(rel_err {cmp['rel_err']:.2%}, tol {cmp['rel_tol']:.0%})"
            ),
        }

    def _madgraph_import_check(self, ufo_dir: str, fr_text: str,
                               located: Set[Tuple[str, str]]) -> dict:
        """Import the UFO into MadGraph5 and report whether it loads. On failure,
        surface MadGraph's real diagnostic (from MG5_debug, not the misleading
        object_library.py wrapper) and a trace: the UFO file, line and object
        that broke, and the .fr lines that declare it."""
        import shutil
        import subprocess
        import tempfile

        mg5 = os.path.join(self.mg5_path, "bin", "mg5_aMC")
        if not os.path.isfile(mg5):
            return {"name": "madgraph:import", "passed": False,
                    "detail": f"mg5_aMC not found under mg5_path ({self.mg5_path})"}
        work = tempfile.mkdtemp(prefix="mg5imp_")

        # Import a COPY. MadGraph converts a UFO to Python 3 in place on first
        # load and leaves __pycache__/ and py3_model.pkl beside it, so pointing
        # it at the deliverable edits the artefact the caller asked for and
        # drops build caches into it. Those caches are also exactly what this
        # repository untracked in #25. A check should not modify what it
        # checks.
        probe = os.path.join(work, os.path.basename(ufo_dir.rstrip("/")) or "UFO")
        try:
            shutil.copytree(ufo_dir, probe)
        except OSError as e:
            return {"name": "madgraph:import", "passed": False,
                    "detail": f"could not stage a copy of the UFO: {e}"}

        cmd = os.path.join(work, "cmd.txt")
        with open(cmd, "w", encoding="utf-8") as fh:
            fh.write(f"import model {probe}\ndisplay particles\n")
        try:
            p = subprocess.run([mg5, cmd], capture_output=True, text=True,
                               timeout=300, stdin=subprocess.DEVNULL, cwd=work)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
        except subprocess.TimeoutExpired:
            return {"name": "madgraph:import", "passed": False, "detail": "MadGraph import timed out"}
        loaded = re.search(r"Current model contains (\d+) particles", out)
        fatal = ("Traceback (most recent call last)" in out or "InvalidCmd" in out
                 or re.search(r'Command ".*" interrupted with error', out))
        if loaded and not fatal:
            return {"name": "madgraph:import", "passed": True,
                    "detail": f"UFO loaded in MadGraph ({loaded.group(1)} particles)"}
        # Prefer the real error from MG5_debug over the object_library.py wrapper.
        real = ""
        dbg = os.path.join(work, "MG5_debug")
        text = ""
        try:
            if os.path.isfile(dbg):
                text = open(dbg, encoding="utf-8", errors="replace").read()
        except OSError:
            text = ""
        for m in re.finditer(r"(?:models\.\S*Error|NameError|SyntaxError|InvalidModel|KeyError|ValueError)\s*:\s*(.+)",
                             text + "\n" + out):
            cand = m.group(1).strip()
            if "object_library.py, line 268" not in cand:
                real = cand
                break
        return {"name": "madgraph:import", "passed": False,
                "detail": ("MadGraph rejected the UFO: " + real) if real
                else "MadGraph did not load the model (see UFO parameters/couplings/lorentz)",
                "trace": _import_trace(ufo_dir, probe, text + "\n" + out, real, fr_text,
                                       located)}
