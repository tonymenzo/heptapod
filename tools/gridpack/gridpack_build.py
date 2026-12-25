"""
# gridpack_build.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Drive `gridpack_generation.sh` for a private/BSM UFO model.

The script itself is short; what this tool encodes is the three path
constraints around it, each of which fails in a way that does not name its
cause (see skills/cmssw/references/pitfalls.md and skills/cmssw/SKILL.md):

  * `carddir` must be RELATIVE to the script's own directory, because
    gridpack_generation.sh does `CARDSDIR=${PRODHOME}/${carddir}` with no
    leading-slash check -- an absolute path is concatenated onto PRODHOME and
    reported as "<PRODHOME>//abs/path does not exist!";
  * the EL8 container binds only the CURRENT WORKING DIRECTORY, so it must be
    launched from a common ancestor of genproductions AND of any absolute path
    the proc card imports a model from, or the model is simply invisible;
  * SCRAM_ARCH must match the release the gridpack will later be showered in,
    since LHE generation is compiled Fortran/C++ (pitfall P6).
"""

import json
import os
import re
import shlex
import socket
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.background import has_exited
from tools.cms_container import CMS_COMMON, container_command
from tools.gridpack_records import os_generation
from tools.run_periods import RUN_PERIODS, describe_run_periods, resolve_run_period

SCHEMA_VERSION = "gridpack-build-1.0"

# SCRAM_ARCH prefix -> the cmssw-elN wrapper that provides a matching OS on a
# host running something else. Same axis as the condor bundle's ApptainerImage
# map, different mechanism: a wrapper command here, a ClassAd there.
_ARCH_CONTAINER: Dict[str, str] = {
    "slc7": "cmssw-el7",
    "el8": "cmssw-el8",
    "el9": "cmssw-el9",
}

# `import model /abs/path/to/UFO` in a proc card. Bare model names (stock, or
# fetched via _extramodels.dat) have no path and need no bind-mount handling.
_IMPORT_MODEL_RE = re.compile(
    r"^\s*import\s+model\s+(?P<model>\S+)", re.MULTILINE)

# genproductions reports the integrated cross-section per run block.
_XSEC_RE = re.compile(r"Cross-section\s*:\s*([0-9.eE+-]+)\s*\+-\s*([0-9.eE+-]+)\s*pb")


# ====================================================================== #
# ========================= Helper functions =========================== #
# ====================================================================== #

_GCC_RE = re.compile(r"_gcc(\d+)$")


def _old_python_arch_warning(scram_arch: str) -> Optional[str]:
    """
    Warn when the arch's toolchain is old enough to carry an old Python.

    Observed: under slc7_amd64_gcc700 the environment's Python is 3.6, and
    MG5_aMC 2.9.18 (what genproductions fetches) refused to run; a gcc10-era
    arch built fine. Other pre-gcc9 arches were not tested, hence "may".
    The gridpack is compiled for the arch it is built under, so building under
    a newer arch than the showering release is NOT a free fix: see the arch
    note below.
    """
    m = _GCC_RE.search(scram_arch or "")
    if not m:
        return None
    digits = int(m.group(1))
    # SCRAM spells old toolchains as major*100+minor*10 (gcc700 = 7.0,
    # gcc630 = 6.3) and new ones as the major alone (gcc10, gcc12).
    major = digits // 100 if len(m.group(1)) >= 3 else digits
    if major >= 9:
        return None
    return (
        f"{scram_arch} is an older toolchain whose Python may be too old for "
        "MG5_aMC 2.9.x (Python 3.6 under slc7_amd64_gcc700 was refused). If "
        "the build aborts on the Python version, build under a newer arch "
        "such as slc7_amd64_gcc10 -- the LHE step is compiled MadGraph "
        "output, and the showering release must be one that can use a "
        "gridpack built that way; check that the pair is compatible before "
        "launching a long build."
    )


def _container_for_arch(scram_arch: str) -> Optional[str]:
    """el8_amd64_gcc10 -> cmssw-el8. None for an unrecognized arch."""
    if not scram_arch:
        return None
    return _ARCH_CONTAINER.get(scram_arch.split("_", 1)[0])


# ---- what the genproductions checkout does on each OS ---------------------
# gridpack_generation.sh takes the CMSSW release (and, without $5, the
# SCRAM_ARCH) from the OS it runs on, which inside the container is the OS of
# the arch. From genproductions a7fbf78a (2026-01-30):
#
#     export SYSTEM_RELEASE=`cat /etc/redhat-release`
#     ...
#     if [ -n "$6" ]; then
#         cmssw_version=${6}
#     else
#         if [[ $SYSTEM_RELEASE == *"release 7"* ]]; then
#             cmssw_version=CMSSW_12_4_8
#         elif [[ $SYSTEM_RELEASE == *"release 8"* ]]; then
#             cmssw_version=CMSSW_12_4_8
#         elif [[ $SYSTEM_RELEASE == *"release 9"* ]]; then
#             cmssw_version=CMSSW_13_2_9
#         else
#             echo "No default CMSSW for current OS!"
#
# and the same shape for scram_arch (el8 -> el8_amd64_gcc10, el9 ->
# el9_amd64_gcc11). The tool passes the arch as $5 and no $6, so the release
# always comes from this table. A checkout of 2023-08-02 (21a9fc70d) knows
# only release 6 and 7: under cmssw-el8 it stops with "No default CMSSW for
# current OS!", which is how a build at LPC ended up switched to el9.
_OS_DEFAULT_RE = re.compile(
    r'\*"release\s+(\d+)"\*\s*\]\]\s*;?\s*then\s*\n\s*(scram_arch|cmssw_version)=(\S+)')

# a7fbf78a's per-OS default arch, used only when the script cannot be read.
_DEFAULT_ARCH_FOR_OS: Dict[int, str] = {
    7: "slc7_amd64_gcc10", 8: "el8_amd64_gcc10", 9: "el9_amd64_gcc11"}


def _os_defaults(script_text: str) -> Dict[str, Dict[int, str]]:
    """
    The per-OS defaults gridpack_generation.sh sets, read from the script:
    {"scram_arch": {8: "el8_amd64_gcc10", ...}, "cmssw_version": {8:
    "CMSSW_12_4_8", ...}}. An empty dict where the script has no such table.
    """
    out: Dict[str, Dict[int, str]] = {"scram_arch": {}, "cmssw_version": {}}
    for release, var, value in _OS_DEFAULT_RE.findall(script_text or ""):
        out[var].setdefault(int(release), value)
    return out


CVMFS_CMS = "/cvmfs/cms.cern.ch"


def _release_on_cvmfs(scram_arch: str, release: str,
                      cvmfs: Optional[str] = None) -> Optional[bool]:
    """Whether /cvmfs has `release` for `scram_arch`; None without /cvmfs."""
    cvmfs = cvmfs or CVMFS_CMS
    if not os.path.isdir(cvmfs):
        return None
    return any(os.path.isdir(os.path.join(cvmfs, scram_arch, "cms", kind, release))
               for kind in ("cmssw", "cmssw-patch"))


def _proc_card_model_path(proc_card_text: str) -> Optional[str]:
    """
    Absolute model path from a proc card's `import model`, if it has one.

    Returns None for a bare model name, which resolves inside the sandboxed
    MG5's own models/ directory and imposes no bind-mount constraint.
    """
    match = _IMPORT_MODEL_RE.search(proc_card_text or "")
    if not match:
        return None
    model = match.group("model")
    if not os.path.isabs(model):
        return None
    # MG5 allows `model-restriction` (e.g. MyModel_UFO-full, -no_b_mass): the
    # directory is the part before the LAST dash of the final component, but
    # only when that directory exists -- a dash can also be part of the name.
    if not os.path.isdir(model):
        head, sep, _ = model.rpartition("-")
        if sep and "/" not in model[len(head):] and os.path.isdir(head):
            return head
    return model


def _common_launch_dir(paths: List[str]) -> str:
    """
    Deepest directory containing every path the build must be able to read.

    The container binds only the cwd, so launching from anywhere below this
    makes one of the inputs invisible -- reported as a plain "No such file or
    directory" with no hint that a bind mount is involved.
    """
    real = [os.path.realpath(p) for p in paths if p]
    if not real:
        return os.getcwd()
    if len(real) == 1:
        return real[0] if os.path.isdir(real[0]) else os.path.dirname(real[0])
    return os.path.commonpath(real)


def _relative_carddir(cards_dir: str, prodhome: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Express cards_dir relative to PRODHOME, or explain why it cannot be.

    Returns (relative_path, error). gridpack_generation.sh concatenates
    PRODHOME and carddir unconditionally, so anything outside the tree has to
    be copied in first -- which the tool does rather than failing.
    """
    cards_real = os.path.realpath(cards_dir)
    prod_real = os.path.realpath(prodhome)
    if not os.path.isdir(cards_real):
        return None, f"Cards directory {cards_dir!r} does not exist."
    try:
        rel = os.path.relpath(cards_real, prod_real)
    except ValueError as e:                      # different drives, Windows only
        return None, str(e)
    if rel.startswith(os.pardir):
        return None, "outside"
    return rel, None


def _parse_gridpack_log(text: str) -> Dict[str, Any]:
    """
    Pull the numbers worth checking out of a gridpack_generation log.

    The LAST non-zero cross-section is the one to trust: the log also contains
    a grid-packing pass that legitimately reports `0 +- 0 pb`, which reads as a
    catastrophic failure and is not.
    """
    found = [(float(v), float(e)) for v, e in _XSEC_RE.findall(text or "")]
    nonzero = [v for v in found if v[0] > 0]
    zeros = len(found) - len(nonzero)
    result: Dict[str, Any] = {
        "cross_sections_pb": [v for v, _ in nonzero],
        "n_cross_section_reports": len(found),
    }
    if zeros:
        # Seen at LPC: "Results Summary for run: GridRun_234567" with
        # "Cross-section : 0 +- 0 pb" and "Nb of events : 1000".
        result["zero_reports_ignored"] = zeros
        result["cross_section_note"] = (
            f"{zeros} report(s) of 0 +- 0 pb left out: the GridRun test of "
            "the packed grid prints a zero cross section, which is not a "
            "result.")
    if nonzero:
        result["cross_section_pb"] = nonzero[-1][0]
        result["cross_section_err_pb"] = nonzero[-1][1]
        result["cross_section_fb"] = nonzero[-1][0] * 1000.0
    return result


# gridpack_generation.sh greps the raw customizecards for this string and
# `exit 1`s on a match -- WITHOUT stripping comments, so merely mentioning it
# in a comment aborts the build. Built from pieces so this module's own source
# is not a false positive when someone greps a checkout.
_FORBIDDEN_CARD_LITERAL = "compute" + "_widths"


def _check_customizecards(cards_dir: str, process_name: str) -> Optional[str]:
    """
    Catch the literal that makes gridpack_generation.sh abort.

    The guard in the script is

        if grep -F "<literal>" $CARDSDIR/${name}_customizecards.dat ; then
            echo ...
            exit 1;

    i.e. a raw substring match over the whole file. A card that only *mentions*
    the command in an explanatory comment is killed the same as one that uses
    it, and the message reads as advice rather than as a fatal error.
    """
    path = os.path.join(cards_dir, f"{process_name}_customizecards.dat")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None
    if _FORBIDDEN_CARD_LITERAL not in text:
        return None
    lines = [str(i + 1) for i, ln in enumerate(text.splitlines())
             if _FORBIDDEN_CARD_LITERAL in ln]
    return (
        f"{os.path.basename(path)} contains the literal "
        f"'{_FORBIDDEN_CARD_LITERAL}' on line(s) {', '.join(lines)}. "
        "gridpack_generation.sh greps the raw file for it and exits 1 -- "
        "comments are NOT stripped, so even mentioning it in a comment aborts "
        "the build after printing what looks like mere advice. Use explicit "
        "widths, or `set param_card decay <pdg> Auto`, and do not name the "
        "command anywhere in the card."
    )


# ---- card names: what gridpack_generation.sh reads ------------------------
# The script reads each card by one fixed name, `$CARDSDIR/${name}_<suffix>`,
# behind an `if [ -e ... ]`, so a card under any other name is skipped with no
# message. Seen at LPC: `<name>_customize_card.dat` (the script wants
# `<name>_customizecards.dat`) was never read, and the gridpack was built at
# the model's default mass. The suffixes below are every one the script
# names in genproductions a7fbf78a (2026-01-30); they are used only when the
# script itself cannot be read.
_KNOWN_CARD_SUFFIXES = frozenset({
    "proc_card.dat", "run_card.dat", "customizecards.dat", "param_card.dat",
    "madspin_card.dat", "reweight_card.dat", "extramodels.dat",
    "externaltarball.dat", "cuts.f", "FKS_params.dat", "setscales.f",
    "reweight_xsec.f", "patch_me.sh",
})
_CARD_REF_RE = re.compile(r"CARDSDIR\}?/\$\{?name\}?_([A-Za-z0-9_.]+)")
# `cat $CARDSDIR/${name}*.patch | patch -p 1`: any <name>*.patch is applied.
_PATCH_GLOB_RE = re.compile(r"CARDSDIR\}?/\$\{?name\}?\*\.patch")


def _card_suffixes_read(script_path: str) -> Tuple[frozenset, bool, str]:
    """
    The card suffixes gridpack_generation.sh reads, from the script itself.

    Returns (suffixes, patches_read, source). Read from the clone, the list
    follows whatever genproductions version is checked out; if the script
    cannot be read or names none, the built-in list is used.
    """
    try:
        with open(script_path, errors="replace") as fh:
            text = fh.read()
    except OSError:
        return _KNOWN_CARD_SUFFIXES, True, "built-in list"
    found = frozenset(_CARD_REF_RE.findall(text))
    if not found:
        return _KNOWN_CARD_SUFFIXES, True, "built-in list"
    return found, bool(_PATCH_GLOB_RE.search(text)), script_path


def _check_card_names(
    cards_dir: str, process_name: str, suffixes: frozenset, patches_read: bool,
) -> Tuple[Optional[str], List[str]]:
    """
    Refuse a card the build would skip without saying so.

    Returns (error, warnings). A `<process_name>_<suffix>` file whose suffix
    the script does not read is an error, with the closest name it does
    read. So is a file carrying a card suffix under another process's name.
    Any other file (a README, notes) is only a warning: the build ignores it.
    """
    import difflib

    prefix = process_name + "_"
    unread: List[str] = []
    other_name: List[str] = []
    ignored: List[str] = []
    for fname in sorted(os.listdir(cards_dir)):
        if not os.path.isfile(os.path.join(cards_dir, fname)):
            continue
        if patches_read and fname.startswith(process_name) and fname.endswith(".patch"):
            continue
        if fname.startswith(prefix):
            suffix = fname[len(prefix):]
            if suffix in suffixes:
                continue
            close = difflib.get_close_matches(suffix, sorted(suffixes), n=1, cutoff=0.6)
            unread.append(f"{fname} (did you mean {prefix}{close[0]}?)" if close
                          else fname)
        elif any(fname.endswith("_" + s) for s in suffixes):
            other_name.append(fname)
        else:
            ignored.append(fname)
    problems: List[str] = []
    if unread:
        problems.append(
            "gridpack_generation.sh reads each card under one fixed name and "
            "skips any other without a message, so these would not be used: "
            + "; ".join(unread) + ".")
    if other_name:
        problems.append(
            f"These are named for another process, not {process_name!r}, so "
            "the build would skip them: " + ", ".join(other_name) + ".")
    error = None
    if problems:
        error = " ".join(problems) + (
            f" The names the script reads are {prefix}<card> with <card> one "
            f"of: {', '.join(sorted(suffixes))}"
            + (f", and {process_name}*.patch" if patches_read else "") + ".")
    warnings: List[str] = []
    if ignored:
        warnings.append(
            f"Not read by the build (no {prefix} prefix): {', '.join(ignored)}.")
    return error, warnings


def _cards_signature(cards_dir: str) -> str:
    """A hash of the cards' names and contents: the build script names only
    the cards directory, so this is what tells two card sets apart."""
    import hashlib
    h = hashlib.sha256()
    for fname in sorted(os.listdir(cards_dir)):
        path = os.path.join(cards_dir, fname)
        if os.path.isfile(path):
            h.update(fname.encode() + b"\0")
            with open(path, "rb") as fh:
                h.update(fh.read() + b"\0")
    return h.hexdigest()[:16]


# ---- what the gridpack was built with -------------------------------------

def _slha_number(tok: str) -> Any:
    """A param_card value: a float, or 'auto' for a width left to MG5."""
    if tok.lower() == "auto":
        return "auto"
    return float(tok.replace("d", "e").replace("D", "E"))


def _parse_slha(text: str) -> Dict[Tuple[str, Tuple[int, ...]], Tuple[Any, Optional[str]]]:
    """
    A param_card's values, keyed by (block, indices) with the block in lower
    case, each with the parameter name MG5 writes in the comment. A width is
    keyed ("decay", (pdg,)); the branching-ratio lines under it are skipped.
    """
    out: Dict[Tuple[str, Tuple[int, ...]], Tuple[Any, Optional[str]]] = {}
    block: Optional[str] = None
    for raw in (text or "").splitlines():
        body, _, comment = raw.partition("#")
        tokens = body.split()
        if not tokens:
            continue
        name = comment.split()[0] if comment.split() else None
        head = tokens[0].lower()
        if head == "block":
            block = tokens[1].lower() if len(tokens) > 1 else None
            continue
        if head == "decay":
            block = None
            try:
                out[("decay", (int(tokens[1]),))] = (_slha_number(tokens[2]), name)
            except (IndexError, ValueError):
                pass
            continue
        if block is None or len(tokens) < 2:
            continue
        try:
            ids = tuple(int(t) for t in tokens[:-1])
            out[(block, ids)] = (_slha_number(tokens[-1]), name)
        except ValueError:
            continue
    return out


# "      9000005 6.500000e+02 # s1m13 : ms1": a value MG5 derives from the
# parameters (here the S1 mass from LQPARAM 1), with its name and expression.
_DERIVED_RE = re.compile(r"#\s*(\S+)\s*:\s*(.+?)\s*$")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def _slha_derived(text: str) -> Dict[Tuple[str, Tuple[int, ...]], str]:
    """
    The entries of a param_card that are derived from a single parameter, as
    {(block, indices): parameter name}. MG5 writes them in a "Dependent
    parameters" part of the block, with `name : expression` in the comment.
    Only a bare parameter name is kept: other expressions need the model.
    """
    out: Dict[Tuple[str, Tuple[int, ...]], str] = {}
    block: Optional[str] = None
    for raw in (text or "").splitlines():
        tokens = raw.partition("#")[0].split()
        if not tokens:
            continue
        if tokens[0].lower() == "block":
            block = tokens[1].lower() if len(tokens) > 1 else None
            continue
        if tokens[0].lower() == "decay":
            block = None
            continue
        m = _DERIVED_RE.search(raw)
        if block is None or not m or not _IDENT_RE.fullmatch(m.group(2)):
            continue
        try:
            out[(block, tuple(int(t) for t in tokens[:-1]))] = m.group(2)
        except ValueError:
            continue
    return out


def _param_key(spec: str) -> Tuple[Optional[Tuple[str, Tuple[int, ...]]], Optional[str]]:
    """'LQPARAM 1' -> (('lqparam', (1,)), None); 'MS1' -> (None, 'MS1')."""
    tokens = spec.split()
    if len(tokens) == 1:
        return None, tokens[0]
    try:
        return (tokens[0].lower(), tuple(int(t) for t in tokens[1:])), None
    except ValueError:
        return None, None


def _customize_requests(text: str) -> List[Tuple[str, Any]]:
    """
    The `set param_card ...` lines of a customizecards file, as
    (parameter, value) pairs: parameter is 'LQPARAM 1', 'DECAY 9000005' or
    a bare name such as 'MS1'. MG5 takes the same three spellings.
    """
    out: List[Tuple[str, Any]] = []
    for raw in (text or "").splitlines():
        tokens = raw.partition("#")[0].split()
        if len(tokens) < 4 or tokens[0].lower() != "set" or tokens[1].lower() != "param_card":
            continue
        try:
            out.append((" ".join(tokens[2:-1]), _slha_number(tokens[-1])))
        except ValueError:
            continue
    return out


# ---- mass lines MG5 does not update ----------------------------------------
#
# A UFO may define a particle's mass as an external parameter in its own
# block (LO_LQ_S1: `mass = Param.MS1`, MS1 in block LQPARAM). MG5 then also
# writes a MASS line for it, "9000005 6.500000e+02 # s1m13 : ms1", with the
# value the parameter had when the process directory was made, and never
# updates it: its `update dependent` step skips masses that are external
# parameters (models/check_param_card.py, ParamCard.update_dependent, MG5
# 2.9.18). `set param_card LQPARAM 1 1000.0` therefore left MASS 9000005 at
# 650 in the gridpack. MG5 generates with MS1, so the events are at 1000, but
# CMSSW passes the LHE header's SLHA block to Pythia (LHAupLesHouches.cc),
# which sets m0 = 650 for the particle (checked with CMSSW_12_4's Pythia
# 8.306). The MASS line can be set like any entry: with
# `set param_card mass 9000005 1000.0` MG5 2.9.18 notes that it ignores that
# parameter, writes 1000 there, and the cross section is unchanged (checked
# at LPC, 2026-12-23). So the tool adds that line.

def _ufo_mass_parameters(model_dir: str) -> Tuple[Dict[Any, Dict[str, Any]], Optional[str]]:
    """
    The model's particles whose mass is an external parameter outside the
    MASS block: {key: {"param", "block", "code", "pdgs"}}, with each
    parameter under two keys, ("name", <lower name>) and (<lower block>,
    <codes>). Read with ast from parameters.py and particles.py, without
    importing the model. Returns ({}, reason) when they cannot be read.
    """
    import ast

    def parse(fname: str):
        path = os.path.join(model_dir, fname)
        try:
            with open(path, errors="replace") as fh:
                return ast.parse(fh.read(), filename=path), None
        except OSError as e:
            return None, f"cannot read {path}: {e}"
        except SyntaxError as e:
            return None, f"cannot parse {path}: {e}"

    def calls(tree, func):
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == func):
                yield {k.arg: k.value for k in node.keywords if k.arg}

    def literal(node):
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            return None

    params_tree, err = parse("parameters.py")
    if err:
        return {}, err
    particles_tree, err = parse("particles.py")
    if err:
        return {}, err
    external: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    for kw in calls(params_tree, "Parameter"):
        name, nature, block = (literal(kw.get(k)) for k in ("name", "nature", "lhablock"))
        code = literal(kw.get("lhacode"))
        if (isinstance(name, str) and nature == "external" and isinstance(block, str)
                and isinstance(code, (list, tuple))):
            try:
                external[name] = (block.lower(), tuple(int(c) for c in code))
            except (TypeError, ValueError):
                continue
    out: Dict[Any, Dict[str, Any]] = {}
    for kw in calls(particles_tree, "Particle"):
        pdg, mass = literal(kw.get("pdg_code")), kw.get("mass")
        if not (isinstance(pdg, int) and isinstance(mass, ast.Attribute)):
            continue
        name = mass.attr
        if name not in external or external[name][0] == "mass":
            continue
        block, code = external[name]
        entry = out.setdefault((block, code), {"param": name, "block": block,
                                               "code": code, "pdgs": []})
        if abs(pdg) not in entry["pdgs"]:
            entry["pdgs"].append(abs(pdg))
        out[("name", name.lower())] = entry
    return out, None


def _mass_lines_to_add(customize_text: str,
                       mass_params: Dict[Any, Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """
    (lines, conflicts): the `set param_card mass <pdg> <value>` lines that
    make the MASS block follow the mass parameters the customizecards sets,
    and the MASS entries it already sets to a different value. The last
    `set` of a parameter counts, as in MG5.
    """
    wanted: Dict[int, Tuple[float, str]] = {}     # pdg -> (value, what set it)
    set_mass: Dict[int, float] = {}
    for param, value in _customize_requests(customize_text):
        key, name = _param_key(param)
        if key is not None and key[0] == "mass" and len(key[1]) == 1:
            if isinstance(value, float):
                set_mass[abs(key[1][0])] = value
            continue
        entry = mass_params.get(key) if key is not None else mass_params.get(
            ("name", (name or "").lower()))
        if entry is None or not isinstance(value, float):
            continue
        label = " ".join([entry["block"].upper()] + [str(c) for c in entry["code"]])
        for pdg in entry["pdgs"]:
            wanted[pdg] = (value, f"{label} ({entry['param']})")
    lines, conflicts = [], []
    for pdg, (value, label) in sorted(wanted.items()):
        if pdg not in set_mass:
            lines.append(f"set param_card mass {pdg} {value!r}")
        elif abs(set_mass[pdg] - value) > 1e-4 * max(abs(value), abs(set_mass[pdg])) + 1e-12:
            conflicts.append(f"MASS {pdg} is set to {set_mass[pdg]!r}, but {label}, "
                             f"which MG5 generates with, is set to {value!r}")
    return lines, conflicts


_PARAM_CARD_MEMBERS = ("process/madevent/Cards/param_card.dat",   # LO
                       "process/Cards/param_card.dat")            # NLO


def _tarball_param_card(tarball: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    The param_card inside a gridpack: (member, text, error). Read by streaming
    the xz archive: under a second for a 29 MB LO gridpack at LPC, though the
    member comes after the MG5 tree, so most of the archive is read.
    """
    import tarfile
    try:
        with tarfile.open(tarball, "r|xz") as tf:
            for member in tf:
                name = member.name[2:] if member.name.startswith("./") else member.name
                if name in _PARAM_CARD_MEMBERS and member.isfile():
                    fh = tf.extractfile(member)
                    if fh is None:
                        break
                    return name, fh.read().decode(errors="replace"), None
    except (tarfile.TarError, OSError, EOFError) as e:
        return None, None, f"could not read {tarball}: {e}"
    return None, None, f"no {' or '.join(_PARAM_CARD_MEMBERS)} in {tarball}"


# PDG ids of the SM particles a param_card lists; anything else is reported.
_SM_PDG = frozenset(list(range(1, 7)) + list(range(11, 17)) + list(range(21, 26)))


def _check_built_params(
    tarball: str, cards_dir: str, process_name: str,
    expect_params: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Compare what was asked for with the param_card the gridpack carries.

    The requests are the `set param_card` lines of <name>_customizecards.dat,
    over the values of <name>_param_card.dat if there is one, then
    expect_params. Each is looked up in the tarball's param_card by block and
    index, or by the parameter name in its comment. A different value, or a
    customizecards or expect_params entry the card does not have, is a
    problem: MG5 did not apply it. A width set to Auto is reported as
    computed. Returns (report, problems).
    """
    member, text, err = _tarball_param_card(tarball)
    if err:
        return {"error": err}, []
    built = _parse_slha(text)
    by_name = {nm.lower(): key for key, (_, nm) in built.items() if nm}

    requests: List[Tuple[str, Any, str, bool]] = []    # param, value, source, required
    pc = os.path.join(cards_dir, f"{process_name}_param_card.dat")
    if os.path.isfile(pc):
        with open(pc, errors="replace") as fh:
            for (blk, ids), (val, _) in _parse_slha(fh.read()).items():
                requests.append((" ".join([blk.upper()] + [str(i) for i in ids]),
                                 val, os.path.basename(pc), False))
    cc = os.path.join(cards_dir, f"{process_name}_customizecards.dat")
    if os.path.isfile(cc):
        with open(cc, errors="replace") as fh:
            for param, val in _customize_requests(fh.read()):
                requests.append((param, val, os.path.basename(cc), True))
    for param, val in (expect_params or {}).items():
        requests.append((param, float(val), "expect_params", True))

    checked: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for param, want, source, required in requests:
        key, name = _param_key(param)
        if key is None and name is not None:
            key = by_name.get(name.lower())
        entry: Dict[str, Any] = {"requested": want, "source": source}
        if key is None or key not in built:
            if not required:
                continue
            entry.update(built=None, ok=False)
            problems.append(
                f"{param} (from {source}) is not in the gridpack's param_card: "
                "MG5 did not apply it. Check the block, index or name against "
                "the model's param_card (InspectUFO lists them).")
        else:
            got, nm = built[key]
            entry["built"] = got
            if nm:
                entry["name"] = nm
            if want == "auto":
                entry["ok"] = got != "auto"
            elif got == "auto" or not isinstance(got, float):
                entry["ok"] = False
            else:
                entry["ok"] = abs(got - want) <= 1e-4 * max(abs(want), abs(got)) + 1e-12
            if not entry["ok"]:
                label = f"{param} ({nm})" if nm and nm.lower() != param.lower() else param
                problems.append(f"{label}: requested {want} in {source}, built with {got}")
        checked[param] = entry      # a later source overrides an earlier one

    # A derived entry must equal the parameter it is defined as. Seen at LPC
    # (MG5 2.9.18): with `set param_card LQPARAM 1 1000.0`, the built card
    # had LQPARAM 1 = 1000 but kept "9000005 6.500000e+02 # s1m13 : ms1" in
    # its MASS block: MG5's "Update the dependent parameter" skips masses
    # that are external parameters (see _ufo_mass_parameters). The events
    # were generated at 1000; the stale line goes into the LHE header, which
    # CMSSW hands to Pythia.
    inconsistent: List[Dict[str, Any]] = []
    stale: Dict[Tuple[str, Tuple[int, ...]], float] = {}
    for key, param in _slha_derived(text).items():
        src = by_name.get(param.lower())
        if src is None or src == key or key not in built:
            continue
        line, source = built[key][0], built[src][0]
        if not (isinstance(line, float) and isinstance(source, float)):
            continue
        if abs(line - source) > 1e-4 * max(abs(line), abs(source)) + 1e-12:
            label = " ".join([key[0].upper()] + [str(i) for i in key[1]])
            inconsistent.append({"entry": label, "value": line, "defined_as": param,
                                 param: source})
            stale[key] = source

    bsm: Dict[str, Dict[str, Any]] = {}
    for (blk, ids), (val, nm) in sorted(built.items()):
        if blk == "mass" and len(ids) == 1 and abs(ids[0]) not in _SM_PDG:
            width = built.get(("decay", ids), (None, None))[0]
            bsm[str(ids[0])] = {"name": nm, "mass_gev": stale.get((blk, ids), val),
                                "width_gev": width}
            if (blk, ids) in stale:
                bsm[str(ids[0])]["mass_line_gev"] = val

    report = {"param_card": member, "checked": checked, "bsm_particles": bsm,
              "match": not problems}
    if inconsistent:
        report["inconsistent"] = inconsistent
    if problems:
        problems = [
            "BUILD DOES NOT MATCH THE CARDS: " + "; ".join(problems) + ". Do "
            "NOT shower this gridpack. If the cards were fixed after this "
            "tarball was built, it is stale: rebuild."]
    return report, problems


def _verify_build(result: Dict[str, Any]) -> List[str]:
    """
    Decide whether a finished build actually produced anything usable.

    gridpack_generation.sh prints "Gridpack created successfully" and writes a
    tarball even when the run failed partway -- observed when compute_widths
    could not compile its temporary decay process, which left a tarball with no
    process/ directory and no integration at all. So a present tarball is not
    evidence of success; a reported cross-section is.
    """
    problems: List[str] = []
    if result.get("tarball") is None:
        problems.append(result.get("tarball_error", "No tarball was produced."))
        return problems
    if "cross_section_pb" not in result:
        problems.append(
            "BUILD LOOKS FAILED: a tarball exists but the log reports no "
            "non-zero cross-section. gridpack_generation.sh prints 'Gridpack "
            "created successfully' even when integration never ran (e.g. a "
            "compute_widths compilation failure), leaving a tarball with no "
            "process/ directory. Do NOT shower this. Search the log for "
            "'MadGraph5Error', 'Error 1' and 'Fail 5 times'."
        )
    size = result.get("tarball_bytes") or 0
    if size and size < 1_000_000:
        problems.append(
            f"Tarball is only {size} bytes, far below the few-MB floor for a "
            "real gridpack -- likely missing its process directory."
        )
    return problems


# Shell lines that clear the server's own Python and compiler environment
# before anything CMS runs; shared by every script this bundle writes.
ENV_SCRUB_LINES: List[str] = [
    "# Scrub any outer Python venv / LCG software view from the environment.",
    "#",
    "# An LCG view (e.g. this toolkit's own venv) is built for EL9 and",
    "# exports FC/CC/CXX as ABSOLUTE paths plus an EL9 LD_LIBRARY_PATH.",
    "# Inside the EL8 container those binaries cannot run:",
    "#   gfortran: /lib64/libc.so.6: version `GLIBC_2.32' not found",
    "# and MG5 reports only \"A compilation Error occurs\" on StringCast.o",
    "# and ranmar.o, naming neither the compiler nor its source.",
    "#",
    "# Scrubbing PATH is NOT enough: make honours $FC directly and never",
    "# consults PATH. The compiler variables are the actual vector.",
    "unset PYTHONPATH PYTHONHOME",
    "unset FC CC CXX F77 F90 LD_LIBRARY_PATH CPATH LIBRARY_PATH PKG_CONFIG_PATH",
    'if [ -n "${VIRTUAL_ENV:-}" ]; then',
    """  PATH=$(printf %s "$PATH" | tr ':' '\\n' | grep -v "^${VIRTUAL_ENV}" | paste -sd: -)""",
    "  unset VIRTUAL_ENV",
    "fi",
    """PATH=$(printf %s "$PATH" | tr ':' '\\n' | grep -v '^/cvmfs/sft.cern.ch/lcg/' | paste -sd: -)""",
    "export PATH",
    "",
]


def _build_gridpack_script(
    process_name: str,
    rel_carddir: str,
    genprod_mg5_dir: str,
    scram_arch: str,
    queue: str,
    launch_dir: str,
    container: Optional[str],
) -> str:
    """Emit the build script, with the reason for each constraint inline."""
    inner = [
        "#!/bin/bash",
        "# Generated by heptapod GridpackBuildTool -- see skills/cmssw/SKILL.md",
        "set -euo pipefail",
        "",
        *ENV_SCRUB_LINES,
        "source /cvmfs/cms.cern.ch/cmsset_default.sh",
        f"export SCRAM_ARCH={scram_arch}",
        "",
        "# carddir is RELATIVE: gridpack_generation.sh does",
        "#   CARDSDIR=${PRODHOME}/${carddir}",
        "# with no leading-slash check, so an absolute path is concatenated.",
        f"cd {genprod_mg5_dir}",
        f"./gridpack_generation.sh {process_name} {rel_carddir} "
        f"{queue} ALL {scram_arch}",
        "",
    ]
    return "\n".join(inner)


def _build_launch_command(
    script_path: str,
    launch_dir: str,
    container: Optional[str],
) -> str:
    """
    How to invoke the build script.

    The container binds only the cwd, so the `cd` is load-bearing: run from
    anywhere deeper and the model (or genproductions) disappears from inside
    the container with no diagnostic beyond ENOENT.
    """
    if container:
        return f"cd {launch_dir} && {container} --command-to-run bash {script_path}"
    return f"cd {launch_dir} && bash {script_path}"


# ====================================================================== #
# =============================== Tool ================================= #
# ====================================================================== #

# ---- background runs: start detached, then report on later calls -----------
# The run outlives the tool call (its own session), writes its exit code to
# <stem>.rc when it ends, and its pid and host to <stem>.pid when it starts.
# A later call with the same arguments reads those instead of starting a
# second run. The host matters where a login alias spreads users over
# several nodes sharing one filesystem (cmslpc-el8, lxplus): a pid means
# nothing on another node, so a run started elsewhere is reported as such.

def _bg_paths(stem: str) -> Dict[str, str]:
    return {"pid": stem + ".pid", "rc": stem + ".rc", "log": stem + ".log",
            "sig": stem + ".sig", "cards": stem + ".cards"}


def _bg_signature(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _bg_state(stem: str) -> Dict[str, Any]:
    """'none' (never started here), 'running', 'finished' (with returncode),
    'elsewhere' (started on another host, not finished) or 'lost'."""
    p = _bg_paths(stem)
    if not os.path.exists(p["pid"]):
        return {"state": "none"}
    try:
        sig = open(p["sig"]).read().strip()
    except OSError:
        sig = None
    # Absent for a build started before the cards were hashed: treated as
    # the same cards, so such a build is not started again.
    try:
        cards = open(p["cards"]).read().strip()
    except OSError:
        cards = None
    try:
        fields = open(p["pid"]).read().split()
        pid, host = int(fields[0]), (fields[1] if len(fields) > 1 else None)
    except (OSError, ValueError, IndexError):
        return {"state": "lost", "reason": f"unreadable {p['pid']}"}
    if os.path.exists(p["rc"]):
        try:
            rc = int(open(p["rc"]).read().strip())
        except (OSError, ValueError):
            rc = None
        return {"state": "finished", "pid": pid, "returncode": rc, "sig": sig,
                "cards": cards}
    if host and host != socket.gethostname():
        return {"state": "elsewhere", "pid": pid, "host": host, "sig": sig,
                "cards": cards}
    if has_exited(pid):
        if os.path.exists(p["rc"]):         # it wrote its code as it ended
            return _bg_state(stem)
        return {"state": "lost", "pid": pid, "sig": sig, "cards": cards,
                "reason": "the process is gone and left no exit code (killed, or the node rebooted)"}
    return {"state": "running", "pid": pid, "sig": sig, "cards": cards}


def _bg_start(command: str, cwd: str, stem: str, sig: str, cards_sig: str) -> int:
    p = _bg_paths(stem)
    with open(p["sig"], "w") as fh:
        fh.write(sig)
    with open(p["cards"], "w") as fh:
        fh.write(cards_sig)
    for k in ("rc",):
        if os.path.exists(p[k]):
            os.remove(p[k])
    wrapped = f"{command}; echo $? > {shlex.quote(p['rc'])}"
    with open(p["log"], "w") as log:
        proc = subprocess.Popen(["bash", "-c", wrapped], cwd=cwd, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    with open(p["pid"], "w") as fh:
        fh.write(f"{proc.pid} {socket.gethostname()}\n")
    return proc.pid


def _write_if_changed(path: str, text: str) -> None:
    """Write a script only when its text changes: a background run may be
    executing it, and bash reads a script as it goes, so truncating it under a
    running build could end that build early."""
    try:
        with open(path) as fh:
            if fh.read() == text:
                return
    except OSError:
        pass
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, 0o755)


def _bg_tail(stem: str, n: int = 15) -> str:
    try:
        with open(_bg_paths(stem)["log"], errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except OSError:
        return ""


def _bg_elapsed(stem: str) -> Optional[int]:
    """Seconds since the background run was started (its pid file was written)."""
    try:
        return max(0, int(time.time() - os.path.getmtime(_bg_paths(stem)["pid"])))
    except OSError:
        return None


def _poll_after(elapsed: Optional[int], floor: int, ceiling: int) -> int:
    """
    How long to wait before the next follow-up call: a quarter of the time
    the run has taken so far, within [floor, ceiling]. An agent that calls
    every few seconds sees "running" again and again and turns to searching
    the output tree itself (gpt-oss-120b did: 7 calls in 50 s, then ls/find,
    while the build finished 3 minutes later).
    """
    return int(min(ceiling, max(floor, (elapsed or 0) // 4)))


_NOTHING_TO_LOOK_FOR = (
    "Until a call answers build='finished' there is no tarball and no "
    "params_check: do not search genproductions for them. That call reports "
    "the tarball, its cross section and params_check, which reads the "
    "param_card inside the tarball. The Cards/param_card.dat in the process "
    "directory is the model's default, from before <name>_customizecards.dat "
    "is applied; it is not what the gridpack generates with.")

# Said with every "started" and "running" answer of the background tools.
FOLLOW_UP_RULE = ("Wait about {poll} s (e.g. run `sleep {poll}` in your shell), then "
                  "call {tool} again with the same arguments. JobStatus does not "
                  "track this run: it knows only the jobs under .jobs/.")


class GridpackBuildTool(BaseTool):
    """
    Build a MadGraph gridpack from a cards directory via CMS genproductions,
    handling the path constraints that make the script fail obscurely.

    What it does for you:

      * copies the cards into the genproductions tree if they are not already
        there and passes a RELATIVE carddir, since the script concatenates it
        onto its own directory;
      * computes the directory the container must be launched from -- the
        common ancestor of genproductions and of any absolute model path in the
        proc card -- because only the cwd is bind-mounted;
      * picks the `cmssw-elN` wrapper matching SCRAM_ARCH, and refuses an arch
        it does not recognize rather than guessing;
      * takes SCRAM_ARCH from run_period when it is not given, and refuses
        one for a newer OS than that period's chain starts on;
      * reads the per-OS default CMSSW release from the checkout's own
        gridpack_generation.sh, and refuses a checkout that has none for the
        arch's OS (it would stop with "No default CMSSW for current OS!");
      * refuses to start next to an earlier build of the process (its process
        directory stops the script, its tarball would be overwritten) and,
        with rebuild=True, moves that build aside instead of deleting it;
      * refuses a card the script would skip: it reads each card under one
        fixed name (<process_name>_customizecards.dat, not
        _customize_card.dat), and a misnamed one is ignored without a word;
      * when the customizecards sets a parameter that is a particle's mass
        outside the MASS block (LQPARAM 1 = MS1 for 9000005), adds `set
        param_card mass <pdg> <value>` to its copy of the card: MG5 would
        leave that MASS line at the model default, and Pythia reads it from
        the LHE header;
      * after a build, verifies the tarball exists and reports its size and the
        integrated cross-section, ignoring the `0 +- 0 pb` grid-packing pass
        that looks like a failure and is not;
      * and reads the param_card out of the tarball, compares it with every
        `set param_card` line of the customizecards (and expect_params), and
        reports the mass and width of each BSM particle in `params_check`.

    Nothing runs unless run_build=True: a gridpack build is long, so the default
    writes the script and returns the command.

    Input:
        process_name: gridpack name, matching the card filename prefix.
        cards_dir: directory holding <process_name>_proc_card.dat,
            <process_name>_run_card.dat and, to set model parameters,
            <process_name>_customizecards.dat (one word, plural). Other cards
            the script reads: _param_card.dat, _madspin_card.dat,
            _reweight_card.dat, _extramodels.dat, and a few more; a file
            under any other <process_name>_ name is refused.
        expect_params: optional {"LQPARAM 1": 1000.0} or {"MS1": 1000.0},
            checked against the built param_card as well.
        genproductions_dir: clone root, or its bin/MadGraph5_aMCatNLO subdir;
            default the genproductions_path config.
        run_period: the Run 3 period the gridpack is for; sets scram_arch.
        scram_arch: must match the release the gridpack will be showered in
            (pitfall P6) -- LHE generation is compiled, not portable.
        rebuild: move an earlier build of the process aside and start again.
        allow_stale_mass_line: build although a MASS line would keep the
            model default (leave False).
    """

    # ======================== Runtime fields ======================== #
    process_name: Optional[str] = RuntimeField(
        default=None,
        description="Gridpack/process name, e.g. MyModel_pp_xx. Must match the "
        "prefix of the card filenames.",
    )
    cards_dir: Optional[str] = RuntimeField(
        default=None,
        description="Directory containing <process_name>_proc_card.dat, "
        "<process_name>_run_card.dat and <process_name>_customizecards.dat "
        "(that spelling: the script skips _customize_card.dat silently). "
        "Copied into the genproductions tree if not already there.",
    )
    genproductions_dir: Optional[str] = RuntimeField(
        default=None,
        description="genproductions clone root, or its "
        "bin/MadGraph5_aMCatNLO subdirectory. Default: the configured "
        "genproductions_path. A checkout whose gridpack_generation.sh has no "
        "default CMSSW for the arch's OS is refused.",
    )
    scram_arch: Optional[str] = RuntimeField(
        default=None,
        description="SCRAM_ARCH to build under; selects the cmssw-elN "
        "container. Default: genproductions' own arch for the OS run_period's "
        "chain starts on (el8_amd64_gcc10 for every Run 3 period), else "
        "el8_amd64_gcc10. Pass run_period rather than an arch: a gridpack "
        "built for a newer OS than the chain does not run in it.",
    )
    run_period: Optional[str] = RuntimeField(
        default=None,
        description="Run 3 period the gridpack is for: 2022, 2022EE, 2023, "
        "2023BPix or 2024 (or the campaign, e.g. Run3Summer22EE). Sets the "
        "default scram_arch, and a scram_arch for a newer OS than that "
        "period's chain is refused.",
    )
    allow_gridpack_arch_mismatch: bool = RuntimeField(
        default=False,
        description="Build for a newer OS than run_period's chain anyway. The "
        "gridpack sets up its own build arch inside the job, and an el9 one "
        "failed in an el8 job at LPC (libcrypt.so.2 missing): leave False.",
    )
    allow_stale_mass_line: bool = RuntimeField(
        default=False,
        description="Build even though a MASS line of the gridpack's "
        "param_card would keep the model's default. When the customizecards "
        "sets a parameter that is a particle's mass outside the MASS block "
        "(LQPARAM 1 = MS1 for 9000005), MG5 leaves MASS <pdg> at the default, "
        "and Pythia reads it from the LHE header. The tool adds `set "
        "param_card mass <pdg> <value>` to its copy of the cards; it refuses "
        "only when it cannot (cards already inside genproductions) or when "
        "the card sets that MASS entry to another value. Leave False.",
    )
    rebuild: bool = RuntimeField(
        default=False,
        description="Start over when an earlier build of this process is in "
        "the way: its process directory, log and tarball for this arch are "
        "moved into <process_name>.previous-<time>/ next to them (nothing is "
        "deleted) before the build starts. Without it such a build is "
        "refused: gridpack_generation.sh stops on an existing process "
        "directory, and would overwrite the tarball. Following a running or "
        "finished background build is not affected.",
    )
    queue: str = RuntimeField(
        default="local",
        description="gridpack_generation.sh queue argument: 'local' runs the "
        "integration here, 'condor' farms it out.",
    )
    build_dir: Optional[str] = RuntimeField(
        default=None,
        description="Where to write the build script. Defaults to "
        "base_directory.",
    )
    run_build: bool = RuntimeField(
        default=False,
        description="Actually run the build (long: tens of minutes to hours). "
        "Default writes the script and returns the command. Named run_build, "
        "not execute, because BaseTool.execute() is how a tool is invoked.",
    )
    background: bool = RuntimeField(
        default=False,
        description="With run_build: start the build detached and return at "
        "once. Call again with the same arguments to follow it: 'running' "
        "with the log's tail, then 'finished' with the tarball and cross-"
        "section checks. A call with different cards while one runs is "
        "refused; once it has finished, different cards start a new build. "
        "Follow it from the node that started it: from another node of a "
        "login alias it is reported 'elsewhere', with that host.",
    )
    expect_params: Optional[Dict[str, float]] = RuntimeField(
        default=None,
        description="Parameter values the finished gridpack must carry, "
        "checked against the param_card inside the tarball alongside the "
        "customizecards' `set param_card` lines: keys by block and index "
        "('LQPARAM 1', 'MASS 9000005', 'DECAY 9000005') or by name ('MS1').",
    )
    verify_log: Optional[str] = RuntimeField(
        default=None,
        description="Path to an existing gridpack_generation log to parse "
        "instead of building -- reports cross-section and tarball only.",
    )
    # ================================================================ #

    # ========================= State fields ========================= #
    base_directory: str = StateField(
        description="Base sandbox directory for file operations"
    )
    genproductions_path: Optional[str] = StateField(
        default=None,
        description="genproductions clone from the toolkit config "
        "(tb config set heptapod genproductions_path <dir>); "
        "genproductions_dir overrides it.",
    )
    # ================================================================ #

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        # Verification-only mode: no build, just read a log.
        if self.verify_log:
            return self._verify_only()

        warnings: List[str] = []
        genprod_in = self.genproductions_dir or self.genproductions_path
        missing = [n for n in ("process_name", "cards_dir") if not getattr(self, n)]
        if not genprod_in:
            missing.append("genproductions_dir (or the genproductions_path "
                           "config: tb config set heptapod genproductions_path "
                           "<clone>)")
        if missing:
            return self.format_error(
                error="Missing required input",
                reason=f"{', '.join(missing)} must be provided.",
            )

        # A relative path is under the sandbox: since 3.15 heptapod passes an
        # absolute path inside base_directory to the tool as a relative one.
        genprod = os.path.realpath(os.path.join(self.base_directory, genprod_in))
        genprod_from = ("genproductions_dir" if self.genproductions_dir
                        else "the genproductions_path config")
        if self.genproductions_dir and self.genproductions_path:
            configured = os.path.realpath(os.path.join(self.base_directory,
                                                       self.genproductions_path))
            sub = os.sep + os.path.join("bin", "MadGraph5_aMCatNLO")

            def root(p: str) -> str:
                return p[:-len(sub)] if p.endswith(sub) else p
            if root(configured) != root(genprod):
                warnings.append(
                    f"genproductions_dir {genprod} is used, not the configured "
                    f"genproductions_path {configured}. Leave genproductions_dir "
                    "out to use the configured checkout.")
        genprod_root = genprod
        mg5_dir = os.path.join(genprod, "bin", "MadGraph5_aMCatNLO")
        if not os.path.isdir(mg5_dir):
            # Caller may have passed the MG5 subdir directly; recover the root,
            # which is what has to be visible inside the container.
            if os.path.isfile(os.path.join(genprod, "gridpack_generation.sh")):
                mg5_dir = genprod
                parent = os.path.dirname(os.path.dirname(genprod))
                if os.path.isdir(os.path.join(parent, "Utilities")):
                    genprod_root = parent
            else:
                return self.format_error(
                    error="genproductions not found",
                    reason=f"No gridpack_generation.sh under {genprod!r} "
                           f"(from {genprod_from}).",
                    suggestion="Pass the clone root or its "
                               "bin/MadGraph5_aMCatNLO subdirectory.",
                )
        gen_script = os.path.join(mg5_dir, "gridpack_generation.sh")
        try:
            with open(gen_script, errors="replace") as fh:
                gen_text = fh.read()
        except OSError:
            gen_text = ""
        os_defaults = _os_defaults(gen_text)

        # --- SCRAM_ARCH: from run_period, checked against its chain --------
        period = None
        if self.run_period:
            period = resolve_run_period(self.run_period)
            if period is None:
                return self.format_error(
                    error="Unknown run_period",
                    reason=f"{self.run_period!r} is not a known Run 3 period.",
                    context=f"Known: {describe_run_periods()}.",
                    suggestion="Pass one of these, or leave run_period out "
                               "and give scram_arch.")
        chain_arch = RUN_PERIODS[period]["first_step_scram_arch"] if period else None
        chain_os = os_generation(chain_arch)
        if self.scram_arch:
            arch, arch_from = self.scram_arch, "scram_arch"
        elif period:
            arch = (os_defaults["scram_arch"].get(chain_os)
                    or _DEFAULT_ARCH_FOR_OS[chain_os])
            arch_from = (f"run_period {period}: its chain starts on {chain_arch}, "
                         f"and this is genproductions' arch for EL{chain_os}")
        else:
            arch, arch_from = "el8_amd64_gcc10", "default"
        arch_os = os_generation(arch)
        if period and arch_os is not None and arch_os > chain_os:
            mismatch = (
                f"scram_arch {arch} is for EL{arch_os}, but the {period} chain "
                f"starts on {chain_arch}. The gridpack's runcmsgrid.sh sets up "
                f"{arch} inside the job, and at LPC an el9 gridpack in an el8 "
                "job stopped with 'python3: error while loading shared "
                "libraries: libcrypt.so.2' and no events.")
            if not self.allow_gridpack_arch_mismatch:
                return self.format_error(
                    error="Gridpack would not run in this run period",
                    reason=mismatch,
                    context="Nothing was written.",
                    suggestion=f"Leave scram_arch out (run_period gives "
                               f"{os_defaults['scram_arch'].get(chain_os) or _DEFAULT_ARCH_FOR_OS[chain_os]}), "
                               "or pass allow_gridpack_arch_mismatch=True to "
                               "build it anyway.")
            warnings.append("allow_gridpack_arch_mismatch=True: " + mismatch)
        elif period and arch_os is not None and arch_os < chain_os:
            warnings.append(
                f"scram_arch {arch} is for an older OS than the {period} chain "
                f"({chain_arch}). Leave scram_arch out to build for EL{chain_os}.")
        elif not period and arch_os is not None and arch_os > max(
                os_generation(i["first_step_scram_arch"]) for i in RUN_PERIODS.values()):
            warnings.append(
                f"No Run 3 production chain starts on EL{arch_os} (all of "
                f"{', '.join(RUN_PERIODS)} start on EL8), so a gridpack built "
                f"for {arch} will not run in them. Pass run_period to build "
                "for the chain.")

        container = _container_for_arch(arch)
        if container is None:
            return self.format_error(
                error="Unrecognized SCRAM_ARCH",
                reason=f"No container known for {arch!r}.",
                context=f"Known prefixes: {', '.join(sorted(_ARCH_CONTAINER))}.",
                suggestion="A mismatched arch fails at showering time, not "
                           "build time, so it is not guessed here.",
            )
        # Off PATH (no cmsset_default.sh in the server's environment) the
        # bare name fails as "No such file or directory": call it by path.
        container_cmd = container_command(container)
        if container_cmd is None and self.run_build:
            return self.format_error(
                error="Container wrapper not found",
                reason=f"{container} is neither on PATH nor in {CMS_COMMON}.",
                suggestion="Run on a host with /cvmfs/cms.cern.ch mounted (an "
                           "LPC or lxplus login node).",
            )

        # --- does this checkout know the container's OS? ------------------
        known_os = os_defaults["cmssw_version"]
        cmssw_release = known_os.get(arch_os) if arch_os is not None else None
        if known_os and arch_os is not None and cmssw_release is None:
            return self.format_error(
                error="genproductions checkout does not support this OS",
                reason=f"{gen_script} has a default CMSSW release only for OS "
                       f"releases {', '.join(str(k) for k in sorted(known_os))}; "
                       f"under {container} (EL{arch_os}) it stops with 'No "
                       "default CMSSW for current OS!'.",
                context=f"The checkout is from {genprod_from}. Nothing was written.",
                suggestion="Use a current genproductions clone "
                           "(https://github.com/cms-sw/genproductions) and set "
                           "it once with tb config set heptapod "
                           "genproductions_path <clone>. Do not change "
                           "scram_arch to get past this.")
        if not known_os:
            warnings.append(
                f"Could not read the per-OS default CMSSW release from "
                f"{gen_script}, so whether it supports EL{arch_os} was not "
                "checked.")
        if cmssw_release and _release_on_cvmfs(arch, cmssw_release) is False:
            paired = os_defaults["scram_arch"].get(arch_os)
            return self.format_error(
                error="CMSSW release not available for this arch",
                reason=f"Under {container} gridpack_generation.sh runs `scram "
                       f"project CMSSW {cmssw_release}` with SCRAM_ARCH={arch}, "
                       f"and /cvmfs/cms.cern.ch/{arch} has no {cmssw_release}.",
                context="Nothing was written.",
                suggestion=(f"Use {paired}, the arch this checkout pairs with "
                            f"{cmssw_release}, or pass run_period and leave "
                            "scram_arch out." if paired and paired != arch else
                            "Pass run_period and leave scram_arch out."))

        # Every refusal below comes before the first write, so a refused call
        # leaves the genproductions tree and build_dir as they were.

        # --- cards: must end up inside the tree, addressed relatively -----
        cards_src = self.cards_dir
        if not os.path.isabs(cards_src):
            cards_src = os.path.join(self.base_directory, cards_src)
        rel, err = _relative_carddir(cards_src, mg5_dir)
        if err and err != "outside":
            return self.format_error(error="Bad cards directory", reason=err)
        dest = None
        if err == "outside":
            dest = os.path.join(mg5_dir, "cards", self.process_name)
            rel = os.path.relpath(dest, mg5_dir)

        # --- card names: a misnamed card is skipped without a message -----
        suffixes, patches_read, names_from = _card_suffixes_read(
            os.path.join(mg5_dir, "gridpack_generation.sh"))
        name_error, name_warnings = _check_card_names(
            cards_src, self.process_name, suffixes, patches_read)
        if name_error:
            return self.format_error(
                error="Card the build would not read",
                reason=name_error,
                context=f"Card names read from {names_from}.",
                suggestion=f"Rename the card in {cards_src} and call again.",
            )
        warnings.extend(name_warnings)

        # --- customizecards: a literal in here can abort the build --------
        card_error = _check_customizecards(cards_src, self.process_name)
        if card_error:
            return self.format_error(
                error="customizecards would abort the build",
                reason=card_error,
            )

        # --- proc card: does it import a model by absolute path? ----------
        proc_card = os.path.join(cards_src, f"{self.process_name}_proc_card.dat")
        model_path = None
        if os.path.isfile(proc_card):
            with open(proc_card) as fh:
                model_path = _proc_card_model_path(fh.read())
        else:
            warnings.append(
                f"No {os.path.basename(proc_card)} in the cards directory -- "
                "the build will fail unless the name matches process_name."
            )

        # --- MASS lines MG5 would leave at the model default --------------
        mass_fix_lines: List[str] = []
        cc_name = f"{self.process_name}_customizecards.dat"
        cc_src = os.path.join(cards_src, cc_name)
        if model_path and os.path.isdir(model_path) and os.path.isfile(cc_src):
            mass_params, ufo_err = _ufo_mass_parameters(model_path)
            if ufo_err:
                warnings.append(
                    f"Could not read the model's mass parameters ({ufo_err}), so "
                    "MASS lines that MG5 leaves at the default are not fixed "
                    "before the build; params_check reports them afterwards.")
            else:
                with open(cc_src, errors="replace") as fh:
                    mass_fix_lines, conflicts = _mass_lines_to_add(fh.read(), mass_params)
                if conflicts and not self.allow_stale_mass_line:
                    return self.format_error(
                        error="customizecards sets two different masses for one particle",
                        reason="; ".join(conflicts) + ". The events would be at "
                               "one mass and the param_card in the LHE header, "
                               "which Pythia reads, would give the other.",
                        context="Nothing was written.",
                        suggestion=f"Make the `set param_card mass` line in {cc_src} "
                                   "match the parameter, or remove it (the tool then "
                                   "adds the right one), and call again.")
                if conflicts:
                    warnings.append("allow_stale_mass_line=True: " + "; ".join(conflicts))
                if mass_fix_lines and dest is None and not self.allow_stale_mass_line:
                    return self.format_error(
                        error="The gridpack's MASS block would keep the model default",
                        reason=(f"{cc_name} sets a parameter that is a particle's "
                                "mass outside the MASS block. MG5 builds with it but "
                                "leaves the MASS line at the model default, and "
                                "Pythia reads that line from the LHE header. The "
                                "cards are inside genproductions, so the tool does "
                                "not add the line itself."),
                        context="Nothing was written.",
                        suggestion=f"Add these lines to {cc_src} and call again: "
                                   + "; ".join(f"`{ln}`" for ln in mass_fix_lines)
                                   + ". Or pass cards from outside genproductions: "
                                   "the tool adds them to its copy.")
                if mass_fix_lines and dest is None:
                    warnings.append(
                        "allow_stale_mass_line=True: the gridpack's MASS block will "
                        "keep the model default where these lines would fix it: "
                        + "; ".join(mass_fix_lines))
                    mass_fix_lines = []

        # --- where the container must be launched from --------------------
        # The genproductions ROOT, not the MG5 subdir: gridpack_generation.sh
        # resolves its helpers as
        #     script_dir=${PRODHOME%genproductions*}/genproductions/Utilities/scripts
        # and reads MetaData/pdflist_*_run3.dat from the same level. Bind only
        # bin/MadGraph5_aMCatNLO and those vanish, and the $DEFAULT_PDF_SETS
        # substitution quietly falls through to "not using the recommended PDF
        # sets" instead of failing.
        bind_paths = [genprod_root]
        if model_path:
            if not os.path.exists(model_path):
                warnings.append(
                    f"Proc card imports a model at {model_path}, which does "
                    "not exist. MG5 resolves this at code-generation time and "
                    "will fail there."
                )
            bind_paths.append(model_path)
        if model_path and os.path.realpath(model_path) != os.path.normpath(model_path):
            # MG5 opens the path as written in the proc card, inside the
            # container, where only launch_dir (a resolved path) is bound.
            # A symlinked spelling (e.g. /uscms_data/d1/<user> -> d2) can
            # then be missing there even though it exists outside.
            warnings.append(
                f"Proc card imports {model_path}, which goes through a "
                f"symlink to {os.path.realpath(model_path)}. The container "
                "binds only the resolved launch directory, so write the "
                "resolved path in the proc card."
            )
        build_dir = self.build_dir or self.base_directory
        if not os.path.isabs(build_dir):
            build_dir = os.path.join(self.base_directory, build_dir)
        # Resolved like launch_dir, so the script path in the command is
        # spelled the way the bound directory is (no symlink to cross).
        # realpath resolves the part that exists; the rest is made below.
        build_dir = os.path.realpath(build_dir)
        # The script itself must be readable from inside the container, so
        # where we WRITE it constrains where we can launch from just as much
        # as what it reads.
        bind_paths.append(build_dir)

        launch_dir = _common_launch_dir(bind_paths)
        if model_path:
            warnings.append(
                f"Proc card imports a local model, so the container is "
                f"launched from {launch_dir} -- the common ancestor of "
                "genproductions and the model. Only the cwd is bind-mounted; "
                "launching from either directory alone hides the other."
            )

        py_warn = _old_python_arch_warning(arch)
        if py_warn:
            warnings.append(py_warn)

        script_path = os.path.join(build_dir,
                                   f"build_{self.process_name}_gridpack.sh")
        script_text = _build_gridpack_script(
            process_name=self.process_name, rel_carddir=rel,
            genprod_mg5_dir=mg5_dir, scram_arch=arch,
            queue=self.queue, launch_dir=launch_dir, container=container)
        command = _build_launch_command(script_path, launch_dir,
                                        container_cmd or container)
        if container_cmd is None:
            warnings.append(
                f"{container} is neither on PATH nor in {CMS_COMMON} on this "
                "host, so the command will not run here.")

        # --- a background build: follow it, or refuse to disturb it -------
        # The script names only the cards directory, so the cards are hashed
        # separately: changed cards are a different build.
        stem = os.path.join(build_dir, f"{self.process_name}_gridpack")
        paths = _bg_paths(stem)
        sig = _bg_signature(script_text + command)
        cards_sig = _cards_signature(cards_src)
        if mass_fix_lines:
            # The copy MG5 reads has these lines too: a build made without
            # them is not this build.
            cards_sig = _bg_signature(cards_sig + "\n" + "\n".join(mass_fix_lines))
        st = (_bg_state(stem) if self.run_build and self.background
              else {"state": "none"})
        same_cards = st.get("cards") in (None, cards_sig)
        live = st["state"] in ("running", "elsewhere")
        if live and not (st.get("sig") in (None, sig) and same_cards):
            where = f" on {st['host']}" if st["state"] == "elsewhere" else ""
            return self.format_error(
                error="Another build is running",
                reason=f"pid {st['pid']}{where} is building {self.process_name} with "
                       "different cards or settings.",
                suggestion=f"Wait for it, or stop it (kill {st['pid']}{where}) first; if it "
                           f"is already gone, remove {paths['pid']}.")

        # --- an earlier build of this process in the way -------------------
        # gridpack_generation.sh works in <mg5_dir>/<name> and stops when an
        # earlier build left <name>/<name>_gridpack there:
        #     echo "Reusing an existing process directory ${name} is not
        #     actually supported in production at the moment.  Please clean or
        #     move the directory and start from scratch."
        # and it writes the tarball over one of the same name. An agent told to
        # "clean" ran rm -rf in genproductions; rebuild=True moves them instead.
        same = st.get("sig") == sig and same_cards
        if self.run_build and self.background:
            # Mirrors the branches below: only the last one starts a build.
            will_start = not (live or (st["state"] in ("finished", "lost") and same))
        else:
            will_start = self.run_build
        proc_dir = os.path.join(mg5_dir, self.process_name)
        old_tarballs = self._old_tarballs(mg5_dir, arch)
        blocking = ([proc_dir] if os.path.isdir(os.path.join(
            proc_dir, f"{self.process_name}_gridpack")) else []) + old_tarballs
        if blocking and not self.rebuild:
            why = []
            if proc_dir in blocking:
                why.append(f"gridpack_generation.sh stops on the existing "
                           f"process directory {proc_dir} ('Reusing an "
                           "existing process directory ... is not actually "
                           "supported in production')")
            if old_tarballs:
                why.append("the build would overwrite "
                           + ", ".join(os.path.basename(t) for t in old_tarballs))
            if will_start:
                return self.format_error(
                    error="An earlier build is in the way",
                    reason="; ".join(why) + ".",
                    context="Nothing was written.",
                    suggestion="Call again with rebuild=True: the tool moves the "
                               f"earlier build into {self.process_name}.previous-"
                               "<time>/ in the same directory. Do not delete "
                               "anything in genproductions by hand.")
            if not self.run_build:
                warnings.append(
                    "A build started now would be refused: " + "; ".join(why)
                    + ". Pass rebuild=True with run_build=True to move the "
                    "earlier build aside first.")
        if self.rebuild and not will_start and self.run_build and st["state"] in (
                "finished", "lost"):
            ended = "finished" if st["state"] == "finished" else "ended"
            warnings.append(
                "rebuild=True had nothing to do: a build of these cards and "
                f"settings has already {ended} here, and calling again follows "
                f"it. To build them again, remove {paths['pid']} and call again "
                "with rebuild=True.")

        # --- writes: none before this point --------------------------------
        moved_aside = None
        if will_start and self.rebuild:
            items = [proc_dir] if os.path.isdir(proc_dir) else []
            items += old_tarballs
            old_log = os.path.join(mg5_dir, f"{self.process_name}.log")
            if os.path.isfile(old_log):
                items.append(old_log)
            if items:
                aside = os.path.join(mg5_dir, f"{self.process_name}.previous-"
                                     + time.strftime("%Y%m%d-%H%M%S"))
                n = 1
                while os.path.exists(aside + ("" if n == 1 else f"-{n}")):
                    n += 1
                aside += "" if n == 1 else f"-{n}"
                moved: List[str] = []
                try:
                    os.makedirs(aside)
                    for item in items:
                        os.rename(item, os.path.join(aside, os.path.basename(item)))
                        moved.append(os.path.basename(item))
                except OSError as e:
                    return self.format_error(
                        error="Could not move the earlier build aside",
                        reason=str(e),
                        context=f"Moved into {aside} so far: "
                                f"{', '.join(moved) or 'nothing'}. Nothing else "
                                "was written and no build was started.")
                moved_aside = {"directory": aside, "moved": moved}
                warnings.append(
                    f"rebuild=True: moved the earlier build into {aside} "
                    f"({', '.join(moved)}). A fragment or job naming the old "
                    "tarball needs the new one once it is built; a "
                    "GridpackTestEvents record of the old file does not apply "
                    "to it.")
        if dest and not live:          # a running build reads these cards
            os.makedirs(dest, exist_ok=True)
            wanted = {f for f in os.listdir(cards_src)
                      if os.path.isfile(os.path.join(cards_src, f))}
            # SYNC, not copy. A card deleted from the source must disappear
            # here too: an orphaned _extramodels.dat left from a previous
            # attempt is still honoured by gridpack_generation.sh, so the
            # build silently uses a card the author believes they removed.
            stale = [f for f in os.listdir(dest)
                     if os.path.isfile(os.path.join(dest, f)) and f not in wanted]
            for fname in stale:
                os.remove(os.path.join(dest, fname))
            if stale:
                warnings.append(
                    f"Removed stale card(s) from the genproductions tree that "
                    f"are no longer in the source directory: "
                    f"{', '.join(sorted(stale))}. They would otherwise still "
                    "have been used by the build."
                )
            for fname in sorted(wanted):
                shutil.copy2(os.path.join(cards_src, fname),
                             os.path.join(dest, fname))
            if mass_fix_lines:
                with open(os.path.join(dest, cc_name), "a") as fh:
                    fh.write("\n# Added by heptapod GridpackBuildTool: MG5 does not "
                             "update a MASS line\n# defined by another block's "
                             "parameter, and Pythia reads it from the LHE header.\n"
                             + "".join(ln + "\n" for ln in mass_fix_lines))
                warnings.append(
                    f"Added to the copy of {cc_name}: "
                    + "; ".join(mass_fix_lines) + ". The customizecards sets the "
                    "parameter that is this particle's mass, and MG5 would "
                    "leave its MASS line at the model default, which Pythia "
                    "reads from the LHE header. Your original card is unchanged.")
            warnings.append(
                f"Cards copied into the genproductions tree at {dest} and "
                f"passed as the relative path {rel!r}. The originals in "
                f"{cards_src} remain authoritative -- edit those and re-run, "
                "or the two copies drift."
            )
        os.makedirs(build_dir, exist_ok=True)
        _write_if_changed(script_path, script_text)
        cards_in_tree = os.path.join(mg5_dir, rel)

        tarball = os.path.join(
            mg5_dir, f"{self.process_name}_{arch}_*_tarball.tar.xz")

        result: Dict[str, Any] = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "genproductions": mg5_dir,
            "genproductions_from": genprod_from,
            "scram_arch": arch,
            "scram_arch_from": arch_from,
            "cmssw_release": cmssw_release,
            "script": script_path,
            "launch_dir": launch_dir,
            "container": container,
            "relative_carddir": rel,
            "model_path": model_path,
            "expected_tarball_glob": tarball,
            "command": command,
            "executed": False,
        }
        if period:
            result["run_period"] = period
        if cmssw_release:
            result["expected_tarball"] = os.path.join(
                mg5_dir, f"{self.process_name}_{arch}_{cmssw_release}_tarball.tar.xz")
        if moved_aside:
            result["moved_aside"] = moved_aside
        if mass_fix_lines and dest:
            result["customizecards_added"] = mass_fix_lines

        if self.run_build and self.background:
            result["log"] = paths["log"]
            same = st.get("sig") == sig and same_cards
            if st["state"] == "elsewhere":
                result.update(build="elsewhere", pid=st["pid"], host=st["host"],
                              log_tail=_bg_tail(stem))
                result["note"] = (f"Started on {st['host']} and not finished: log in there "
                                  "(the pid means nothing on this node) and call again to "
                                  f"follow it. If it was killed, remove {paths['pid']}.")
            elif st["state"] == "running":
                elapsed = _bg_elapsed(stem)
                poll = _poll_after(elapsed, 60, 600)
                result.update(build="running", pid=st["pid"], log_tail=_bg_tail(stem),
                              elapsed_seconds=elapsed, poll_after_seconds=poll)
                result["note"] = ("Still building. "
                                  + FOLLOW_UP_RULE.format(poll=poll, tool="GridpackBuild")
                                  + " " + _NOTHING_TO_LOOK_FOR)
            elif st["state"] == "finished" and same:
                result.update(build="finished", executed=True, returncode=st["returncode"])
                with open(paths["log"], errors="replace") as fh:
                    result.update(_parse_gridpack_log(fh.read()))
                result.update(self._find_tarball(mg5_dir, arch))
                warnings.extend(_verify_build(result))
                self._add_params_check(result, cards_in_tree, warnings)
                if st.get("cards") is None and not result.get(
                        "params_check", {}).get("match", True):
                    warnings.append(
                        "This build was recorded before the tool hashed the "
                        "cards, so changed cards do not start a new one: "
                        f"remove {paths['pid']} and call again to rebuild.")
                if st["returncode"] not in (0, None):
                    warnings.append(f"The build exited with {st['returncode']}; "
                                    f"see {paths['log']}.")
            elif st["state"] == "lost" and same:
                result.update(build="lost", pid=st.get("pid"), log_tail=_bg_tail(stem))
                warnings.append(f"{st['reason']}. Remove {paths['pid']} to start again.")
            else:
                pid = _bg_start(command, launch_dir, stem, sig, cards_sig)
                poll = _poll_after(0, 60, 600)
                result.update(build="started", pid=pid, poll_after_seconds=poll)
                result["note"] = ("Building in the background (minutes for a simple "
                                  "process, hours for a large one). "
                                  + FOLLOW_UP_RULE.format(poll=poll, tool="GridpackBuild")
                                  + " " + _NOTHING_TO_LOOK_FOR)
                if st["state"] == "finished" and not same_cards:
                    result["note"] += (" The cards changed since the last build "
                                       "here, so this is a new build.")
        elif self.run_build:
            log_path = os.path.join(build_dir,
                                    f"{self.process_name}_gridpack.log")
            try:
                with open(log_path, "w") as log_fh:
                    completed = subprocess.run(
                        command, shell=True, cwd=launch_dir,
                        stdout=log_fh, stderr=subprocess.STDOUT,
                        timeout=60 * 60 * 12,
                    )
            except subprocess.TimeoutExpired:
                result["executed"] = False
                warnings.append("Build exceeded the 12 h timeout.")
            else:
                result["executed"] = True
                result["returncode"] = completed.returncode
                result["log"] = log_path
                with open(log_path, errors="replace") as fh:
                    result.update(_parse_gridpack_log(fh.read()))
                result.update(self._find_tarball(mg5_dir, arch))
                warnings.extend(_verify_build(result))
                self._add_params_check(result, cards_in_tree, warnings)

        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=2)

    def _add_params_check(self, result: Dict[str, Any], cards_dir: str,
                          warnings: List[str]) -> None:
        """Compare the tarball's param_card with the cards; a mismatch goes
        first among the warnings, since the gridpack must not be used."""
        if not result.get("tarball"):
            return
        report, problems = _check_built_params(
            result["tarball"], cards_dir, self.process_name, self.expect_params)
        result["params_check"] = report
        if "error" in report:
            warnings.append(
                f"The built parameters were not checked: {report['error']}.")
        for bad in report.get("inconsistent", []):
            param = bad["defined_as"]
            pdg = bad["entry"].split()[-1]
            warnings.append(
                f"The gridpack's param_card is inconsistent: {bad['entry']} is "
                f"{bad['value']}, but it is defined as {param}, which is "
                f"{bad[param]}. MG5 generates with {param}, so the LHE events "
                "are right, but the stale line goes into the LHE header, and "
                "CMSSW's Pythia reads it: it sets m0 to the stale value. The "
                "events keep their LHE masses (checked, CMSSW_12_4 Pythia "
                "8.306); a particle Pythia makes or decays itself would not. "
                f"Fix: add `set param_card mass {pdg} {bad[param]!r}` to the "
                "customizecards and rebuild with rebuild=True. This tool adds "
                "it itself when it can read the model (an absolute `import "
                "model` path) and copies the cards.")
        warnings[:0] = problems

    def _old_tarballs(self, mg5_dir: str, arch: str) -> List[str]:
        """Tarballs of this process and arch already in the tree."""
        prefix = f"{self.process_name}_{arch}_"
        return [os.path.join(mg5_dir, f) for f in sorted(os.listdir(mg5_dir))
                if f.startswith(prefix) and f.endswith("_tarball.tar.xz")]

    def _find_tarball(self, mg5_dir: str, arch: str) -> Dict[str, Any]:
        """Locate the produced tarball and report its size."""
        prefix = f"{self.process_name}_{arch}_"
        for fname in sorted(os.listdir(mg5_dir)):
            if fname.startswith(prefix) and fname.endswith("_tarball.tar.xz"):
                path = os.path.join(mg5_dir, fname)
                return {"tarball": path,
                        "tarball_bytes": os.path.getsize(path)}
        return {"tarball": None,
                "tarball_error": "No tarball matching "
                                 f"{prefix}*_tarball.tar.xz in {mg5_dir}."}

    def _verify_only(self) -> str:
        path = self.verify_log
        if not os.path.isabs(path):
            path = os.path.join(self.base_directory, path)
        if not os.path.isfile(path):
            return self.format_error(
                error="Log not found", reason=f"{path!r} does not exist.")
        with open(path, errors="replace") as fh:
            parsed = _parse_gridpack_log(fh.read())
        result = {"status": "ok", "schema": SCHEMA_VERSION,
                  "verified_log": path}
        result.update(parsed)
        if "cross_section_pb" not in result:
            result["warning"] = (
                "No non-zero cross-section found. A log reporting only "
                "'0 +- 0 pb' has not completed its pilot run.")
        return json.dumps(result, indent=2)
