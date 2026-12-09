"""
# run.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Running MaRTIn on a problem: the problem file written from a description,
MaRTIn run so that a failure is seen as one, and the summed result read.

WHAT MaRTIn COMPUTES

  MaRTIn integrates vacuum integrals only. A diagram with external momenta
  is first made into vacuum integrals, in one of two ways (code/main.frm):

  uv         infrared rearrangement (IRA, hep-ph/9711266): every
             propagator gets an auxiliary mass mIRA and the integrand is
             expanded in external momenta. The 1/ep poles of a one-loop
             diagram are then exact; finite parts are not, and are cut
             off (FINALEPLIM = -1). Above one loop, mIRA counterterms are
             needed that this module does not add.
  expansion  Taylor expansion of every propagator in the external momenta
             (EXPDENO), finite parts kept (FINALEPLIM = 0). This is the
             hard region of the expansion in small external momenta:
             when every internal line is heavy, the whole amplitude as a
             series; when some are light or massless, the part a heavy
             particle contributes -- the matching coefficient -- with
             the IR regions dropped, their divergences showing as 1/ep
             poles (a loop of massless lines alone is scaleless and
             gives 0). Massless internal lines are fine: MaRTIn stops
             ("Deno(q,0) encountered") only on a propagator carrying no
             loop momentum, which a 1PI diagram does not have.

  Either way only terms up to `order` powers of external momenta survive.
  For "uv" the default is the superficial degree of divergence, 4 - E_B -
  3/2 E_F with ghosts counted as bosons, which is every power a one-loop
  pole of a renormalisable theory can carry. For "expansion" the default
  is 2.

HOW A RUN CAN FAIL WITHOUT SAYING SO, AND WHAT IS DONE ABOUT IT

  martin.py exits 0 when a diagram's FORM run fails; make stops, and the
  sum is never written. Diagrams are computed with make -k, so that every
  failure is seen, and then summed only if every diagram exists. A failed
  diagram is rerun on its own to capture its message.

  martin.py looks for a model it cannot find in the explicit directory in
  the directories of ~/.martin.conf, which may hold a model of the same
  name -- MaRTIn's own SM, typically. Every model the problem names must
  therefore exist in the given models directory before anything runs.

  MaRTIn's Makefile is written for GNU awk and calls it `awk`; on macOS
  `awk` is BSD awk. gawk is put first on PATH under that name.

  make can spin, at full CPU, on a results directory left by an
  earlier run. Every run gets a fresh one.

LAYOUT

  <run_dir>/problems/<name>/loop.<name>.dat   the problem (martin.py
                                        requires problems/<dir>/loop*.dat)
  <run_dir>/results/                    MaRTIn's results
  <run_dir>/results/form.<name>/diasum.sav   the sum, a FORM saved
                                        expression
  <run_dir>/results/math.<name>/diasum.m     the same in Mathematica
  <run_dir>/martin.log                  martin.py's output
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .model_files import read_form, read_qgraf

#: Dirac-algebra schemes code/prc/diracalgebra4d implements.
SCHEMES = ("NDR", "sNDR", "HV", "JEMhv", "NDRmisiak", "LARIN")

QUANTITIES = ("uv", "expansion")

#: Problem folds MaRTIn includes, in its order (code/main.frm).
PROBLEM_FOLDS = ("USERDEF", "TEST", "FOLD1", "FOLD2", "FOLD3", "FOLD4", "FOLD5")

#: Code for FOLD1 before docolour, rather than after. docolour reduces
#: colour to traces and stops on one with an open adjoint index -- a quark
#: or scalar loop with three external gluons, tr(T^a T^b T^c) -- so such
#: a colour structure must be projected out before it runs.
PRECOLOUR = "PRECOLOUR"

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

#: The auxiliary fields from_ufo writes for four-fermion vertices.
AUX_FIELD = re.compile(r"^aux(bar)?\d+$")
_LEG = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*(?:\[\s*([A-Za-z][A-Za-z0-9]*)\s*\])?\s*$")


class MartinRunError(Exception):
    """A problem that cannot be run as described."""


@dataclass
class Problem:
    """A MaRTIn calculation: which amplitude, and how it is evaluated.

    Legs are QGRAF field names, optionally with a momentum, 'ft[q1]'.
    Without one, incoming legs get q1, q2, ... and outgoing legs continue
    the count -- except a two-point function, whose legs share q1.
    """

    model: str
    incoming: Sequence[str]
    outgoing: Sequence[str]
    qgraf_model: Optional[str] = None
    loops: int = 1
    quantity: str = "uv"
    order: Optional[int] = None
    eplim: Optional[int] = None
    scheme: str = "NDR"
    qgraf_options: Optional[str] = None
    qgraf_extra: str = ""
    insertions: int = 0
    defines: Dict[str, str] = field(default_factory=dict)
    folds: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not _NAME.match(self.model):
            raise MartinRunError(f"model {self.model!r}: a FORM name is a letter, then letters, digits, _")
        self.qgraf_model = self.qgraf_model or self.model.lower()
        if self.quantity not in QUANTITIES:
            raise MartinRunError(f"quantity {self.quantity!r}: one of {', '.join(QUANTITIES)}")
        if self.scheme not in SCHEMES:
            raise MartinRunError(f"scheme {self.scheme!r}: one of {', '.join(SCHEMES)}")
        if self.loops not in (0, 1, 2):
            raise MartinRunError("MaRTIn computes tree, one- and two-loop diagrams")
        if self.loops == 0 and self.quantity == "uv":
            raise MartinRunError("a tree has no UV poles; use quantity expansion at loops 0")
        if self.insertions < 0:
            raise MartinRunError("insertions counts four-fermion operators, at least 0")
        if not self.incoming or not self.outgoing:
            raise MartinRunError("give at least one incoming and one outgoing leg")
        unknown = set(self.folds) - set(PROBLEM_FOLDS) - {PRECOLOUR}
        if unknown:
            raise MartinRunError(f"unknown folds {sorted(unknown)}; MaRTIn reads "
                                 f"{', '.join(PROBLEM_FOLDS)}, and {PRECOLOUR} goes before docolour")
        if self.order is not None and self.order < 0:
            raise MartinRunError("order is a number of powers of external momenta, at least 0")

    def legs(self):
        """(incoming, outgoing) as QGRAF 'field[momentum]' strings."""
        parsed = []
        for leg in list(self.incoming) + list(self.outgoing):
            m = _LEG.match(leg)
            if not m:
                raise MartinRunError(f"leg {leg!r}: a field name, optionally with [momentum]")
            parsed.append([m.group(1), m.group(2)])
        if all(mom is None for _, mom in parsed):
            if len(self.incoming) == 1 and len(self.outgoing) == 1:
                parsed[0][1] = parsed[1][1] = "q1"
            else:
                for n, leg in enumerate(parsed, 1):
                    leg[1] = f"q{n}"
        elif any(mom is None for _, mom in parsed):
            raise MartinRunError("give a momentum to every leg or to none")
        legs = [f"{f}[{mom}]" for f, mom in parsed]
        k = len(self.incoming)
        return legs[:k], legs[k:]

    def fields(self) -> List[str]:
        return [_LEG.match(leg).group(1) for leg in list(self.incoming) + list(self.outgoing)]


def superficial_degree(kinds: Sequence[str], insertions: int = 0) -> int:
    """4 - E_B - 3/2 E_F of a 1PI function, plus 2 per inserted
    dimension-six operator (its coefficient has mass dimension -2), at
    least 0; kinds as lint's ("F" Dirac fermion, "G" ghost, "V", "S")."""
    fermions = sum(1 for k in kinds if k == "F")
    bosons = len(kinds) - fermions
    return max(0, int(4 - bosons - 1.5 * fermions) + 2 * insertions)


def field_kinds(qgraf_files: Sequence[str], form_files: Sequence[str]) -> Dict[str, str]:
    """Field name -> "F", "G", "V", "S" or "?", read as the linter reads it."""
    from .lint import Linter
    return Linter(read_qgraf(list(qgraf_files)), [read_form(p) for p in form_files])._kinds()


def qgraf_selection(problem: Problem, aux: Sequence[str] = (),
                    physical: Sequence[str] = ()) -> Tuple[str, List[str]]:
    """QGRAF options and filter statements for a problem.

    Without four-fermion operators: onepi above tree level, nothing at
    tree level. With them (aux fields, see four_fermion.py), the number
    of auxiliary propagators is the number of operator insertions, and
    onepi -- which would reject a 1PI diagram whose contact line is a
    bridge -- becomes "no bridge among the physical fields". An explicit
    qgraf_options replaces the options and the bridge filter, not the
    insertion count."""
    filters = []
    if aux:
        filters.append(f"true = iprop[{', '.join(aux)}, {problem.insertions}, {problem.insertions}] ;")
    if problem.qgraf_options is not None:
        return problem.qgraf_options, filters
    if problem.loops == 0:
        return "", filters
    if aux:
        filters.append(f"true = bridge[{', '.join(physical)}, 0, 0] ;")
        return "", filters
    return "onepi", filters


def problem_text(problem: Problem, order: int, eplim: int, aux: Sequence[str] = (),
                 physical: Sequence[str] = ()) -> str:
    """The loop.dat for a problem, with its order and eplim settled; aux
    and physical are the model's auxiliary and other fields (particle
    names, one per propagator)."""
    from .from_ufo import _qgraf_text
    incoming, outgoing = problem.legs()
    q = problem.qgraf_model
    defines = {
        "FINALEPLIM": str(eplim),
        "NM": "1",
        "MODEL1": problem.model,
        "DSCHEME": problem.scheme,
        ("IRA" if problem.quantity == "uv" else "EXPDENO"): str(order),
    }
    defines.update(problem.defines)
    folds = {name: "" for name in PROBLEM_FOLDS}
    # docolour turns the models' colour objects into MaRTIn's and sums
    # them; MaRTIn's manual puts it in FOLD1 of the problem.
    folds["FOLD1"] = "#include docolour\n"
    precolour = problem.folds.get(PRECOLOUR, "").strip()
    if precolour:
        # Run once, before the first docolour: models written by from_ufo
        # call docolour themselves, at the end of INSERTVERTICES, and run
        # this fold there (from_ufo.PRECOLOUR_HOOK); others reach it here.
        defines["PRECOLOUR"] = "1"
        folds["FOLD1"] = ("#ifndef `PRECOLOURDONE'\n  #define PRECOLOURDONE \"1\"\n"
                          "  #include `PROBLEM' # PRECOLOUR\n  .sort\n#endif\n" + folds["FOLD1"])
    if problem.quantity == "uv":
        # IRA's auxiliary mass enters as eM(mIRA) = (mu^2/mIRA^2)^ep-like
        # factors, which do not change a one-loop pole.
        folds["FOLD5"] = "id eM(mIRA) = 1;\n"
    for name, body in problem.folds.items():
        if name != PRECOLOUR:
            folds[name] += body.rstrip() + "\n"

    options, filters = qgraf_selection(problem, aux, physical)
    qgraf = [f"model = '{q}.prop.lag' ;",
             f"model = '{q}.vrtx.lag' ;",
             f"in = {', '.join(incoming)} ;",
             f"out = {', '.join(outgoing)} ;",
             f"loops = {problem.loops} ;",
             "loop_momentum = p ;",
             f"options = {options} ;", *filters]
    if problem.qgraf_extra.strip():
        qgraf += problem.qgraf_extra.strip().splitlines()
    # QGRAF reads 80 characters a line; a bridge filter over a model's
    # fields is longer, and QGRAF reads a statement across lines.
    lines = ["*--#[ QGRAF :", *_qgraf_text(qgraf).splitlines(), "*--#] QGRAF :", "*--#[ MAIN :"]
    lines += [f'#define {k} "{v}"' for k, v in defines.items()]
    lines.append("*--#] MAIN :")
    for name in PROBLEM_FOLDS:
        lines += [f"*--#[ {name} :", folds[name].rstrip(), f"*--#] {name} :"]
    if precolour:
        lines += [f"*--#[ {PRECOLOUR} :", precolour, f"*--#] {PRECOLOUR} :"]
    return "\n".join(line for line in lines if line != "") + "\n"


#: MaRTIn's own stop messages, and what to change.
HINTS = {
    "Error 127":
        "the makefile could not run a command: FORM (check form_path), or the shell's "
        "`time`, which needs bash on PATH (or GNU time) where /bin/sh is dash",
    "no g5s should ever appear in a trace":
        "NDR cannot take a trace with gamma5; use scheme sNDR (or HV, LARIN)",
    "Deno(0,0) encountered":
        "a scaleless propagator: keep qgraf_options = onepi",
    "Deno(q,0) encountered":
        "a massless propagator carries no loop momentum (a one-particle-reducible "
        "diagram): keep qgraf_options = onepi",
    "Deno(q,M) encountered":
        "IRA met a massive line carrying only external momentum: use onepi",
    "Could not resolve colour contractions":
        "docolour cannot reduce a colour trace with open adjoint indices (a quark or "
        "scalar loop with three or more external gluons): project the colour in the "
        "PRECOLOUR fold",
    "Declaration out of order":
        "a fold's statements are followed by declarations: end the fold with .sort",
}


def _make_environment(base, path: str) -> Dict[str, str]:
    """The environment MaRTIn's make runs in. Its makefile sets SHELL=/bin/sh and
    times FORM with the shell's own `time`; where /bin/sh is dash (Debian,
    Ubuntu) there is no such word, and every diagram fails with "Error 127"
    unless GNU time happens to be installed. A variable given to make through
    MAKEFLAGS overrides the makefile's, so make is handed bash."""
    env = {**base, "PATH": path}
    bash = shutil.which("bash", path=path)
    if bash:
        env["MAKEFLAGS"] = (env.get("MAKEFLAGS", "") + f" SHELL={bash}").strip()
    return env


def hint(message: str) -> Optional[str]:
    for key, text in HINTS.items():
        if key in message:
            return text
    return None


@dataclass
class DiagramFailure:
    diagram: int
    message: str


@dataclass
class MartinRun:
    status: str                       # "ok" | "failed"
    run_dir: str
    problem: str
    diagrams: int = 0
    failures: List[DiagramFailure] = field(default_factory=list)
    form_result: Optional[str] = None
    math_result: Optional[str] = None
    log: str = ""
    message: str = ""
    order: int = 0
    eplim: int = 0


def _gnu_awk_path(bindir: str) -> str:
    """A PATH whose `awk` is GNU awk."""
    path = os.environ.get("PATH", "")
    awk = shutil.which("awk")
    if awk:
        probe = subprocess.run([awk, "--version"], capture_output=True, text=True, errors="replace")
        if "GNU Awk" in probe.stdout:
            return path
    gawk = shutil.which("gawk")
    if not gawk:
        raise MartinRunError("MaRTIn's Makefile needs GNU awk; install gawk (brew install gawk)")
    os.makedirs(bindir, exist_ok=True)
    link = os.path.join(bindir, "awk")
    if not os.path.islink(link):
        os.symlink(gawk, link)
    return f"{bindir}{os.pathsep}{path}"


def _failure_message(output: str) -> str:
    """The lines a failed FORM run left before it terminated: its own
    error lines (file Line n --> ...) when there are any, else what it
    printed last. A failed FORM run can also print binary garbage, which
    is dropped."""
    printable = re.compile(r"[^\t\x20-\x7e]")
    lines = [printable.sub("", l) for l in output.splitlines()]
    errors = []
    for n, line in enumerate(lines):
        if "-->" in line and "Program terminating" not in line:
            text = line.split("-->", 1)[1].strip()
            # FORM wraps its messages at 80 columns
            while n + 1 < len(lines) and lines[n + 1] and "-->" not in lines[n + 1] \
                    and not lines[n + 1].startswith(("++++", "Proper order", "Declarations,")):
                n += 1
                text += lines[n].strip()
            if text not in errors:
                errors.append(text)
    if errors:
        return "\n".join(errors[:4])
    for n, line in enumerate(lines):
        if line.startswith("Program terminating") or "Terminate called" in line:
            start = max(0, n - 4)
            keep = [l for l in lines[start:n + 1]
                    if l.strip() and not l.startswith(("FORM ", "    #-", "Computing "))]
            return "\n".join(keep)
    errors = [l for l in lines if re.search(r"error|Error|ERROR", l)]
    return "\n".join(errors[-5:]) or "\n".join(lines[-10:])


class MartinRunner:
    """Runs martin.py with explicit paths for everything it would otherwise
    look up."""

    def __init__(self, martin_path: str, qgraf_path: str, form_path: str):
        self.martin = os.path.join(martin_path, "martin.py")
        if not os.path.isfile(self.martin):
            raise MartinRunError(f"no martin.py in {martin_path}")
        if not os.path.isfile(qgraf_path):
            raise MartinRunError(f"QGRAF not found at {qgraf_path}")
        self.qgraf = qgraf_path
        self.form = shutil.which(form_path) or form_path
        if not os.path.isfile(self.form):
            raise MartinRunError(f"FORM not found at {form_path}")

    def _martin(self, loop_dat, models_dir, results, prc, env, targets, jobs, timeout):
        cmd = [sys.executable, "-W", "ignore", self.martin, loop_dat, "-j", str(jobs),
               "-f", os.path.join(models_dir, "form"), "-q", os.path.join(models_dir, "qgraf"),
               "-p", prc, "-r", results,
               "--qgraf-bin", self.qgraf, "--form-bin", self.form, "--form-opt=-M"]
        cmd += ["--", *targets] if targets and targets[0].startswith("-") else targets
        return subprocess.run(cmd, cwd=os.path.dirname(results), env=env,
                              capture_output=True, text=True, errors="replace", timeout=timeout)

    def run(self, problem: Problem, run_dir: str, models_dir: str, *, jobs: int = 4,
            timeout: int = 1800, overwrite: bool = False, max_reruns: int = 3) -> MartinRun:
        qgraf_files = [os.path.join(models_dir, "qgraf", f"{problem.qgraf_model}.{part}.lag")
                       for part in ("prop", "vrtx")]
        form_file = os.path.join(models_dir, "form", f"model_{problem.model}")
        missing = [p for p in qgraf_files + [form_file] if not os.path.isfile(p)]
        if missing:
            raise MartinRunError(
                "model files not found: " + ", ".join(missing) +
                ". (MaRTIn would look for them in ~/.martin.conf's directories next, "
                "and may find a different model of the same name there.)")

        kinds = field_kinds(qgraf_files, [form_file])
        unknown = [f for f in problem.fields() if f not in kinds]
        if unknown:
            raise MartinRunError(f"fields not in {problem.qgraf_model}: {', '.join(unknown)}")
        propagated = [p.field for p in read_qgraf(qgraf_files).propagators]
        aux = [f for f in propagated if AUX_FIELD.match(f)]
        physical = [f for f in propagated if not AUX_FIELD.match(f)]
        if problem.insertions and not aux:
            raise MartinRunError(f"{problem.qgraf_model} has no four-fermion operators to insert")
        if problem.order is not None:
            order = problem.order
        elif problem.quantity == "uv":
            order = superficial_degree([kinds[f] for f in problem.fields()], problem.insertions)
        else:
            order = 2
        eplim = problem.eplim if problem.eplim is not None else (-1 if problem.quantity == "uv" else 0)

        if os.path.exists(run_dir):
            if not overwrite:
                raise MartinRunError(f"{run_dir} exists; choose another name or overwrite it")
            shutil.rmtree(run_dir)
        name = os.path.basename(os.path.normpath(run_dir))
        if not _NAME.match(name):
            raise MartinRunError(f"run name {name!r}: a letter, then letters, digits, _")
        # A suffix, loop.<name>.dat: with none, the Makefile's ifndef
        # PROBLEM_SUFFIX sets it to a literal "".
        loop_dat = os.path.join(run_dir, "problems", name, f"loop.{name}.dat")
        results = os.path.join(run_dir, "results")
        prc = os.path.join(run_dir, "prc")
        for d in (os.path.dirname(loop_dat), prc):
            os.makedirs(d)
        with open(loop_dat, "w") as fh:
            fh.write(problem_text(problem, order, eplim, aux, physical))
        env = _make_environment(os.environ, _gnu_awk_path(os.path.join(run_dir, ".bin")))
        # FORM 5 reads FORM_PATH from the environment as its include path,
        # replacing the FORMPATH MaRTIn's Makefile exports; MaRTIn's own
        # procedures (maindeclare, ...) are then not found and every diagram
        # fails. FORM_PATH is also heptapod's override for form_path, so it is
        # set wherever that override is used. The FORM binary is passed
        # explicitly; the variable is not needed below this point.
        env.pop("FORM_PATH", None)

        out = MartinRun(status="failed", run_dir=run_dir, problem=loop_dat,
                        log=os.path.join(run_dir, "martin.log"), order=order, eplim=eplim)
        log = []
        try:
            proc = self._martin(loop_dat, models_dir, results, prc, env, ["-k"], jobs, timeout)
        except subprocess.TimeoutExpired:
            out.message = f"MaRTIn did not finish in {timeout} s"
            return out
        log.append(proc.stdout + proc.stderr)

        info = os.path.join(results, f"make.{name}.info")
        n = 0
        if os.path.isfile(info):
            m = re.search(r"NUMBER_OF_DIAGRAMS\s*=\s*(\d+)", open(info).read())
            n = int(m.group(1)) if m else 0
        out.diagrams = n
        if n == 0:
            out.message = _failure_message(proc.stdout + proc.stderr)
            self._write_log(out.log, log)
            return out

        form_dir = os.path.join(results, f"form.{name}")
        failed = [i for i in range(1, n + 1) if not os.path.isfile(os.path.join(form_dir, f"dia{i}.sav"))]
        for i in failed[:max_reruns]:
            rerun = self._martin(loop_dat, models_dir, results, prc, env, [f"dia{i}"], 1, timeout)
            log.append(rerun.stdout + rerun.stderr)
            out.failures.append(DiagramFailure(i, _failure_message(rerun.stdout + rerun.stderr)))
        out.failures += [DiagramFailure(i, "not rerun") for i in failed[max_reruns:]]
        if failed:
            out.message = f"{len(failed)} of {n} diagrams failed"
            self._write_log(out.log, log)
            return out

        proc = self._martin(loop_dat, models_dir, results, prc, env, ["sum"], jobs, timeout)
        log.append(proc.stdout + proc.stderr)
        self._write_log(out.log, log)
        total = os.path.join(form_dir, "diasum.sav")
        if not os.path.isfile(total):
            out.message = "the diagrams were computed but not summed: " + _failure_message(proc.stdout)
            return out
        out.status = "ok"
        out.form_result = total
        math = os.path.join(results, f"math.{name}", "diasum.m")
        out.math_result = math if os.path.isfile(math) else None
        return out

    @staticmethod
    def _write_log(path, parts):
        with open(path, "w") as fh:
            fh.write("\n".join(parts))


def print_result(form: str, sav: str, expression: str = "diasum", bracket: str = "ep",
                 statements: str = "", timeout: int = 300) -> str:
    """A saved expression as FORM prints it, bracketed in `bracket`."""
    # A tree-level result has no ep; declaring it is harmless otherwise.
    program = (f"Off statistics;\nLoad {sav} {expression};\nS ep;\nG R = {expression};\n.sort\n"
               f"{statements}\nB {bracket};\nFormat 120;\nPrint +s;\n.end\n")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "print.frm")
        with open(path, "w") as fh:
            fh.write(program)
        proc = subprocess.run([form, "-q", path], cwd=tmp, capture_output=True,
                              text=True, errors="replace", timeout=timeout)
    m = re.search(r"^\s+R =\s*\n(.*?;)\s*$", proc.stdout, re.M | re.S)
    if not m:
        raise MartinRunError("FORM could not print the result:\n" + proc.stdout[-2000:])
    return m.group(1)
