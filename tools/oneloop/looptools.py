"""
# looptools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
LoopTools as a subprocess.

looptools_driver.c, built against a LoopTools install by
scripts/build_looptools_driver.sh, reads one JSON request per line and
writes one JSON answer per line, like FORM or wolframscript but long-lived:
one process serves every integral of a call, so LoopTools' cache works.

A request names a function the pvexpr way (C12), with LoopTools' arguments
(squared momenta, then squared masses) and its settings: mu^2 (mudim),
Delta, whether the UV pole is in the 1/eps coefficient (uvdiv), and the IR
regulator lambda^2 (> 0: photon mass squared; 0, -1, -2: dimensional
regularisation, finite part and pole coefficients). Every answer carries
the eps^0, eps^-1 and eps^-2 coefficients.
"""


import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import sympy as sp

from .pvexpr import (PVEvalError, PVExpr, Value, evaluate, gram_conditioning, mass_hierarchy, pv_function,
                     pv_mpmath, unrealisable_momenta, uv_coefficient)

DRIVER_NAME = "heptapod-looptools"
_SOURCE = Path(__file__).with_name("looptools_driver.c")
_BUILD_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_looptools_driver.sh"


class LoopToolsError(RuntimeError):
    """LoopTools is missing, failed, or refused a request."""


#: Below this |det G|/scale^n a C or D tensor coefficient is recomputed by
#: integrating its Feynman parameters (mpmath), which never inverts G.
#: Measured on b -> s gamma's C11(0, mb^2, 0; MPhi^2, MPhi^2, MChi^2) at
#: MPhi = 1200: LoopTools is right to 5 digits at ratio 3e-7 (mb = 40), 64%
#: off at 4e-11 (mb = 4.18) and 1e5 times off at 1e-14 (mb = 0.5).
GRAM_THRESHOLD = 1e-5

#: Below this max|p^2|/max m^2 (with some p^2 nonzero) a C or D function is
#: integrated over Feynman parameters too: LoopTools' C0 and D0 are about
#: 1e-11 right at 1e-4 and lose a digit or more per decade below it (C0 is
#: 2e-7 off in a lepton dipole at m_mu-like masses against 800 GeV). Where
#: the Feynman-parameter integral cannot stand in, the LoopTools value is
#: kept with a warning, or listed unreliable below HIERARCHY_UNRELIABLE.
HIERARCHY_THRESHOLD = 1e-4
HIERARCHY_UNRELIABLE = 1e-8


def _fallback_value(name: str, args: Sequence[float], settings: "Settings") -> Value:
    """The mpmath value of one integral, in LoopTools' conventions for
    these settings (Delta's value in the finite part)."""
    v = pv_mpmath(name, args, mu2_value=settings.mudim)
    if settings.delta:
        v.finite += settings.delta * v.eps1
    return v


@dataclass
class Settings:
    """LoopTools' regulator settings (LoopTools 2.16 manual, sect. 4)."""
    mudim: float = 1.0       # mu^2
    delta: float = 0.0       # Delta in the finite part; 0 is MS-bar
    uvdiv: float = 1.0       # 1: the UV pole is in the eps^-1 coefficient
    lam: float = 1.0         # lambda^2 > 0: photon-mass IR regulator; 0, -1, -2: dim. reg.
    minmass: float = 0.0     # masses below this are treated as zero (collinear)

    def request(self) -> Dict[str, float]:
        return {"mudim": self.mudim, "delta": self.delta, "uvdiv": self.uvdiv,
                "lambda": self.lam, "minmass": self.minmass}


def resolve_looptools(path: Optional[str] = None) -> Optional[str]:
    """The LoopTools install prefix: explicit, else looptools_path config."""
    if path:
        return path
    from config_resolve import resolve_path
    return resolve_path("looptools_path")


def driver_path(prefix: str) -> Path:
    return Path(prefix) / "bin" / DRIVER_NAME


def build_driver(prefix: str, output: Optional[str] = None, timeout: int = 120) -> str:
    """Build the driver against LoopTools at prefix; returns its path.

    gfortran links (LoopTools is Fortran): FC overrides it, CC the C compiler."""
    if not _BUILD_SCRIPT.is_file():
        raise LoopToolsError(f"build script missing: {_BUILD_SCRIPT}")
    env = dict(os.environ)
    if "FC" not in env:
        env["FC"] = shutil.which("gfortran") or "/opt/homebrew/bin/gfortran"
    cmd = ["bash", str(_BUILD_SCRIPT), prefix] + ([output] if output else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise LoopToolsError(f"building the LoopTools driver failed:\n{proc.stderr.strip()[-2000:]}")
    return proc.stdout.strip().splitlines()[-1]


def find_driver(prefix: Optional[str], build: bool = True) -> str:
    """The driver for a LoopTools prefix, built on first use (or when the
    source is newer)."""
    if not prefix:
        raise LoopToolsError("looptools_path is not configured: set it to the LoopTools "
                             "install prefix (with include/clooptools.h and lib/libooptools.a)")
    exe = driver_path(prefix)
    if exe.is_file() and exe.stat().st_mtime >= _SOURCE.stat().st_mtime:
        return str(exe)
    if not build:
        raise LoopToolsError(f"no driver at {exe}; run scripts/build_looptools_driver.sh {prefix}")
    return build_driver(prefix)


def _messages_by_request(stderr: str) -> Dict[str, str]:
    """Split the driver's stderr at its "@@heptapod-request <id>" marks."""
    out: Dict[str, List[str]] = {}
    current = None
    for line in stderr.splitlines():
        if line.startswith("@@heptapod-request "):
            current = line.split(" ", 1)[1].strip().strip('"')
            out.setdefault(current, [])
        elif current is not None and line.strip():
            out[current].append(line.rstrip())
    return {k: "\n".join(v) for k, v in out.items() if v}


class LoopTools:
    """One driver process; evaluate() sends a batch of requests."""

    def __init__(self, driver: str, timeout: float = 120.0):
        self.driver = driver
        self.timeout = timeout

    @classmethod
    def from_config(cls, prefix: Optional[str] = None, timeout: float = 120.0) -> "LoopTools":
        return cls(find_driver(resolve_looptools(prefix)), timeout)

    def run(self, requests: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
        """Send raw requests, return raw answers in order.

        Whatever LoopTools printed while computing a request comes back
        as that answer's "messages" (the driver marks each request on
        stderr)."""
        lines = []
        for i, r in enumerate(requests):
            lines.append(json.dumps({"id": i, **r}))
        env = dict(os.environ, GFORTRAN_UNBUFFERED_PRECONNECTED="y")
        try:
            proc = subprocess.run([self.driver], input="\n".join(lines) + "\n", env=env,
                                  capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            raise LoopToolsError(f"LoopTools timed out after {self.timeout} s") from None
        except OSError as exc:
            raise LoopToolsError(f"cannot run {self.driver}: {exc}") from None
        answers = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                answers.append(json.loads(line))
        if len(answers) != len(requests):
            raise LoopToolsError(
                f"LoopTools answered {len(answers)} of {len(requests)} requests "
                f"(exit {proc.returncode}): {proc.stderr.strip()[-1500:]}")
        messages = _messages_by_request(proc.stderr)
        for a in answers:
            text = messages.get(str(a.get("id")), "")
            if text:
                a["messages"] = text
        return answers

    def integrals(self, calls: Sequence[Mapping[str, object]],
                  settings: Optional[Settings] = None,
                  imag_args: Optional[Sequence[Optional[Sequence[float]]]] = None) -> List[Value]:
        """Evaluate [{function, args}...]; one Value per call."""
        settings = settings or Settings()
        reqs, ill = [], {}
        for i, c in enumerate(calls):
            f = pv_function(str(c["function"]))
            args = [float(a) for a in c["args"]]
            if len(args) != f.nargs:
                raise LoopToolsError(f"{f.name} takes {f.nargs} arguments, got {len(args)}")
            req = {"family": f.family, "index": f.offset,
                   "args": args, **settings.request()}
            if imag_args and imag_args[i]:
                req["args_im"] = [float(a) for a in imag_args[i]]
            g = gram_conditioning(f.name, args)
            h = mass_hierarchy(f.name, args)
            if unrealisable_momenta(f.name, args):
                ill[i] = {"why": "external invariants no real momenta have (a timelike invariant, "
                                 "Gram determinant > 0)",
                          "loss": f"LoopTools' {f.name} is not the integral there",
                          "vanishes": "the momenta are not real four-vectors",
                          "unreliable": True}
            elif g is not None and g < GRAM_THRESHOLD:
                ill[i] = {"why": f"Gram determinant ratio {g:.1e} < {GRAM_THRESHOLD:g}",
                          "loss": f"LoopTools' tensor reduction loses about "
                                  f"{-math.log10(max(g, 1e-300)):.0f} digits here",
                          "vanishes": f"the Gram determinant vanishes (ratio {g:.1e})",
                          "unreliable": True}
            elif h is not None and h < HIERARCHY_THRESHOLD:
                ill[i] = {"why": f"external invariants {h:.1e} of the largest squared mass "
                                 f"(< {HIERARCHY_THRESHOLD:g})",
                          "loss": f"LoopTools' {f.name} loses digits at this hierarchy",
                          "vanishes": f"the invariants are {h:.1e} of the masses",
                          "unreliable": h < HIERARCHY_UNRELIABLE}
            reqs.append(req)
        # An ill-conditioned Gram determinant, or external invariants far
        # below the masses: the integral is integrated over its Feynman
        # parameters instead (exact Gram zeros included, where LoopTools
        # returns no number at all). Where that cannot be done (above a
        # threshold, IR divergent, complex masses) LoopTools' value is kept
        # and flagged.
        replaced: Dict[int, Value] = {}
        for i, info in ill.items():
            c = calls[i]
            what = f"{c['function']}{tuple(float(a) for a in c['args'])}"
            why = None
            if imag_args and imag_args[i]:
                why = "complex masses"
            elif settings.uvdiv != 1.0:
                why = "uvdiv != 1"
            else:
                try:
                    v = _fallback_value(str(c["function"]), [float(a) for a in c["args"]], settings)
                    v.fallback.append(f"{what}: {info['why']}, evaluated with mpmath (Feynman "
                                      "parameters) instead of LoopTools")
                    replaced[i] = v
                except PVEvalError as exc:
                    why = str(exc)
            if why is not None:
                info["cannot"] = why
        keep = [i for i in range(len(calls)) if i not in replaced]
        answers = dict(zip(keep, self.run([reqs[i] for i in keep]))) if keep else {}
        out = []
        for i, c in enumerate(calls):
            if i in replaced:
                out.append(replaced[i])
                continue
            a = answers[i]
            bad = "error" in a or not all(math.isfinite(x) for pair in a.get("eps", []) for x in pair)
            if bad and i in ill:
                info = ill[i]
                raise LoopToolsError(
                    f"{c['function']}{tuple(c['args'])}: {info['vanishes']} and LoopTools gives no "
                    f"finite number; the Feynman-parameter integral cannot stand in "
                    f"({info['cannot']}). Evaluate in closed form instead (EvaluateOneLoop mode "
                    "analytic, with series in the small invariant)")
            if bad and not (imag_args and imag_args[i]) and settings.uvdiv == 1.0:
                # LoopTools has no number (a scalar C0 with a tiny external mass,
                # e.g. m_mu^2 against TeV masses): the Feynman-parameter integral,
                # when it exists, stands in -- said so; otherwise the error below.
                try:
                    v = _fallback_value(str(c["function"]), [float(x) for x in c["args"]], settings)
                    v.fallback.append(f"{c['function']}{tuple(float(x) for x in c['args'])}: LoopTools "
                                      "returned no finite number; evaluated with mpmath (Feynman parameters)")
                    out.append(v)
                    continue
                except PVEvalError:
                    pass
            if "error" in a:
                raise LoopToolsError(f"{c['function']}: {a['error']}")
            e = [complex(re, im) for re, im in a["eps"]]
            for z in e:
                if not (math.isfinite(z.real) and math.isfinite(z.imag)):
                    raise LoopToolsError(
                        f"{c['function']}{tuple(c['args'])} is not finite: an IR or collinear "
                        "divergence without a regulator, or a tensor coefficient at a vanishing "
                        "Gram determinant (e.g. dipole kinematics at q^2 = 0), which LoopTools' "
                        "reduction cannot take -- evaluate it in closed form (EvaluateOneLoop "
                        "mode analytic) instead")
            v = Value(e[0], e[1], e[2])
            f = pv_function(str(c["function"]))
            if i in ill:
                info = ill[i]
                msg = (f"{f.name}{tuple(c['args'])}: {info['why']}; {info['loss']} and the "
                       f"Feynman-parameter integral cannot stand in ({info['cannot']})")
                if info["unreliable"]:
                    v.unreliable.append(msg + ". Do not trust this value: use EvaluateOneLoop mode "
                                        "analytic (series in the small invariant)")
                else:
                    v.warnings.append(msg)
            if f.family == "A" and settings.uvdiv:
                # LoopTools leaves the eps^-1 slot of A0 and A00 empty (it
                # fills it for B, C and D); A has no IR pole, so the slot is
                # the exact UV coefficient.
                v.eps1 = complex(uv_coefficient(f.name, [sp.nsimplify(x) for x in c["args"]]))
            if "Discrepancy" in a.get("messages", ""):
                v.warnings.append(
                    f"{f.name}{tuple(c['args'])}: LoopTools' two implementations disagree "
                    "(\"Discrepancy\"); the value is unreliable. Check that the kinematics are "
                    "physical: two timelike momenta need |p1.p2| >= sqrt(p1^2 p2^2), i.e. "
                    "(p1+p2)^2 above (sqrt(p1^2) + sqrt(p2^2))^2 or below (sqrt(p1^2) - sqrt(p2^2))^2.")
            out.append(v)
        return out

    def evaluate(self, expr: PVExpr, point: Mapping[str, float],
                 settings: Optional[Settings] = None) -> Value:
        """A pvexpr at a point: every integral in one driver call."""
        from .pvexpr import looptools_calls
        calls = looptools_calls(expr, point)
        values = dict(((c["function"], tuple(c["args"])), v)
                      for c, v in zip(calls, self.integrals(calls, settings)))

        def pv(name, args):
            return values[(name, tuple(args))]

        return evaluate(expr, point, pv)


# ── precision of a sum ───────────────────────────────────────────────────

#: Digits a float64 integral is trusted to, and the cancellation between the
#: PV terms of a result that is reported (warning) and that leaves too few of
#: them (unreliable).
ENGINE_DIGITS = 15
CANCELLATION_WARNING = 4
CANCELLATION_UNRELIABLE = 7


def precision(value: Value) -> Dict[str, object]:
    """How many digits the PV terms of a result cancelled, and what that
    leaves of the engine's ENGINE_DIGITS. Above CANCELLATION_UNRELIABLE the
    value is listed unreliable, above CANCELLATION_WARNING it carries a
    warning; a sum that is exactly zero while its terms are not is
    unreliable too (it is zero only to the terms' rounding)."""
    d = value.digits_cancelled()
    out: Dict[str, object] = {"terms_magnitude": value.size()}
    if d is None:
        out.update({"digits_cancelled": None, "digits_left": 0})
        value.unreliable.append(
            f"the PV terms (sum of moduli {value.size():.3e}) cancel exactly in float64: the "
            f"result is zero only to about {value.size() * 10 ** -ENGINE_DIGITS:.1e}. Use "
            "EvaluateOneLoop mode analytic to see whether it vanishes")
        return out
    left = ENGINE_DIGITS - d
    out.update({"digits_cancelled": round(d, 1), "digits_left": round(left, 1)})
    if d > CANCELLATION_UNRELIABLE:
        value.unreliable.append(
            f"the PV terms cancel {d:.1f} digits (sum of moduli {value.size():.3e} against "
            f"|value| {abs(value.finite):.3e}), leaving about {left:.0f} of float64's "
            f"{ENGINE_DIGITS}. Use EvaluateOneLoop mode analytic (points evaluate the closed "
            "form at raised precision)")
    elif d > CANCELLATION_WARNING:
        value.warnings.append(
            f"the PV terms cancel {d:.1f} digits; about {left:.0f} remain")
    return out


# ── stability of a result ────────────────────────────────────────────────

def _close(a: complex, b: complex, scale: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(scale, 1e-300)


def stability(lt: LoopTools, expr: PVExpr, point: Mapping[str, float],
              settings: Optional[Settings] = None, mu_factor: float = 1e4,
              lambda_factor: float = 1e4, rtol: float = 1e-8) -> Dict[str, object]:
    """Checks that a numerical result is what it claims to be.

    mu: the finite part at mu^2 and mu^2*mu_factor must differ by exactly
    eps1*L + eps2*L^2/2, L = log(mu_factor) -- the whole result scales as
    (mu^2)^eps. A failure means the evaluation is not trustworthy (loss of
    precision, a function evaluated outside its domain).

    lambda (photon-mass IR regulator): the finite part at lambda^2 and
    lambda^2*lambda_factor. Equal: the result is IR finite. Different: it
    depends on log(lambda^2) with the coefficient reported -- IR divergent,
    to be cancelled against real emission.

    ir (dimensional regularisation): the IR poles, i.e. the eps^-2
    coefficient and the eps^-1 coefficient less the UV pole.

    uv: the UV pole (the 1/eps coefficient with a photon-mass regulator)
    against the exact pole PVExpr.uv_pole() gives at this point."""
    from .pvexpr import evaluate_closed_form
    s0 = settings or Settings()
    base = lt.evaluate(expr, point, s0)
    s_mu = Settings(**{**s0.__dict__, "mudim": s0.mudim * mu_factor})
    moved = lt.evaluate(expr, point, s_mu)
    L = math.log(mu_factor)
    expected = base.eps1 * L + base.eps2 * L * L / 2
    got = moved.finite - base.finite
    scale = max(abs(base.finite), abs(moved.finite), abs(expected))
    out: Dict[str, object] = {
        "mu": {"verdict": "ok" if _close(got, expected, scale, rtol) else "failed",
               "mu2": [s0.mudim, s_mu.mudim],
               "finite_difference": [got.real, got.imag],
               "expected": [expected.real, expected.imag]},
    }
    # The UV pole alone: with a photon-mass regulator the 1/eps coefficient
    # holds nothing else.
    uv_run = base if s0.lam > 0 else lt.evaluate(expr, point, Settings(**{**s0.__dict__, "lam": 1.0}))
    exact = complex(evaluate_closed_form(expr.uv_pole(), point)) if expr.terms else 0j
    # A pole that cancels (to 0, or to rounding) is compared on the scale of
    # the result's terms: float64 leaves about 1e-15 of them of a zero.
    uv_ok = abs(uv_run.eps1 - exact) <= max(1e-7 * max(abs(exact), abs(uv_run.eps1)), 1e-12 * base.size(), 1e-19)
    out["uv"] = {"verdict": "ok" if uv_ok else "failed",
                 "numeric": [uv_run.eps1.real, uv_run.eps1.imag],
                 "exact": [exact.real, exact.imag]}
    if s0.lam > 0:
        s_l = Settings(**{**s0.__dict__, "lam": s0.lam * lambda_factor})
        lv = lt.evaluate(expr, point, s_l)
        d = lv.finite - base.finite
        ok = _close(lv.finite, base.finite, max(abs(base.finite), abs(lv.finite)), rtol)
        coeff = d / math.log(lambda_factor)
        out["lambda"] = {"verdict": "ok" if ok else "ir_divergent",
                         "lambda2": [s0.lam, s_l.lam],
                         "log_lambda2_coefficient": [coeff.real, coeff.imag]}
    else:
        ir1 = base.eps1 - uv_run.eps1
        scale = max(abs(base.finite), abs(base.eps1), abs(base.eps2), 1e-300)
        finite_ir = abs(ir1) <= 1e-9 * scale and abs(base.eps2) <= 1e-9 * scale
        out["ir"] = {"verdict": "ok" if finite_ir else "ir_divergent",
                     "eps^-1": [ir1.real, ir1.imag], "eps^-2": [base.eps2.real, base.eps2.imag]}
    warnings = sorted(set(base.warnings + moved.warnings))
    if warnings:
        out["warnings"] = warnings
    return out
