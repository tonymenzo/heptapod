"""
# records.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Hadronic matrix elements as cited, versioned records: formats
heptapod-hadronic/1 (docs/design/hadronic-matrix-elements.md) and
heptapod-hadronic/2 (docs/design/hadronic-weak-sector.md).

A record lives in data/hadrons/records/<id>@<version>/entry.json with the
sources it quotes in sources/ beside it:

  format          "heptapod-hadronic/1" or "heptapod-hadronic/2"
  id, version     a slug and a semantic version; released records never change
  kind            transition_ff | elastic_ff | timelike_ff | meson_meson_ff |
                  decay_constant | nucleon_coupling | nuclear_ff | branching_fraction
                  | sm_input (/2 only)
  process         what the matrix element describes, e.g. "pi0 -> gamma* gamma"
  variable        {"name": "q2", "unit": "GeV^2", "min": .., "max": ..,
                   "outside": "refuse" | "hold" | "extrapolate"}; omitted for a constant
  parametrisation {"form": one of FORMS, plus the form's fixed settings}
  parameters      {name: {"value", "error" (one sigma, symmetric), "cite" | "rationale"}}
  correlations    optional {"names": [...], "matrix": [[...]]} for the parameters
  normalisation   optional {"value": F(0) or the quantity normalised to, "cite" | "rationale"}
  alternatives    [{"id": "<id>@<version>", "why": ...}]
  validation      [{"quantity", "value", "error", "tolerance", "cite", "test"}]
  citations       [{"id", "source", "locator", "quote", "file", "sha256"}]
  notes           what the record does not cover

heptapod-hadronic/2 adds:

  unit            optional; the unit of a dimensionful value ("GeV", "GeV^-2"), which is
                  otherwise dimensionless or the variable's
  definition      {"tex": the matrix element or quantity, "conventions": the
                   normalisation, sign and phase conventions and the isospin factor};
                  required for decay_constant and meson_meson_ff
  components      {name: {"parametrisation", "parameters", "normalisation"}}, in place of
                  the top-level parametrisation and parameters, for a record holding
                  several form factors (f_plus, f_zero; V, A0, A1, A12; ...). Its
                  parameters are named "<component>.<parameter>" in correlations, so a
                  correlation can span form factors.
  derived         a parameter of a component may be {"derived": {"equal_at":
                  {"component": c, "x": x0, "factor": k}}, "cite" | "rationale"} in place
                  of a value: it is solved so that this component at x0 equals k (default
                  1) times component c at x0. Only a series coefficient (a_k of z_expansion,
                  bcl, bsz), the value of a constant, or the multiplicative norm of slope,
                  linear, dipole and kl3_dispersive can be derived. A derived
                  parameter has no error and is not correlated; it is recomputed whenever the
                  free parameters move, so its uncertainty follows from theirs.

Every parameter, the normalisation and every validation entry carry cite (a
citation id or list) or rationale. Each citation's quote must appear in its
saved file (whitespace-normalised) and the file's SHA-256 must match.

FORMS (F as a function of the variable x, q2 in GeV^2 unless stated):

  constant      F = value
  slope         F = norm / (1 - b x)                     b in GeV^-2 (single pole, b = 1/Lambda^2)
  linear        F = norm (1 + a x / m^2)                 a dimensionless, m in GeV (setting "mass")
  dipole        F = norm / (1 - x / Lambda^2)^2
  vmd           F = sum_i c_i m_i^2 / (m_i^2 - x - i m_i Gamma_i)   complex for x > 0
                parameters c_1.., m_1.., Gamma_1.. (Gamma may be omitted: 0)
  z_expansion   F = P(x)^-1 sum_k a_k z(x)^k,  z = (sqrt(tc - x) - sqrt(tc - t0)) / (sqrt(tc - x) + sqrt(tc - t0))
                settings: t_cut, t0, pole_mass (P = 1 - x/pole_mass^2, or 1 without a pole)
                parameters a_0, a_1, ...
  bcl           F = P(x)^-1 sum_{k=0}^{N-1} a_k [z^k - (-1)^(k-N) (k/N) z^N]   (Bourrely, Caprini,
                Lellouch), the z and P of z_expansion, N the number of coefficients
  bsz           F = P(x)^-1 sum_k a_k (z(x) - z(0))^k   (Bharucha, Straub, Zwicky), the z and P
                of z_expansion
  kl3_dispersive
                the dispersive K -> pi form factors of Bernard, Oertel, Passemar, Stern
                (arXiv:0903.1654), with their polynomial G and H; y = x / (m_K - m_pi)^2:
                setting "part": "plus"   F = norm exp[x/m_pi^2 (Lambda_plus + H_1 y + H_2 y^2)]
                setting "part": "zero"   F = norm exp[x/(m_K^2 - m_pi^2) (lnC - G)],
                                         G = y D + (1 - y) d + y (1 - y) k
                settings: m_K, m_pi (GeV); parameters norm and Lambda_plus, H_1, H_2 (plus),
                or norm and lnC, d, D, k (zero)
  rational      F = sum_k a_k y^k / (1 + sum_k b_k y^k),  y = sign * x / scale^2
                settings: scale (GeV), sign (+1, or -1 to work in Q^2 = -q2)
                parameters a_0.., b_1..
  helm          F(q) = 3 j1(q R) / (q R) exp(-q^2 s^2 / 2),  x = |q| in GeV
                parameters R and s in fm
  tabulated     F from points: settings "x", "y" lists (and "y_imag" for complex),
                "interpolation": linear | loglinear; parameters may be empty

A form is added to this list with its formula and a test, and a record names
only forms in it.
"""
from __future__ import annotations

import cmath
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

FORMAT = "heptapod-hadronic/1"
FORMAT_2 = "heptapod-hadronic/2"
FORMATS = {FORMAT, FORMAT_2}
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "hadrons" / "records"
KINDS = {"transition_ff", "elastic_ff", "timelike_ff", "meson_meson_ff", "decay_constant",
         "nucleon_coupling", "nuclear_ff", "branching_fraction"}
KINDS_2 = KINDS | {"sm_input"}
NEEDS_DEFINITION = {"decay_constant", "meson_meson_ff"}
FORMS = {"constant", "slope", "linear", "dipole", "vmd", "z_expansion", "bcl", "bsz", "kl3_dispersive", "rational",
         "helm", "tabulated"}
SERIES_FORMS = {"z_expansion", "bcl", "bsz"}
NORM_FORMS = {"slope", "linear", "dipole", "kl3_dispersive"}       # F is proportional to norm


def derivable(form: str, param: str) -> bool:
    """Whether a parameter may be derived: a form is linear in its series coefficients, in a
    constant, and in the norm of a form proportional to it."""
    return (form in SERIES_FORMS and re.fullmatch(r"a_\d+", param) is not None) or \
        (form == "constant" and param == "value") or (form in NORM_FORMS and param == "norm")
HBARC_GEV_FM = 0.1973269804
SEP = "."


class RecordError(ValueError):
    pass


# ------------------------------------------------------------------ evaluation

def _p(params: Dict[str, float], name: str, default=None) -> float:
    if name in params:
        return params[name]
    if default is None:
        raise RecordError(f"missing parameter {name}")
    return default


def _indexed(params: Dict[str, float], stem: str, start: int = 0) -> List[float]:
    out, k = [], start
    while f"{stem}{k}" in params:
        out.append(params[f"{stem}{k}"])
        k += 1
    return out


def z_variable(x: float, t_cut: float, t0: float = 0.0) -> complex:
    """The conformal variable z(x) of the series forms; |z| < 1 below t_cut, z(t_cut) = -1, z(t0) = 0."""
    return (cmath.sqrt(t_cut - x) - cmath.sqrt(t_cut - t0)) / (cmath.sqrt(t_cut - x) + cmath.sqrt(t_cut - t0))


def _pole(settings: Dict, x: float) -> float:
    pole = settings.get("pole_mass")
    return 1.0 - x / pole ** 2 if pole else 1.0


def evaluate_form(form: str, settings: Dict, params: Dict[str, float], x: float) -> complex:
    """F(x) for one parametrisation with the given parameter values."""
    norm = params.get("norm", settings.get("norm", 1.0))
    if form == "constant":
        return complex(_p(params, "value"))
    if form == "slope":
        return complex(norm / (1.0 - _p(params, "b") * x))
    if form == "linear":
        return complex(norm * (1.0 + _p(params, "a") * x / settings["mass"] ** 2))
    if form == "dipole":
        return complex(norm / (1.0 - x / _p(params, "Lambda") ** 2) ** 2)
    if form == "vmd":
        cs = _indexed(params, "c_", 1)
        out = 0j
        for i, c in enumerate(cs, start=1):
            m = params[f"m_{i}"]
            g = params.get(f"Gamma_{i}", 0.0)
            out += c * m * m / complex(m * m - x, -m * g)
        return out
    if form in SERIES_FORMS:
        tc, t0 = settings["t_cut"], settings.get("t0", 0.0)
        z = z_variable(x, tc, t0)
        a = _indexed(params, "a_")
        if not a:
            raise RecordError(f"{form}: no coefficients a_0, a_1, ...")
        if form == "z_expansion":
            series = sum(ak * z ** k for k, ak in enumerate(a))
        elif form == "bcl":
            n = len(a)
            series = sum(ak * (z ** k - (-1) ** ((n - k) % 2) * (k / n) * z ** n) for k, ak in enumerate(a))
        else:                                                    # bsz
            dz = z - z_variable(0.0, tc, t0)
            series = sum(ak * dz ** k for k, ak in enumerate(a))
        return series / _pole(settings, x)
    if form == "kl3_dispersive":
        mk, mpi = settings["m_K"], settings["m_pi"]
        y = x / (mk - mpi) ** 2
        if settings["part"] == "plus":
            h = _p(params, "H_1") * y + _p(params, "H_2") * y * y
            return complex(norm * math.exp(x / mpi ** 2 * (_p(params, "Lambda_plus") + h)))
        if settings["part"] == "zero":
            g = y * _p(params, "D") + (1 - y) * _p(params, "d") + y * (1 - y) * _p(params, "k")
            return complex(norm * math.exp(x / (mk * mk - mpi * mpi) * (_p(params, "lnC") - g)))
        raise RecordError("kl3_dispersive: setting part must be plus or zero")
    if form == "rational":
        y = settings.get("sign", 1) * x / settings["scale"] ** 2
        num = sum(a * y ** k for k, a in enumerate(_indexed(params, "a_")))
        den = 1.0 + sum(b * y ** k for k, b in enumerate(_indexed(params, "b_", 1), start=1))
        return complex(num / den)
    if form == "helm":
        q = x / HBARC_GEV_FM                      # fm^-1
        r, s = _p(params, "R"), _p(params, "s")
        qr = q * r
        j1 = (math.sin(qr) / qr ** 2 - math.cos(qr) / qr) if qr > 1e-6 else qr / 3.0
        f = 3.0 * j1 / qr if qr > 1e-6 else 1.0
        return complex(f * math.exp(-(q * s) ** 2 / 2.0))
    if form == "tabulated":
        xs, ys = settings["x"], settings["y"]
        yi = settings.get("y_imag", [0.0] * len(ys))
        if x <= xs[0]:
            return complex(ys[0], yi[0])
        if x >= xs[-1]:
            return complex(ys[-1], yi[-1])
        j = next(k for k in range(1, len(xs)) if xs[k] >= x)
        t = (x - xs[j - 1]) / (xs[j] - xs[j - 1])
        if settings.get("interpolation") == "loglinear" and ys[j - 1] > 0 and ys[j] > 0:
            re_ = math.exp(math.log(ys[j - 1]) + t * (math.log(ys[j]) - math.log(ys[j - 1])))
        else:
            re_ = ys[j - 1] + t * (ys[j] - ys[j - 1])
        return complex(re_, yi[j - 1] + t * (yi[j] - yi[j - 1]))
    raise RecordError(f"unknown form {form!r}")


class _Component:
    """One function of a record: its form, settings, free and derived parameters."""

    def __init__(self, name: Optional[str], block: Dict):
        par = block["parametrisation"]
        self.name = name
        self.form = par["form"]
        self.settings = {k: v for k, v in par.items() if k != "form"}
        self.free: List[str] = []
        self.derived: Dict[str, Dict] = {}
        for k, v in block.get("parameters", {}).items():
            if isinstance(v, dict) and "derived" in v:
                self.derived[k] = v["derived"]
            else:
                self.free.append(k)

    def key(self, param: str) -> str:
        """The record-wide name of a parameter: "<component>.<parameter>", or the bare name."""
        return f"{self.name}{SEP}{param}" if self.name is not None else param


class Record:
    """A loaded record: evaluate(x) gives the value and its uncertainty.

    A record with components evaluates one of them: value(x, component=...) and
    evaluate(x, component=...). A record without components has a single function,
    and its form, settings, values and errors are those of /1 records."""

    def __init__(self, data: Dict, path: Optional[Path] = None):
        self.data, self.path = data, path
        self.id = f"{data['id']}@{data['version']}"
        blocks = data.get("components")
        if blocks:
            self._components = {n: _Component(n, b) for n, b in blocks.items()}
            self.form, self.settings = None, None
        else:
            self._components = {None: _Component(None, data)}
            only = self._components[None]
            self.form, self.settings = only.form, only.settings
        self.values: Dict[str, float] = {}
        self.errors: Dict[str, float] = {}
        for comp in self._components.values():
            raw = (blocks[comp.name] if blocks else data).get("parameters", {})
            for k in comp.free:
                self.values[comp.key(k)] = float(raw[k]["value"])
                self.errors[comp.key(k)] = float(raw[k].get("error", 0.0))
        names = list(self.values)
        self.corr = [[1.0 if i == j else 0.0 for j in range(len(names))] for i in range(len(names))]
        corr = data.get("correlations")
        if corr:
            idx = {n: i for i, n in enumerate(corr["names"])}
            for a in names:
                for b in names:
                    if a in idx and b in idx:
                        self.corr[names.index(a)][names.index(b)] = corr["matrix"][idx[a]][idx[b]]
        self.names = names

    @property
    def components(self) -> List[str]:
        """The names of the record's components; empty for a record with one function."""
        return [n for n in self._components if n is not None]

    def _component(self, name: Optional[str]) -> _Component:
        if name is None and None not in self._components:
            raise RecordError(f"{self.id}: give a component, one of {self.components}")
        if name is not None and name not in self._components:
            raise RecordError(f"{self.id}: no component {name!r}; components are {self.components}")
        return self._components[name]

    def _check_domain(self, x: float) -> float:
        var = self.data.get("variable")
        if not var:
            return x
        lo, hi = var.get("min", -math.inf), var.get("max", math.inf)
        if lo <= x <= hi:
            return x
        rule = var.get("outside", "refuse")
        if rule == "hold":
            return min(max(x, lo), hi)
        if rule == "extrapolate":
            return x
        raise RecordError(f"{self.id}: {var.get('name', 'x')} = {x} outside [{lo}, {hi}]")

    def _local(self, comp: _Component, params: Dict[str, float], depth: int = 0) -> Dict[str, float]:
        """The component's parameters by their bare names, with every derived one solved."""
        local = {k: params[comp.key(k)] for k in comp.free}
        for k, rule in comp.derived.items():
            local[k] = self._solve(comp, k, rule, local, params, depth)
        return local

    def _solve(self, comp: _Component, k: str, rule: Dict, local: Dict[str, float],
               params: Dict[str, float], depth: int) -> float:
        eq = rule.get("equal_at")
        if not eq:
            raise RecordError(f"{self.id}: {comp.key(k)}: unknown derivation {rule!r}")
        if depth > len(self._components):
            raise RecordError(f"{self.id}: derived parameters depend on each other in a cycle")
        if not derivable(comp.form, k):
            raise RecordError(f"{self.id}: {comp.key(k)}: only a series coefficient, a constant or a norm "
                              "can be derived")
        other = self._component(eq["component"])
        x0 = float(eq.get("x", 0.0))
        target = float(eq.get("factor", 1.0)) * evaluate_form(
            other.form, other.settings, self._local(other, params, depth + 1), x0)
        # The component is A + B p in the derived parameter p; check that, then solve.
        at = [evaluate_form(comp.form, comp.settings, dict(local, **{k: p}), x0) for p in (0.0, 1.0, 2.0)]
        a, b = at[0], at[1] - at[0]
        if abs(b) == 0.0:
            raise RecordError(f"{self.id}: {comp.key(k)} does not enter its component at x = {x0}")
        if abs(at[2] - (a + 2.0 * b)) > 1e-9 * max(abs(a), abs(b), 1.0):
            raise RecordError(f"{self.id}: {comp.key(k)}: the component is not linear in it")
        p = (target - a) / b
        if abs(p.imag) > 1e-12 * max(abs(p), 1.0):
            raise RecordError(f"{self.id}: {comp.key(k)} solves to a complex value")
        return p.real

    def value(self, x: float = 0.0, params: Optional[Dict[str, float]] = None,
              component: Optional[str] = None) -> complex:
        comp = self._component(component)
        local = self._local(comp, params or self.values)
        return evaluate_form(comp.form, comp.settings, local, self._check_domain(x))

    def parameter(self, name: str, component: Optional[str] = None) -> float:
        """A parameter's central value, solved if it is derived."""
        comp = self._component(component)
        return self._local(comp, self.values)[name]

    def evaluate(self, x: float = 0.0, of: str = "value", component: Optional[str] = None) -> Dict:
        """The value (or |F|^2 with of="abs2") and its one-sigma uncertainty from the
        parameter errors and correlations (linear propagation, numerical derivatives)."""
        central = self.value(x, component=component)
        cplx = abs(central.imag) > 1e-12 * max(abs(central), 1e-300)
        # the uncertainty is on the real value, |F| for a complex one, or |F|^2
        real = (lambda v: abs(v) ** 2) if of == "abs2" else ((lambda v: abs(v)) if cplx else (lambda v: v.real))
        grads = []
        for n in self.names:
            h = (abs(self.values[n]) or 1.0) * 1e-6
            up = dict(self.values, **{n: self.values[n] + h})
            dn = dict(self.values, **{n: self.values[n] - h})
            grads.append((real(self.value(x, up, component)) - real(self.value(x, dn, component))) / (2 * h))
        var = 0.0
        for i, a in enumerate(self.names):
            for j, b in enumerate(self.names):
                var += grads[i] * grads[j] * self.corr[i][j] * self.errors[a] * self.errors[b]
        if of == "abs2":
            central = abs(central) ** 2
        out = {"record": self.id, "x": x, "uncertainty": math.sqrt(max(var, 0.0))}
        if component is not None:
            out["component"] = component
        if isinstance(central, complex) and cplx:
            out.update(value=central.real, value_imag=central.imag, abs=abs(central),
                       uncertainty_of="abs")
        else:
            out["value"] = central.real if isinstance(central, complex) else central
        return out


def load(ref: str, data_dir: Optional[Path] = None) -> Record:
    """A record by "<id>@<version>", or by "<id>" for its highest version."""
    root = Path(data_dir) if data_dir else DATA_DIR
    if "@" in ref:
        path = root / ref / "entry.json"
    else:
        cands = sorted(root.glob(f"{ref}@*/entry.json"),
                       key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.name.split("@")[1])])
        if not cands:
            raise RecordError(f"no record {ref!r} in {root}")
        path = cands[-1]
    if not path.is_file():
        raise RecordError(f"no record {ref!r} in {root}")
    return Record(json.loads(path.read_text()), path)


def _forms(d: Dict) -> str:
    comps = d.get("components")
    if comps:
        return ", ".join(f"{n}: {b.get('parametrisation', {}).get('form')}" for n, b in comps.items())
    return d.get("parametrisation", {}).get("form")


def available(data_dir: Optional[Path] = None) -> List[Dict]:
    root = Path(data_dir) if data_dir else DATA_DIR
    out = []
    for p in sorted(root.glob("*@*/entry.json")):
        d = json.loads(p.read_text())
        row = {"record": f"{d['id']}@{d['version']}", "kind": d.get("kind"), "process": d.get("process"),
               "form": _forms(d)}
        if d.get("components"):
            row["components"] = list(d["components"])
        out.append(row)
    return out


# ------------------------------------------------------------------ the check

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def check(data: Dict, record_dir: Optional[Path] = None, require_sources: bool = True) -> List[str]:
    """Problems with a record: the schema, a cite or rationale on every value,
    each quote present in its saved file, each hash.

    Release archives leave the saved sources out (most may not be
    redistributed), so with require_sources=False a missing file is not a problem; a
    file that is present must still match its hash and contain its quote."""
    p = []
    fmt = data.get("format")
    if fmt not in FORMATS:
        p.append(f"format must be one of {sorted(FORMATS)}")
        return p
    v2 = fmt == FORMAT_2
    comps = data.get("components")
    if comps is not None and not v2:
        p.append(f"components need format {FORMAT_2}")
    if comps is not None and ("parametrisation" in data or "parameters" in data):
        p.append("a record with components has no top-level parametrisation or parameters")
    required = ("id", "version", "kind", "process", "citations") + (() if comps else ("parametrisation",))
    for k in required:
        if k not in data:
            p.append(f"missing {k}")
    if p:
        return p
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]*", data["id"]):
        p.append("id must be a lower-case slug")
    if not re.fullmatch(r"\d+\.\d+\.\d+", data["version"]):
        p.append("version must be MAJOR.MINOR.PATCH")
    kinds = KINDS_2 if v2 else KINDS
    if data["kind"] not in kinds:
        p.append(f"kind must be one of {sorted(kinds)}")
    if v2 and data["kind"] in NEEDS_DEFINITION:
        d = data.get("definition")
        if not isinstance(d, dict) or not d.get("tex") or not d.get("conventions"):
            p.append(f"a {data['kind']} record needs definition.tex and definition.conventions")
    cites = {c.get("id") for c in data["citations"]}

    def sourced(obj, where):
        if not isinstance(obj, dict):
            p.append(f"{where}: must be an object with cite or rationale")
            return
        c = obj.get("cite")
        if c is None and not obj.get("rationale"):
            p.append(f"{where}: needs cite or rationale")
        for cid in ([c] if isinstance(c, str) else c or []):
            if cid not in cites:
                p.append(f"{where}: cites unknown citation {cid!r}")

    blocks = comps.items() if comps else [(None, data)]
    free_names = []
    for name, block in blocks:
        where = f"components.{name}" if name is not None else ""
        par = block.get("parametrisation")
        if not isinstance(par, dict) or par.get("form") not in FORMS:
            p.append(f"{where + '.' if where else ''}parametrisation.form must be one of {sorted(FORMS)}")
            continue
        for pname, val in block.get("parameters", {}).items():
            at = f"{where + '.' if where else ''}parameters.{pname}"
            if isinstance(val, dict) and "derived" in val:
                if not v2:
                    p.append(f"{at}: derived parameters need format {FORMAT_2}")
                eq = (val["derived"] or {}).get("equal_at") if isinstance(val["derived"], dict) else None
                if not eq or "component" not in eq:
                    p.append(f"{at}: derived needs equal_at with a component")
                elif not comps or eq["component"] not in comps:
                    p.append(f"{at}: equal_at names no component of the record: {eq['component']!r}")
                elif eq["component"] == name:
                    p.append(f"{at}: equal_at names its own component")
                if par.get("form") in FORMS and not derivable(par["form"], pname):
                    p.append(f"{at}: only a series coefficient, a constant or a norm can be derived")
                if "value" in val:
                    p.append(f"{at}: a derived parameter has no value")
            else:
                if "value" not in val:
                    p.append(f"{at}: missing value")
                free_names.append(f"{name}{SEP}{pname}" if name is not None else pname)
            sourced(val, at)
        if "normalisation" in block:
            sourced(block["normalisation"], f"{where + '.' if where else ''}normalisation")
    for i, v in enumerate(data.get("validation", [])):
        sourced(v, f"validation[{i}]")
    for a in data.get("alternatives", []):
        if "@" not in a.get("id", "") or not a.get("why"):
            p.append(f"alternatives: {a!r} needs id@version and why")
    corr = data.get("correlations")
    if corr:
        n = len(corr.get("names", []))
        m = corr.get("matrix", [])
        if len(m) != n or any(len(r) != n for r in m):
            p.append("correlations.matrix must be square in names")
        elif any(abs(m[i][j] - m[j][i]) > 1e-12 for i in range(n) for j in range(n)) \
                or any(abs(m[i][i] - 1.0) > 1e-12 for i in range(n)):
            p.append("correlations.matrix must be symmetric with a unit diagonal")
        if v2:
            unknown = [x for x in corr.get("names", []) if x not in free_names]
            if unknown:
                p.append(f"correlations name parameters the record does not have as free parameters: {unknown}")
    for c in data["citations"]:
        for k in ("id", "source", "locator", "quote"):
            if not c.get(k):
                p.append(f"citation {c.get('id')!r}: missing {k}")
        if record_dir is not None and c.get("file"):
            f = Path(record_dir) / c["file"]
            if not f.is_file():
                if require_sources:
                    p.append(f"citation {c['id']!r}: file {c['file']} missing")
                continue
            raw = f.read_bytes()
            if c.get("sha256") and hashlib.sha256(raw).hexdigest() != c["sha256"]:
                p.append(f"citation {c['id']!r}: sha256 does not match {c['file']}")
            if _norm_ws(c["quote"]) not in _norm_ws(raw.decode("utf-8", errors="replace")):
                p.append(f"citation {c['id']!r}: quote not found in {c['file']}")
    if not p:
        x0 = data.get("variable", {}).get("min", 0.0) if data.get("variable") else 0.0
        try:
            r = Record(data)
            for name in (r.components or [None]):
                r.evaluate(x0, component=name)
        except Exception as exc:                      # noqa: BLE001
            p.append(f"does not evaluate: {exc}")
    return p
