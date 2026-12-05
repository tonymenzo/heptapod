"""
# amplitude_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
ComputeUFOSquaredAmplitude / ComputeUFORate — tree-level |M|^2 and rates
from any UFO model, computed with FORM.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from tools.form import FormRunner
from tools.logging.findings import append_finding

from .amplitude import AmplitudeError, SquaredAmplitude
from .model import Model, ModelError
from .numeric import EvaluationError, evaluate, two_body
from .rates import cross_section, decay_width, rate_factors

DEFINITIONS = {
    "SP[p,q]": "Minkowski dot product p.q, metric (+,-,-,-)",
    "Den[q2,M,W]": "1/(q2 - M^2 + I*Abs[M]*W), a propagator denominator",
    "DenC[q2,M,W]": "1/(q2 - M^2 - I*Abs[M]*W), its complex conjugate",
    "signed masses": "an SLHA mass may be negative (Majorana); it enters spin sums "
                     "and propagator numerators with its sign, kinematics as |M|",
    "Eps[a,b,c,d]": "FORM's Levi-Civita: Tr(g5 a-slash b-slash c-slash d-slash) = 4 Eps[a,b,c,d], "
                    "g5 = I g0 g1 g2 g3; appears only for five or more particles",
    "s, t, u": "(p1+p2)^2, (p1-p3)^2, (p1-p4)^2 for 2 -> 2",
    "p1..pn": "physical momenta, incoming first; sum(incoming) = sum(outgoing)",
}

_ORDER = re.compile(r"^\s*([A-Za-z]\w*)\s*(<=|=)\s*(\d+)\s*$")
ORDERS_SYNTAX = ("comma-separated NAME=n or NAME<=n with the model's coupling-order names, "
                 "e.g. 'QED=0' or 'QED<=2, NP<=1' (both forms bound the order from above, as in "
                 "MadGraph; squared orders such as 'NP^2<=2' and '>=' bounds are not supported)")


def _parse_orders(text: Optional[str]) -> Dict[str, int]:
    """'QED=0, QCD<=2' -> {'QED': 0, 'QCD': 2}. As in MadGraph, X=n bounds
    the order from above.

    An HTML-escaped value ('NP&lt;=2', as some clients send '<') is read
    unescaped: the syntax has no '&' of its own, so nothing else can be
    meant. Anything else that does not parse is an error naming the syntax."""
    raw = text or ""
    if "&" in raw:
        import html
        raw = html.unescape(raw)
    out: Dict[str, int] = {}
    for part in raw.split(","):
        if not part.strip():
            continue
        m = _ORDER.match(part)
        if not m:
            raise ModelError(f"Cannot read coupling order {part.strip()!r} in orders={text!r}. "
                             f"Write {ORDERS_SYNTAX}.")
        out[m.group(1)] = int(m.group(3))
    return out


def _resolve_model(model: str, base_directory: str, mg5_path: Optional[str]) -> str:
    """A UFO directory from a path, or from a model name in MadGraph's models/."""
    cands = [model]
    if not os.path.isabs(model):
        cands.append(os.path.join(base_directory, model))
        if mg5_path:
            cands.append(os.path.join(mg5_path, "models", model))
    for c in cands:
        if os.path.isfile(os.path.join(c, "particles.py")):
            return os.path.abspath(c)
    hint = "" if mg5_path else " (a bare model name such as 'sm' needs mg5_path to be configured)"
    raise ModelError(f"No UFO model found for {model!r}{hint}")


INLINE_LIMIT = 4000  # characters of |M|^2 returned inline


class _UFOToolBase(BaseTool):
    """Fields and model building shared by both tools."""

    model: str = RuntimeField(
        description="UFO model: a directory path, or a model name in MadGraph's models/ "
                    "directory such as 'sm' or 'loop_sm'"
    )
    process: str = RuntimeField(
        description="MadGraph-style process, e.g. 'e+ e- > mu+ mu-' or 't > b w+'"
    )
    exclude: Optional[List[str]] = RuntimeField(
        default=None,
        description="Particles forbidden on internal lines, like MadGraph's '/ h', e.g. ['Z']"
    )
    orders: Optional[str] = RuntimeField(
        default=None,
        description="Upper bounds on coupling orders, MadGraph syntax: 'QED=0' or 'QED<=2, QCD=2'"
    )
    madgraph_order_selection: bool = RuntimeField(
        default=False,
        description="Keep only the lowest weighted coupling order, as MadGraph does by default. "
                    "False keeps every tree diagram: the full leading-order amplitude."
    )
    gauge: str = RuntimeField(
        default="unitary",
        description="'unitary' or 'feynman' (Feynman needs a UFO with Goldstones, like MadGraph's sm)"
    )
    restriction: Optional[str] = RuntimeField(
        default="default",
        description="MadGraph-style restriction: 'default' (restrict_default.dat when present), "
                    "another restriction name, a card path, or 'none' for the full model"
    )
    param_card: Optional[str] = RuntimeField(
        default=None,
        description="SLHA param_card overriding parameter values for the numbers"
    )
    script_name: Optional[str] = RuntimeField(
        default=None,
        description="Stem for the saved FORM programs"
    )
    inline_expression: bool = RuntimeField(
        default=False, description="Return a long |M|^2 inline instead of in a file (msq_summed_file)")

    base_directory: str = StateField(description="Working directory for program output")
    form_path: Optional[str] = StateField(
        default=None, description="Path to the form executable, or the directory holding it")
    mg5_path: Optional[str] = StateField(
        default=None, description="MadGraph install, used only to resolve model names like 'sm'")

    def _param_card(self):
        """The param_card's path (relative paths from base_directory), None when none is given, False when the
        file does not exist."""
        card = self.param_card
        if not card:
            return None
        if not os.path.isabs(card):
            card = os.path.join(self.base_directory, card)
        return card if os.path.isfile(card) else False

    def _missing_card(self) -> str:
        return self.format_error(error="Param Card Not Found",
                                 reason=f"no file {self.param_card} (a relative path is from base_directory)",
                                 suggestion="Write the card first, or give the path of an existing one")

    def _amplitude(self, nc: Optional[int] = 3, mandelstam: bool = True) -> SquaredAmplitude:
        ufo = _resolve_model(self.model, self.base_directory, self.mg5_path)
        card = self._param_card()
        if card is False:
            raise ModelError(f"param_card {self.param_card}: no such file (a relative path is from base_directory)")
        model = Model(ufo, gauge=self.gauge, restriction=self.restriction, param_card=card)
        return SquaredAmplitude(
            model, self.process, exclude=self.exclude or (), nc=nc, mandelstam=mandelstam,
            max_orders=_parse_orders(self.orders),
            minimal_weighted=self.madgraph_order_selection,
        )

    def _workdir(self) -> str:
        path = os.path.join(self.base_directory, "scripts")
        os.makedirs(path, exist_ok=True)
        return path

    def _stem(self) -> str:
        return self.script_name or "ufo_" + re.sub(r"\W+", "_", self.process).strip("_")

    def _expression(self, msq: str) -> dict:
        """A short |M|^2 inline; a long one in a file (its path, length and a
        preview), so a caller's context does not carry tens of kilobytes."""
        if self.inline_expression or len(msq) <= INLINE_LIMIT:
            return {"msq_summed": msq}
        path = os.path.join(self._workdir(), self._stem() + "_msq.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(msq + "\n")
        return {"msq_summed_file": os.path.relpath(path, self.base_directory), "msq_length": len(msq),
                "msq_preview": msq[:400] + " ..."}

    def _fail(self, exc: Exception) -> str:
        kind = {ModelError: "Model Error", AmplitudeError: "Amplitude Error"}.get(type(exc), "Error")
        return self.format_error(error=kind, reason=str(exc))

    def _common(self, amp: SquaredAmplitude, result) -> dict:
        model = amp.model
        ns = model.numeric_namespace()
        used = sorted(set(re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", result.msq)) & set(ns))
        out = {
            "diagrams": result.diagrams,
            "diagram_channels": result.descriptions,
            "parameters": {k: (ns[k].real if ns[k].imag == 0 else str(ns[k])) for k in used},
            "gauge": model.gauge,
            "restriction": os.path.basename(model.restriction) if model.restriction else None,
            "color_program": result.color_program,
            "lorentz_program": result.lorentz_program,
        }
        if model.notes:
            out["model_notes"] = model.notes
        return out


class ComputeUFOSquaredAmplitude(_UFOToolBase):
    """
    Tree-level |M|^2 of a process, from any UFO model, computed exactly with
    FORM. No Mathematica and no MadGraph run needed: give a UFO (MadGraph's
    'sm', or a FeynRules output directory) and a process.

    The result is SUMMED over all spins, polarisations and colors (not
    averaged), in Mathematica syntax over the model's own parameters (ee, sw,
    cw, G, ymb, MZ, ...). For 2 -> 2 it is written in s, t, u; for 1 -> 2 in
    masses only; otherwise in SP[pi,pj]. Functions it may contain are listed
    in `definitions` (Den[q2,M,W] = 1/(q2 - M^2 + I M W), ...).
    `averaging` gives the initial-state count and identical-particle factor
    for turning it into an averaged |M|^2 or a rate.

    Diagrams: every tree diagram by default -- the complete leading-order
    amplitude. madgraph_order_selection=true keeps only MadGraph's default
    (lowest weighted order: u u~ > d d~ then has 1 diagram instead of 4);
    `orders` ('QED=0') and `exclude` (['Z']) restrict further.

    Optionally evaluates |M|^2 numerically at a 2 -> 2 point given by
    sqrt_s and cos_theta (of particle 3 relative to particle 1, CM frame).

    Verified against MadGraph's standalone matrix elements (both gauges,
    widths on and off), FeynCalc via the EDA tools, and textbook forms.

    Supported: tree level; spin 0, 1/2 (Dirac and Majorana -- neutralinos,
    gluinos) and 1; fermion-number-violating vertices (leptoquarks);
    color singlets, triplets and octets. Particles may be named by PDG code
    ('1000011 > 1000022 11'). Refused with a reason: four-fermion vertices,
    spin 3/2 and 2, color sextets and epsilons, and Lorentz structures with
    Epsilon or Sigma. Conventions: tools/ufoform/README.md.
    """

    nc: Optional[int] = RuntimeField(
        default=3, description="Number of colors substituted in the result; 0 keeps NC symbolic")
    mandelstam: bool = RuntimeField(
        default=True, description="Write 2 -> 2 results in s, t, u and decays in masses")
    sqrt_s: Optional[float] = RuntimeField(
        default=None, description="For a numeric value of a 2 -> 2 |M|^2: centre-of-mass energy, GeV")
    cos_theta: Optional[float] = RuntimeField(
        default=None, description="For a numeric value of a 2 -> 2 |M|^2: cos(theta) of particle 3")

    def _run(self) -> str:
        try:
            amp = self._amplitude(nc=self.nc, mandelstam=self.mandelstam)
            result = amp.compute(FormRunner(form_path=self.form_path, timeout_sec=1800),
                                 self._workdir(), stem=self._stem())
        except (ModelError, AmplitudeError) as exc:
            return self._fail(exc)

        factors = rate_factors(amp)
        output = {
            "status": "ok",
            "process": self.process,
            **self._expression(result.msq),
            "averaging": {
                "initial_states": factors.initial_states,
                "identical_final_factor": factors.identical_factor,
                "averaged": "msq_summed / (initial_states * identical_final_factor)",
            },
            "definitions": DEFINITIONS,
        }
        output.update(self._common(amp, result))

        if self.sqrt_s is not None or self.cos_theta is not None:
            if self.sqrt_s is None or self.cos_theta is None:
                return self.format_error(error="Missing Parameter",
                                         reason="A numeric value needs both sqrt_s and cos_theta")
            try:
                ns = amp.model.numeric_namespace()
                masses = [abs(ns[amp.model.form_symbol[amp.model.particle(e.particle).mass]].real)
                          if amp.model.particle(e.particle).mass else 0.0 for e in amp.externals]
                if len(masses) != 4 or sum(e.incoming for e in amp.externals) != 2:
                    raise EvaluationError("numeric evaluation here is for 2 -> 2 processes")
                point = two_body(self.sqrt_s, *masses, cos_theta=self.cos_theta)
                value = evaluate(result.msq, point, ns, incoming=2).real
                output["numeric"] = {
                    "sqrt_s": self.sqrt_s, "cos_theta": self.cos_theta,
                    "msq_summed": value,
                    "msq_averaged": value / factors.initial_states / factors.identical_factor,
                }
            except (EvaluationError, ValueError) as exc:
                output["warnings"] = [f"No numeric value: {exc}"]

        try:
            append_finding(self.base_directory, f"UFO |M|^2: {self.process}", [
                f"Model: {self.model} ({amp.model.gauge} gauge)",
                f"Diagrams: {result.diagrams}",
                f"Lorentz program: {result.lorentz_program}",
            ])
        except Exception:
            pass
        return json.dumps(output, indent=2)


class ComputeUFORate(_UFOToolBase):
    """
    Tree-level decay width (1 -> 2) or cross section (2 -> 2) from any UFO
    model, computed with FORM: |M|^2 exactly, then the two-body phase space.

    Decays: give a process like 't > b w+'; returns width_GeV.
    Scattering: give 'e+ e- > mu+ mu-' and sqrt_s (GeV); returns sigma_pb,
    integrated over cos(theta) of particle 3 in [cos_min, cos_max]. Narrow
    the range for a process with a forward singularity (massless t-channel
    exchange, e.g. Bhabha), which diverges at cos(theta) -> 1.

    Averaging over initial spins and colors and the 1/n! for identical final
    particles are applied and reported in `factors`. Widths in propagators
    come from the model or param_card; parameter values are reported.

    Verified against closed forms (Gamma(t -> bW) reproduces MadGraph's
    1.4915 GeV), FeynCalc via the EDA tools, and MadGraph matrix elements.
    """

    sqrt_s: Optional[float] = RuntimeField(
        default=None, description="Centre-of-mass energy in GeV, for a 2 -> 2 cross section")
    cos_min: float = RuntimeField(
        default=-1.0, description="Lower bound on cos(theta) of particle 3 (2 -> 2)")
    cos_max: float = RuntimeField(
        default=1.0, description="Upper bound on cos(theta) of particle 3 (2 -> 2)")

    def _run(self) -> str:
        try:
            amp = self._amplitude()
            incoming = sum(e.incoming for e in amp.externals)
            if (incoming, len(amp.externals)) not in ((1, 3), (2, 4)):
                return self.format_error(
                    error="Unsupported Process",
                    reason="Rates are computed for 1 -> 2 decays and 2 -> 2 scattering; use "
                           "ComputeUFOSquaredAmplitude for the |M|^2 of other multiplicities")
            if incoming == 2 and self.sqrt_s is None:
                return self.format_error(error="Missing Parameter",
                                         reason="A cross section needs sqrt_s (GeV)")
            result = amp.compute(FormRunner(form_path=self.form_path, timeout_sec=1800),
                                 self._workdir(), stem=self._stem())
            if incoming == 1:
                value, factors = decay_width(amp, result.msq)
                output = {"status": "ok", "process": self.process, "width_GeV": value}
            else:
                value, factors = cross_section(amp, result.msq, self.sqrt_s,
                                               self.cos_min, self.cos_max)
                output = {"status": "ok", "process": self.process, "sqrt_s": self.sqrt_s,
                          "sigma_pb": value, "sigma_fb": value * 1e3,
                          "cos_theta_range": [self.cos_min, self.cos_max]}
        except (ModelError, AmplitudeError) as exc:
            return self._fail(exc)
        except (ValueError, EvaluationError) as exc:
            return self.format_error(error="Rate Error", reason=str(exc))

        output["factors"] = {"initial_states": factors.initial_states,
                             "identical_final_factor": factors.identical_factor}
        output.update(self._expression(result.msq))
        output["definitions"] = DEFINITIONS
        output.update(self._common(amp, result))
        try:
            append_finding(self.base_directory, f"UFO rate: {self.process}", [
                f"Model: {self.model} ({amp.model.gauge} gauge)",
                ("Width: %.6g GeV" % value) if incoming == 1 else
                ("sigma(%g GeV): %.6g pb" % (self.sqrt_s, value)),
            ])
        except Exception:
            pass
        return json.dumps(output, indent=2)


UFO_DECAY_TABLE_SCHEMA = "heptapod-ufo-decay-table-1"


class ComputeUFODecayTable(_UFOToolBase):
    """
    Tree-level two-body decay table of a particle in any UFO model, computed
    exactly with FORM: every open 1 -> 2 channel, its partial width (number
    and closed form in the model's parameters), branching ratios, the total
    width, and the SLHA DECAY block for a param_card.

    Channels are found from the model's own vertices; nothing is listed by
    hand. A channel the translator cannot compute (e.g. a vertex needing
    charge-conjugate fermion flow, or a Levi-Civita tensor) is reported under
    `uncomputed`; the table is then marked `complete: false` with status
    `incomplete` and a message saying its total width is a lower bound. When
    no open channel can be computed the tool returns an error instead, since
    the width is unknown, not zero.

    When the UFO carries FeynRules' decays.py, each channel is compared with
    FeynRules' own width (`feynrules_comparison`). Agreement shows the UFO
    was exported and read consistently; it does not validate the Lagrangian,
    since both start from the same vertices.

    A vector boson below 2 GeV does not decay to free quarks: its u, d and
    s channels are replaced by the exclusive hadronic channels measured in
    e+e- -> hadrons (pi pi, 3 pi, 4 pi, pi0 gamma, K K, K K pi, other;
    arXiv:1801.04847), with the quark couplings read from the model's
    vertices, as VectorBosonDecaysFromHadronData computes them. These
    channels have `source: "data"` and their SLHA final states; the
    tree-level quark channels they replace are listed under `replaced`.
    `light_hadrons="quarks"` keeps the tree-level quarks.

    The table is also written to <output_dir>/<script_name or decay_<particle>>_table.json
    (`result_file`; output_dir defaults to scripts/), the file DecayTableToLaTeX
    reads exact widths from (`width_results`). Choose output_dir up front
    rather than moving the file afterwards: the call's record names the path
    it was written to, and a moved file no longer matches it.

    `orders` and `exclude` do not restrict a decay table (every open
    tree-level channel is computed); an `orders` value is still checked.

    Leave `process` empty; give `particle` instead.
    """

    process: str = RuntimeField(default="", description="Unused here; give `particle`")
    particle: str = RuntimeField(description="The decaying particle, e.g. 't', 'Z', 'H', 'S1'")
    write_card: Optional[str] = RuntimeField(
        default=None,
        description="Optional path (relative to base_directory) to write the SLHA DECAY block to")
    rel_tol: float = RuntimeField(
        default=1e-6, description="Relative tolerance for the comparison with decays.py")
    light_hadrons: str = RuntimeField(
        default="data",
        description="For a vector boson below 2 GeV: 'data' (default) replaces the u, d, s "
                    "channels by measured hadronic channels; 'quarks' keeps tree-level quarks.")
    output_dir: Optional[str] = RuntimeField(
        default=None,
        description="Directory, relative to base_directory, for the table file "
                    "<script_name>_table.json (default 'scripts'). Cite the file where it is "
                    "written; moving it afterwards breaks the call's record.")

    def _table_dir(self) -> Optional[str]:
        """The directory for the table file, inside base_directory; None if it escapes."""
        if not self.output_dir or not self.output_dir.strip():
            return self._workdir()
        base = os.path.realpath(self.base_directory)
        real = os.path.realpath(os.path.join(base, self.output_dir.strip()))
        if real != base and not real.startswith(base + os.sep):
            return None
        # Joined to base_directory as given, so result_file is relative to it.
        path = os.path.normpath(os.path.join(self.base_directory, os.path.relpath(real, base)))
        os.makedirs(path, exist_ok=True)
        return path

    def _run(self) -> str:
        from .decays import compare_with_ufo_decays, decay_table, slha_block
        try:
            orders = _parse_orders(self.orders)
        except ModelError as exc:
            return self.format_error(error="Invalid Orders", reason=str(exc),
                                     suggestion="Fix `orders`, or leave it out: a decay table "
                                                "computes every open tree-level channel anyway.")
        table_dir = self._table_dir()
        if table_dir is None:
            return self.format_error(
                error="Access Denied",
                reason=f"output_dir {self.output_dir!r} is outside base_directory",
                suggestion="Give a directory relative to base_directory, e.g. 'tables'.")
        try:
            ufo = _resolve_model(self.model, self.base_directory, self.mg5_path)
            card = self._param_card()
            if card is False:
                return self._missing_card()
            model = Model(ufo, gauge=self.gauge, restriction=self.restriction, param_card=card)
            stem = self.script_name or "decay_" + re.sub(r"\W+", "_", self.particle)
            table = decay_table(model, self.particle,
                                FormRunner(form_path=self.form_path, timeout_sec=1800),
                                self._workdir(), stem=stem, hadrons=self.light_hadrons)
        except (ModelError, AmplitudeError) as exc:
            return self._fail(exc)

        if table.refused and not table.channels:
            # Nothing computed: the width is unknown, and a zero would read as a value.
            fr = {}
            try:
                fr = {" ".join(c.daughters): c.feynrules
                      for c in (compare_with_ufo_decays(model, table, self.rel_tol) or [])
                      if c.feynrules}
            except Exception:
                pass
            why = "; ".join(f"{ch}: {reason}" for ch, reason in table.refused.items())
            known = ", ".join(f"{ch} {w:.4g} GeV" for ch, w in fr.items())
            return self.format_error(
                error="Width Not Computed",
                reason=(f"None of {table.particle}'s open decays could be computed, so its "
                        f"total width is unknown, not zero. {why}"),
                suggestion=("Compute these channels another way (an analytic formula, or "
                            "MadGraph's compute_widths) and say which in the record"
                            + (f"; the UFO's own decays.py gives {known}, unchecked here."
                               if known else ".")))

        block = slha_block(table, model)
        output = {
            "status": "ok" if table.complete else "incomplete",
            "particle": table.particle,
            "pdg": table.pdg,
            "mass_GeV": table.mass,
            "total_width_GeV": table.total_width,
            "complete": table.complete,
            "channels": [
                {"daughters": list(c.daughters), "width_GeV": c.width,
                 "branching_ratio": c.branching_ratio, "source": c.source,
                 **({"diagrams": c.diagrams, "width_formula": c.width_formula}
                    if c.source == "tree" else
                    {"final_states": [{"pdg": list(ids), "width_GeV": w, "note": n}
                                      for w, ids, n in c.final_states]})}
                for c in table.channels
            ],
            "closed_channels": [list(c) for c in table.closed],
            "slha": block,
        }
        if table.refused:
            output["uncomputed"] = table.refused
            output["message"] = (
                f"{len(table.refused)} open channel(s) of {table.particle} could not be "
                f"computed ({', '.join(table.refused)}), so the total width "
                f"{table.total_width:.4g} GeV is a lower bound and the branching ratios, "
                f"taken relative to it, are upper bounds. The reason for each is under "
                f"'uncomputed'.")
        if table.replaced:
            output["replaced"] = [{"daughters": list(c.daughters), "width_GeV": c.width,
                                   "reason": "below open flavour (2 m_D, 2 m_B) or, for u, d, s, below 2 GeV, "
                                             "a vector decays to hadrons, not quarks"}
                                  for c in table.replaced]
        if table.warnings:
            output["warnings"] = list(table.warnings)
        if orders or self.exclude:
            output.setdefault("warnings", []).append(
                "orders and exclude do not restrict ComputeUFODecayTable: every open tree-level "
                "two-body channel was computed. To restrict one channel, use ComputeUFORate "
                "with process 'X > a b'.")
        comparison = compare_with_ufo_decays(model, table, self.rel_tol)
        if comparison:
            output["feynrules_comparison"] = {
                "disagreements": [list(c.daughters) for c in comparison if c.status == "disagree"],
                "agreed": [list(c.daughters) for c in comparison if c.status == "agree"],
                "unchecked": [list(c.daughters) for c in comparison if c.status == "unchecked"],
                "what_it_checks": "UFO export and reading consistency, not the Lagrangian",
                "channels": [
                    {"daughters": list(c.daughters), "status": c.status, "ours_GeV": c.ours,
                     "feynrules_GeV": c.feynrules, "rel_diff": c.rel_diff,
                     **({"note": c.note} if c.note else {})}
                    for c in comparison if c.status != "zero"
                ],
            }
        if self.write_card:
            path = os.path.join(self.base_directory, self.write_card)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as fh:
                fh.write(block + "\n")
            output["card_path"] = path
        if model.notes:
            output["model_notes"] = model.notes
        # The table as a file, so DecayTableToLaTeX (width_results) reads the
        # widths from it rather than from numbers copied out of this result.
        result_path = os.path.join(table_dir, stem + "_table.json")
        output["result_file"] = os.path.relpath(result_path, self.base_directory)
        output["result_file_note"] = (
            f"The table is written to {output['result_file']}. Cite it at that path and do not "
            f"move or rename it: this call's record names that path. To put tables elsewhere, "
            f"pass output_dir on the call.")
        with open(result_path, "w", encoding="utf-8") as fh:
            json.dump({"schema": UFO_DECAY_TABLE_SCHEMA, "tool": "ComputeUFODecayTable",
                       "inputs": {"model": self.model, "particle": self.particle, "param_card": self.param_card,
                                  "restriction": self.restriction, "light_hadrons": self.light_hadrons},
                       **output}, fh, indent=1)
            fh.write("\n")
        try:
            append_finding(self.base_directory, f"UFO decay table: {table.particle}", [
                f"Model: {self.model}",
                f"Total width: {table.total_width:.6g} GeV" + ("" if table.complete else " (incomplete)"),
                *(f"{' '.join(c.daughters)}: BR {c.branching_ratio:.4g}" for c in table.channels[:6]),
            ])
        except Exception:
            pass
        return json.dumps(output, indent=2)


class CheckUFOGaugeInvariance(_UFOToolBase):
    """
    Gauge-invariance checks on a UFO model through one process -- a test of
    the model's Feynman rules themselves, not of how they were exported.

    WARD IDENTITY: for each external massless gauge boson (photon, gluon),
    |k.M|^2 with every other gauge boson physically polarised must vanish;
    it is reported relative to the mean |M|^2 over the sample points.
    GAUGE COMPARISON: when the model has Goldstones, |M|^2 in unitary and
    Feynman gauge must agree. Both run at random phase-space points with
    widths set to zero (a fixed width breaks gauge invariance by itself).

    A wrong sign or normalisation in a gauge interaction typically shows up
    as a violation of 1e-1 to 1e5; correct models stay below ~1e-6, and the
    tolerance is 1e-4. Choose a process that contains the vertices in
    question: a broken W-W-photon coupling fails 'u d~ > w+ a' by 1e5. Not
    caught: gauge-invariant errors (a wrong Yukawa or mass), and errors the
    two gauges share.
    """

    points: int = RuntimeField(default=5, description="Random phase-space points to test")

    def _run(self) -> str:
        from .gauge import check_gauge_invariance
        try:
            ufo = _resolve_model(self.model, self.base_directory, self.mg5_path)
            card = self._param_card()
            if card is False:
                return self._missing_card()
            model = Model(ufo, gauge=self.gauge, restriction=self.restriction, param_card=card)
            report = check_gauge_invariance(
                model, self.process, FormRunner(form_path=self.form_path, timeout_sec=1800),
                self._workdir(), points=self.points, ufo_dir=ufo, stem=self._stem() + "_gauge",
                exclude=self.exclude or (), max_orders=_parse_orders(self.orders),
                minimal_weighted=self.madgraph_order_selection)
        except (ModelError, AmplitudeError, ValueError) as exc:
            return self._fail(exc)
        output = {
            "status": "ok",
            "process": self.process,
            "passed": report.passed,
            "tolerance": report.tolerance,
            "ward_identity": {f"particle {label} ({self._label(model, label)})": v
                              for label, v in report.ward.items()},
            "gauge_comparison_max_rel_diff": report.gauge_difference,
            "skipped": report.skipped,
            "what_it_checks": "gauge invariance of this process's amplitude; not "
                              "gauge-invariant parameters (Yukawas, masses)",
        }
        if not report.ward and report.gauge_difference is None:
            output["passed"] = False
            output["note"] = "nothing was tested for this process; choose one with an " \
                             "external photon or gluon, or use a model with Goldstones"
        return json.dumps(output, indent=2)

    def _label(self, model, label):
        from .diagrams import parse_process
        return parse_process(self.process, model)[label - 1].particle
