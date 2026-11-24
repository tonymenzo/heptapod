"""
# gauge.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Gauge-invariance checks on a model, through one process.

Unlike comparing a UFO with the widths its own generator wrote, these test
the Feynman rules themselves: a gauge-invariant theory satisfies them
whatever tool produced the model, and a wrong sign or normalisation in a
gauge interaction generically does not.

WARD IDENTITY. For each external massless gauge boson, its polarisation
sum is replaced by k^mu k^nu, with every other massless vector physically
polarised. The result is the summed |k.M|^2, which a gauge-invariant
amplitude makes zero. It is reported relative to the MEAN |M|^2 over the
sample points, not the |M|^2 at the same point: an amplitude can vanish
inside phase space -- u d~ > w+ a has a radiation zero -- and dividing
rounding-level |k.M|^2 by a vanishing |M|^2 there would report a gauge-invariant
amplitude as violating at 8e-5. Rounding leaves up to ~2e-6 in correct
models (u d~ > w+ a); a wrong-sign gauge coupling gives 1e-1 to 1e5, so the
tolerance is 1e-4.
It does not catch everything: a color-index error in q q~ > g g g fails
against MadGraph while passing the Ward identity.

GAUGE COMPARISON. When the model has Goldstone bosons, |M|^2 in unitary and
Feynman gauge must agree.

Both are evaluated at random phase-space points with every width set to
zero, since a fixed width in a propagator breaks gauge invariance by
itself.

WHAT THEY DO NOT CATCH. An error that is itself gauge invariant -- a wrong
Yukawa, a wrong mass, a coupling scaled together with everything it
cancels against -- passes both. The gauge comparison only sees errors that
treat the two gauges differently: flipping the sign of the SM's GC_4,
which the W-W-photon vertex shares with three others, breaks
u d~ > w+ a's Ward identity by 1e5 but leaves t t~ > w+ w- agreeing between
gauges to 5e-13, since both gauges carry the same wrong coupling. And a
process only tests the vertices in it, so the process decides what is
checked.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .amplitude import SquaredAmplitude
from .model import Model
from .numeric import evaluate, rambo


@dataclass
class GaugeReport:
    process: str
    ward: Dict[int, float] = field(default_factory=dict)       # label -> max |k.M|^2/|M|^2
    gauge_difference: Optional[float] = None                   # max relative difference
    skipped: List[str] = field(default_factory=list)
    tolerance: float = 1e-4

    @property
    def passed(self) -> bool:
        checks = list(self.ward.values())
        if self.gauge_difference is not None:
            checks.append(self.gauge_difference)
        return bool(checks) and all(v <= self.tolerance for v in checks)


def _points(amp: SquaredAmplitude, n: int):
    ns = amp.model.numeric_namespace()

    def mass(e):
        q = amp.model.particle(e.particle)
        return abs(ns[amp.model.form_symbol[q.mass]].real) if q.mass else 0.0

    m_in = [mass(e) for e in amp.externals if e.incoming]
    m_out = [mass(e) for e in amp.externals if not e.incoming]
    if len(m_in) == 1:
        if m_in[0] <= sum(m_out):
            raise ValueError(f"{amp.process} is closed")
        energy = m_in[0]
    else:
        energy = max(1000.0, 3 * (sum(m_out) + sum(m_in)))
    return [rambo(energy, m_in, m_out, seed=11 + k) for k in range(n)]


def _zero_width_namespace(model: Model) -> Dict[str, complex]:
    ns = model.numeric_namespace()
    for p in model.particles.values():
        if p.width:
            ns[model.form_symbol[p.width]] = 0.0
    return ns


def check_gauge_invariance(model: Model, process: str, runner, workdir: str,
                           points: int = 5, tolerance: float = 1e-4,
                           ufo_dir: Optional[str] = None,
                           stem: str = "gauge", **amplitude_options) -> GaugeReport:
    """Ward identities and the unitary/Feynman comparison for one process."""
    report = GaugeReport(process, tolerance=tolerance)
    base = SquaredAmplitude(model, process, metric_shortcut=False, **amplitude_options)
    incoming = sum(e.incoming for e in base.externals)
    pts = _points(base, points)
    ns = _zero_width_namespace(model)
    msq = base.compute(runner, workdir, stem=f"{stem}_base").msq
    reference = [evaluate(msq, p, ns, incoming).real for p in pts]

    massless = [e.label for e in base.externals
                if model.particle(e.particle).is_vector and not model.particle(e.particle).mass]
    if not massless:
        report.skipped.append("Ward identity: no external massless gauge boson")
    for label in massless:
        probe = SquaredAmplitude(model, process, ward_probe=label, **amplitude_options)
        kmsq = probe.compute(runner, workdir, stem=f"{stem}_ward{label}").msq
        scale = sum(abs(r) for r in reference) / len(reference)
        report.ward[label] = max(abs(evaluate(kmsq, p, ns, incoming).real)
                                 for p in pts) / scale

    if not any(p.goldstone for p in model.particles.values()):
        report.skipped.append("gauge comparison: the model has no Goldstones (unitary gauge only)")
    elif not any(p.is_vector and p.mass for p in model.particles.values()):
        report.skipped.append("gauge comparison: no massive gauge bosons")
    else:
        other = Model(ufo_dir or model.ufo_dir,
                      gauge="feynman" if model.gauge == "unitary" else "unitary",
                      restriction=model.restriction)
        alt = SquaredAmplitude(other, process, metric_shortcut=False, **amplitude_options)
        amsq = alt.compute(runner, workdir, stem=f"{stem}_{other.gauge}").msq
        ons = _zero_width_namespace(other)
        report.gauge_difference = max(
            abs(evaluate(amsq, p, ons, incoming).real - r) / abs(r)
            for p, r in zip(pts, reference))
    return report
