"""
# rates.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Decay widths and cross sections from a summed |M|^2.

Both start from the SUMMED |M|^2 a SquaredAmplitude returns and apply,
explicitly and visibly, the factors that turn it into a rate:

    average over initial states   1 / prod(spin states x color states)
                                  spin states: scalar 1, fermion 2,
                                  massless vector 2, massive vector 3
    identical final particles     1 / prod(n_i!)

1 -> 2 width, in the parent's rest frame (|M|^2 is constant there):

    Gamma = |p| / (8 pi M^2) <|M|^2>

2 -> 2 cross section, integrated over the scattering angle by
Gauss-Legendre quadrature (|M|^2 is smooth in cos(theta) once any
forward singularity is cut away with ``cos_max``):

    d sigma / d cos(theta) = |p_f| / (32 pi s |p_i|) <|M|^2>

Results are in GeV (widths) and pb (cross sections, 1 GeV^-2 =
0.3893793721e9 pb).
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .amplitude import SquaredAmplitude
from .numeric import _kallen, decay_two_body, evaluate, two_body

GEV2_TO_PB = 0.3893793721e9


@dataclass
class RateFactors:
    initial_states: int
    identical_factor: int


def rate_factors(amp: SquaredAmplitude) -> RateFactors:
    """The averaging and symmetry factors for a process."""
    model = amp.model
    states = 1
    for e in amp.externals:
        if not e.incoming:
            continue
        p = model.particle(e.particle)
        spin = {1: 1, 2: 2, 3: 3 if p.mass else 2}[p.spin]
        states *= spin * abs(p.color)
    counts = Counter(e.particle for e in amp.externals if not e.incoming)
    identical = math.prod(math.factorial(c) for c in counts.values())
    return RateFactors(states, identical)


def _mass(amp: SquaredAmplitude, name: str, ns: Dict[str, complex]) -> float:
    p = amp.model.particle(name)
    # Kinematic mass: |M|. A signed (SLHA) mass stays signed in the algebra.
    return abs(ns[amp.model.form_symbol[p.mass]].real) if p.mass else 0.0


def decay_width(amp: SquaredAmplitude, msq: str) -> Tuple[float, RateFactors]:
    """Gamma in GeV for a 1 -> 2 decay."""
    if [e.incoming for e in amp.externals] != [True, False, False]:
        raise ValueError("decay_width needs a 1 -> 2 process")
    ns = amp.model.numeric_namespace()
    m0, m1, m2 = (_mass(amp, e.particle, ns) for e in amp.externals)
    if m0 <= m1 + m2:
        raise ValueError(f"{amp.process} is closed: {m0} <= {m1} + {m2}")
    point = decay_two_body(m0, m1, m2)
    value = evaluate(msq, point, ns, incoming=1).real
    factors = rate_factors(amp)
    p = math.sqrt(_kallen(m0 * m0, m1 * m1, m2 * m2)) / (2 * m0)
    width = p / (8 * math.pi * m0 * m0) * value / factors.initial_states / factors.identical_factor
    return width, factors


def _gauss_legendre(n: int) -> List[Tuple[float, float]]:
    """Nodes and weights on [-1, 1] by Newton iteration on P_n."""
    out = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15:
                break
        out.append((x, 2 / ((1 - x * x) * dp * dp)))
    return out


def cross_section(amp: SquaredAmplitude, msq: str, sqrt_s: float,
                  cos_min: float = -1.0, cos_max: float = 1.0,
                  points: int = 96) -> Tuple[float, RateFactors]:
    """sigma in pb for a 2 -> 2 process at ``sqrt_s`` (GeV), integrated over
    cos(theta) of particle 3 relative to particle 1 in [cos_min, cos_max]."""
    if [e.incoming for e in amp.externals] != [True, True, False, False]:
        raise ValueError("cross_section needs a 2 -> 2 process")
    ns = amp.model.numeric_namespace()
    m = [_mass(amp, e.particle, ns) for e in amp.externals]
    s = sqrt_s * sqrt_s
    if sqrt_s <= m[2] + m[3] or sqrt_s <= m[0] + m[1]:
        raise ValueError(f"sqrt(s) = {sqrt_s} GeV is below threshold for {amp.process}")
    p_in = math.sqrt(_kallen(s, m[0] ** 2, m[1] ** 2)) / (2 * sqrt_s)
    p_out = math.sqrt(_kallen(s, m[2] ** 2, m[3] ** 2)) / (2 * sqrt_s)
    factors = rate_factors(amp)

    half, mid = (cos_max - cos_min) / 2, (cos_max + cos_min) / 2
    total = 0.0
    for x, w in _gauss_legendre(points):
        c = mid + half * x
        point = two_body(sqrt_s, *m, cos_theta=c)
        total += w * half * evaluate(msq, point, ns, incoming=2).real
    sigma = p_out / (32 * math.pi * s * p_in) * total / factors.initial_states \
        / factors.identical_factor
    return sigma * GEV2_TO_PB, factors
