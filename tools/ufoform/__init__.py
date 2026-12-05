"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

UFO models to FORM: tree-level squared amplitudes from any UFO.

Load a UFO (MadGraph's `sm`, or anything FeynRules writes), generate a
process's tree diagrams from its vertices, and compute the spin-,
polarisation- and color-summed |M|^2 in FORM, symbolic in the model's own
parameters and, for 2 -> 2 and 1 -> 2, in s, t, u.

    model      — Model: particles, vertices, Lorentz and color structures,
                 couplings translated into FORM; gauge and restriction
    diagrams   — tree-level diagram generation, coupling-order selection
    amplitude  — SquaredAmplitude: the color and Lorentz FORM programs
    numeric    — evaluating a result at a phase-space point
    rates      — 1 -> 2 widths and 2 -> 2 cross sections
    decays     — two-body decay tables, checked against decays.py
    gauge      — Ward identities and unitary-vs-Feynman checks on a model
    tensor     — exact expansion of UFO tensor strings

Tools (amplitude_tools):
    ComputeUFOSquaredAmplitude — the summed |M|^2, symbolic, optionally numeric
    ComputeUFORate             — a width or cross section from it
    ComputeUFODecayTable       — every two-body channel of a particle, as an SLHA block
    CheckUFOGaugeInvariance    — a model's gauge interactions, tested through a process

Requires FORM (tools.form) and nothing beyond the standard library.
"""

from .amplitude import AmplitudeError, AmplitudeResult, SquaredAmplitude
from .diagrams import DiagramGenerator, parse_process
from .model import Model, ModelError

__all__ = [
    "AmplitudeError",
    "AmplitudeResult",
    "DiagramGenerator",
    "Model",
    "ModelError",
    "SquaredAmplitude",
    "parse_process",
]
