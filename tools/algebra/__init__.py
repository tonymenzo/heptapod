"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Exact gauge-theory algebra via FORM.

Structured tools that take a physics object, emit the FORM program that
reduces it, run it through tools.form, and read the result back in the
input's own vocabulary. The agent never writes FORM; the generated program
is saved beside the result for anyone who wants to check it.

Tools:
    ComputeColorFactor  — SU(N) color factors and color-structure reduction
    ComputeDiracTrace   — products of Dirac traces, contracted
"""

from .color_factor_tool import ComputeColorFactor
from .dirac_trace_tool import ComputeDiracTrace

__all__ = ["ComputeColorFactor", "ComputeDiracTrace"]
