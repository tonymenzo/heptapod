"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""POWHEG-BOX-V2 tools for NLO event generation."""
from .powheg import (
    PowhegBoxFromInputTool,
    get_powheg_param,
    resolve_pwhg_main,
    scan_lhe,
    set_powheg_param,
    stage_plan,
)
