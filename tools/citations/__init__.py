"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The references the software behind HEPTAPOD's tools asks for.
"""
from .software import owed, registry
from .tool import SoftwareCitationsTool

__all__ = ["SoftwareCitationsTool", "owed", "registry"]
