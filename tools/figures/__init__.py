"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Figure tools: read the numbers a vector figure plots.

DigitizeFigureTool renders a PDF, EPS/PS or SVG figure to SVG (poppler's
pdftocairo, ghostscript for PostScript), calibrates the axes from the tick
marks and labels, and extracts chosen curves as data points with a reading
uncertainty. numpy is imported when the tool runs, not here.
"""

from .digitize_tool import DigitizeFigureTool

__all__ = ["DigitizeFigureTool"]
