"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Wilson-coefficient bookkeeping for EFTs, built on WCxf objects and the
``wilson`` library (Aebischer, Kumar, Straub; arXiv:1804.05033).

Tools:
    InspectWCxfTool             -- read and validate a WCxf file, or list the
                                   EFTs, bases and translators available
    WriteWCxfTool               -- write a validated WCxf file from values
    TranslateWCxfTool           -- change basis (chained translators; to
                                   SMEFTsim_U35 as a reported projection)
    RunWCxfTool                 -- RG running, SMEFT -> WET matching
    WCxfToSMEFTsimCardTool      -- WCxf -> SMEFTsim U35 MwScheme param_card
    SMEFTsimCardToWCxfTool      -- that card -> WCxf
    CompareSMEFTsimCardWCxfTool -- does a card agree with a WCxf set?

Library:
    wcxf_io   -- load, dump, validate, summary, translate, run
    smeftsim  -- the SMEFTsim U35 <-> Warsaw up mapping and card IO; also
                 registers wcxf translators for the SMEFTsim_U35 basis
"""

from .eft_tools import (
    CompareSMEFTsimCardWCxfTool,
    InspectWCxfTool,
    RunWCxfTool,
    SCHEMA_VERSION,
    SMEFTsimCardToWCxfTool,
    TranslateWCxfTool,
    WCxfToSMEFTsimCardTool,
    WriteWCxfTool,
)
from . import smeftsim, wcxf_io

__all__ = [
    "CompareSMEFTsimCardWCxfTool",
    "InspectWCxfTool",
    "RunWCxfTool",
    "SCHEMA_VERSION",
    "SMEFTsimCardToWCxfTool",
    "TranslateWCxfTool",
    "WCxfToSMEFTsimCardTool",
    "WriteWCxfTool",
    "smeftsim",
    "wcxf_io",
]
