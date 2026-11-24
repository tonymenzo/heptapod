"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Decays of light vector bosons into hadrons, from e+e- -> hadrons data.

Hadronic matrix elements for light new physics, as cited, versioned records
(heptapod-hadronic/1, records.py) and the tools that use them:
EvaluateHadronicRecordTool and CheckHadronicRecordTool (any record),
MesonDecaysToLightStatesTool (production in meson decays),
WeakMesonDecaysTool (P -> l N, tau -> P N and P -> P' l nu from decay constants,
form factors and CKM records),
ProtonBremsstrahlungFluxTool (radiation off a proton beam) and
NuclearCoherentFactorTool (coherent production on nuclei).

VectorBosonDecaysFromHadronDataTool gives the partial widths, branching fractions and
lifetime of a vector boson with any vector couplings to the Standard Model
fermions over a mass grid; the hadronic decays below 2 GeV are split into
exclusive final states and their rho, omega and phi contributions.
"""
