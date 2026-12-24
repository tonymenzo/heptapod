"""
# run_periods.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The Run 3 run periods, shared by the central_production bundle (which walks
each period's example chain in McM) and the gridpack bundle (which builds a
gridpack that has to run in that chain). Bundles do not import each other, so
the table lives here.
"""

from typing import Dict, Optional

# One finished NanoAOD request per Run 3 run period and chain type, for the
# `run_period` input. Within a period every request of a type follows the same
# chained campaign (e.g. chain_Run3Summer22EEwmLHEGS_flowRun3Summer22EEDRPremix
# _flowRun3Summer22EEMiniAODv4_flowRun3Summer22EENanoAODv12), so one request
# gives the period's conditions, era, beamspot, pileup and HLT menu; the chain
# is still read live from McM, not copied here. "lhe": the first step is
# LHE,GEN,SIM, for a fragment that reads a gridpack through ExternalLHEProducer
# (MadGraph, Powheg). "gen": GEN,SIM, for generators that run inside CMSSW
# (Pythia 8 alone, Sherpa, Herwig). Chosen 2026-12-14 from McM's public API;
# all status "done", and each walked to the expected first step. The CMSSW
# release is set per request, so another request of the same campaign can use
# a different patch release.
#
# "first_step_scram_arch": the SCRAM_ARCH of the first step of the "lhe"
# chain, the job a gridpack runs in. Read 2026-12-23 by walking each "lhe" and
# "gen" request above with MCMChainTool; both chains of a period start on the
# same arch (2022 and 2022EE CMSSW_12_4_x, 2023 and 2023BPix CMSSW_13_0_13,
# 2024 CMSSW_14_0_19). Every Run 3 period starts on EL8.
RUN_PERIODS: Dict[str, Dict[str, str]] = {
    "2022": {"campaign": "Run3Summer22",
             "lhe": "TOP-Run3Summer22NanoAODv12-00001",
             "gen": "BPH-Run3Summer22NanoAODv12-00001",
             "first_step_scram_arch": "el8_amd64_gcc10"},
    "2022EE": {"campaign": "Run3Summer22EE",
               "lhe": "TOP-Run3Summer22EENanoAODv12-00001",
               "gen": "BPH-Run3Summer22EENanoAODv12-00001",
               "first_step_scram_arch": "el8_amd64_gcc10"},
    "2023": {"campaign": "Run3Summer23",
             "lhe": "TOP-Run3Summer23NanoAODv12-00001",
             "gen": "BPH-Run3Summer23NanoAODv12-00001",
             "first_step_scram_arch": "el8_amd64_gcc11"},
    "2023BPix": {"campaign": "Run3Summer23BPix",
                 "lhe": "TOP-Run3Summer23BPixNanoAODv12-00001",
                 "gen": "BPH-Run3Summer23BPixNanoAODv12-00001",
                 "first_step_scram_arch": "el8_amd64_gcc11"},
    "2024": {"campaign": "RunIII2024Summer24",
             "lhe": "TOP-RunIII2024Summer24NanoAODv15-00001",
             "gen": "BPH-RunIII2024Summer24NanoAODv15-00001",
             "first_step_scram_arch": "el8_amd64_gcc12"},
}


def resolve_run_period(name: str) -> Optional[str]:
    """'2022EE', '2022ee' or 'Run3Summer22EE' -> '2022EE'; None if unknown."""
    key = (name or "").strip().lower()
    for period, info in RUN_PERIODS.items():
        if key in (period.lower(), info["campaign"].lower()):
            return period
    return None


def describe_run_periods() -> str:
    """'2022 (Run3Summer22), 2022EE (Run3Summer22EE), ...' for a refusal."""
    return ", ".join(f"{p} ({i['campaign']})" for p, i in RUN_PERIODS.items())
