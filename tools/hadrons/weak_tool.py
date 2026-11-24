"""
# weak_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import os
from typing import List

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import records as rec
from . import weak

SCHEMA_VERSION = "weak-meson-decays-1.0"
FORMULAS = {
    "leptonic": "Bondarenko, Boyarsky, Gorbunov, Ruchayskiy, JHEP 11 (2018) 032, arXiv:1805.08567v3, Eq. (A.11)",
    "tau": "Bondarenko, Boyarsky, Gorbunov, Ruchayskiy, JHEP 11 (2018) 032, arXiv:1805.08567v3, Eq. (2.6)",
    "semileptonic": "FLAG Review 2024, Phys. Rev. D 113 (2026) 014508, arXiv:2411.04268v3, Eq. (eq:DtoPiKFull), "
                    "with eta_EW^2 -> S_EW; a massless neutrino",
}


class WeakMesonDecaysTool(BaseTool):
    """
    Weak decays of mesons and the tau with a neutral lepton in the final state,
    from HEPTAPOD's cited hadronic records (decay constants, form factors, CKM,
    G_F, S_EW; heptapod-hadronic/2) and the PDG 2026 masses and lifetimes.

    mode = "leptonic": Gamma(P -> l N) for P in piplus, kplus, dplus, dsplus,
    bplus, bcplus and l in e, mu, tau, for a neutral lepton of mass m_n and
    mixing u2 (a Standard Model neutrino: m_n = 0, u2 = 1). Formula of
    Bondarenko et al. 2018, Eq. (A.11).
    mode = "tau": Gamma(tau -> P N) for P in piplus, kplus (Eq. (2.6)).
    mode = "semileptonic": Gamma(P -> P' l nu) for the processes k0-pi,
    d0-k, b0-pi, b0-d, bs-k, bs-ds, with the lepton mass kept and a massless
    neutrino (FLAG 2024, Eq. (eq:DtoPiKFull)); the form-factor covariance is
    propagated.

    Each row gives the width, its one-sigma uncertainty (from the records),
    the branching fraction where the parent's lifetime is known, the records
    used (id@version) and the formula. Rates are at tree level, times S_EW
    with s_ew = true; long-distance electromagnetic corrections are never
    included. Any default record can be replaced by a named alternative
    (decay_constant, form_factors, ckm), e.g. ckm = "ckm-vud-beta".
    """

    mode: str = RuntimeField(default="leptonic", description="'leptonic', 'tau' or 'semileptonic'")
    parents: List[str] = RuntimeField(default=[], description="leptonic: parents (piplus, kplus, dplus, dsplus, bplus, bcplus); tau: mesons (piplus, kplus); semileptonic: processes (k0-pi, d0-k, b0-pi, b0-d, bs-k, bs-ds). Empty: all")
    leptons: List[str] = RuntimeField(default=["e", "mu", "tau"], description="Charged leptons for leptonic and semileptonic modes")
    m_n: float = RuntimeField(default=0.0, description="Neutral-lepton mass in GeV (leptonic and tau modes; 0 for a neutrino)")
    u2: float = RuntimeField(default=1.0, description="|U|^2 of the neutral lepton (1 for a neutrino)")
    s_ew: bool = RuntimeField(default=False, description="Multiply by the short-distance factor S_EW (record s-ew)")
    decay_constant: str = RuntimeField(default="", description="Optional decay-constant record replacing the default (e.g. fk-nf21)")
    form_factors: str = RuntimeField(default="", description="Optional form-factor record replacing the default")
    ckm: str = RuntimeField(default="", description="Optional CKM record replacing the default (e.g. ckm-vud-beta, ckm-vcb-exclusive)")
    output_path: str = RuntimeField(default="", description="Optional relative path for the result as JSON")
    base_directory: str = StateField(default=".", description="Base directory for safe paths")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        if self.mode not in FORMULAS:
            return self.format_error(error="Invalid Parameter", reason="mode must be leptonic, tau or semileptonic")
        if self.m_n < 0 or self.u2 < 0:
            return self.format_error(error="Invalid Parameter", reason="m_n and u2 must not be negative")
        if self.mode == "semileptonic" and self.m_n > 0:
            return self.format_error(error="Invalid Parameter",
                                     reason="semileptonic mode is for a massless neutrino; m_n must be 0")
        rows = []
        try:
            if self.mode == "leptonic":
                for p in self.parents or sorted(weak.PARENTS):
                    for lep in self.leptons:
                        out = weak.leptonic_width(p, lep, m_n=self.m_n, u2=self.u2,
                                                  decay_constant=self.decay_constant or None,
                                                  ckm=self.ckm or None, s_ew=self.s_ew)
                        rows.append({"parent": p, "lepton": lep, **out})
            elif self.mode == "tau":
                for p in self.parents or ["piplus", "kplus"]:
                    out = weak.tau_to_meson_width(p, m_n=self.m_n, u2=self.u2,
                                                  decay_constant=self.decay_constant or None,
                                                  ckm=self.ckm or None, s_ew=self.s_ew)
                    rows.append({"meson": p, **out})
            else:
                for p in self.parents or sorted(weak.SEMILEPTONIC):
                    for lep in self.leptons:
                        out = weak.semileptonic_width(p, lep, form_factors=self.form_factors or None,
                                                      ckm=self.ckm or None, s_ew=self.s_ew)
                        rows.append({"process": p, "lepton": lep, **out})
        except (rec.RecordError, ValueError, KeyError) as exc:
            return self.format_error(error="Calculation Failed", reason=str(exc))
        result = {"status": "ok", "schema": SCHEMA_VERSION, "mode": self.mode, "m_n_gev": self.m_n, "u2": self.u2,
                  "s_ew": self.s_ew, "formula": FORMULAS[self.mode],
                  "records_used": sorted({r for row in rows for r in row["records"]}),
                  "masses": "data/hadrons/pdg_masses.json (PDG 2026)", "rows": rows}
        if self.output_path:
            path = os.path.abspath(os.path.join(self.base_directory, self.output_path))
            if os.path.commonpath([path, self.base_directory]) != self.base_directory:
                return self.format_error(error="Invalid Path", reason="output_path leaves the base directory")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as fh:
                json.dump(result, fh, indent=1)
            result["output_path"] = self.output_path
        return json.dumps(result, indent=1)
