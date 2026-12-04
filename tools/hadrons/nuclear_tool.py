"""
# nuclear_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import os
from typing import Any, Dict, List

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import nuclear as nu
from . import records

SCHEMA_VERSION = "nuclear-coherent-1.0"
QUANTITIES = ("helm", "g2", "chi")


def _sources(rec: records.Record) -> List[Dict[str, Any]]:
    return [{"id": c["id"], "source": c["source"], "locator": c["locator"]} for c in rec.data["citations"]]


class NuclearCoherentFactorTool(BaseTool):
    """
    Nuclear and atomic form factors of a target, and the effective photon
    flux chi for coherent production on it by an electron or photon beam
    (dark photons, ALPs at beam dumps), from cited records.

    quantity="helm": the Helm nuclear form factor F(q) at momentum transfer
    |q| in GeV (Lewin and Smith 1996, Eqs. 4.7, 4.10, 4.11: c = 1.23 A^(1/3)
    - 0.60 fm, a = 0.52 fm, s = 0.9 fm), the conventional coherence factor
    |F|^2 for elastic scattering of dark matter or neutrinos on nuclei.

    quantity="g2": the Tsai / Kim-Tsai atomic form factors G2_el(t) and
    G2_in(t) at t = q^2 (GeV^2), as written in Bjorken, Essig, Schuster, Toro
    2009 (arXiv:0906.0580) Appendix A: screening a = 111 Z^(-1/3)/m_e,
    nuclear size d = 0.164 GeV^2 A^(-2/3), inelastic a' = 773 Z^(-2/3)/m_e.

    quantity="chi": chi = int dt (t - t_min)/t^2 G2(t), the effective photon
    flux (alpha chi/pi) of the Weizsacker-Williams approximation, for beam
    energy E0 and new-state mass m with t_min = (m^2/2E0)^2, t_max = m^2
    (BEST App. A), or for t_min, t_max given directly. chi/Z^2 is the "Log"
    of BEST Fig. 10, which this calculation reproduces to 0.5 %. BEST warn
    that the parametrisation is uncertain at the order-of-magnitude level at
    high mass (where the inelastic term matters).

    The inelastic nuclear factor enters to the power 1 by default (what
    BEST's Fig. 10 was computed with); inelastic_nuclear_power=2 gives their
    equation as printed. Every result names the record id@version and its
    sources. Targets: C, Al, Si, Ar, Fe, Cu, Ge, Xe, W, Pb by symbol or Z
    (the most abundant isotope), or any nucleus as (Z, A).
    """

    target: Any = RuntimeField(
        default="W",
        description="Element symbol (C, Al, Si, Ar, Fe, Cu, Ge, Xe, W, Pb), its Z, or [Z, A].")
    quantity: str = RuntimeField(
        default="chi",
        description="helm (F at q), g2 (G2_el and G2_in at t), or chi (effective photon flux).")
    q_gev: List[float] = RuntimeField(
        default=[],
        description="helm: momentum transfers |q| in GeV (0 to 0.5).")
    t_gev2: List[float] = RuntimeField(
        default=[],
        description="g2: t = -q^2 > 0 in GeV^2.")
    beam_energy_gev: float = RuntimeField(
        default=0.0,
        description="chi: beam energy E0 in GeV (with masses_gev).")
    masses_gev: List[float] = RuntimeField(
        default=[],
        description="chi: masses of the produced state in GeV; t_min = (m^2/2E0)^2, t_max = m^2.")
    t_min_gev2: float = RuntimeField(
        default=0.0,
        description="chi: explicit t_min in GeV^2 (instead of beam_energy_gev and masses_gev).")
    t_max_gev2: float = RuntimeField(
        default=0.0,
        description="chi: explicit t_max in GeV^2 (with t_min_gev2).")
    inelastic_nuclear_power: float = RuntimeField(
        default=0.0,
        description="g2/chi: power of the inelastic nuclear factor; 0 uses the record's (1); "
                    "2 is BEST's equation as printed.")
    base_directory: str = StateField(
        default=".", description="Base directory for safe paths")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        quantity = (self.quantity or "").strip().lower()
        if quantity not in QUANTITIES:
            return self.format_error(error="Invalid Parameter", reason=f"quantity must be one of {QUANTITIES}")
        try:
            target = self.target
            if isinstance(target, str) and target.strip().lstrip("-").isdigit():
                target = int(target)
            sym, z, a = nu.resolve_target(target)
        except (ValueError, TypeError) as exc:
            return self.format_error(error="Invalid Parameter", reason=str(exc))
        power = self.inelastic_nuclear_power or None
        result: Dict[str, Any] = {"status": "ok", "schema": SCHEMA_VERSION, "quantity": quantity,
                                  "target": {"symbol": sym, "Z": z, "A": a}}
        try:
            if quantity == "helm":
                if not self.q_gev:
                    return self.format_error(error="Invalid Parameter", reason="helm needs q_gev")
                rows = [nu.helm(float(q), (z, a)) for q in self.q_gev]
                rec = records.load(rows[0]["record"])
                result["rows"] = [{"q_gev": r["x"], "F": r["value"], "F2": r["value"] ** 2} for r in rows]
                result.update(R_fm=rows[0]["R_fm"], s_fm=rows[0]["s_fm"], method=rows[0]["method"])
            else:
                rec = records.load(nu.TSAI_RECORD)
                if quantity == "g2":
                    if not self.t_gev2 or any(t <= 0 for t in self.t_gev2):
                        return self.format_error(error="Invalid Parameter", reason="g2 needs t_gev2 > 0")
                    g = nu.TsaiG2(z, a, rec, power)
                    result["rows"] = [{"t_gev2": t, "G2_el": g.elastic(t), "G2_in": g.inelastic(t),
                                       "G2": g.elastic(t) + g.inelastic(t)} for t in self.t_gev2]
                    result["inelastic_nuclear_power"] = g.n
                    result["scales"] = nu.tsai_scales(z, a, g.p)
                elif self.t_max_gev2 > 0:
                    c = nu.chi(z, a, self.t_min_gev2, self.t_max_gev2, rec, power)
                    result["rows"] = [c]
                else:
                    if self.beam_energy_gev <= 0 or not self.masses_gev:
                        return self.format_error(
                            error="Invalid Parameter",
                            reason="chi needs beam_energy_gev and masses_gev, or t_min_gev2 and t_max_gev2")
                    result["rows"] = [nu.chi_for_beam(z, a, self.beam_energy_gev, float(m), rec, power)
                                      for m in self.masses_gev]
                    result["t_limits"] = "t_min = (m^2/2E0)^2, t_max = m^2 (BEST arXiv:0906.0580 App. A)"
                if quantity == "chi":
                    for r in result["rows"]:
                        r.pop("record", None)
                    result["warning"] = ("BEST: at high masses the parametrisation is uncertain at the "
                                         "order-of-magnitude level; the inelastic term is valid for t << 4 m_p^2.")
        except (ValueError, records.RecordError) as exc:
            return self.format_error(error="Invalid Parameter", reason=str(exc))
        result["record"] = rec.id
        result["sources"] = _sources(rec)
        return json.dumps(result, indent=1)
