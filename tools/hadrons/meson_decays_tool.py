"""
# meson_decays_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import os
from typing import Dict, List

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import meson_decays as md
from . import records as rec
from . import vector_widths as vw

SCHEMA_VERSION = "meson-decays-light-1.0"


class MesonDecaysToLightStatesTool(BaseTool):
    """
    Branching fractions (and q^2 spectra) for producing a light new state in
    meson decays, with the hadronic matrix elements from HEPTAPOD's cited
    records (meson transition form factors, PDG branching fractions).

    state = "vector": a light vector X with couplings to quarks (a dark photon,
    B-L, baryon number, or your own vector couplings, as in
    VectorBosonDecaysFromHadronData): BR(P -> gamma X) for pi0, eta, eta',
    with the transition form factor at q^2 = m_X^2.

    state = "pair": a fermion pair of charge eps*e and mass m (a millicharged
    particle): BR(P -> gamma chi chibar) for pi0, eta, eta' (Kroll-Wada with
    the mass kept in the phase space and the matrix element, and the
    transition form factor), BR(V -> chi chibar) for rho, omega, phi, J/psi,
    psi(2S), Upsilon(1S), and BR(omega, phi -> pi0 chi chibar). Three-body
    decays come with their dBR/dq^2 spectrum (in output_path). With
    llp_spectra_dir, each channel is also written as a MesonDecayToLLP
    spectrum (the energy of one new particle in the parent frame, a table for
    three-body and a two_body delta otherwise) with B_hat = BR / coupling^2
    times the particles per decay, and each row lists the grid entries to
    pass to MesonDecayToLLP per parent.

    Every result names the records (id@version) it used and propagates their
    uncertainties. Flux and production per proton or per collision are not
    included: combine with the meson spectra (HarvestForwardFlux) yourself.
    """

    state: str = RuntimeField(default="vector", description="'vector' (a light vector X) or 'pair' (chi chibar of charge eps e)")
    model: str = RuntimeField(default="dark_photon",
                              description="For state=vector: dark_photon, b_minus_l, baryon_number, lmu_minus_ltau, or custom")
    coupling: float = RuntimeField(default=1.0, description="epsilon for dark_photon (times e), g otherwise; for state=pair, eps")
    vector_couplings: Dict[str, float] = RuntimeField(default={}, description="custom: v_u, v_d, v_s in units of the coupling")
    masses: List[float] = RuntimeField(default=[], description="Masses of X, or of chi, in GeV")
    parents: List[str] = RuntimeField(default=[], description="Restrict to these parents (pi0, eta, etaprime, rho0, omega, phi, jpsi, psi2s, upsilon1s)")
    spectrum_points: int = RuntimeField(default=200, description="q^2 points per three-body spectrum")
    output_path: str = RuntimeField(default="", description="Optional relative path for the full result (with spectra) as JSON")
    llp_spectra_dir: str = RuntimeField(default="", description="Optional relative directory: write one spectrum per channel and mass for MesonDecayToLLP (grid mode), with B_hat = BR/coupling^2 x multiplicity")
    base_directory: str = StateField(default=".", description="Base directory for safe paths")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)

    def _run(self) -> str:
        if not self.masses or any(m <= 0 for m in self.masses):
            return self.format_error(error="Invalid Parameter", reason="give positive masses in GeV")
        vector = {}
        if self.state == "vector":
            if self.model == "custom":
                vector = {q: self.coupling * float(self.vector_couplings.get(q, 0.0)) for q in ("u", "d", "s")}
            elif self.model in vw.PRESETS:
                g = self.coupling * (vw.E_CHARGE if self.model == "dark_photon" else 1.0)
                vector = {q: g * vw.PRESETS[self.model][q] for q in ("u", "d", "s")}
            else:
                return self.format_error(error="Invalid Parameter", reason=f"unknown model {self.model!r}")
        elif self.state != "pair":
            return self.format_error(error="Invalid Parameter", reason="state must be 'vector' or 'pair'")
        rows = []
        try:
            for m in self.masses:
                chans = md.light_state_decays(self.state, float(m), vector=vector, eps=self.coupling,
                                              parents=self.parents or None, n=max(20, int(self.spectrum_points)))
                row = {"mass_gev": m, "channels": chans}
                if self.llp_spectra_dir:
                    d = os.path.abspath(os.path.join(self.base_directory, self.llp_spectra_dir))
                    if os.path.commonpath([d, self.base_directory]) != self.base_directory:
                        return self.format_error(error="Invalid Path", reason="llp_spectra_dir leaves the base directory")
                    grid = md.write_llp_spectra(chans, float(m), self.coupling, d)
                    for g in grid:
                        g["spectrum_spec"] = os.path.relpath(g["spectrum_spec"], self.base_directory)
                    row["llp_grid"] = grid
                rows.append(row)
        except (rec.RecordError, ValueError, KeyError) as exc:
            return self.format_error(error="Calculation Failed", reason=str(exc))
        used = sorted({r for row in rows for c in row["channels"] for r in c.get("records", [])})
        result = {"status": "ok", "schema": SCHEMA_VERSION, "state": self.state, "model": self.model,
                  "coupling": self.coupling, "records_used": used,
                  "sources": "records in data/hadrons/records/ (see each record's citations); formulas in "
                             "tools/hadrons/meson_decays.py", "rows": rows}
        if self.output_path:
            path = os.path.abspath(os.path.join(self.base_directory, self.output_path))
            if os.path.commonpath([path, self.base_directory]) != self.base_directory:
                return self.format_error(error="Invalid Path", reason="output_path leaves the base directory")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as fh:
                json.dump(result, fh, indent=1)
            result["output_path"] = self.output_path
        for row in result["rows"]:
            for c in row["channels"]:
                c.pop("spectrum", None)
        return json.dumps(result, indent=1)
