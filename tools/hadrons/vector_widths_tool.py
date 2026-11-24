"""
# vector_widths_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import math
import os
from typing import Any, Dict, List

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import vector_widths as vw

SCHEMA_VERSION = "vector-widths-1.0"


class VectorBosonDecaysFromHadronDataTool(BaseTool):
    """
    Partial widths, branching fractions and lifetime of a light vector boson
    X (a dark photon, a B-L or baryon-number boson, an L_mu - L_tau boson, or
    any vector with your own couplings) over a mass grid, with its hadronic
    decays taken from data.

    Below 2 GeV the decays to hadrons are split into the exclusive final
    states pi+pi-, pi+pi-pi0, 2pi+2pi-, pi+pi-2pi0, pi0 gamma, KK, KK pi and
    "other", and each into its rho, omega and phi contributions (and the
    omega-phi interference), from the vector-meson-dominance fits to
    e+e- -> hadrons of arXiv:1801.04847 (the DarkCast data, shipped with the
    tool).  The model's quark couplings weight each meson, so an isoscalar
    boson such as B-L gets no rho contribution.  Above 2 GeV the light quarks
    are perturbative with the O(alpha_s) correction; `above_data="hold"`
    keeps the 2 GeV values instead, as DarkCast does.  Leptons, neutrinos and
    the c and b quarks (above the open-flavour thresholds) are perturbative.

    For a dark photon, `R` in each row is Gamma(hadrons) divided by
    (eps e)^2 m/(12 pi), i.e. sigma(e+e- -> hadrons)/sigma(e+e- -> mu+mu-),
    the quantity measured in e+e- annihilation.

    Not modelled: axial couplings to u, d, s (refused), the J/psi, psi(2S)
    and Upsilon resonances, mixing with the Z, and decays into a dark sector
    (add their width to `total` yourself).  Each row states which regime it
    used and carries `warnings` where something it leaves out matters.

    With `slha_path` it writes one SLHA DECAY block per mass for MadGraph or
    Pythia: the exclusive channels as their final states, K Kbar split into
    K+K- and K_S K_L, and K Kbar pi and the inclusive remainder as the quark
    pair of their meson, for the shower to hadronize.

    ComputeUFODecayTable uses the same calculation for a vector boson in a
    UFO; this tool is for couplings stated directly, without a model.
    """

    model: str = RuntimeField(
        default="dark_photon",
        description="dark_photon, b_minus_l, baryon_number, lmu_minus_ltau, or "
                    "custom (give vector_couplings).")
    coupling: float = RuntimeField(
        default=1.0,
        description="The model's coupling: epsilon for dark_photon (the tool "
                    "multiplies by e), g for the gauge models, and an overall "
                    "factor on vector_couplings and axial_couplings for custom.")
    vector_couplings: Dict[str, float] = RuntimeField(
        default={},
        description="custom only: v_f for e, mu, tau, u, d, s, c, b and the "
                    "left-handed couplings for nue, numu, nutau, in "
                    "L = X_mu fbar gamma^mu (v_f + a_f gamma5) f. Missing "
                    "fermions are zero.")
    axial_couplings: Dict[str, float] = RuntimeField(
        default={},
        description="custom only: a_f for e, mu, tau, c, b. Axial couplings "
                    "to u, d, s are not supported and are refused.")
    masses: List[float] = RuntimeField(
        default=[],
        description="Masses of X in GeV.")
    above_data: str = RuntimeField(
        default="perturbative",
        description="Light quarks above 2 GeV: 'perturbative' (default) or "
                    "'hold' (DarkCast's behaviour, the 2 GeV values).")
    include_components: bool = RuntimeField(
        default=False,
        description="Also return each hadronic channel's rho, omega, phi and "
                    "omega-phi parts.")
    pdg: int = RuntimeField(
        default=0,
        description="PDG id of the boson, for the SLHA blocks (required with slha_path).")
    slha_path: str = RuntimeField(
        default="",
        description="Optional relative path for SLHA DECAY blocks, one per mass.")
    output_path: str = RuntimeField(
        default="",
        description="Optional relative path for the full result as JSON.")
    base_directory: str = StateField(
        default=".", description="Base directory for safe paths")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.exists(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _couplings(self):
        name = (self.model or "").strip()
        if name == "custom":
            given = set(self.vector_couplings) | set(self.axial_couplings)
            unknown = sorted(given - set(vw.CHARGED) - set(vw.NEUTRINOS))
            if unknown:
                raise ValueError(f"unknown fermions {unknown}; use {list(vw.CHARGED + vw.NEUTRINOS)}")
            v = {f: self.coupling * float(x) for f, x in self.vector_couplings.items()}
            a = {f: self.coupling * float(x) for f, x in self.axial_couplings.items()}
            return v, a, None
        if name not in vw.PRESETS:
            raise ValueError(f"unknown model {name!r}; one of {sorted(vw.PRESETS)} or custom")
        g = self.coupling * (vw.E_CHARGE if name == "dark_photon" else 1.0)
        return {f: g * x for f, x in vw.PRESETS[name].items()}, {}, g

    def _path(self, rel: str):
        path = os.path.abspath(os.path.join(self.base_directory, rel))
        if os.path.commonpath([path, self.base_directory]) != self.base_directory:
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        return path

    def _run(self) -> str:
        if not self.masses:
            return self.format_error(error="Invalid Parameter", reason="no masses given",
                                     suggestion="Pass masses in GeV, e.g. [0.3, 1.0, 2.5].")
        if any(m <= 0 for m in self.masses):
            return self.format_error(error="Invalid Parameter", reason="masses must be positive")
        try:
            v, a, g = self._couplings()
            rows = [vw.widths(float(m), v, a, above_data=self.above_data) for m in self.masses]
        except ValueError as exc:
            return self.format_error(error="Invalid Parameter", reason=str(exc))

        if self.slha_path and not self.pdg:
            return self.format_error(error="Invalid Parameter", reason="slha_path needs the boson's pdg")
        out_rows = []
        for r in rows:
            m, total = r["mass_gev"], r["total"]
            row: Dict[str, Any] = {
                "mass_gev": m,
                "light_quark_regime": r["light_quark_regime"],
                "total_width_gev": total,
                "ctau_m": vw.HBARC_GEV_M / total if total > 0 else None,
                "widths_gev": {k: w for k, w in r["channels"].items() if w > 0},
                "branching_fractions": {k: w / total for k, w in r["channels"].items()
                                        if w > 0 and total > 0},
                "hadronic_width_gev": r["hadronic"],
                "hadronic_branching_fraction": r["hadronic"] / total if total > 0 else 0.0,
            }
            if self.model == "dark_photon" and g:
                row["R"] = r["hadronic"] / (g ** 2 * m / (12 * math.pi))
            notes = vw.warnings(m, v)
            if notes:
                row["warnings"] = notes
            if self.include_components:
                row["hadronic_components_gev"] = r["components"]
            out_rows.append(row)

        result = {
            "status": "ok",
            "schema": SCHEMA_VERSION,
            "model": self.model,
            "coupling": self.coupling,
            "couplings_used": {"vector": v, "axial": a},
            "above_data": self.above_data,
            "rows": out_rows,
            "sources": {
                "method": "arXiv:1801.04847 eqs. 2.13-2.18 (vector-meson dominance fits to e+e- -> hadrons)",
                "data": {"repository": vw.DARKCAST_REPO, "commit": vw.DARKCAST_COMMIT,
                         "licence": "GPL-2.0-or-later", "files": vw.data_files()},
                "data_range_gev": [0.14, vw.DATA_MAX_GEV],
                "alpha_s_mz": vw.ALPHA_S_MZ,
            },
        }
        if self.slha_path:
            path = self._path(self.slha_path)
            if path is None:
                return self.format_error(error="Invalid Path", reason="slha_path leaves the base directory")
            with open(path, "w") as fh:
                fh.write("\n\n".join(vw.slha_block(self.pdg, r, self.model) for r in rows) + "\n")
            result["slha_path"] = self.slha_path
        if self.output_path:
            path = self._path(self.output_path)
            if path is None:
                return self.format_error(error="Invalid Path", reason="output_path leaves the base directory")
            with open(path, "w") as fh:
                json.dump(result, fh, indent=1)
            result["output_path"] = self.output_path
            result["rows"] = [{k: row[k] for k in ("mass_gev", "light_quark_regime", "total_width_gev",
                                                   "ctau_m", "hadronic_branching_fraction")}
                              | {k: row[k] for k in ("R", "warnings") if k in row} for row in out_rows]
            result["note"] = "rows abbreviated; the full result is in output_path"
        return json.dumps(result, indent=1)
