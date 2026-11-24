"""
# bremsstrahlung_tool.py is a part of the HEPTAPOD package.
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

from . import bremsstrahlung as br
from . import vector_widths as vw

SCHEMA_VERSION = "llpflux-2.0"
MANIFEST_SCHEMA_VERSION = "llpflux-manifest-2.0"
WEIGHT_CONVENTION = "g2_stripped_per_primary_interaction"
PRODUCTION_MODE = "proton_bremsstrahlung"
PARENT_CHANNEL = "p_brem"


class ProtonBremsstrahlungFluxTool(BaseTool):
    """
    Flux of a light vector X radiated by a proton beam (proton
    bremsstrahlung, p -> p' X), as LLP flux records ready for
    DecayInVolumeVsCoupling / DecayInVolumeVsLifetime.

    Physics (tools/hadrons/bremsstrahlung.py states every choice and its
    source): the quasi-real (Fermi-Weizsacker-Williams) factorisation
    d^2N/(dz dpT^2) = w(z, pT^2) sigma_pp(s')/sigma_pp(s) per primary pp
    interaction, X carrying the fraction z of the beam momentum.
    splitting="blumlein_brunner" (default) is the splitting function of
    arXiv:1311.3870 eq. MAT1 with the timelike form factor at k^2 = m_X^2 and
    pT < pt_max_gev (1 GeV by default), the "modified WW approximation" of
    arXiv:2108.05900, with the pp cross section of 1311.3870.
    splitting="quasi_real" is the quasi-real ISR splitting function of
    2108.05900 with its off-shell form factor (lambda_p_gev, 1.5 GeV central,
    1-2 GeV as the uncertainty band) and sigma_NSD.  Kinematic validity is
    imposed as in 2108.05900 (each "<<" as at most 20%).

    The coupling to the proton is computed from the quark couplings: the
    isovector (rho family) part of the timelike form factor is weighted by
    g_u - g_d and the isoscalar (omega family) part by 3 (g_u + g_d), so a
    B-L or baryon-number boson sees only the omega family.  The form factor
    is the record proton-f1-timelike-vmd@1.0.0 (Faessler et al. 2010 eVMD
    with the coefficients written in 2108.05900); results name it.

    Frames: beam_mode="fixed_target" gives lab-frame momenta along +z for a
    beam of energy beam_energy_gev on protons at rest (weights per proton
    interacting in the target: use n_int = N_POT for a thick dump);
    beam_mode="collider" gives centre-of-mass momenta for the beam of energy
    beam_energy_gev moving towards +z (weights per inelastic collision: use
    n_int = sigma_inel L; the opposite beam's radiation into -z is not
    written).

    Output: per mass, one JSON line per (z, pT, phi) cell with E, px, py,
    pz (GeV), vx = vy = vz = 0 (m), theta_lab, parent_channel "p_brem",
    production_mode "proton_bremsstrahlung" and event_weight_g2_stripped,
    the expected number of X per primary interaction at coupling = 1.  The
    physical number is coupling^2 times the sum of weights.  A manifest
    beside the files names the form-factor record id@version, the splitting,
    the cross section and the sources.

    Not included: radiation from the target, elastic and single-diffractive
    topologies, the Pauli (F_2) coupling, the phi family (s-quark coupling).
    """

    model: str = RuntimeField(
        default="dark_photon",
        description="dark_photon, b_minus_l, baryon_number, lmu_minus_ltau (no "
                    "quark couplings: zero flux), or custom (give quark_couplings).")
    coupling: float = RuntimeField(
        default=1.0,
        description="The model's coupling: epsilon for dark_photon (times e), g "
                    "for the gauge models, an overall factor on quark_couplings "
                    "for custom. Weights are written per coupling^2.")
    quark_couplings: Dict[str, float] = RuntimeField(
        default={},
        description="custom only: vector couplings to u and d (s is accepted "
                    "and ignored), L = X_mu sum_q g_q qbar gamma^mu q.")
    masses: List[float] = RuntimeField(
        default=[],
        description="Masses of X in GeV (up to 2 GeV, the form factor's domain).")
    beam_energy_gev: float = RuntimeField(
        default=0.0,
        description="Energy of the radiating proton beam in GeV (fixed-target "
                    "beam energy, or one collider beam's energy, e.g. 6800).")
    beam_mode: str = RuntimeField(
        default="fixed_target",
        description="'fixed_target' (lab frame) or 'collider' (centre-of-mass "
                    "frame, symmetric beams).")
    splitting: str = RuntimeField(
        default="blumlein_brunner",
        description="'blumlein_brunner' (modified WW, pT cut, default) or "
                    "'quasi_real' (2108.05900 ISR with off-shell form factor).")
    cross_section: str = RuntimeField(
        default="",
        description="pp cross section in the ratio sigma(s')/sigma(s): 'bb2014', "
                    "'far2022_nsd' or 'far2022_total'. Empty: bb2014 for "
                    "blumlein_brunner, far2022_nsd for quasi_real.")
    pt_max_gev: float = RuntimeField(
        default=-1.0,
        description="Upper pT cut in GeV. Negative: 1 GeV for blumlein_brunner, "
                    "10 GeV (no effective cut) for quasi_real.")
    theta_min_rad: float = RuntimeField(
        default=0.0, description="Minimum polar angle of X (frame of the output).")
    theta_max_rad: float = RuntimeField(
        default=-1.0, description="Maximum polar angle of X; negative: no cut.")
    z_min: float = RuntimeField(default=0.0, description="Minimum momentum fraction z.")
    z_max: float = RuntimeField(default=1.0, description="Maximum momentum fraction z.")
    validity_fraction: float = RuntimeField(
        default=0.2,
        description="Each kinematic '<<' condition holds when the small side is at "
                    "most this fraction of the large one (2108.05900: 20%). 0 "
                    "switches the conditions off.")
    lambda_p_gev: float = RuntimeField(
        default=1.5, description="quasi_real only: off-shell form-factor scale Lambda_p.")
    form_factor_record: str = RuntimeField(
        default=br.DEFAULT_FF_RECORD,
        description="Timelike F_1^p record (id@version) with isovector and isoscalar parts.")
    n_z: int = RuntimeField(default=100, description="Cells in z.")
    n_pt: int = RuntimeField(default=40, description="Cells in pT (uniform in ln H).")
    n_phi: int = RuntimeField(default=4, description="Azimuths written per cell (weight split).")
    seed: int = RuntimeField(default=1, description="Seed for the azimuth offset per cell.")
    output_dir: str = RuntimeField(
        default="brem_flux",
        description="Relative directory for llp_p_brem_m<mass>.jsonl and the manifest.")
    base_directory: str = StateField(default=".", description="Base directory for safe paths")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.exists(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _path(self, rel: str):
        path = os.path.abspath(os.path.join(self.base_directory, rel))
        if os.path.commonpath([path, self.base_directory]) != self.base_directory:
            return None
        return path

    def _gq(self) -> Dict[str, float]:
        if self.model == "custom":
            unknown = sorted(set(self.quark_couplings) - {"u", "d", "s"})
            if unknown:
                raise ValueError(f"unknown quarks {unknown}; give u and d")
            return br.quark_couplings("custom", 1.0, self.quark_couplings)
        return br.quark_couplings(self.model, 1.0)

    def _run(self) -> str:
        if not self.masses or any(m <= 0 for m in self.masses):
            return self.format_error(error="Invalid Parameter", reason="give positive masses in GeV")
        if self.beam_energy_gev <= 0:
            return self.format_error(error="Invalid Parameter", reason="beam_energy_gev is required",
                                     suggestion="e.g. 120 for the Fermilab Main Injector, 400 for the SPS, "
                                                "6800 for one LHC beam with beam_mode='collider'")
        if self.n_z < 1 or self.n_pt < 1 or self.n_phi < 1:
            return self.format_error(error="Invalid Parameter", reason="n_z, n_pt, n_phi must be >= 1")
        out_dir = self._path(self.output_dir)
        if out_dir is None:
            return self.format_error(error="Invalid Path", reason="output_dir leaves the base directory (access denied)")
        try:
            gq = self._gq()
            beam = br.Beam(self.beam_energy_gev, self.beam_mode)
            ff = br.TimelikeFormFactor(self.form_factor_record)
        except Exception as exc:                          # noqa: BLE001
            return self.format_error(error="Invalid Parameter", reason=str(exc))
        os.makedirs(out_dir, exist_ok=True)

        import numpy as np
        rng = np.random.default_rng(self.seed)
        pt_max = None if self.pt_max_gev < 0 else self.pt_max_gev
        theta_max = None if self.theta_max_rad < 0 else self.theta_max_rad
        warnings: List[str] = []
        if abs(gq.get("s", 0.0)) > 0:
            warnings.append("the s-quark coupling is ignored: the proton form factor has no phi family")
        rows, files = [], []
        for m in self.masses:
            m = float(m)
            try:
                calc = br.Bremsstrahlung(beam, m, gq, splitting=self.splitting,
                                         cross_section=self.cross_section, ff=ff,
                                         lambda_p=self.lambda_p_gev,
                                         validity_fraction=self.validity_fraction)
                cells = calc.cells(n_z=self.n_z, n_pt=self.n_pt, z_min=self.z_min, z_max=self.z_max,
                                   pt_max=pt_max, theta_min=self.theta_min_rad, theta_max=theta_max,
                                   apply_validity=self.validity_fraction > 0)
            except Exception as exc:                      # noqa: BLE001
                return self.format_error(error="Calculation Error", reason=str(exc), context=f"m = {m} GeV")
            rel = os.path.join(self.output_dir, f"llp_{PARENT_CHANNEL}_m{m:.4f}.jsonl")
            path = self._path(rel)
            n, wsum = 0, 0.0
            with open(path, "w") as fh:
                for z, pt2, w in cells:
                    pz, pt = z * beam.P, math.sqrt(max(pt2, 0.0))
                    e = math.sqrt(pz * pz + pt2 + m * m)
                    theta = math.atan2(pt, pz)
                    phi0 = rng.uniform(0.0, 2 * math.pi)
                    for k in range(self.n_phi):
                        phi = phi0 + 2 * math.pi * k / self.n_phi
                        wk = w / self.n_phi
                        fh.write(json.dumps({
                            "schema": SCHEMA_VERSION, "event_id": n,
                            "E": e, "px": pt * math.cos(phi), "py": pt * math.sin(phi), "pz": pz,
                            "vx": 0.0, "vy": 0.0, "vz": 0.0, "theta_lab": theta,
                            "parent_channel": PARENT_CHANNEL, "production_mode": PRODUCTION_MODE,
                            "event_weight_g2_stripped": wk,
                        }, separators=(",", ":")) + "\n")
                        n += 1
                        wsum += wk
            ffabs2 = calc.form_factor_abs2()
            rows.append({
                "mass_gev": m, "path": rel, "n_samples": n,
                "sum_weights": wsum,
                "n_per_interaction": wsum * self.coupling ** 2,
                "proton_coupling_at_0": calc.pc["charge"],
                "form_factor_abs2_at_m2": None if math.isnan(ffabs2) else ffabs2,
                "coupling_abs2_at_m2": calc.coupling_abs2,
                "sigma_pp_s_mb": calc.sigma_s,
            })
            files.append(rel)
            if n == 0:
                warnings.append(f"m = {m} GeV: no cell passes the cuts and validity conditions (empty file)")

        sources = {
            "splitting": {
                "blumlein_brunner": "Blumlein and Brunner, arXiv:1311.3870, eq. MAT1 (and MAT5 for the rate per interaction); "
                                    "used with a timelike form factor and pT < 1 GeV as in arXiv:2108.05900 Sec. 'Versions of the WW approximation'",
                "quasi_real": "Foroughi-Abari and Ritz, arXiv:2108.05900, eqs. SplitVectorMain, FFoffshell, FormFactor, diffSplit",
            }[self.splitting],
            "cross_section": {
                "bb2014": "arXiv:1311.3870, parametrisation below eq. MAT3 (PDG 2010)",
                "far2022_nsd": "arXiv:2108.05900, sigma_NSD(s) = 1.76 + 19.8 (s/GeV^2)^0.057 mb",
                "far2022_total": "arXiv:2108.05900, sigma_tot(s) parametrisation (as written)",
            }[self.cross_section or br.DEFAULT_CROSS_SECTION[self.splitting]],
            "validity": "arXiv:2108.05900 eqs. KinConditions, kin2 ('at most 20%'); arXiv:1311.3870 eq. Eq:approx",
            "proton_coupling": "isovector/isoscalar split of F_1^p (arXiv:0910.5589 eq. 5); "
                               "baryonic case as arXiv:1609.01770",
            "form_factor_record": ff.id,
            "proton_mass": "PDG 2026, pdgapi S016M (2022 CODATA)",
            "alpha": f"e = {vw.E_CHARGE} (alpha(0)) from tools/hadrons/vector_widths.py",
        }
        manifest = {
            "schema": MANIFEST_SCHEMA_VERSION,
            "production_mode": PRODUCTION_MODE,
            "weight_convention": WEIGHT_CONVENTION,
            "weight_definition": "event_weight_g2_stripped = d^2N/(dz dpT^2) dz dpT^2 / n_phi at coupling = 1, "
                                 "per primary interaction; N_sig(g) = N_int * g^2 * BR_vis * sum_i w_i * P_dec,i(g) * acc_i",
            "model": self.model, "coupling": self.coupling, "quark_couplings_per_unit_coupling": gq,
            "beam": {"energy_gev": beam.E, "mode": beam.mode, "s_gev2": beam.s(),
                     "frame": "lab" if beam.mode == "fixed_target" else "centre of mass"},
            "splitting": self.splitting,
            "cross_section": self.cross_section or br.DEFAULT_CROSS_SECTION[self.splitting],
            "cuts": {"pt_max_gev": pt_max if pt_max is not None else
                     (br.PT_MAX_BB_GEV if self.splitting == "blumlein_brunner" else 10.0),
                     "theta_min_rad": self.theta_min_rad, "theta_max_rad": theta_max,
                     "z_min": self.z_min, "z_max": self.z_max,
                     "validity_fraction": self.validity_fraction},
            "lambda_p_gev": self.lambda_p_gev if self.splitting == "quasi_real" else None,
            "grid": {"n_z": self.n_z, "n_pt": self.n_pt, "n_phi": self.n_phi, "seed": self.seed},
            "form_factor_record": ff.id,
            "masses": rows,
            "sources": sources,
            "warnings": warnings,
        }
        man_rel = os.path.join(self.output_dir, "brem_manifest.json")
        with open(self._path(man_rel), "w") as fh:
            json.dump(manifest, fh, indent=1)
        result: Dict[str, Any] = {
            "status": "ok", "production_mode": PRODUCTION_MODE,
            "form_factor_record": ff.id, "splitting": manifest["splitting"],
            "cross_section": manifest["cross_section"], "beam": manifest["beam"],
            "weight_convention": WEIGHT_CONVENTION,
            "masses": rows, "manifest_path": man_rel, "sources": sources,
            "next": "feed the files to DecayInVolumeVsCoupling (events_paths) with n_int = N_POT "
                    "(fixed target) or sigma_inel * L (collider) and g_grid in units of `coupling`",
        }
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result, indent=1)
