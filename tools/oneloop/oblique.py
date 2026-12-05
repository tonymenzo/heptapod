"""
# oblique.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
ObliqueParameters: Peskin-Takeuchi S, T, U of new fields added to the SM
(a WriteFeynArtsModel / LagrangianToFeynRules model with load_sm), in closed form.

The four transverse self-energies Pi_WW, Pi_ZZ, Pi_gamma-gamma, Pi_Z-gamma
with only the model's own fields in the loop (loop_particles="new"), each
as Package-X's Taylor series in p^2 about 0 -- Pi(0) and Pi'(0) exactly; a
reduction at p^2 = pp followed by pp -> 0 would divide by zero. With the
self-energy normalisation of ProjectFormFactors (M^2 -> M^2 + Pi_T(M^2)),
[PS] Peskin & Schroeder eq. (21.153):
  alpha S = 4 s^2 c^2 [Pi'_ZZ(0) - (c^2 - s^2)/(s c) Pi'_Zg(0) - Pi'_gg(0)]
  alpha T = Pi_WW(0)/MW^2 - Pi_ZZ(0)/MZ^2
  alpha U = 4 s^2 [Pi'_WW(0) - c^2 Pi'_ZZ(0) - 2 s c Pi'_Zg(0) - s^2 Pi'_gg(0)]
with s, c = sw, cw and alpha = e^2/(4 pi), MZ = MW/cw.
"""

import json
import os
from typing import Dict, Optional

import sympy as sp

from orchestral.tools.base.field_utils import RuntimeField

from . import loopfunctions as L
from .oneloop_tools import _OneLoopBase, OneLoopAmplitude, ProjectFormFactors
from .pvexpr import Delta, PVExpr, from_mathematica, text

_SELF_ENERGIES = {"WW": ("W+", "W+"), "ZZ": ("Z", "Z"), "gg": ("a", "a"), "Zg": ("Z", "a")}


class ObliqueParameters(_OneLoopBase):
    """
    The Peskin-Takeuchi oblique parameters S, T, U of the new fields of a
    model added to the SM (WriteFeynArtsModel with load_sm=true, or
    LagrangianToFeynRules gauge 'sm'), in closed form: Pi_WW, Pi_ZZ, Pi_gg, Pi_Zg
    with only the model's own fields in the loop, each as a Taylor series in
    p^2 (Package-X) giving Pi(0) and Pi'(0), combined as in Peskin &
    Schroeder (21.153); alpha = e^2/(4 pi), s = sw, c = cw, MZ = MW/cw.

    Output: {"status", "S", "T", "U" (each {"sympy", "latex", "uv_pole"}),
    "self_energies": {"WW": {"Pi0", "dPi0"}, ...}, "file"}. A nonzero
    uv_pole means the new sector does not decouple as assumed (e.g. it
    mixes with the SM Higgs); the finite part is then scheme dependent.
    """

    model: str = RuntimeField(description="WriteFeynArtsModel manifest of an SM add-on")
    packagex_path: Optional[str] = RuntimeField(default=None, description="Package-X OneLoop.m directory")
    name: str = RuntimeField(default="oblique", description="Name for the files")
    output_dir: str = RuntimeField(default="oneloop", description="Directory, relative to base_directory")

    def _run(self) -> str:
        from . import analytic
        from config_resolve import resolve_path
        err = self._check_name(self.name)
        if err:
            return err
        px = self.packagex_path or resolve_path("packagex_path")
        workdir = self._abs(self.output_dir)
        os.makedirs(workdir, exist_ok=True)
        pp = sp.Symbol("pp")
        pis: Dict[str, Dict[str, sp.Expr]] = {}
        for key, (a, b) in _SELF_ENERGIES.items():
            raw = OneLoopAmplitude(
                base_directory=self.base_directory, wolframscript_path=self.wolframscript_path,
                model=self.model, process=f"{a} > {b}", invariants={"p1.p1": "pp"},
                loop_particles="new", name=f"{self.name}_{key}", output_dir=self.output_dir)._run()
            try:
                amp = json.loads(raw)
            except json.JSONDecodeError:
                return self.format_error(error="Self-Energy Failed", reason=f"Pi_{key}: {raw}")
            raw = ProjectFormFactors(
                base_directory=self.base_directory, wolframscript_path=self.wolframscript_path,
                amplitude=amp["files"]["pvexpr"], preset="vector_self_energy",
                params={"p": "p1", "mu": "mu", "nu": "nu"}, name=f"{self.name}_{key}_proj")._run()
            try:
                ff = json.loads(raw)
            except json.JSONDecodeError:
                return self.format_error(error="Projection Failed", reason=f"Pi_{key}: {raw}")
            pv = PVExpr.read(ff["form_factors"]["piT"]["file"])
            try:
                cf = analytic.run(pv, px, workdir, f"{self.name}_{key}_series",
                                  series={"variable": "pp", "point": 0, "order": 1},
                                  wolframscript=self.wolframscript_path)
            except Exception as exc:                     # Package-X's own message
                return self.format_error(error="Package-X Error", reason=f"Pi_{key}: {exc}")
            ser = sp.expand(from_mathematica(cf.closed))
            pis[key] = {"Pi0": ser.subs(pp, 0), "dPi0": sp.diff(ser, pp).subs(pp, 0)}
        e, s, c, mw = sp.symbols("e sw cw MW")
        alpha = e ** 2 / (4 * sp.pi)
        mz = mw / c
        Pi = {k: v["Pi0"] for k, v in pis.items()}
        dPi = {k: v["dPi0"] for k, v in pis.items()}
        out = {
            "S": 4 * s ** 2 * c ** 2 / alpha * (dPi["ZZ"] - (c ** 2 - s ** 2) / (s * c) * dPi["Zg"] - dPi["gg"]),
            "T": (Pi["WW"] / mw ** 2 - Pi["ZZ"] / mz ** 2) / alpha,
            "U": 4 * s ** 2 / alpha * (dPi["WW"] - c ** 2 * dPi["ZZ"] - 2 * s * c * dPi["Zg"] - s ** 2 * dPi["gg"]),
        }
        res: Dict[str, object] = {"status": "ok", "conventions": "Peskin & Schroeder (21.153); alpha = "
                                  "e^2/(4 pi), s = sw, c = cw, MZ = MW/cw; MS-bar finite parts at mu^2 = mu2"}
        for k, v in out.items():
            v = sp.simplify(v)
            res[k] = {"sympy": text(v.subs(Delta, 0)), "latex": L.latex(v.subs(Delta, 0)),
                      "uv_pole": text(sp.simplify(sp.expand(v).coeff(Delta, 1)))}
        res["self_energies"] = {k: {kk: text(vv) for kk, vv in v.items()} for k, v in pis.items()}
        path = os.path.join(workdir, f"{self.name}.json")
        with open(path, "w") as fh:
            json.dump(res, fh, indent=2)
        res["file"] = path
        return json.dumps(res, indent=2)
