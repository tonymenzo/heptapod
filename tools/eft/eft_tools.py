"""
# eft_tools.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tools for Wilson-coefficient bookkeeping in WCxf, through ``wilson``:
read, write, translate, RG-run and match WCxf sets, and convert between
WCxf and SMEFTsim U35 ({m_W, m_Z, G_F}) parameter cards.
"""

import json
import os
from typing import Any, Dict, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from wilson import wcxf

from . import smeftsim
from . import wcxf_io

SCHEMA_VERSION = "eft-wcxf-1.0"

SOURCES = {
    "wcxf": "arXiv:1712.05298 (WCxf format)",
    "wilson": "arXiv:1804.05033 (wilson: running and matching)",
}
SMEFTSIM_SOURCES = {
    "paper": "I. Brivio, SMEFTsim 3.0, arXiv:2012.11343: eq. (1.10) "
             "normalisation, eq. (3.1) flavour basis, eq. (3.5) CKM, "
             "eqs. (3.16)-(3.21) and Tables 10-15 the U35 flavour structures, "
             "Tables 16, 17, 20 the parameter names, Sec. 8.1 the card blocks",
    "ufo": f"{smeftsim.MODEL} v{smeftsim.SMEFTSIM_VERSION} "
           f"(github.com/SMEFTsim/SMEFTsim @ {smeftsim.SMEFTSIM_COMMIT[:7]}): "
           "restrict_SMlimit_massless.dat block layout and SM defaults, "
           "FeynRules_source/SMEFTsim_d6_lagrangian.fr U35 Lagrangian",
}


def _cj(v) -> Any:
    return wcxf_io.to_json_value(v)


class _EFTTool(BaseTool):
    """Shared helpers (not registered as a tool)."""

    base_directory: str = StateField(default=".", description="Base sandbox directory")

    def _setup(self):
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.isdir(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _inside(self, rel: str) -> Optional[str]:
        base = os.path.realpath(self.base_directory)
        full = os.path.realpath(os.path.join(base, rel or ""))
        return full if full == base or full.startswith(base + os.sep) else None

    def _existing(self, rel: str, what: str):
        """(path, None) or (None, error string)."""
        p = self._inside(rel)
        if p is None:
            return None, self.format_error(error="Access Denied",
                                           reason=f"{what} escapes base_directory", context=rel,
                                           suggestion="Use a path relative to base_directory")
        if not os.path.isfile(p):
            return None, self.format_error(error="File Not Found", reason=f"{what} does not exist",
                                           context=rel)
        return p, None

    def _output(self, rel: str, what: str):
        p = self._inside(rel)
        if p is None or p == os.path.realpath(self.base_directory):
            return None, self.format_error(error="Access Denied",
                                           reason=f"{what} escapes base_directory", context=rel,
                                           suggestion="Use a file path relative to base_directory")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p, None

    def _load(self, rel: str):
        """(WC, None) or (None, error string)."""
        p, err = self._existing(rel, "wcxf_path")
        if err:
            return None, err
        try:
            wc = wcxf_io.load(p)
        except Exception as exc:
            return None, self.format_error(error="Invalid WCxf", reason=f"cannot read {rel}: {exc}",
                                           suggestion="A WCxf file is JSON or YAML with eft, basis, "
                                                      "scale and values")
        problems = wcxf_io.validate(wc)
        if problems:
            return None, self.format_error(error="Invalid WCxf", reason="; ".join(problems),
                                           context=rel)
        return wc, None

    def _json_object(self, text: Optional[str], what: str):
        """(dict, None) or (None, error string); empty text is {}."""
        if not text:
            return {}, None
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError("not a JSON object")
            return obj, None
        except ValueError as exc:
            return None, self.format_error(error="Invalid Parameter", reason=f"{what}: {exc}",
                                           context=text[:200])

    def _sm(self, text: Optional[str]):
        obj, err = self._json_object(text, "sm_inputs")
        if err:
            return None, err
        try:
            return smeftsim.sm_inputs(obj), None
        except (ValueError, TypeError) as exc:
            return None, self.format_error(error="Invalid Parameter", reason=str(exc))

    @staticmethod
    def _dump(result: Dict[str, Any]) -> str:
        return json.dumps(result, indent=1, default=str)


# =========================================================================== #
class InspectWCxfTool(_EFTTool):
    """
    Read and validate a WCxf file (Wilson coefficient exchange format,
    arXiv:1712.05298), or list what this installation can do with one.

    With wcxf_path: the file's EFT, basis and scale, validation against the
    basis definition (every coefficient exists, real ones are real), the
    non-zero coefficients largest first, their count per sector, and the
    bases it can be translated to.
    Without wcxf_path: every EFT and basis wcxf knows (SMEFT Warsaw,
    Warsaw up, Warsaw mass, SMEFTsim_U35, SMEFTsim_general, ...; WET JMS,
    flavio, EOS, Bern, ...), the registered translators and matchers.

    Input:
        wcxf_path: optional, a .json/.yaml/.yml WCxf file relative to
            base_directory.
        max_listed: how many non-zero coefficients to list (default 50).

    Returns JSON: {"status": "ok", "schema", "valid", "eft", "basis",
    "scale_gev", "n_nonzero", "nonzero_by_sector", "coefficients",
    "translatable_to"} or {"status": "ok", "catalogue": {...}}.
    An invalid file is an error naming every unknown coefficient.
    """

    wcxf_path: Optional[str] = RuntimeField(
        default=None, description="WCxf file relative to base_directory; omit to list EFTs, bases, translators")
    max_listed: int = RuntimeField(default=50, description="Non-zero coefficients to list (default 50)")

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        if not self.wcxf_path:
            return self._dump({"status": "ok", "schema": SCHEMA_VERSION,
                               "catalogue": wcxf_io.catalogue(), "versions": wcxf_io.versions()})
        wc, err = self._load(self.wcxf_path)
        if err:
            return err
        targets = sorted(b for e, b in wcxf.Basis.instances
                         if e == wc.eft and b != wc.basis
                         and (wcxf_io.translation_path(wc.eft, wc.basis, b)
                              or (b == "SMEFTsim_U35" and wc.eft == "SMEFT")))
        out = {"status": "ok", "schema": SCHEMA_VERSION, "wcxf_path": self.wcxf_path,
               "valid": True}
        out.update(wcxf_io.summary(wc, int(self.max_listed or 50)))
        out["translatable_to"] = targets
        if wc.eft == "SMEFT":
            out["note"] = ("SMEFTsim_U35 as a target is a projection onto the U(3)^5-symmetric part; "
                           "TranslateWCxf reports what it drops")
        out["versions"] = wcxf_io.versions()
        return self._dump(out)


# =========================================================================== #
class WriteWCxfTool(_EFTTool):
    """
    Write a WCxf file from coefficient values, validating them against the
    basis first.

    Values use WCxf's own convention: L = sum_i C_i O_i over the basis's
    non-redundant operators, dimensionful (GeV^-2 for dimension 6 in the
    SMEFT Warsaw bases), complex ones as {"Re": x, "Im": y}. In the
    SMEFTsim_U35 basis the values are SMEFTsim card coefficients at
    LambdaSMEFT = 1 TeV. Names follow the basis file, e.g. Warsaw:
    "phiBox", "phil1_11", "ll_1221", "uphi_33"; SMEFTsim_U35: "cHl1", "cll1",
    "cuHRe". InspectWCxf without a path lists the bases.

    Input:
        eft: e.g. "SMEFT", "WET".
        basis: e.g. "Warsaw", "Warsaw up", "SMEFTsim_U35", "JMS", "flavio".
        scale_gev: renormalisation scale of the values, GeV.
        values: JSON object {name: number or {"Re","Im"}}.
        output_path: .json, .yaml or .yml, relative to base_directory.

    Returns JSON: {"status": "ok", "schema", "output_path", "eft", "basis",
    "scale_gev", "n_nonzero"}. Unknown names, or an imaginary part on a real
    coefficient, are an error and nothing is written.
    """

    eft: str = RuntimeField(description='EFT name, e.g. "SMEFT" or "WET"')
    basis: str = RuntimeField(description='Basis name, e.g. "Warsaw", "Warsaw up", "SMEFTsim_U35", "JMS"')
    scale_gev: float = RuntimeField(description="Scale of the values in GeV")
    values: str = RuntimeField(description='JSON object {name: value or {"Re": x, "Im": y}}')
    output_path: str = RuntimeField(description="Output .json/.yaml/.yml path relative to base_directory")

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        vals, err = self._json_object(self.values, "values")
        if err:
            return err
        try:
            wc = wcxf.WC(self.eft, self.basis, float(self.scale_gev), vals)
        except Exception as exc:
            return self.format_error(error="Invalid Parameter", reason=str(exc))
        problems = wcxf_io.validate(wc)
        if problems:
            return self.format_error(error="Invalid WCxf", reason="; ".join(problems),
                                     suggestion="InspectWCxf without a path lists the bases; "
                                                "names follow the basis definition")
        path, err = self._output(self.output_path, "output_path")
        if err:
            return err
        wcxf_io.dump(wc, path)
        return self._dump({"status": "ok", "schema": SCHEMA_VERSION, "output_path": self.output_path,
                           "eft": wc.eft, "basis": wc.basis, "scale_gev": float(wc.scale),
                           "n_nonzero": sum(1 for v in wc.dict.values() if complex(v) != 0),
                           "versions": wcxf_io.versions()})


# =========================================================================== #
class TranslateWCxfTool(_EFTTool):
    """
    Translate a WCxf file to another basis of the same EFT, through the
    translators wilson registers (e.g. SMEFT Warsaw <-> Warsaw up <->
    Warsaw mass, Higgs-Warsaw up, SMEFTsim_general; WET JMS <-> flavio <->
    EOS, Bern, FlavorKit, formflavor), chaining them when no direct one
    exists. The scale is unchanged; this is not RG running.

    Translating SMEFT to SMEFTsim_U35 is a projection onto the
    U(3)^5-symmetric part (SMEFTsim 3.0, arXiv:2012.11343 Sec. 3.2). The
    dropped part is reported as "projection.residual" in units of
    Lambda^-2 at Lambda = 1 TeV; coefficients that are invisible at the SM
    inputs (e.g. lepton-Yukawa-weighted ones with massless leptons) are
    listed as "undetermined".

    Input:
        wcxf_path: input WCxf file, relative to base_directory.
        to_basis: target basis name.
        output_path: output WCxf file, relative to base_directory.
        parameters: optional JSON object passed to the translators, e.g.
            wilson's CKM inputs {"Vus": .., "Vub": .., "Vcb": .., "gamma": ..}
            for Warsaw <-> Warsaw up, or SMEFTsim SM inputs {"ymt": ..}
            for SMEFTsim_U35.

    Returns JSON: {"status": "ok", "schema", "output_path", "path" (bases
    traversed), "from_basis", "to_basis", "scale_gev", "n_nonzero",
    "projection" (SMEFTsim_U35 only)}.
    """

    wcxf_path: str = RuntimeField(description="Input WCxf file relative to base_directory")
    to_basis: str = RuntimeField(description='Target basis, e.g. "Warsaw up", "SMEFTsim_U35", "flavio"')
    output_path: str = RuntimeField(description="Output WCxf file relative to base_directory")
    parameters: Optional[str] = RuntimeField(
        default=None, description='Optional JSON object of translator parameters, e.g. {"Vus": 0.2245}')

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        wc, err = self._load(self.wcxf_path)
        if err:
            return err
        params, err = self._json_object(self.parameters, "parameters")
        if err:
            return err
        try:
            out, path, proj = wcxf_io.translate(wc, self.to_basis, params or None)
        except ValueError as exc:
            return self.format_error(error="No Translation", reason=str(exc),
                                     suggestion="InspectWCxf without a path lists the translators")
        except Exception as exc:
            return self.format_error(error="Translation Failed", reason=f"{type(exc).__name__}: {exc}")
        dest, err = self._output(self.output_path, "output_path")
        if err:
            return err
        wcxf_io.dump(out, dest)
        result = {"status": "ok", "schema": SCHEMA_VERSION, "output_path": self.output_path,
                  "path": path, "from_basis": wc.basis, "to_basis": out.basis,
                  "scale_gev": float(out.scale),
                  "n_nonzero": sum(1 for v in out.dict.values() if complex(v) != 0),
                  "versions": wcxf_io.versions(), "sources": SOURCES}
        if proj is not None:
            result["projection"] = {k: proj[k] for k in ("residual", "undetermined", "degenerate")}
            result["sources"] = {**SOURCES, **SMEFTSIM_SOURCES}
        return self._dump(result)


# =========================================================================== #
class RunWCxfTool(_EFTTool):
    """
    RG-evolve a WCxf set between scales, and match the SMEFT onto the
    weak effective theory (WET) below the electroweak scale, with wilson
    (arXiv:1804.05033).

    SMEFT -> SMEFT runs the one-loop SMEFT RGEs (Jenkins, Manohar, Trott;
    Alonso et al., arXiv:1308.2627, 1310.4838, 1312.2014) in the Warsaw
    basis, e.g. from Lambda down to m_Z. SMEFT -> WET runs to the matching
    scale (91.1876 GeV), matches at tree level (Jenkins, Manohar, Stoffer,
    arXiv:1709.04486; wilson's default smeft_matching_order 0) and runs the
    WET (QCD and QED) to scale_out, crossing the b and c thresholds for
    WET-4 / WET-3. WET -> WET runs only. The input is first translated to
    the basis wilson runs in (Warsaw / JMS).

    Input:
        wcxf_path: input WCxf file, relative to base_directory.
        scale_out_gev: target scale, GeV.
        eft_out: "SMEFT", "WET", "WET-4", "WET-3" or "WET-2" (default:
            the input EFT).
        basis_out: optional target basis (default Warsaw for the SMEFT,
            JMS for the WET).
        output_path: output WCxf file, relative to base_directory.
        accuracy: "integrate" (default, numerical solution) or
            "leadinglog" (first-order log, faster, approximate).
        qcd_order, qed_order: wilson's WET running orders (default 1, 1).

    Check "wilson.warnings": wilson's WET QED running is numerically
    unstable for the four-quark dF=0 sector (a defective anomalous-dimension
    matrix is diagonalised), which can inflate those coefficients by many
    orders of magnitude; the tool flags any output larger than 1e3 x the
    input, and qed_order=0 avoids that path.

    Returns JSON: {"status": "ok", "schema", "output_path", "scale_in_gev",
    "scale_out_gev", "eft_in", "eft_out", "basis_out", "n_nonzero",
    "largest" (top 20 coefficients), "wilson": {options, bases traversed}}.
    """

    wcxf_path: str = RuntimeField(description="Input WCxf file relative to base_directory")
    scale_out_gev: float = RuntimeField(description="Target scale in GeV")
    output_path: str = RuntimeField(description="Output WCxf file relative to base_directory")
    eft_out: Optional[str] = RuntimeField(
        default=None, description='"SMEFT", "WET", "WET-4", "WET-3" or "WET-2"; default the input EFT')
    basis_out: Optional[str] = RuntimeField(default=None, description="Optional output basis")
    accuracy: str = RuntimeField(default="integrate", description='"integrate" (default) or "leadinglog"')
    qcd_order: Optional[int] = RuntimeField(default=None, description="wilson qcd_order (default 1)")
    qed_order: Optional[int] = RuntimeField(
        default=None, description="wilson qed_order (default 1; 0 turns off WET QED running)")

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        if self.accuracy not in ("integrate", "leadinglog"):
            return self.format_error(error="Invalid Parameter",
                                     reason='accuracy must be "integrate" or "leadinglog"')
        if not self.scale_out_gev or self.scale_out_gev <= 0:
            return self.format_error(error="Invalid Parameter", reason="scale_out_gev must be positive")
        wc, err = self._load(self.wcxf_path)
        if err:
            return err
        eft_out = self.eft_out or wc.eft
        try:
            out, info = wcxf_io.run(wc, float(self.scale_out_gev), eft_out, self.basis_out,
                                    accuracy=self.accuracy, qcd_order=self.qcd_order,
                                    qed_order=self.qed_order)
        except Exception as exc:
            return self.format_error(
                error="Running Failed", reason=f"{type(exc).__name__}: {exc}",
                suggestion="The SMEFT runs only above the matching scale (91.1876 GeV); "
                           "use eft_out='WET' (or WET-4/WET-3) below it")
        dest, err = self._output(self.output_path, "output_path")
        if err:
            return err
        wcxf_io.dump(out, dest)
        s = wcxf_io.summary(out, 20)
        return self._dump({
            "status": "ok", "schema": SCHEMA_VERSION, "output_path": self.output_path,
            "scale_in_gev": float(wc.scale), "scale_out_gev": float(out.scale),
            "eft_in": wc.eft, "basis_in": wc.basis, "eft_out": out.eft, "basis_out": out.basis,
            "n_nonzero": s["n_nonzero"], "largest": s["coefficients"],
            "warnings": info["warnings"],
            "wilson": info, "versions": wcxf_io.versions(), "sources": SOURCES,
        })


# =========================================================================== #
def _card_parameters(p: Dict[str, float]) -> Dict[str, float]:
    """Translator parameters consistent with a card: its CKM (for
    Warsaw <-> Warsaw up) and its SM inputs (for SMEFTsim_U35)."""
    return {**smeftsim.wilson_ckm_parameters(p), **p}


class WCxfToSMEFTsimCardTool(_EFTTool):
    """
    Write a MadGraph param_card for the SMEFTsim U35 model in the
    {m_W, m_Z, G_F} input scheme (SMEFTsim_U35_MwScheme_UFO, SMEFTsim 3.0,
    arXiv:2012.11343) from a SMEFT WCxf set.

    Normalisation (arXiv:2012.11343 eq. (1.10)): L_6 = (1/Lambda^2) sum c_a Q_a
    with Lambda = LambdaSMEFT (block SMEFTcutoff) and c_a the dimensionless
    card values. A WCxf Warsaw coefficient C (GeV^-2) maps to
    c_a = C Lambda^2 / X_a, with X_a the U(3)^5 flavour structure of
    eqs. (3.16)-(3.21) (delta's for currents, Yukawa matrices
    Y = sqrt(2) ym / vhat for the chirality-flipping operators, where
    vhat = (sqrt(2) G_F)^-1/2 and ym is block YUKAWA). Lambda is not read
    from the WCxf file: give it explicitly.

    The input may be in any SMEFT basis wcxf can translate to Warsaw up,
    including SMEFTsim_U35. Only its U(3)^5-symmetric part has a card; the
    rest is reported as "residual" (expected after RG running, which breaks
    U(3)^5). Coefficients with no effect at the SM inputs are listed as
    "undetermined" (with the default massless restriction: the lepton-Yukawa
    weighted ones), and cquqd1/cquqd11 (and the 8 pair), which fill the same
    entry when only the b and t Yukawas are non-zero, as "degenerate": the
    unprimed one takes the sum. The WCxf scale is recorded in the card
    header; SMEFTsim does not run.

    SM inputs default to restrict_SMlimit_massless.dat of the UFO (v3.0.2):
    MW 80.387, Gf 1.166379e-5, aS 0.1179, MZ 91.1876, MH 125.09, MT = ymt =
    172.76, MB = ymb = 4.18, all other fermion masses 0, CKM = 1.

    Input:
        wcxf_path: SMEFT WCxf file, relative to base_directory.
        lambda_gev: LambdaSMEFT in GeV (required; SMEFTsim's default is 1000).
        output_path: param_card path, relative to base_directory.
        sm_inputs: optional JSON object overriding SM inputs by UFO name,
            e.g. {"MT": 172.5, "ymt": 172.5, "MH": 125.25}.

    Returns JSON: {"status": "ok", "schema", "output_path", "lambda_gev",
    "wcxf": {eft, basis, scale_gev}, "coefficients" (non-zero card values),
    "residual", "undetermined", "degenerate", "warnings", "sources"}.
    """

    wcxf_path: str = RuntimeField(description="SMEFT WCxf file relative to base_directory")
    lambda_gev: float = RuntimeField(description="LambdaSMEFT in GeV, e.g. 1000")
    output_path: str = RuntimeField(description="Output param_card path relative to base_directory")
    sm_inputs: Optional[str] = RuntimeField(
        default=None, description='Optional JSON object of SM input overrides by UFO name, e.g. {"MT": 172.5}')

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        if not self.lambda_gev or self.lambda_gev <= 0:
            return self.format_error(error="Invalid Parameter", reason="lambda_gev must be positive",
                                     suggestion="SMEFTsim's default is LambdaSMEFT = 1000 GeV")
        wc, err = self._load(self.wcxf_path)
        if err:
            return err
        if wc.eft != "SMEFT":
            return self.format_error(error="Invalid Input", reason=f"EFT is {wc.eft}, not SMEFT")
        p, err = self._sm(self.sm_inputs)
        if err:
            return err
        params = _card_parameters(p)
        try:
            up, path, _ = wcxf_io.translate(wc, "Warsaw up", params)
        except ValueError as exc:
            return self.format_error(error="No Translation", reason=str(exc))
        res = smeftsim.warsaw_up_to_card(up.dict, float(self.lambda_gev), p)
        coeffs = res["coefficients"]
        warnings = smeftsim.ckm_warnings(coeffs, p)
        if res["residual"]["relative"] > 1e-6:
            warnings.append(f"the input is not U(3)^5 symmetric: {res['residual']['relative']:.3g} "
                            "of its norm has no SMEFTsim U35 card and is dropped (see residual)")
        dest, err = self._output(self.output_path, "output_path")
        if err:
            return err
        header = [f"from WCxf {self.wcxf_path}: {wc.eft}/{wc.basis} at scale {float(wc.scale)} GeV",
                  f"translated {' -> '.join(path)}, projected onto U(3)^5 (dropped relative "
                  f"norm {res['residual']['relative']:.3g})",
                  "written by HEPTAPOD WCxfToSMEFTsimCard"]
        smeftsim.write_card(dest, coeffs, float(self.lambda_gev), p, header)
        return self._dump({
            "status": "ok", "schema": SCHEMA_VERSION, "output_path": self.output_path,
            "model": smeftsim.MODEL, "lambda_gev": float(self.lambda_gev),
            "wcxf": {"eft": wc.eft, "basis": wc.basis, "scale_gev": float(wc.scale),
                     "translated": path},
            "coefficients": {k: v for k, v in coeffs.items() if v},
            "residual": res["residual"], "undetermined": res["undetermined"],
            "degenerate": res["degenerate"], "warnings": warnings,
            "sm_inputs": p, "versions": wcxf_io.versions(),
            "sources": {**SOURCES, **SMEFTSIM_SOURCES},
        })


# =========================================================================== #
class SMEFTsimCardToWCxfTool(_EFTTool):
    """
    Read a SMEFTsim U35 {m_W, m_Z, G_F} param_card (SMEFTsim_U35_MwScheme_UFO,
    arXiv:2012.11343) and write the equivalent WCxf set.

    Each Warsaw coefficient is C = c_a X_a / Lambda^2 (GeV^-2), with
    Lambda = LambdaSMEFT from block SMEFTcutoff, c_a the card values (blocks
    SMEFT, SMEFTcpv) and X_a the U(3)^5 flavour structure of
    arXiv:2012.11343 eqs. (3.16)-(3.21) evaluated with the card's own YUKAWA
    (Y = sqrt(2) ym / vhat, vhat from Gf) and CKMBLOCK. The card carries no
    renormalisation scale: give the scale at which the values are meant.

    Input:
        card_path: param_card, relative to base_directory.
        scale_gev: scale assigned to the WCxf values, GeV (required).
        output_path: WCxf file to write (.json/.yaml/.yml).
        basis_out: "Warsaw up" (default, SMEFTsim's own flavour basis),
            "Warsaw", "SMEFTsim_U35" (card values at Lambda = 1 TeV) or any
            SMEFT basis reachable by translation.

    Returns JSON: {"status": "ok", "schema", "output_path", "lambda_gev",
    "scale_gev", "basis", "card_coefficients" (non-zero), "n_nonzero",
    "largest", "missing_sm" (inputs absent from the card, defaults used),
    "warnings", "sources"}. An alphaScheme card, or a non-U35 SMEFTsim card,
    is an error.
    """

    card_path: str = RuntimeField(description="SMEFTsim U35 MwScheme param_card relative to base_directory")
    scale_gev: float = RuntimeField(description="Scale in GeV assigned to the WCxf values")
    output_path: str = RuntimeField(description="Output WCxf file relative to base_directory")
    basis_out: str = RuntimeField(default="Warsaw up",
                                  description='"Warsaw up" (default), "Warsaw", "SMEFTsim_U35", ...')

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        if not self.scale_gev or self.scale_gev <= 0:
            return self.format_error(error="Invalid Parameter", reason="scale_gev must be positive",
                                     suggestion="The card has no scale; state the one its values refer to")
        path, err = self._existing(self.card_path, "card_path")
        if err:
            return err
        try:
            card = smeftsim.read_card(path)
        except (OSError, ValueError) as exc:
            return self.format_error(error="Invalid Card", reason=str(exc), context=self.card_path)
        p = card["sm"]
        coeffs = card["coefficients"]
        lam = card["lambda_gev"]
        try:
            up = smeftsim.card_to_warsaw_up(coeffs, lam, p)
            wc = wcxf.WC("SMEFT", "Warsaw up", float(self.scale_gev), wcxf.WC.dict2values(up))
            out, tpath, proj = wcxf_io.translate(wc, self.basis_out, _card_parameters(p))
        except ValueError as exc:
            return self.format_error(error="Conversion Failed", reason=str(exc))
        dest, err = self._output(self.output_path, "output_path")
        if err:
            return err
        wcxf_io.dump(out, dest)
        s = wcxf_io.summary(out, 20)
        warnings = smeftsim.ckm_warnings(coeffs, p)
        if card["missing_sm"]:
            warnings.append(f"SM inputs absent from the card, restriction defaults used: {card['missing_sm']}")
        res = {
            "status": "ok", "schema": SCHEMA_VERSION, "output_path": self.output_path,
            "model": smeftsim.MODEL, "lambda_gev": lam, "scale_gev": float(self.scale_gev),
            "basis": out.basis, "translated": tpath,
            "card_coefficients": {k: v for k, v in coeffs.items() if v},
            "n_nonzero": s["n_nonzero"], "largest": s["coefficients"],
            "missing_sm": card["missing_sm"], "warnings": warnings,
            "versions": wcxf_io.versions(), "sources": {**SOURCES, **SMEFTSIM_SOURCES},
        }
        if proj is not None:
            res["projection"] = {k: proj[k] for k in ("residual", "undetermined", "degenerate")}
        return self._dump(res)


# =========================================================================== #
class CompareSMEFTsimCardWCxfTool(_EFTTool):
    """
    Check that a SMEFTsim U35 {m_W, m_Z, G_F} param_card and a SMEFT WCxf set
    describe the same Wilson coefficients.

    Both are brought to WCxf Warsaw up and compared entry by entry, in card
    units (C * Lambda^2, Lambda = the card's LambdaSMEFT): an entry agrees
    when |a - b| <= atol + rtol * max(|a|, |b|). The card's YUKAWA and
    CKMBLOCK fix the Yukawa-weighted structures (arXiv:2012.11343
    eqs. (3.18)-(3.21)) and the Warsaw <-> Warsaw up rotation. Per card
    parameter, the WCxf set's U(3)^5 projection is listed next to the card
    value, so a disagreement names the parameter as well as the entries.
    Scales are not compared: SMEFTsim does not run, and the WCxf scale is
    reported for the caller to judge.

    Input:
        card_path: param_card, relative to base_directory.
        wcxf_path: SMEFT WCxf file, relative to base_directory.
        rtol: relative tolerance (default 1e-6).
        atol: absolute tolerance in card units (default 1e-9).

    Returns JSON: {"status": "ok", "schema", "agree", "lambda_gev",
    "wcxf_scale_gev", "n_compared", "mismatches": [{"wcxf", "card",
    "wcxf_value"}], "parameters": [{"name", "card", "wcxf_projection",
    "agree"}] (non-zero in either), "wcxf_non_u35_residual",
    "undetermined", "degenerate"}.
    """

    card_path: str = RuntimeField(description="SMEFTsim U35 MwScheme param_card relative to base_directory")
    wcxf_path: str = RuntimeField(description="SMEFT WCxf file relative to base_directory")
    rtol: float = RuntimeField(default=1e-6, description="Relative tolerance (default 1e-6)")
    atol: float = RuntimeField(default=1e-9, description="Absolute tolerance in card units (default 1e-9)")

    def _run(self) -> str:
        try:
            self._setup()
        except ValueError as exc:
            return self.format_error(error="Setup Error", reason=str(exc))
        path, err = self._existing(self.card_path, "card_path")
        if err:
            return err
        try:
            card = smeftsim.read_card(path)
        except (OSError, ValueError) as exc:
            return self.format_error(error="Invalid Card", reason=str(exc), context=self.card_path)
        wc, err = self._load(self.wcxf_path)
        if err:
            return err
        if wc.eft != "SMEFT":
            return self.format_error(error="Invalid Input", reason=f"EFT is {wc.eft}, not SMEFT")
        p, lam = card["sm"], card["lambda_gev"]
        try:
            up, tpath, _ = wcxf_io.translate(wc, "Warsaw up", _card_parameters(p))
        except ValueError as exc:
            return self.format_error(error="No Translation", reason=str(exc))
        from_card = smeftsim.card_to_warsaw_up(card["coefficients"], lam, p)
        from_wcxf = {k: complex(v) for k, v in up.dict.items() if complex(v) != 0}
        lam2 = lam * lam
        rtol, atol = float(self.rtol), float(self.atol)
        mismatches = []
        keys = sorted(set(from_card) | set(from_wcxf))
        for k in keys:
            a = from_card.get(k, 0) * lam2
            b = from_wcxf.get(k, 0) * lam2
            if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
                mismatches.append({"wcxf": k, "card": _cj(a), "wcxf_value": _cj(b)})
        proj = smeftsim.warsaw_up_to_card(from_wcxf, lam, p)
        params = []
        for name in smeftsim.U35_PARAMS:
            a = float(card["coefficients"].get(name, 0.0))
            b = float(proj["coefficients"].get(name, 0.0))
            if a or b:
                params.append({"name": name, "card": a, "wcxf_projection": b,
                               "agree": abs(a - b) <= atol + rtol * max(abs(a), abs(b))})
        return self._dump({
            "status": "ok", "schema": SCHEMA_VERSION, "agree": not mismatches,
            "card_path": self.card_path, "wcxf_path": self.wcxf_path,
            "lambda_gev": lam, "wcxf_scale_gev": float(wc.scale), "wcxf_basis": wc.basis,
            "translated": tpath, "n_compared": len(keys), "rtol": rtol, "atol": atol,
            "mismatches": mismatches[:50], "n_mismatches": len(mismatches),
            "parameters": params,
            "wcxf_non_u35_residual": proj["residual"],
            "undetermined": proj["undetermined"], "degenerate": proj["degenerate"],
            "units": "card units, C * LambdaSMEFT^2",
            "versions": wcxf_io.versions(), "sources": {**SOURCES, **SMEFTSIM_SOURCES},
        })
