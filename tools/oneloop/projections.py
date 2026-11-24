"""
# projections.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Form-factor projections of a saved one-loop amplitude ({amps, M, tree},
written by OneLoopAmplitude), as Wolfram Language programs.

  scalar_to_two_photons  M^{mu nu} = A (k1.k2 g^{mu nu} - k2^mu k1^nu) + (terms with
      k1^mu or k2^nu, which physical polarisations kill). A by the
      D-dimensional projector P_{mu nu} = [g - (k1_nu k2_mu + k2_nu k1_mu)/k1.k2]/((D-2) k1.k2):
      P.T = 1, and P annihilates k1^mu X^nu and Y^mu k2^nu for k1^2 = k2^2 = 0.
      A CP-odd coupling adds A5 eps^{mu nu rho sigma} k1_rho k2_sigma, projected
      by the eps tensor itself (four-dimensional; NDR's gamma5). Traces of
      gamma5 with four matrices, which NDR leaves alone, are taken in four
      dimensions after the projection -- right for a UV-finite coefficient
      (the count is reported; a pole in such a form factor means BMHV).
  dipole  f_in(p1) -> f_out(p2) V(q), q = p1 - p2 outgoing, polarisation amputated:
      M^mu = ubar(p2) [ i sigma^{mu nu} q_nu (sigma_L P_L + sigma_R P_R) + gamma^mu (...)
      + q^mu (...) ] u(p1) (x the colour factor T^a_(out,in) or delta_(out,in),
      stripped). Gordon (Lavoura, hep-ph/0302221, eqs. 1-6): i sigma^{mu nu} q_nu P_L,R
      = (p1+p2)^mu P_L,R - gamma^mu (...), so with M's (p1+p2)^mu ubar (alpha + beta
      gamma5) u, sigma_L = alpha - beta and sigma_R = alpha + beta, at any masses.
      Diagonal (f_out = f_in, mass m): the tree's T of ubar gamma^mu u normalises
      Gamma = T [gamma^mu F1 + i sigma^{mu nu} q'_nu F2/(2m)] (q' = p2 - p1), so
      F2(0) = -2 m alpha/T = -m (sigma_L + sigma_R)/T, F2g5 = -2 m beta/T (F3 of
      Gamma = T [... + i sigma q'/(2m) (F2 + F3 gamma5)]), and the EDM (H = -d sigma.E)
      d = -i e Q F2g5/(2m), which in FeynRules' D = d - i e Q A (T = e Q) is
      d = i beta = i (sigma_R - sigma_L)/2. An effective L = c_R fbar_out sigma^{mu nu}
      P_R f_in F_{mu nu} + c_L (P_L) gives sigma_R,L = -2 c_R,L.
  fermion_vector_vertex  f_in(p1) -> f_out(p2) V(q), q = p1 - p2, on-shell
      fermions (p1^2 = m1^2, p2^2 = m2^2), any q^2, polarisation amputated.
      On shell six Dirac structures span the vertex; the basis is
      M^mu = ubar(p2) [gamma^mu (F_L P_L + F_R P_R) + i sigma^{mu nu} q_nu
      (sigma_L P_L + sigma_R P_R) + q^mu (S_L P_L + S_R P_R)] u(p1), colour
      stripped as for dipole. With M's (p1+p2)^mu ubar (alpha + beta gamma5) u,
      gamma^mu ubar (c_V + c_A gamma5) u and q^mu ubar (s + t gamma5) u, the
      Gordon identities (i sigma q = (p1+p2)^mu - (m1 + m2) gamma^mu and
      i sigma q gamma5 = (p1+p2)^mu gamma5 + (m1 - m2) gamma^mu gamma5 between
      the spinors) give sigma_L,R = alpha -+ beta, F_V = c_V + alpha (m1 + m2),
      F_A = c_A - beta (m1 - m2), F_L,R = F_V -+ F_A and S_L,R = s -+ t.
      For f_in = f_out the anapole (q^2 gamma^mu - q^mu qslash) gamma5 is
      F_A gamma^mu gamma5 + F_P q^mu gamma5 with F_P = 2 m F_A/q^2, and a
      photon's Ward identity q_mu Gamma^mu = e Q [Sigma(p1) - Sigma(p2)] fixes
      S_L,R by F_L,R.
  fermion_scalar_vertex  f_in(p1) -> f_out(p2) S, on-shell fermions, any
      q^2 = (p1 - p2)^2: M = ubar(p2) (G_L P_L + G_R P_R) u(p1) (colour stripped
      as for dipole), the whole on-shell vertex (between the two spinors every
      Dirac structure without an open index reduces to 1 and gamma5). With M's
      ubar (alpha + beta gamma5) u, G_L,R = alpha -+ beta; scalar and pseudoscalar
      parts G_S = (G_L + G_R)/2, G_P = (G_R - G_L)/2 of G_S + G_P gamma5.
  vector_vector_vector_vertex  V1(p1, alpha) -> V2(p2, beta) V3(q, mu), q = p1 - p2, with
      V1, V2 on shell (p1^2 = M1^2, p2^2 = M2^2, their polarisations transverse, so p1^alpha
      and p2^beta drop out) and V3 at any q^2; K = p1 + p2:
        M = g^{alpha beta} (F1 K + F1q q)^mu + p2^alpha p1^beta (F2 K + F2q q)^mu
          + F3 (q^alpha g^{beta mu} - q^beta g^{alpha mu}) + F4 (q^alpha g^{beta mu} + q^beta g^{alpha mu})
          + F5 eps^{alpha beta mu K} + F6 eps^{alpha beta mu q} + (F7 K + F7q q)^mu eps^{alpha beta q K},
      ten structures: complete for two transverse vectors and a third with all four
      polarisations. The even part is read off monomial by monomial in D dimensions; the
      epsilon part (traces with gamma5, four dimensions) is projected with the polarisation
      sums of V1, V2 and the metric for V3, and what it leaves over is printed (odd_left).
  vector_self_energy  Pi^{mu nu} = Pi_T g^{mu nu} + B p^mu p^nu: Pi_T and
      Pi_L = Pi_T + p^2 B.
  fermion_self_energy  the amputated f -> f amplitude, a Dirac matrix:
      Sigma(p) = pslash (Sigma_L P_L + Sigma_R P_R) + Sigma^S_L P_L + Sigma^S_R P_R,
      by traces in D dimensions: Sigma_L = tr(Sigma pslash P_R)/(2 p^2),
      Sigma_R = tr(Sigma pslash P_L)/(2 p^2), Sigma^S_L,R = tr(Sigma P_L,R)/2
      (tr 1 = 4; the traces have at most two gammas besides gamma5).
  scalar_self_energy  the S -> S amplitude itself, Sigma(p^2).
  four_fermion  M = sum_k c_k S_k in four dimensions (Dirac chains
      simplified, dummy indices canonical), for structures S_k written as
      products of the amplitude's own spinor chains (OneLoopAmplitude lists
      them); the remainder is reported. Chains of three or more gamma
      matrices are not Chisholm-reduced: they land in the remainder.
"""

import re
from typing import Dict

from .amplitude import PREAMBLE, STRUCTURES, AmplitudeError, _scalar_products

PRESETS = ("scalar_to_two_photons", "dipole", "fermion_vector_vertex", "fermion_scalar_vertex",
           "scalar_scalar_vector_vertex", "vector_vector_vector_vertex", "vector_self_energy", "fermion_self_energy", "scalar_self_energy", "four_fermion")

_SAFE = re.compile(r"^[\w+\-*/ ()^.]+$")


def _head(saved: str, invariants: Dict[str, str]) -> str:
    return PREAMBLE + STRUCTURES + _scalar_products(invariants) + f'''
heptapodSaved = Get["{saved}"];
{{heptapodAmps, heptapodR, heptapodTreeSaved}} = heptapodSaved[[1 ;; 3]];
(* each diagram's reduced amplitude, when OneLoopAmplitude saved it (older files: none) *)
heptapodDiagrams = If[Length[heptapodSaved] >= 4, heptapodSaved[[4]], {{}}];
heptapodR = heptapodClean[FCI[heptapodR]];
'''


def build_project_script(saved: str, invariants: Dict[str, str], preset: str,
                         params: Dict[str, object], per_diagram: bool = False) -> str:
    """The projection program. per_diagram: the same projection of each
    diagram on its own (tags suffixed _d1, _d2, ...), instead of the sum --
    not separately gauge invariant, but what tells a missing diagram."""
    if preset not in PRESETS:
        raise AmplitudeError(f"preset must be one of {', '.join(PRESETS)}")
    for k, v in params.items():
        if k not in ("structures",) and not k.startswith("_") and not _SAFE.match(str(v)):
            raise AmplitudeError(f"parameter {k}: {v!r} is not a name or a momentum sum")
    need = {"scalar_to_two_photons": ("k1", "k2", "mu", "nu"), "dipole": ("p1", "p2", "mu"),
            "fermion_vector_vertex": ("p1", "p2", "mu", "m1", "m2"), "fermion_scalar_vertex": ("p1", "p2"),
            "scalar_scalar_vector_vertex": ("p1", "p2", "mu"),
            "vector_vector_vector_vertex": ("p1", "p2", "alpha", "beta", "mu", "M1", "M2"),
            "vector_self_energy": ("p", "mu", "nu"), "fermion_self_energy": ("p",),
            "scalar_self_energy": (), "four_fermion": ("structures",)}[preset]
    missing = [x for x in need if x not in params]
    if missing:
        raise AmplitudeError(f"preset {preset} needs params {', '.join(need)}; missing {', '.join(missing)}")
    if preset == "scalar_to_two_photons":
        k1, k2, mu, nu = (params[x] for x in need)
        body = f'''
heptapodK2 = {k2};
heptapodProj = (MTD[{mu}, {nu}] - (FVD[{k1}, {nu}] FVD[heptapodK2, {mu}] + FVD[heptapodK2, {nu}] FVD[{k1}, {mu}])/SPD[{k1}, heptapodK2])/((D - 2) SPD[{k1}, heptapodK2]);
(* NDR leaves a trace with gamma5 and >= 4 other matrices unevaluated in the
   amplitude; contracted with the projector it shrinks to one FeynCalc evaluates. *)
heptapodTrace[x_] := Module[{{y = Contract[x] /. DiracTrace[t_] :> DiracTrace[DiracSimplify[t], DiracTraceEvaluate -> True]}},
  (* what NDR still refuses -- gamma5 and four matrices -- in four dimensions,
     right when its coefficient is UV finite; counted and reported *)
  heptapodG5in4 += Count[y, DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]], Infinity];
  y /. DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]] :> DiracTrace[ChangeDimension[t, 4], DiracTraceEvaluate -> True]];
heptapodG5in4 = 0;
heptapodFf = heptapodTrace[FCI[heptapodProj] heptapodR] // Contract // EpsEvaluate // ExpandScalarProduct // Expand;
If[!FreeQ[heptapodFf, LorentzIndex], Print["STATUS: open indices left"]; Exit[1]];
heptapodEmit[heptapodFf, "A"];
(* the CP-odd part, A5 eps^(mu nu rho sigma) k1_rho k2_sigma, by the eps tensor itself *)
heptapodEps = FCI[LC[{mu}, {nu}][{k1}, heptapodK2]];
heptapodN = Contract[heptapodEps heptapodEps] // EpsEvaluate // ExpandScalarProduct // Expand // Simplify;
heptapodFf5 = heptapodTrace[heptapodEps heptapodR] // Contract // EpsEvaluate // Contract // ExpandScalarProduct // Expand;
If[!FreeQ[heptapodFf5, LorentzIndex], Print["STATUS: open indices left"]; Exit[1]];
heptapodEmit[Expand[heptapodFf5/heptapodN], "A5"];
Print["NUMERICAL_RESULT[gamma5_traces_in_4d]: ", heptapodG5in4];
'''
    elif preset == "scalar_scalar_vector_vertex":
        p1, p2, mu = (params[x] for x in need)
        for k, v in (("p1", p1), ("p2", p2)):
            if not re.fullmatch(r"\w+", str(v)):
                raise AmplitudeError(f"{k}: {v!r} must be a momentum of the amplitude (one the last outgoing "
                                     "momentum is not eliminated into): the incoming and the outgoing scalar's")
        body = f'''
(* closed fermion loops: their traces, gamma5 with four other matrices in four
   dimensions (counted, as for scalar_to_two_photons) *)
heptapodG5in4 = 0;
heptapodR = Module[{{y = Contract[heptapodR] /. DiracTrace[t_] :> DiracTrace[DiracSimplify[t], DiracTraceEvaluate -> True]}},
  heptapodG5in4 += Count[y, DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]], Infinity];
  y /. DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]] :> DiracTrace[ChangeDimension[t, 4], DiracTraceEvaluate -> True]] //
  Contract // EpsEvaluate // ExpandScalarProduct // Expand;
Print["NUMERICAL_RESULT[gamma5_traces_in_4d]: ", heptapodG5in4];
If[!FreeQ[heptapodR, DiracGamma | Spinor | DiracTrace], Print["STATUS: unexpected Dirac structure: the legs are scalars"]; Exit[1]];
If[!FreeQ[heptapodR, SUNIndex | SUNFIndex], Print["STATUS: coloured legs: this preset takes colourless scalars"]; Exit[1]];
(* a p1^mu + b p2^mu is every vector a scalar-scalar-vector vertex has, at any
   virtualities: F (p1 + p2)^mu + Fq q^mu, q = p1 - p2 *)
heptapodSsv[x_] := Module[{{y = Expand[ExpandScalarProduct[x] /. {{
     Pair[LorentzIndex[{mu}, ___], Momentum[{p1}, ___]] -> hP1, Pair[LorentzIndex[{mu}, ___], Momentum[{p2}, ___]] -> hP2}}], a, b}},
  a = Coefficient[y, hP1]; b = Coefficient[y, hP2];
  If[Expand[y - a hP1 - b hP2] =!= 0 || !FreeQ[{{a, b}}, LorentzIndex | hP1 | hP2], $Failed, {{(a + b)/2, (a - b)/2}}]];
heptapodFF = heptapodSsv[heptapodR];
If[heptapodFF === $Failed, Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[heptapodR], InputForm]];
  Print["STATUS: structures outside the basis (p1 + p2)^mu, q^mu"]; Exit[1]];
heptapodEmit[heptapodFF[[1]], "F"];
heptapodEmit[heptapodFF[[2]], "Fq"];
heptapodTreeFF = heptapodSsv[heptapodClean[FCI[heptapodTreeSaved]]];
If[heptapodTreeFF =!= $Failed, Print["SYMBOLIC_RESULT[tree]: ", ToString[FCE[heptapodTreeFF[[1]]], InputForm]]];
'''
    elif preset == "vector_vector_vector_vertex":
        p1, p2, a, b, m, M1, M2 = (params[x] for x in ("p1", "p2", "alpha", "beta", "mu", "M1", "M2"))
        # the tree keeps the momentum the loop amplitude eliminated by conservation
        g = params.get("_gone") or {}
        gone = "{}"
        if g and re.fullmatch(r"\w+", str(g.get("name", ""))) and re.fullmatch(r"[\w+\- ]+", str(g.get("as", ""))):
            rhs = re.sub(r"\b([A-Za-z]\w*)\b", r"Momentum[\1, hd]", str(g["as"]))
            gone = f"{{Momentum[{g['name']}, hd___] :> ({rhs})}}"
        for k, v in (("p1", p1), ("p2", p2)):
            if not re.fullmatch(r"\w+", str(v)):
                raise AmplitudeError(f"{k}: {v!r} must be a momentum of the amplitude (one the last outgoing "
                                     "momentum is not eliminated into): the incoming and the outgoing vector's")
        body = f'''
(* closed loops: their traces, gamma5 with four other matrices in four dimensions (counted) *)
heptapodG5in4 = 0;
heptapodR = Module[{{y = Contract[heptapodR] /. DiracTrace[t_] :> DiracTrace[DiracSimplify[t], DiracTraceEvaluate -> True]}},
  heptapodG5in4 += Count[y, DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]], Infinity];
  y /. DiracTrace[t_] /; !FreeQ[t, DiracGamma[5]] :> DiracTrace[ChangeDimension[t, 4], DiracTraceEvaluate -> True]] //
  Contract // EpsEvaluate // ExpandScalarProduct // Expand;
Print["NUMERICAL_RESULT[gamma5_traces_in_4d]: ", heptapodG5in4];
If[!FreeQ[heptapodR, DiracGamma | Spinor | DiracTrace], Print["STATUS: unexpected Dirac structure: the legs are vectors"]; Exit[1]];
If[!FreeQ[heptapodR, SUNIndex | SUNFIndex], Print["STATUS: coloured legs: this preset takes colourless vectors"]; Exit[1]];
heptapodLI[i_] := LorentzIndex[i, ___];
heptapodEven = Select[heptapodR + hZero, FreeQ[#, Eps] &] /. hZero -> 0;
heptapodOdd = Expand[heptapodR - heptapodEven];
(* the even part, monomial by monomial; epsilon1.p1 = 0 and epsilon2*.p2 = 0 drop p1^alpha, p2^beta *)
heptapodMono[x_] := Expand[x /. {{
   Pair[LorentzIndex[{a}, ___], Momentum[{p1}, ___]] -> 0, Pair[LorentzIndex[{b}, ___], Momentum[{p2}, ___]] -> 0}} /. {{
   Pair[LorentzIndex[{a}, ___], LorentzIndex[{b}, ___]] -> hGab, Pair[LorentzIndex[{a}, ___], LorentzIndex[{m}, ___]] -> hGam,
   Pair[LorentzIndex[{b}, ___], LorentzIndex[{m}, ___]] -> hGbm,
   Pair[LorentzIndex[{a}, ___], Momentum[{p2}, ___]] -> hA2, Pair[LorentzIndex[{b}, ___], Momentum[{p1}, ___]] -> hB1,
   Pair[LorentzIndex[{m}, ___], Momentum[{p1}, ___]] -> hM1, Pair[LorentzIndex[{m}, ___], Momentum[{p2}, ___]] -> hM2}}];
heptapodE = heptapodMono[heptapodEven];
heptapodC[s_] := Coefficient[heptapodE, s];
heptapodA = {{heptapodC[hGab hM1], heptapodC[hGab hM2], heptapodC[hGam hB1], heptapodC[hGbm hA2],
   Coefficient[Coefficient[heptapodE, hA2 hB1], hM1], Coefficient[Coefficient[heptapodE, hA2 hB1], hM2]}};
heptapodLeft = Expand[heptapodE - heptapodA[[1]] hGab hM1 - heptapodA[[2]] hGab hM2 - heptapodA[[3]] hGam hB1
   - heptapodA[[4]] hGbm hA2 - heptapodA[[5]] hA2 hB1 hM1 - heptapodA[[6]] hA2 hB1 hM2];
If[heptapodLeft =!= 0 || !FreeQ[heptapodA, LorentzIndex | hGab | hGam | hGbm | hA2 | hB1 | hM1 | hM2],
  Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[heptapodLeft], InputForm]];
  Print["STATUS: even structures outside the basis"]; Exit[1]];
(* K = p1 + p2, q = p1 - p2: g^{{alpha beta}} (F1 K + F1q q)^mu + p2^alpha p1^beta (F2 K + F2q q)^mu
   + F3 (q^alpha g^{{beta mu}} - q^beta g^{{alpha mu}}) + F4 (q^alpha g^{{beta mu}} + q^beta g^{{alpha mu}}) *)
heptapodEmit[(heptapodA[[1]] + heptapodA[[2]])/2, "F1"];
heptapodEmit[(heptapodA[[1]] - heptapodA[[2]])/2, "F1q"];
heptapodEmit[(heptapodA[[5]] + heptapodA[[6]])/2, "F2"];
heptapodEmit[(heptapodA[[5]] - heptapodA[[6]])/2, "F2q"];
heptapodEmit[-(heptapodA[[3]] + heptapodA[[4]])/2, "F3"];
heptapodEmit[(heptapodA[[3]] - heptapodA[[4]])/2, "F4"];
(* the odd part, four dimensions: projected on F5 eps^{{alpha beta mu K}}, F6 eps^{{alpha beta mu q}},
   F7 K^mu eps^{{alpha beta q K}}, F7q q^mu eps^{{alpha beta q K}} with the polarisation sums of the two
   on-shell vectors and the metric for the third *)
heptapodLI4[x_] := LorentzIndex[x];
heptapodEK[x_, y_, z_] := Eps[heptapodLI4[x], heptapodLI4[y], heptapodLI4[z], Momentum[{p1}]] + Eps[heptapodLI4[x], heptapodLI4[y], heptapodLI4[z], Momentum[{p2}]];
heptapodEQ[x_, y_, z_] := Eps[heptapodLI4[x], heptapodLI4[y], heptapodLI4[z], Momentum[{p1}]] - Eps[heptapodLI4[x], heptapodLI4[y], heptapodLI4[z], Momentum[{p2}]];
heptapodEQK[x_, y_] := 2 Eps[heptapodLI4[x], heptapodLI4[y], Momentum[{p1}], Momentum[{p2}]];
heptapodBasis[x_, y_, z_] := {{heptapodEK[x, y, z], heptapodEQ[x, y, z],
   (Pair[heptapodLI4[z], Momentum[{p1}]] + Pair[heptapodLI4[z], Momentum[{p2}]]) heptapodEQK[x, y],
   (Pair[heptapodLI4[z], Momentum[{p1}]] - Pair[heptapodLI4[z], Momentum[{p2}]]) heptapodEQK[x, y]}};
heptapodPol[x_, y_, p_, mm_] := -Pair[LorentzIndex[x], LorentzIndex[y]] + Pair[LorentzIndex[x], Momentum[p]] Pair[LorentzIndex[y], Momentum[p]]/(mm)^2;
heptapodP = heptapodPol[{a}, hpA, {p1}, {M1}] heptapodPol[{b}, hpB, {p2}, {M2}] Pair[LorentzIndex[{m}], LorentzIndex[hpM]];
heptapodS[x_] := Expand[ExpandScalarProduct[Contract[EpsEvaluate[Expand[x]]]]];
heptapodTB = heptapodBasis[hpA, hpB, hpM];
heptapodGram = Table[heptapodS[ChangeDimension[heptapodBasis[{a}, {b}, {m}][[i]] heptapodP heptapodTB[[j]], 4]], {{i, 4}}, {{j, 4}}];
heptapodRhs = Table[heptapodS[ChangeDimension[heptapodOdd heptapodP heptapodTB[[j]], 4]], {{j, 4}}];
If[!FreeQ[{{heptapodGram, heptapodRhs}}, LorentzIndex | Eps], Print["STATUS: open indices left in the odd projection"]; Exit[1]];
heptapodOddC = If[heptapodOdd === 0, {{0, 0, 0, 0}}, LinearSolve[Simplify[heptapodGram], heptapodRhs]];
heptapodOddLeft = heptapodS[ChangeDimension[(heptapodOdd - heptapodOddC . heptapodBasis[{a}, {b}, {m}]) heptapodP *
   (heptapodOdd - heptapodOddC . heptapodBasis[{a}, {b}, {m}] /. {{LorentzIndex[{a}, ___] -> LorentzIndex[hpA],
     LorentzIndex[{b}, ___] -> LorentzIndex[hpB], LorentzIndex[{m}, ___] -> LorentzIndex[hpM]}}), 4]];
Print["SYMBOLIC_RESULT[odd_left]: ", ToString[FCE[Simplify[heptapodOddLeft]], InputForm]];
heptapodEmit[heptapodOddC[[1]], "F5"];
heptapodEmit[heptapodOddC[[2]], "F6"];
heptapodEmit[heptapodOddC[[3]], "F7"];
heptapodEmit[heptapodOddC[[4]], "F7q"];
heptapodTreeE = heptapodMono[heptapodClean[FCI[heptapodTreeSaved]] /. {gone} // Contract // ExpandScalarProduct // Expand];
Print["SYMBOLIC_RESULT[tree]: ", ToString[FCE[{{(Coefficient[heptapodTreeE, hGab hM1] + Coefficient[heptapodTreeE, hGab hM2])/2,
   -(Coefficient[heptapodTreeE, hGam hB1] + Coefficient[heptapodTreeE, hGbm hA2])/2}}], InputForm]];
'''
    elif preset == "vector_self_energy":
        p, mu, nu = (params[x] for x in need)
        body = f'''
heptapodRr = Expand[heptapodR];
heptapodG = Coefficient[heptapodRr, Pair[LorentzIndex[{mu}, D], LorentzIndex[{nu}, D]]];
heptapodB = Coefficient[heptapodRr, Pair[LorentzIndex[{mu}, D], Momentum[{p}, D]] Pair[LorentzIndex[{nu}, D], Momentum[{p}, D]]];
If[!FreeQ[{{heptapodG, heptapodB}}, LorentzIndex], Print["STATUS: unexpected tensor structure"]; Exit[1]];
heptapodEmit[heptapodG, "piT"];
heptapodEmit[heptapodG + SPD[{p}, {p}] heptapodB, "piL"];
'''
    elif preset == "fermion_self_energy":
        p = params["p"]
        body = f'''
If[!FreeQ[heptapodR, Spinor], Print["STATUS: the amplitude has external spinors: compute it with amputate_spinors"]; Exit[1]];
heptapodTr[x_] := Expand[DiracTrace[x, DiracTraceEvaluate -> True] // DiracSimplify // ExpandScalarProduct];
heptapodSE = DiracSimplify[heptapodR];
heptapodEmit[heptapodTr[heptapodSE . GSD[{p}] . GA[6]]/(2 SPD[{p}, {p}]), "SigmaL"];
heptapodEmit[heptapodTr[heptapodSE . GSD[{p}] . GA[7]]/(2 SPD[{p}, {p}]), "SigmaR"];
heptapodEmit[heptapodTr[heptapodSE . GA[7]]/2, "SigmaSL"];
heptapodEmit[heptapodTr[heptapodSE . GA[6]]/2, "SigmaSR"];
'''
    elif preset == "scalar_self_energy":
        body = '''
If[!FreeQ[heptapodR, DiracGamma | Spinor | LorentzIndex], Print["STATUS: unexpected tensor structure"]; Exit[1]];
heptapodEmit[Expand[heptapodR], "Sigma"];
'''
    elif preset == "fermion_scalar_vertex":
        p1, p2 = params["p1"], params["p2"]
        sp2, sp1 = f"Spinor[Momentum[{p2}, ___], ___]", f"Spinor[Momentum[{p1}, ___], ___]"
        cin, cout = int(params.get("_col_in", 1)), int(params.get("_col_out", 2))
        body = f'''
heptapodChains[x_] := Expand[x /. {{
   Dot[{sp2}, {sp1}] -> hSS, Dot[{sp2}, DiracGamma[5], {sp1}] -> hSP,
   Dot[{sp2}, DiracGamma[6], {sp1}] -> (hSS + hSP)/2, Dot[{sp2}, DiracGamma[7], {sp1}] -> (hSS - hSP)/2}}];
(* the colour of the fermion line, delta_(out,in) or T^a_(out,in), stripped and said which *)
heptapodColOut = SUNFIndex[Col{cout}]; heptapodColIn = SUNFIndex[Col{cin}];
heptapodColour[x_] := Expand[x /. {{SUNTF[{{_}}, heptapodColOut, heptapodColIn] -> hCT,
   SUNFDelta[heptapodColOut, heptapodColIn] -> hCD, SUNFDelta[heptapodColIn, heptapodColOut] -> hCD}}];
heptapodStrip[x_] := Module[{{y = heptapodColour[x], c}},
  c = Select[{{hCT, hCD}}, !FreeQ[y, #] &];
  Which[c === {{}}, {{y, "none"}}, Length[c] == 1 && FreeQ[Expand[y - Coefficient[y, First[c]] First[c]], SUNIndex | SUNFIndex],
    {{Coefficient[y, First[c]], If[First[c] === hCT, "T^a_(out,in)", "delta_(out,in)"]}}, True, {{$Failed, "mixed"}}]];
{{heptapodLoop, heptapodColL}} = heptapodStrip[heptapodChains[DiracSimplify[heptapodR]]];
{{heptapodTree, heptapodColT}} = heptapodStrip[heptapodChains[DiracSimplify[heptapodClean[FCI[heptapodTreeSaved]]]]];
If[heptapodLoop === $Failed || heptapodTree === $Failed || !FreeQ[{{heptapodLoop, heptapodTree}}, SUNIndex | SUNFIndex],
  Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[{{heptapodLoop, heptapodTree}}], InputForm]];
  Print["STATUS: unrecognised colour structure"]; Exit[1]];
(* ubar (alpha + beta gamma5) u is all there is between two on-shell spinors *)
heptapodRest = Expand[heptapodLoop - Coefficient[heptapodLoop, hSS] hSS - Coefficient[heptapodLoop, hSP] hSP];
If[heptapodRest =!= 0 || !FreeQ[{{heptapodLoop, heptapodTree}}, Spinor | LorentzIndex | DiracGamma],
  Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[{{heptapodRest, heptapodTree}}], InputForm]];
  Print["STATUS: structures outside ubar u and ubar gamma5 u"]; Exit[1]];
Print["SYMBOLIC_RESULT[colour]: ", heptapodColL];
heptapodEmit[Coefficient[heptapodLoop, hSS] - Coefficient[heptapodLoop, hSP], "GL"];
heptapodEmit[Coefficient[heptapodLoop, hSS] + Coefficient[heptapodLoop, hSP], "GR"];
heptapodTreeG = {{Coefficient[heptapodTree, hSS] - Coefficient[heptapodTree, hSP],
   Coefficient[heptapodTree, hSS] + Coefficient[heptapodTree, hSP]}};
Print["SYMBOLIC_RESULT[tree]: ", ToString[FCE[heptapodTreeG], InputForm]];
'''
    elif preset in ("dipole", "fermion_vector_vertex"):
        p1, p2, mu = (params[x] for x in ("p1", "p2", "mu"))
        m = params.get("mass")
        # The tree's f f gamma coefficient normalises F2 (F2 = a for a photon
        # coupling with the fermion's charge). A neutral fermion has none:
        # tree_coupling then gives T explicitly, the coefficient of
        # ubar gamma^mu u in the tree amplitude M (= -i x vertex), e.g. "e Q".
        tree_T = (f"({params['tree_coupling']})" if params.get("tree_coupling") is not None
                  else "Coefficient[heptapodTree, hV]")
        sp2, sp1 = f"Spinor[Momentum[{p2}, ___], ___]", f"Spinor[Momentum[{p1}, ___], ___]"
        gmu = f"DiracGamma[LorentzIndex[{mu}, ___], ___]"
        cin, cout = int(params.get("_col_in", 1)), int(params.get("_col_out", 2))
        body = f'''
heptapodChains[x_] := Expand[x /. {{
   Dot[{sp2}, {sp1}] -> hSS, Dot[{sp2}, DiracGamma[5], {sp1}] -> hSP,
   Dot[{sp2}, DiracGamma[6], {sp1}] -> (hSS + hSP)/2, Dot[{sp2}, DiracGamma[7], {sp1}] -> (hSS - hSP)/2,
   Dot[{sp2}, {gmu}, {sp1}] -> hV, Dot[{sp2}, {gmu}, DiracGamma[5], {sp1}] -> hVA,
   Dot[{sp2}, {gmu}, DiracGamma[6], {sp1}] -> (hV + hVA)/2, Dot[{sp2}, {gmu}, DiracGamma[7], {sp1}] -> (hV - hVA)/2,
   Pair[LorentzIndex[{mu}, ___], Momentum[{p1}, ___]] -> hP1, Pair[LorentzIndex[{mu}, ___], Momentum[{p2}, ___]] -> hP2}}];
(* the colour of the fermion line: T^a_(out,in) for a gluon, delta_(out,in) for a
   photon on coloured fermions; stripped, and said which *)
heptapodColOut = SUNFIndex[Col{cout}]; heptapodColIn = SUNFIndex[Col{cin}];
heptapodColour[x_] := Expand[x /. {{SUNTF[{{_}}, heptapodColOut, heptapodColIn] -> hCT,
   SUNFDelta[heptapodColOut, heptapodColIn] -> hCD, SUNFDelta[heptapodColIn, heptapodColOut] -> hCD}}];
heptapodStrip[x_] := Module[{{y = heptapodColour[x], c}},
  c = Select[{{hCT, hCD}}, !FreeQ[y, #] &];
  Which[c === {{}}, {{y, "none"}}, Length[c] == 1 && FreeQ[Expand[y - Coefficient[y, First[c]] First[c]], SUNIndex | SUNFIndex],
    {{Coefficient[y, First[c]], If[First[c] === hCT, "T^a_(out,in)", "delta_(out,in)"]}}, True, {{$Failed, "mixed"}}]];
{{heptapodLoop, heptapodColL}} = heptapodStrip[heptapodChains[DiracSimplify[heptapodR]]];
{{heptapodTree, heptapodColT}} = heptapodStrip[heptapodChains[DiracSimplify[heptapodClean[FCI[heptapodTreeSaved]]]]];
If[heptapodLoop === $Failed || heptapodTree === $Failed || !FreeQ[{{heptapodLoop, heptapodTree}}, SUNIndex | SUNFIndex],
  Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[{{heptapodLoop, heptapodTree}}], InputForm]];
  Print["STATUS: unrecognised colour structure"]; Exit[1]];
If[!FreeQ[{{heptapodLoop, heptapodTree}}, Spinor | LorentzIndex],
  Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[{{heptapodLoop, heptapodTree}}], InputForm]];
  Print["STATUS: unrecognised Dirac structures"]; Exit[1]];
Print["SYMBOLIC_RESULT[colour]: ", heptapodColL];
(* (p1 + p2)^mu ubar (alpha + beta gamma5) u: sigma_L,R = alpha -+ beta *)
heptapodCplus = (Coefficient[heptapodLoop, hSS hP1] + Coefficient[heptapodLoop, hSS hP2])/2;
heptapodDplus = (Coefficient[heptapodLoop, hSP hP1] + Coefficient[heptapodLoop, hSP hP2])/2;
heptapodEmit[heptapodCplus - heptapodDplus, "sigmaL"];
heptapodEmit[heptapodCplus + heptapodDplus, "sigmaR"];
'''
        if preset == "fermion_vector_vertex":
            m1, m2 = params["m1"], params["m2"]
            body += f'''
(* the rest of the basis: gamma^mu ubar (c_V + c_A gamma5) u and q^mu ubar (s + t gamma5) u;
   the six structures are all there is on shell *)
heptapodRest = Expand[heptapodLoop - Coefficient[heptapodLoop, hV] hV - Coefficient[heptapodLoop, hVA] hVA
   - Coefficient[heptapodLoop, hSS hP1] hSS hP1 - Coefficient[heptapodLoop, hSS hP2] hSS hP2
   - Coefficient[heptapodLoop, hSP hP1] hSP hP1 - Coefficient[heptapodLoop, hSP hP2] hSP hP2];
If[heptapodRest =!= 0, Print["SYMBOLIC_RESULT[left]: ", ToString[FCE[heptapodRest], InputForm]];
  Print["STATUS: structures outside the on-shell basis"]; Exit[1]];
heptapodFV = Coefficient[heptapodLoop, hV] + heptapodCplus (({m1}) + ({m2}));
heptapodFA = Coefficient[heptapodLoop, hVA] - heptapodDplus (({m1}) - ({m2}));
heptapodSq = (Coefficient[heptapodLoop, hSS hP1] - Coefficient[heptapodLoop, hSS hP2])/2;
heptapodTq = (Coefficient[heptapodLoop, hSP hP1] - Coefficient[heptapodLoop, hSP hP2])/2;
heptapodEmit[heptapodFV - heptapodFA, "FL"];
heptapodEmit[heptapodFV + heptapodFA, "FR"];
heptapodEmit[heptapodSq - heptapodTq, "SL"];
heptapodEmit[heptapodSq + heptapodTq, "SR"];
'''
        else:
            body += f'''heptapodT = {tree_T};
Print["SYMBOLIC_RESULT[tree]: ", ToString[FCE[heptapodT], InputForm]];
'''
        if preset == "dipole" and params.get("_diagonal", True):
            body += 'heptapodEmit[I heptapodDplus, "edm"];\n'
            if m is not None:
                body += f'''If[heptapodT === 0, Print["SYMBOLIC_RESULT[no_tree]: 1"],
  heptapodEmit[-2 ({m}) heptapodCplus/heptapodT, "F2"];
  heptapodEmit[-2 ({m}) heptapodDplus/heptapodT, "F2g5"]];
'''
    else:
        structs = params.get("structures")
        if not isinstance(structs, list) or not structs or not all(isinstance(x, str) for x in structs):
            raise AmplitudeError("four_fermion needs structures: a list of FeynCalc spinor-chain products")
        for st in structs:
            if re.search(r"[;:=\"]|\b(Get|Put|Run|Import|Export|Delete|Set|ToExpression)\b", st):
                raise AmplitudeError(f"structure {st!r}: products of spinor chains only")
        sl = ", ".join(f"FCI[{x}]" for x in structs)
        body = f'''
heptapodCanon[x_] := Expand[FCCanonicalizeDummyIndices[Expand[DiracSimplify[Contract[ChangeDimension[FCI[x], 4]]]],
   LorentzIndexNames -> Table[Symbol["heptapodI" <> ToString[j]], {{j, 9}}]]];
heptapodSplit[x_] := Module[{{assoc = <||>}},
  Do[With[{{fs = If[Head[heptapodT] === Times, List @@ heptapodT, {{heptapodT}}]}},
     With[{{heptapodSt = Times @@ Select[fs, heptapodIsStruct], c = Times @@ Select[fs, ! heptapodIsStruct[#] &]}},
       assoc[heptapodSt] = Lookup[assoc, heptapodSt, 0] + c]], {{heptapodT, If[Head[x] === Plus, List @@ x, {{x}}]}}];
  assoc];
heptapodBasis = heptapodCanon /@ {{{sl}}};
heptapodTarget = heptapodCanon[heptapodR];
heptapodSb = heptapodSplit /@ heptapodBasis; heptapodSt = heptapodSplit[heptapodTarget];
heptapodMons = Union[Keys[heptapodSt], Flatten[Keys /@ heptapodSb]];
heptapodCoeffs = Array[heptapodC, Length[heptapodBasis]];
heptapodEqs = Map[Lookup[heptapodSt, #, 0] - Sum[heptapodCoeffs[[heptapodK]] Lookup[heptapodSb[[heptapodK]], #, 0], {{heptapodK, Length[heptapodBasis]}}] &, heptapodMons];
heptapodSol = Quiet[Solve[Thread[heptapodEqs == 0], heptapodCoeffs]];
If[heptapodSol === {{}},
  heptapodInBasis = Select[heptapodMons, Or @@ Map[Function[heptapodB, KeyExistsQ[heptapodB, #]], heptapodSb] &];
  heptapodSol = Quiet[Solve[Thread[Map[Lookup[heptapodSt, #, 0] - Sum[heptapodCoeffs[[heptapodK]] Lookup[heptapodSb[[heptapodK]], #, 0], {{heptapodK, Length[heptapodBasis]}}] &,
     heptapodInBasis] == 0], heptapodCoeffs]];
  Print["SYMBOLIC_RESULT[basis]: incomplete"], Print["SYMBOLIC_RESULT[basis]: complete"]];
If[heptapodSol === {{}}, Print["STATUS: the structures are not independent, or do not match the amplitude's chains"]; Exit[1]];
heptapodRes = heptapodCoeffs /. First[heptapodSol] /. heptapodC[_] -> 0;
heptapodLeft = Expand[heptapodTarget - heptapodRes . heptapodBasis];
Do[heptapodEmit[heptapodRes[[heptapodK]], "C" <> ToString[heptapodK]], {{heptapodK, Length[heptapodRes]}}];
Print["SYMBOLIC_RESULT[remainder]: ", ToString[FCE[heptapodClean[Simplify[heptapodLeft]]], InputForm]];
'''
    if per_diagram:
        if preset == "four_fermion":
            raise AmplitudeError("per_diagram is for every preset but four_fermion")
        body = re.sub(r'heptapodEmit\[(.+?), "(\w+)"\]', r'heptapodEmit[\1, "\2" <> heptapodSfx]', body)
        body = ('heptapodNd = Length[heptapodDiagrams];\n'
                'Print["NUMERICAL_RESULT[ndiagrams]: ", heptapodNd];\n'
                'Do[heptapodR = heptapodClean[FCI[heptapodDiagrams[[heptapodDk]]]]; '
                'heptapodSfx = "_d" <> ToString[heptapodDk];\n' + body + '\n, {heptapodDk, heptapodNd}];\n')
    return _head(saved, invariants) + body + 'Print["STATUS: complete"];\n'
