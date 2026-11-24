# Traces with gamma-5

## Key identities

$$\text{Tr}[\gamma^5] = 0$$

$$\text{Tr}[\gamma^\mu \gamma^\nu \gamma^5] = 0$$

$$\text{Tr}[\gamma^\mu \gamma^\nu \gamma^\rho \gamma^\sigma \gamma^5] = -4i\,\varepsilon^{\mu\nu\rho\sigma}$$

with $\gamma^5 = i\gamma^0\gamma^1\gamma^2\gamma^3$ and $\varepsilon^{0123} = +1$ ($\varepsilon_{0123} = -1$), the convention heptapod uses throughout.

## With slashed momenta

$$\text{Tr}[\not{a}\not{b}\gamma^5] = 0$$

$$\text{Tr}[\not{a}\not{b}\not{c}\not{d}\gamma^5] = -4i\,\varepsilon^{\mu\nu\rho\sigma} a_\mu b_\nu c_\rho d_\sigma$$

## Properties of gamma-5

- $(\gamma^5)^2 = 1$
- $\{\gamma^5, \gamma^\mu\} = 0$ (anticommutes with all gamma matrices)
- $\gamma^5 = i\gamma^0\gamma^1\gamma^2\gamma^3$

## FeynCalc code

```mathematica
<< FeynCalc`
$LeviCivitaSign = -1;  (* FeynCalc's default: eps^{0123} = +1 *)

(* Trace with gamma5 - vanishes for less than 4 gammas *)
DiracTrace[GSD[a] . GSD[b] . GA[5]] // DiracSimplify
(* Result: 0 *)

(* Trace of 4 gammas with gamma5, in four dimensions: in the default NDR scheme *)
(* the same trace with GSD is left unevaluated *)
DiracTrace[GS[a] . GS[b] . GS[c] . GS[d] . GA[5]] // DiracSimplify
(* Result: -4 I Eps[Momentum[a], Momentum[b], Momentum[c], Momentum[d]] *)

(* V-A structure common in electroweak: Tr[(gV - gA gamma5) gamma^mu (p-slash + m1) gamma^nu (q-slash - m2)] *)
DiracTrace[(gV - gA GA[5]) . GA[mu] . (GS[p] + m1) . GA[nu] . (GS[q] - m2)] // DiracSimplify
(* Result: 4 gV (FV[p,mu] FV[q,nu] + FV[p,nu] FV[q,mu] - MT[mu,nu] (SP[p,q] + m1 m2)) *)
(*         - 4 I gA Eps[LorentzIndex[mu], LorentzIndex[nu], Momentum[p], Momentum[q]] *)
```

## Useful combined traces for V-A vertices

For $Z \to f\bar{f}$ type calculations with vertex $ig\gamma^\mu(g_V - g_A\gamma^5)$:

$$\text{Tr}[(g_V - g_A\gamma^5)\gamma^\mu(\not{p_1}+m)\gamma^\nu(\not{p_2}-m)]$$

This decomposes as follows:

- The pure V part ($g_V^2$ trace) gives the standard vector coupling result.
- The pure A part ($g_A^2$ trace) gives the same form as the vector result, because $(\gamma^5)^2 = 1$.
- The V x A cross term is proportional to the Levi-Civita tensor and vanishes when contracted with a symmetric polarization sum.

## Pitfalls

- gamma-5 is intrinsically 4-dimensional. In D-dimensional regularization, use FeynCalc's `GA[5]` (always 4D). FeynCalc's default scheme is NDR, in which a trace of `GA[5]` with D-dimensional matrices (`GAD`, `GSD`) is left unevaluated: write such traces with `GA`, `GS`, or set a scheme with `FCSetDiracGammaScheme` (e.g. `"BMHV"`).
- Never use `GAD[5]` -- it does not exist. gamma-5 is always `GA[5]`.
- The Levi-Civita tensor in FeynCalc is `Eps[LorentzIndex[mu], LorentzIndex[nu], LorentzIndex[rho], LorentzIndex[sigma]]`.
- Sign conventions for the Levi-Civita tensor vary. Here $\varepsilon^{0123} = +1$: FeynCalc with `$LeviCivitaSign = -1` (its default; heptapod's scripts set it explicitly), Peskin–Schroeder, Denner. FeynRules' `Eps` and the UFO's `Epsilon` (ALOHA, MadGraph) have $\varepsilon^{0123} = -1$, where the trace above is $+4i\,\varepsilon^{\mu\nu\rho\sigma}$. Products of two $\varepsilon$ are the same in both; a term linear in $\varepsilon$ changes sign.

## Links

- trace_identities.basic_traces
- feynman_rules.vertices_vector
- feyncalc_reference.spinors_and_traces
