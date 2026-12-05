# From UV poles to counterterms and beta functions

`OneLoopAmplitude` and `ProjectFormFactors` give each result's `uv_pole`:
the coefficient of Δ = 1/ε − γ_E + log 4π, in D = 4 − 2ε
(`conventions.md`). MS-bar counterterms are read off these poles. The
running then follows from the counterterms by a fixed formula. Two
factors of 2 are easy to lose in that last step; both are below.

## Counterterms

1. **Fields.** One self-energy per field. MS-bar δZ is the Δ coefficient
   that cancels the pole of the p̸ (fermion) or p² (scalar, transverse
   vector) structure. Fix the sign once, on a case you know, before
   trusting it: QED's vacuum polarisation gives δZ_A = −e²/(12π²) Δ
   (`vector_self_energy`, `derivative`).
2. **Vertex.** The vertex's pole over its tree vertex is δV (the tree
   coefficient comes from the same amplitude with `loops=0`, or from the
   Feynman rule). A pole that is not proportional to the tree vertex is a
   missing diagram or a new operator.
3. **Coupling.** δZ_g = δV − ½ Σ_legs δZ_leg, **every external leg
   counted once**. For φψ̄ψ that is ½(δZ_φ + 2 δZ_ψ). For φ⁴ it is
   ½(4 δZ_φ) = 2 δZ_φ.

## Running

Write δZ_x = a_x Δ, with a_x a polynomial in the couplings. With the bare
coupling x₀ = μ^{k_x ε} Z_x x (k = 1 for a gauge or Yukawa coupling,
k = 2 for a quartic):

    β_x = dx/d ln μ = x Σ_y k_y y ∂a_x/∂y

At one loop a_x is quadratic in cubic couplings, so **β_g = 2 a_g g** for
a gauge or Yukawa coupling g whose a_g is quadratic in g or y. β is
not a_g g: the factor 2 is the μ^ε of D = 4 − 2ε acting through the
couplings in a_g.

Before reporting a beta function, calibrate the chain on these:

| Theory | Pole | Result |
|---|---|---|
| QED | δZ_A = −e²/(12π²) Δ, δV = δZ_ψ (Ward), so a_e = −½ δZ_A / Δ = e²/(24π²) | β_e = e³/(12π²) |
| real φ⁴, −λφ⁴/4! | δV = 3λ/(32π²) Δ (s, t, u fish, ½ each), δZ_φ = 0 | β_λ = 3λ²/(16π²) |

`RenormaliseMartin` (martin skill) runs the same chain on MaRTIn's poles.
Give it `legs` there (`[{"dZ": ..., "n": ...}]`), and it forms the ½ Σ
itself.

## Matching onto operators with identical bilinears

`four_fermion` returns coefficients of the **amplitude**. An operator
built from two identical bilinears, such as (s̄ γ^μ P_L d)(s̄ γ_μ P_L d),
has two Wick contractions in its own matrix element. So the Lagrangian's
c_O is the direct structure's coefficient over 2, and a Hamiltonian's
C_H = −c_O. The output's `matching` states both (validated for "d s~ > s d~").
With `{"operators": "delta_f2"}` (colourless external fermions) the Wick
factor is in the operators' matrix elements: the outputs are the c_O
themselves, of VLL, VRR, SLL, SRR and SLR, and the other Dirac structures
follow from the Fierz relations ⟨VLR⟩ = −2⟨SLR⟩, ⟨TLL⟩ = −12⟨SLL⟩.
To check a coefficient you derived, use `VerifyResult quantity="four_fermion"`,
with `conventions` {"dirac": "VLL", "hamiltonian": true}.
