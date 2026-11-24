# Conventions and the conversions between packages

Every factor below is pinned by the named test; change one, and the test fails.

## pvexpr (the interchange format)

LoopTools' normalisation:

    T = μ^{4−D}/(iπ^{D/2} r_Γ) ∫dᴰq N/(D₀…D_{N−1}),  D_i = (q+k_i)² − m_i² + i0,
    r_Γ = Γ²(1−ε)Γ(1+ε)/Γ(1−2ε),  D = 4 − 2ε,  Δ = 1/ε − γ_E + log 4π  (MS-bar: Δ = 0).

Arguments: squared momenta then **squared** masses, LoopTools' order;
tensor coefficients in the k_i basis (C^μ = k₁^μ C₁ + k₂^μ C₂, k₁ = p₁,
k₂ = p₁+p₂). A coefficient may contain D; it is expanded, keeping
O(ε) × pole rational terms. Tests: `test_pvexpr.py`
(`test_uv_coefficients_match_denner`, `test_coefficients_with_eps_keep_their_rational_term`),
`test_looptools.py::test_tensor_coefficients_against_feynman_parameters`
(every coefficient against the Feynman-parameter formula).

Levi-Civita: Tr[γ^μγ^νγ^ργ^σγ₅] = −4i ε^{μνρσ} with γ₅ = iγ⁰γ¹γ²γ³, so
ε^{0123} = +1 (FeynCalc `$LeviCivitaSign = −1`, set by every program; the
pvexpr's `levi_civita`). CP-odd signs follow from it:
`test_oneloop.py::test_cp_odd_sign_follows_the_levi_civita_convention`.

FeynRules, the UFO (ALOHA) and MadGraph have ε^{0123} = −1. An `Eps` in a
`LagrangianToFeynRules` spec has ε^{0123} = +1: the `.fr` carries `−Eps[...]`
(the UFO describes the stated operator), and `WriteFeynArtsModel` writes
each four-index `Eps` of the `.fr` negated into the FeynArts model (so does
it for a `.fr` written by hand, whose `Eps` is FeynRules'). The UFO and the
FeynArts model of one spec then give the same CP-odd interference:
`test_levi_civita_interface.py` (S → f f̄ γ against MadGraph and a hand
calculation).

## OneLoopAmplitude: FeynArts/FeynCalc → pvexpr

`CreateFeynAmp[..., PreFactor -> 1]` gives iM with the measure dᴰq/(2π)ᴰ;
FeynCalc's TID writes ∫dᴰq as iπ² PaVe with (2πμ)^{4−D} normalisation, so
**M = TID/(16iπ⁴)** exactly, and ∫d⁴q/(2π)⁴ = i/(16π²) × [PV].
FeynCalc's PaVe invariant order is LoopTools'. Tests:
`test_oneloop.py::test_vacuum_polarisation_pole` (Peskin's −α/3π),
`test_h_to_gamma_gamma_against_djouadi`, `test_schwinger_term`.

M of V → V is Π^{μν} with M² → M² + Π_T: QED gives Peskin's
Π^{μν} = (q²g − qq)Π₂ (`test_vacuum_polarisation_finite_part`).

## Package-X (OneLoop.m)

`PVC[#00 pairs, #1s, #2s, invariants, masses]`, masses **unsquared**, same
invariant order; its `1/Eps` is Δ, `Mu` is μ. Tests:
`test_packagex.py::test_b0_closed_form_three_regions`,
`test_rank_two_triangle_against_looptools` (and against FeynHelpers'
PaXEvaluate). DiscB(s, m0, m1) = √λ/s log((m0²+m1²−s+√λ)/(2m0m1)), s + i0
(`test_pvexpr.py::test_discb_reproduces_b0`). For 1/ε² (IR) poles Package-X
and LoopTools differ in the O(ε²) part of the prefactor; single poles agree
(`test_soft_c0_ir_pole_and_finite_part`).

## LoopTools

`setlambda(λ² > 0)`: photon mass, log λ² in the finite part, ε⁻¹ UV only;
`λ² = 0`: dimensional regularisation, all three ε coefficients from the
Nget sets. A0's ε⁻¹ slot is empty in LoopTools and filled with its exact UV
coefficient. Tests: `test_looptools.py::test_soft_c0_lambda_dependence`,
`test_db0_ir_limit`, `test_b0_uv_coefficient_is_one`.

## MaRTIn

MaRTIn's result R is i × the amputated amplitude, with its 1/ep equal to
pvexpr's Δ (both MS-bar: the γ_E and log 4π go with the pole). Its coupling
symbols are its own: eM (a bookkeeping factor, set to 1), G (g_s), eex (e),
nc, MT, ...; mIRA, the infrared-rearrangement mass, drops out of a UV pole
and is set to 0. `CompareWithMartin` divides R by i and applies `rules`
(MaRTIn side) and `oneloop_rules` (oneloop side, e.g. `yu[3, 3] -> yt`).
`real_couplings` (default on) drops `Conjugate` on both sides: FeynArts
writes a conjugated Yukawa where MaRTIn's UFO has the real parameter.
Tests: `test_compare_martin.py::test_top_self_energy_uv_pole_both_ways`
(also against Peskin & Schroeder's C_F g²/(16π²)(p̸ − 4m) pole),
`test_h_to_gamma_gamma_heavy_top_limit` (7 m_H²/(120 m_t²) = (14τ/45)/(4/3),
Djouadi).

## Dipoles (ProjectFormFactors `dipole`, VerifyResult)

For f_in(p1) → f_out(p2) V(q), with q = p1 − p2:

    M^μ = ū_out [iσ^{μν}q_ν(σ_L P_L + σ_R P_R) + ...] u_in

- The couplings are included in σ. The colour T^a_(out,in) or δ is stripped.
- With FeynRules' D = ∂ − ieQA (every WriteFeynArtsModel model), σ = i e σ_Lavoura. Lavoura is hep-ph/0302221, with L = B F̄(L γ_L + R γ_R)f + h.c.
- For a gluon, the colour sums replace the charges: N/2 on an octet F and +1/6 on an anti-triplet B (C_F Q for a photon around an octet).
- Effective couplings:
  - c = −σ/2 for L_eff = c f̄_out σ^{μν}P_R f_in F_μν.
  - C = σ/(2N) for H_eff = −L_eff = C N O.
- f → f:
  - a = F2 = −m(σ_L + σ_R)/T.
  - The EDM (H = −d σ·E) is d = i(σ_R − σ_L)/2.
  - a and d do not change with the sign convention of D; σ, c and C do.

Tests: `test_leptoquark_dipole_from_a_dot_chain_matches_lavoura` and
`test_octet_transition_dipoles_match_lavoura`, both exact in the masses
(`tests/lavoura.py`), and `test_schwinger_term`.

## Four-fermion structures

FeynCalc's `GA[7]` is P_L = (1 − γ5)/2 and `GA[6]` is P_R. They are
projectors, not 1 ∓ γ5. Structures are also shown in this notation, e.g.
`[ubar(k1) gamma^mu P_L u(p1)] [vbar(p2) gamma^mu P_L v(k2)] delta(c1,c3) delta(c2,c4)`.
The coefficient multiplies the structure exactly as displayed.

For "d s~ > s d~" and O = (s̄γ^μP_L d)(s̄γ_μP_L d):

- L_eff = c O gives c = C_direct/2. The 2 is the two Wick contractions.
- H_eff = C_H O gives C_H = −C_direct/2.

Test: `test_box_matching_four_fermion`, against Dorsner et al.,
Phys. Rept. 641 (2016) 1.
