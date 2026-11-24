---
name: oneloop
bundle: oneloop
description: Compute one-loop quantities from a Lagrangian -- loop-induced decays (S -> gamma gamma, Z gamma), dipole moments (g-2, EDMs, b -> s gamma / C7, C8), self-energies and oblique parameters, Wilson coefficients from heavy loops, finite one-loop amplitudes -- with FeynArts, FeynCalc, Package-X and LoopTools, and check them; and VALIDATE a one-loop result derived by hand in one call (VerifyResult). Use whenever a task involves a loop diagram, Passarino-Veltman functions (A0, B0, C0, D0), a UV pole, a closed form with DiscB or log^2, or a number that only exists at one loop. Also use before choosing between this pipeline and MaRTIn.
---

# One-loop calculations

```
.fr ──WriteFeynArtsModel──▶ FeynArts model ──OneLoopAmplitude──▶ pvexpr (M in PV functions)
                                                   │
                       ProjectFormFactors ◀────────┘   (A, F2, Pi_T, four-fermion C)
                               │
     EvaluateOneLoop (closed form: Package-X | numbers: LoopTools)   CheckOneLoop (always)
```

Every result is a **pvexpr** file: PV functions times coefficients, LoopTools'
normalisation written into the file (`references/conventions.md`).

**Derived it by hand? Check it in one call.** `VerifyResult(model=<toy spec>,
quantity, process, claims, point)` runs this whole pipeline on its own and
answers `agree`, `disagree` (with a diagnosis: overall sign, factor 2 or 4,
a colour factor, complex conjugation, L and R swapped, a diagram missing or
with its sign flipped) or `cannot_verify` (with the reason -- never `agree`
by default). It takes about half a minute, cheap next to a wrong answer:
make it the last step of every hand derivation of a dipole, S → γγ/Zγ width
or four-fermion Wilson coefficient (`references/worked_dipoles.md`).

## Which tool for which question

| Question | Tool |
|---|---|
| Is my hand-derived number or formula right? | `VerifyResult` (dipole a, d, σ_L/R, C7, C8; S → γγ, Zγ; four-fermion C) |
| A whole process (decay, scattering, self-energy) from a model | `LagrangianToFeynRules` (a stated toy Lagrangian) → `WriteFeynArtsModel` → `OneLoopAmplitude` → `ProjectFormFactors` |
| Oblique parameters S, T, U of new fields added to the SM | `LagrangianToFeynRules` (gauge `sm`) → `WriteFeynArtsModel` → `ObliqueParameters` |
| The new fields' part of an SM process | `OneLoopAmplitude` with `loop_particles="new"` |
| One integral, "what is this C0", a tensor integral in closed form | `ComputeLoopIntegral` (packagex) |
| A number for a PV function, or for a result at points | `EvaluateLoopIntegrals`, `EvaluateOneLoopNumeric` (looptools) |
| Closed form or Taylor series of a result | `EvaluateOneLoop mode=analytic` (`series` for limits; `series.scale` for several small scales at once) |
| A result as clean LaTeX in named loop functions (B0, B1, Lavoura's f/g, Djouadi's A_1/2, f, g, I_1, I_2, zero-momentum D_0 and D_00, Inami-Lim S_0, ...) | `ExportExpression named_functions=true` |
| Wilson coefficients of four-fermion operators (chiral basis, or Delta F = 2 with its Fierz relations) | `OneLoopAmplitude zero_momenta=true` → `ProjectFormFactors four_fermion` with `{"operators": "chiral"}` or `"delta_f2"` |
| Counterterms and beta functions from this pipeline's UV poles | `OneLoopAmplitude` `uv_pole` per self-energy and vertex, then `references/renormalisation.md` |
| UV poles by infrared rearrangement, heavy-mass **expansions** with logs, running, anomalous dimensions | MaRTIn: `RunMartin`, `RenormaliseMartin` (martin skill) |
| Is the oneloop result right? | `CheckOneLoop`; `CompareWithMartin` when a heavy limit exists |

Package-X's `LoopRefineSeries` does Taylor series only: a heavy-mass limit
with logarithms fails -- that is MaRTIn's `expansion`.

## Standard workflow

1. **Model.** Built-in `SM` (FeynArts' own, Feynman gauge), or a `.fr` through
   `WriteFeynArtsModel` (Feynman gauge by default). **For a toy Lagrangian,
   use `LagrangianToFeynRules`**: fields (spin, charge -- a number, or symbols
   such as `"QF + QS"` that stay symbols in the result -- colour 1/3/8, mass), couplings
   (real, or complex as `[re, im]`) and the interaction terms in, a correct
   `.fr` out, with the gauge groups (`qed`, `qcd`, `qed+qcd`, `sm`), kinetic
   and mass terms generated, and colour tied for you (a delta, or T^a_ij for
   an octet with a triplet pair: `"-Phibar Chibar.(aL PL + aR PR).bq + h.c."`);
   a bilinear with a coloured fermion is written with explicit spinor
   indices, the form FeynRules reads. Pass its `next.WriteFeynArtsModel`
   arguments on, or give the spec to `WriteFeynArtsModel` as `lagrangian_spec`. To write the `.fr` by hand instead, copy a tested template -- `references/toy_model.fr` (QED
   with new charged fields), `scalar_model.fr` (no gauge group),
   `sm_addon_doublet.fr` (a doublet added to the SM) -- see
   `references/toy_models.md`, which also lists what FeynRules silently
   misreads. Read the lint: every verdict `ok`. Use the manifest's
   particle names in processes.
2. **Amplitude.** `OneLoopAmplitude(model, process, invariants)`. Give
   `invariants` for every scalar product of the independent momenta (the
   last outgoing momentum is eliminated), **in the model's symbols** (`mH`,
   `mt`, `MFF`, ...; the result lists them). Matching onto operators:
   `zero_momenta=true`.
3. **Form factors.** `ProjectFormFactors` with a preset:
   `scalar_to_two_photons` (A, and A5 for a CP-odd coupling; Γ(S → γγ) =
   (|A|² + |A5|²) m³/64π for **two photons only** -- S → Zγ is
   (|A|² + |A5|²) m³(1 − m_Z²/m²)³/32π, no identical-particle ½; see
   pitfalls), `dipole` (f_in → f_out γ or g at any masses, q² = 0
   invariants: σ_L, σ_R of ū_out iσ^{μν}q_ν(σ_L P_L + σ_R P_R)u_in, colour
   T^a stripped; for f → f also F2(0) = a over the tree vertex, F2g5 and the
   EDM `edm`; `dipole_conventions` gives C7/C8 from σ), `fermion_vector_vertex`
   (the whole on-shell f_in → f_out V vertex at any q²: F_L, F_R of γ^μ,
   σ_L, σ_R, and S_L, S_R of q^μ, params p1, p2, mu, m1, m2; compute the
   amplitude with `exclude_topologies=["WFCorrections"]` for the 1PI vertex;
   a photon's Ward identity ties F and S to the self-energy -- in a linear
   gauge only for loops without a charged gauge boson),
   `fermion_scalar_vertex` (f_in(p1) → f_out(p2) S on shell at any q²:
   GL, GR of ū_out(GL P_L + GR P_R)u_in, params p1, p2, the tree's {GL, GR} in
   `tree`; G_S = (GL + GR)/2, G_P = (GR − GL)/2; use
   `exclude_topologies=["WFCorrections"]` for the 1PI vertex),
   `vector_vector_vector_vertex` (V1(p1) → V2(p2) V3 with V1, V2 on shell:
   F1, F1q, F2, F2q, F3, F4 of g^{αβ}, p2^α p1^β and q^α g^{βμ} ∓ q^β g^{αμ}, and
   F5, F6, F7, F7q of the ε structures; params p1, p2, alpha, beta, mu, M1, M2; for
   W W γ, Δκ = (F3 − 2F1)/F1_tree and ΔQ = −2M_W² F2/F1_tree; the ε part of a fermion
   triangle with chiral couplings holds the anomaly's routing-dependent constant (F6
   ∝ (Q1 + Q2)(|g_L|² − |g_R|²), mass independent), so it is physical only in an
   anomaly-free sum),
   `scalar_scalar_vector_vertex` (S_in(p1) → S_out(p2) V at any
   virtualities: F of (p1 + p2)^μ and Fq of q^μ, params p1, p2, mu, the tree's
   F in `tree`; with the scalar self-energy Σ of the same loop a conserved
   current obeys (p1² − p2²)F + q²Fq = F_tree[Σ(p1²) − Σ(p2²)]), `vector_self_energy`
   (Π_T, Π_L, `derivative` for Π′), `fermion_self_energy` (Σ_L, Σ_R, Σ^S_L,
   Σ^S_R of an amplitude computed with `amputate_spinors=true`; Denner's Σ),
   `scalar_self_energy` (Σ(p²), Denner's), `four_fermion` (your structures in the
   amplitude's own spinor chains, which `structures` lists, shown in P_L/P_R
   notation; `matching` states the Wick factor and the L vs H sign; or
   `{"operators": "chiral" | "delta_f2"}` for colourless external fermions:
   the Wilson coefficients c_O of L_eff = Σ c_O O themselves, by
   four-dimensional Fierz identities. `chiral` is the ten operators
   (z̄ Γ x)(ȳ Γ′ w) of "x y~ > z w~"; `delta_f2` is VLL, VRR, SLL, SRR, SLR of
   (b̄ Γ a)(b̄ Γ′ a) for "a b~ > b a~", refused when the direct and crossed
   boxes are not one operator set's two contractions (Fierz consistency).
   `definitions` states each operator and its matrix element).
   `per_diagram=true` adds each diagram's form factors (every preset but
   `four_fermion`; a self-energy's bubbles and seagulls come apart by `class`).
4. **Evaluate.** `EvaluateOneLoop` analytic for the formula, numeric for
   numbers (C functions at invariants no real momenta have -- f₁ → f₂ V with
   (m₁ − m₂)² < q² < (m₁ + m₂)² -- are integrated over Feynman parameters, as
   LoopTools' value there is not the integral); `ExportExpression` for
   LaTeX/Python/Fortran, with `named_functions=true` for LaTeX in named loop
   functions, C and D functions included (each rewrite
   checked numerically, the definitions and their sources, and the LaTeX read
   back: a `round_trip` that fails fails the export). Numbers from a
   closed form: give `points` to the analytic mode (mpmath, precision
   raised until stable) or use `ExportExpression` python -- **never
   lambdify the sympy text in float64**: a light-mass closed form cancels
   many digits (`digits_cancelled`; an EDM at m_μ loses 17 and flips sign).
5. **Check** (below), then report. A result with a closed form you wrote
   yourself: `VerifyResult` with the formula as a claim.

## Cross-checking with MaRTIn (`CompareWithMartin`, bundle `oneloop_martin`)

An independent second calculation of the same model: MaRTIn (QGRAF + FORM)
on the UFO that `WriteFeynArtsModel` wrote from the same `.fr`.

- `mode="uv"`: the UV pole, structure by structure. Off-shell fermion
  self-energies need `amputate_spinors=True` in `OneLoopAmplitude`.
- `mode="expansion"`: MaRTIn's small-momentum expansion against Package-X's
  `series` of the oneloop result, e.g. h → γγ in m_H/m_t.
- Pass `model` (the manifest) and `martin_problem` to have the tool run
  MaRTIn, or `martin` to reuse a `RunMartin` run.
- Name one structure per side (`oneloop_structure`, `martin_structure`), and
  map the symbols with `rules` (MaRTIn side) and `oneloop_rules`.
- A `different` verdict reports the residual and, when constant, the ratio.
  A ratio of 4/3, 3 or −1 is usually a colour factor, N_c or a phase, not a
  physics disagreement. Check the mapping before reporting a bug.

## Statuses: "ok" means ok

- `CheckOneLoop` `status` is `failed` if any check failed, else `error` if
  any could not run, else `ok` (`not_applicable` counts as ok); `not_ok`
  names the culprits.
- Numbers (`EvaluateOneLoop` numeric, `EvaluateOneLoopNumeric`,
  `EvaluateLoopIntegrals`): a C or D tensor coefficient with an
  ill-conditioned Gram determinant, and any C or D function whose external
  invariants are below 1e-4 of its masses (a lepton against TeV loop masses,
  where LoopTools' C0 is 2e-7 off), is integrated with mpmath instead of
  LoopTools, listed in `engine_fallback` with a warning; a value no engine
  can vouch for is listed `unreliable` and `status` is `unreliable`. Each
  point's `precision` gives the digits its PV terms cancel: above 7 (or an
  exact zero from nonzero terms) it is `unreliable` too.
- `EvaluateOneLoop` analytic with `points`: `digits_cancelled` per point
  and a warning above 8.
- `OneLoopAmplitude`'s `gamma5.ambiguous_traces` counts only traces with an
  odd number of γ5 (and ≥ 4 other gammas) under NDR; 0 under BMHV.
- `LagrangianToFeynRules` `notes`: defaults it applied (a gauge-`sm` singlet's
  hypercharge Y = Q, colour contractions). `WriteFeynArtsModel`'s lints:
  `photon` fails a charged field with no photon vertex, `interactions` a
  coupling of the interaction terms that is in no vertex (FeynRules dropped
  the term), `generic` an empty generic coupling.
- `VerifyResult`: `agree` only when every claim agrees with a value the
  toolkit vouched for (`validated`: model lint, UV finiteness, the photon's
  Ward identity, LoopTools against Feynman-parameter integrals);
  otherwise `cannot_verify` with the `reason`.

## The checklist -- always

- `CheckOneLoop uv_finite` on anything that should be finite (S → γγ, g-2,
  T, a box). A pole here is a missing diagram or counterterm, not noise.
- `ward` on an amplitude with external photons or gluons, before projection.
  For S → g g, `scalar_to_two_photons` leaves the colour structure δ^{ab} as a
  symbol (`struct1`, set it to 1): A is the coefficient of δ^{ab}, the photon
  result with e²Q² → g_s² T(R). For S → Z γ through a W in the SM, the
  one-particle-irreducible g^{μν} part needs the γ–Z mixing on the photon leg
  (not generated): take A from the −k₂^μ k₁^ν coefficient of the amplitude.
- `analytic_vs_numeric` at a point below and one above any threshold.
- `mu_independence` on a renormalised result (on one with a UV pole it
  checks instead that the finite part runs as d/d ln μ² = + the pole).
- A heavy-mass limit you know (A_1/2 → 4/3, A_0 → 1/3, G(0) = 1) or
  `CompareWithMartin`.
- The amplitude's **overall sign** is a phase convention (FeynArts' SM gives
  −1 relative to Djouadi for h → γγ); ratios between loops and |M|² are not.
  Dipole σ, C7, C8 flip with D = ∂ ± ieQA (`VerifyResult` `gauge_sign`);
  a and the EDM d do not. A Wilson coefficient's sign also depends on
  L_eff vs H_eff = −L_eff: state which.
- `VerifyResult` on the final answer.

## References

- `references/toy_models.md` and the templates `toy_model.fr`,
  `scalar_model.fr`, `sm_addon_doublet.fr` -- a toy Lagrangian as a
  FeynRules model, and what FeynRules silently misreads.
- `references/conventions.md` -- normalisations of pvexpr, FeynCalc,
  Package-X, LoopTools and MaRTIn, each conversion pinned by a named test.
- `references/worked_h_to_gamgam.md` -- the SM h → γγ end to end.
- `references/worked_dipoles.md` -- a leptoquark-like g-2 and EDM, b → sγ
  and b → sg through a colour octet (C7, C8), and checking each with
  `VerifyResult`.
- `references/renormalisation.md` -- UV poles to counterterms and beta
  functions (the factor 2 in β = 2 a g, legs counted once), and matching
  onto operators with identical bilinears.
- `references/pitfalls.md` -- γ5, boxes, IR divergences, thresholds, Gram
  determinants, colour sums, FeynArts vs FeynRules SM.
