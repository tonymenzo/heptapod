# Pitfalls

**γ5 in fermion loops.** NDR is the default and fine for traces with γ5 and
fewer than four other gammas, for an even number of γ5 (they anticommute
away), and for open lines. `OneLoopAmplitude` counts the traces with an
**odd** number of γ5 (chiral projectors written out) and ≥ 4 other gammas
(`gamma5.ambiguous_traces`, NDR only; BMHV reports 0); if nonzero, rerun with
`gamma5="BMHV"` -- NDR's answer there depends on the trace's starting point.
W or Z couplings to a fermion loop, and a pseudoscalar coupling with external
vectors, are the usual sources. `ProjectFormFactors` and `CheckOneLoop ward`
take what is left of them in four dimensions after projection or
contraction (counted, `gamma5_traces_in_4d`): right for a UV-finite result.

**Boxes.** Package-X has scalar D0 but its closed forms are long; four-point
`ComputeLoopIntegral` returns only the PV decomposition (status `ok`,
`closed_form` null, a `note`) without `series`, and a whole 2 → 2
amplitude is best evaluated numerically (`EvaluateOneLoop mode=numeric`,
LoopTools). At zero external momenta (matching) boxes reduce to A0/B0.

**IR divergences.** Soft and collinear poles are physical; they cancel
against real emission, not inside the virtual amplitude. LoopTools: photon
mass (`ir_regulator="mass"`, λ-dependence reported) or dimensional
regularisation (`dimreg`, IR poles in ε⁻¹, ε⁻²). Package-X writes IR-divergent
C0 as `ScalarC0IR6` (`expand_c0` for logs/dilogs). `CheckOneLoop uv_finite`
looks at the UV pole only.

**Gram determinants.** Tensor reduction divides by the Gram determinant of
the loop's momenta. At degenerate kinematics -- the dipole at q² = 0,
forward scattering -- it vanishes; *near* them -- b → sγ at physical m_b,
|det G|/scale² ≈ 4e−11 -- LoopTools' C11 is silently wrong (64 % off at m_b,
10⁵ times at m_b = 0.5). Every numeric tool measures |det G|/scaleⁿ for
each C and D tensor coefficient and below 1e−5 integrates its Feynman
parameters with mpmath instead (`engine_fallback`, with a warning); so is
any integral LoopTools returns no finite number for (a C0 with m_μ² next to
TeV masses). Above a threshold, or with a massless line making the
parameter integral singular at a corner (the QED vertex at q² = 0), mpmath
cannot: the value is flagged `unreliable` (status `unreliable`), or the
call errors when there is no number at all. Use the closed form, or its
`series` in the small invariant.

**Closed forms in floating point.** Package-X's closed forms of light-mass
limits cancel between terms: a dipole's terms of order m_T/m_μ³ cancel to
m_μ m_T/m_S⁴, 17 digits. `float64` (numpy, a lambdify of the sympy text)
then gives a wrong sign. Evaluate them with `EvaluateOneLoop` analytic
`points` (mpmath, `digits_cancelled` reported, warning above 8),
`ExportExpression` python (mpmath, 50 digits), or use the `series` form.

**S → Zγ is not S → γγ.** The `scalar_to_two_photons` projector also gives
A and A5 for one massive vector when the photon's Ward identity holds (a
warning names the non-photon leg; check with `CheckOneLoop ward` on the
photon's index), but its documented width is γγ's:
Γ(S → γγ) = (|A|² + |A5|²) m_S³/64π (identical photons, ½), while
Γ(S → Zγ) = (|A|² + |A5|²) m_S³ (1 − m_Z²/m_S²)³/32π (Σ|M|² =
2(|A|² + |A5|²)(k1·k2)², distinct particles). The γγ formula is 48 % low
for m_S = 750 GeV.

**Analytic continuation above threshold.** Closed forms with √(s(s − 4m²))
and log² are written for s + i0; mpmath and Mathematica both take principal
branches, which is right for Package-X's forms (checked above threshold in
the tests). Hand-written forms are not: compare with LoopTools above every
threshold.

**Colour sums.** FeynArts writes a closed quark loop's colour sum as
`SumOver[c, 3]`; dropping it (FCFAConvert's `DropSumOver -> True`) loses N_c.
The tools keep it.

**FeynArts' SM is not a FeynRules SM.** Different symbols (`mH`, `sinW`, `e`
vs `MH`, `sw`, `ee`), different sign conventions for some couplings, its own
Goldstone/ghost sector. Compare results through physical quantities, not
term by term. A WriteFeynArtsModel model also loads the FeynCalc-patched copy
(`<name>_FeynCalc`), where SM masses read FCGV["MH"] → `MH`.

**Unphysical kinematics.** Two timelike momenta with |p1·p2| < √(p1²p2²)
have no real configuration; LoopTools' C0 versions disagree there and the
value is flagged. Build invariants from a physical point.

**Invariants in the model's symbols.** `OneLoopAmplitude` substitutes only
the scalar products you give; anything else stays as SPD[a, b] and cannot be
evaluated numerically.

**GA[7] is P_L.** FeynCalc's `GA[7]` is the projector (1 − γ5)/2, not 1 − γ5.
Reading it as 2P_L doubles each structure. The overall sign of a ΔF = 2
Wilson coefficient depends on the convention: read `structures_readable` and
`matching`, and state whether your C belongs to L_eff or to H_eff = −L_eff.

**A transition dipole has no F2.** For b → sγ, take σ_L and σ_R and then
C7 = σ_R/(2N). Forcing `tree_coupling` gives an F2 normalised as m/T,
which is not a Wilson coefficient. It is refused.

**The EDM's sign.** d is defined by H = −d σ·E. With FeynRules' D = ∂ − ieQA,
d = i(σ_R − σ_L)/2. With D = ∂ + ieQA, σ flips sign and the relation flips
with it, d = −i(σ_R − σ_L)/2. The physical d is the same in both. A
formula for d in terms of σ or F3 holds only in its own convention.

**Mass symbols that are FeynArts SM names.** FeynCalc's patch renames
`MS`, `MT`, `MH`, `MW`, ... in a FeynArts model, for example `MS` → `ms`.
A toy scalar with mass `MS` then appears as `ms` in results. Choose other
symbols, or use the names the result lists.
