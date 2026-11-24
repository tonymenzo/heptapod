# Worked example: h → γγ in the SM

The test `tools/oneloop/tests/test_oneloop.py::test_h_to_gamma_gamma_against_djouadi`
does exactly this.

1. **Amplitude** (FeynArts' SM, light fermions dropped):

       OneLoopAmplitude(model="SM", process="S[1] -> V[1], V[1]",
           incoming_momenta=["p"], outgoing_momenta=["k1", "k2"],
           invariants={"p.p": "mH^2", "p.k1": "mH^2/2", "k1.k1": "0"},
           exclude_particles=["F[1]", "F[2]", "F[3, {1|2}]", "F[4]"], name="hgg")

   k2 = p − k1 is eliminated. 28 diagrams: 22 triangles (top, W, Goldstone,
   ghost), 6 bubbles (quartic couplings); UV pole 0.

2. **Ward identity** before projection:

       CheckOneLoop(amplitude="oneloop/hgg.pvexpr.json", checks=["uv_finite", "ward"],
           ward={"index": "mu", "momentum": "k1", "replace": {"p": "k1 + k2"},
                 "drop": [["k2", "nu"]], "invariants": {"k1.k2": "mH^2/2", "k2.k2": "0"}},
           points=[{"e": 0.31345, "sinW": 0.48, "mW": 80.4, "mt": 172.5, "mH": 125}])

3. **Form factor**: `ProjectFormFactors(amplitude=..., preset="scalar_to_two_photons",
   params={"k1": "k1", "k2": "p - k1", "mu": "mu", "nu": "nu"})` gives A in
   M = A (k1·k2 g^{μν} − k2^μ k1^ν) ε1* ε2*; Γ = |A|² mH³/(64π) (two identical
   photons; h → Zγ is |A|² mH³(1 − mZ²/mH²)³/(32π), see pitfalls.md).

4. **Closed form**: `EvaluateOneLoop(mode="analytic")` — logs squared of
   (2m² − mH² + √(mH²(mH² − 4m²)))/(2m²), i.e. Djouadi's f(τ). Compare:

       A = −(α/2πv) [3 (2/3)² A_{1/2}(τ_t) + A_1(τ_W)],  v = 2 mW sinW/e,
       A_{1/2} = 2[τ + (τ−1)f]/τ²,  A_1 = −[2τ² + 3τ + 3(2τ−1)f]/τ²,  τ = mH²/4m²

   (A. Djouadi, Phys. Rept. 457 (2008) 1). The overall − is FeynArts' phase.

5. **Checks**: `analytic_vs_numeric` at mH = 125 and 400 (above 2mt), and
   `mu_independence`.

Pitfall met on the way: dropping FeynArts' `SumOver` wholesale loses the
quark loop's N_c = 3 (see pitfalls.md).
