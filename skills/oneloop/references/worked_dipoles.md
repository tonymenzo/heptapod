# Worked example: dipoles -- g-2, EDM, b → sγ and b → sg

Pinned by `tools/oneloop/tests/test_oneloop.py`:
`test_leptoquark_dipole_from_a_dot_chain_matches_lavoura`,
`test_octet_transition_dipoles_match_lavoura`, `test_verify_result_dipole`.
All three are checked against Lavoura's general formulae (hep-ph/0302221),
exact in the external masses.

## The convention, once

For f_in(p1) → f_out(p2) V(q), with q = p1 − p2 outgoing and M as in
`OneLoopAmplitude` (iM = sum of diagrams):

    M^μ = ū_out [ iσ^{μν} q_ν (σ_L P_L + σ_R P_R) + γ^μ(...) + q^μ(...) ] u_in × colour

- e or g_s is inside σ. The colour factor T^a_(out,in) (gluon) or δ (photon) is stripped.
- Lavoura's σ equals σ/(i e) here, with FeynRules' D = ∂ − ieQA.
- L_eff = c_R f̄_out σ^{μν} P_R f_in F_μν + c_L (P_L) gives c = −σ/2.
- With H_eff = −L_eff = C N f̄_out σ^{μν} P_R f_in F_μν: C_R = σ_R/(2N).
  - C7 uses N = e m_b/16π².
  - C8 uses N = g_s m_b/16π², with T^a G^a_μν.
- f → f (diagonal):
  - F2 = a = −m(σ_L + σ_R)/T, where T is the tree's ū γ^μ u coefficient (eQ in FeynRules).
  - The EDM (H = −d σ·E) is d = −i eQ F2g5/(2m) = i(σ_R − σ_L)/2.
  - a and d are physical. σ, c and C flip sign with D = ∂ + ieQA.

## g-2 and EDM through a coloured scalar and fermion

```
WriteFeynArtsModel(name="LQdot", lagrangian_spec={"name": "LQdot", "gauge": "qed",
  "fields": [{"name": "lep", "spin": "1/2", "charge": "-1", "mass": "mmu", "mass_value": 0.1056583755},
             {"name": "Tq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass": "mT", "mass_value": 900},
             {"name": "Slq", "spin": 0, "charge": "5/3", "colour": 3, "mass": "mS", "mass_value": 1100}],
  "parameters": {"yL": 0.4, "yR": [0.15, -0.2]},
  "interactions": ["-Slq Tqbar.(yL PL + yR PR).lep + h.c."]})
OneLoopAmplitude(model="feynarts_models/LQdot.manifest.json", process="lep- > lep- a",
  exclude_particles=["V[1]"], invariants={"p1.p1": "mmu^2", "k1.k1": "mmu^2", "p1.k1": "mmu^2"})
ProjectFormFactors(amplitude=..., preset="dipole", params={"p1": "p1", "p2": "k1", "mu": "mu", "mass": "mmu"})
EvaluateOneLoop(pvexpr_file=<F2 or edm>, mode="numeric",
  points=[{"mmu": 0.1056583755, "mT": 900, "mS": 1100, "yL": 0.4, "yR": [0.15, -0.2], "e": 0.30282212}])
```

- **Exclude the photon from the loop.** `exclude_particles=["V[1]"]` keeps the Schwinger term out.
- **Coloured bilinears.** The dot chain with a coloured `Tq` is rewritten with explicit spinor indices: FeynRules drops such a vertex silently from a dot chain. The `interactions` lint fails if a vertex is lost.
- **Complex couplings.** A complex coupling is `[re, im]` in the spec and in `points`.

## b → sγ and b → sg through a colour octet

```
lagrangian_spec = {"name": "OctFC", "gauge": "qed+qcd",
  "fields": [{"name": "Chi", "spin": "1/2", "charge": -1, "colour": 8, "mass": "mchi", "mass_value": 650},
             {"name": "Phi", "spin": 0, "charge": "2/3", "colour": 3, "mass": "mphi", "mass_value": 950},
             {"name": "bq", "spin": "1/2", "charge": "-1/3", "colour": 3, "mass": "mb", "mass_value": 4.8},
             {"name": "sq", "spin": "1/2", "charge": "-1/3", "colour": 3, "mass": "ms", "mass_value": 0.5}],
  "parameters": {"abL": 0.4, "abR": [0.02, 0.01], "asL": 0.25, "asR": 0.1},
  "interactions": ["-Phibar Chibar.(abL PL + abR PR).bq + h.c.", "-Phibar Chibar.(asL PL + asR PR).sq + h.c."]}
```

`Phibar Chibar.(…).bq` becomes Φ*_i χ̄^a T^a_ij b_j.

1. Run `OneLoopAmplitude` with process `"bq- > sq- a"` (or `"bq- > sq- g"`) and
   invariants `{"p1.p1": "mb^2", "k1.k1": "ms^2", "p1.k1": "(mb^2 + ms^2)/2"}`.
2. Run `ProjectFormFactors(preset="dipole", params={"p1": "p1", "p2": "k1", "mu": "mu"})`.

The result:
- `sigmaL` and `sigmaR`, both UV finite.
- `colour`: `delta_(out,in)` for the photon, `T^a_(out,in)` for the gluon.

A transition has no tree vertex, so there is no F2. `tree_coupling` is
refused; forcing it gives a normalisation 2× off.

## Check a hand derivation in one call

```
VerifyResult(model=lagrangian_spec, quantity="dipole", process="bq- > sq- a",
  claims={"C7": "<your closed form, sympy, in the point's symbols>", "C7:number": [re, im]},
  point={"mb": 4.8, "ms": 0.5, "mchi": 650, "mphi": 950, "abL": 0.4, "abR": [0.02, 0.01],
         "asL": 0.25, "asR": 0.1, "e": 0.30282212},
  conventions={"gauge_sign": "minus", "normalisation": "e*mb/(16*pi^2)", "chirality": "R"})
```

- **What it returns.** `verdict` and, per claim, the toolkit's value, the ratio and a `diagnosis`. The toolkit's value of every quantity is in `toolkit`, and each diagram's in `per_diagram`.
- **Convention flags:**
  - `gauge_sign: "plus"` if your problem states D = ∂ + ieQA.
  - `hamiltonian: false` if your C is defined by L_eff = +C N O.
- **For f → f,** claim `a` and `d` instead.
