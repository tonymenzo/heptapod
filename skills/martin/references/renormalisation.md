# Counterterms and running from MaRTIn's poles

All conventions are those of a model written by `WriteMartinModel` and of
MaRTIn's output, which is i × (the amputated 1PI function). External
momenta are incoming along the fermion flow. Every value is the residue
of 1/ε, with d = 4 − 2ε. MS-bar: the counterterm is minus the pole.

## Counterterms

| Field | Counterterm Lagrangian | Read off the pole c[·] |
|---|---|---|
| fermion | ψ̄ i∂̸ (δZ_L P_L + δZ_R P_R) ψ − ψ̄ (δM_L P_L + δM_R P_R) ψ | δZ_X = i c[p̸P_X], δM_X = −i c[P_X]; for a Dirac mass, δM = m δZ + δm |
| vector | −¼ δZ F² (+ mass) | δZ = c[q²g − qq]/i, δM² = i c[g]; a qq-only part means it is not transverse |
| scalar | δZ \|∂φ\|² − δM² \|φ\|² | δZ = i c[q²], δM² = −i c[1] |
| vertex | δV × (tree vertex) | δV = −c[tree] |

The vector and scalar parts are separated by their dependence on q².
`mIRA` terms are dropped: IRA's own counterterms cancel them.

## Running

For a coupling x with x₀ = μ^{k_x ε} Z_x x and Z_x = 1 + a_x/ε:

    β_x = x Σ_y k_y y ∂a_x/∂y

For a gauge coupling, Z_g = Z_V / Π Z_legs^{1/2}, so a_g = δV − ½ Σ δZ_legs
(the tool forms the ½ Σ from `legs`; `legs_dZ` is it written out). With a_g = c g², β_g = 2c g³.

For an operator basis with Q_bare = Z Q (Buras' convention):

    Z = 1 + M + ½ Σ_legs δZ_leg        γ = −Σ_y k_y y ∂(Z−1)/∂y        μ dC/dμ = γᵀ C

M is the matrix of one-loop insertion poles, ⟨Q_j⟩^(1)|pole = Σ_i M_ji ⟨Q_i⟩^tree.

## Worked example: current–current operators

Model: the SM plus O₁ = (s̄_i c_j)(ū_j d_i)_{V−A} and O₂ = (s̄_i c_i)(ū_j d_j)_{V−A}
(FeynRules UFO, `tools/martin/tests/fixtures/four_fermion/CC4F_UFO`),
written as `CCF`.

1. **Tree structures:** `RunMartin(model="CCF", incoming=["fc"],
   outgoing=["fs","fu","fdbar"], loops=0, quantity="expansion", order=0,
   insertions=1, name="tree")`.
2. **One-loop QCD poles of the insertion:** the same legs,
   `insertions=1`, `qgraf_extra="true = iprop[fg, 1, 1] ;"`,
   `name="loop"`.
3. **Quark field counterterm:** `RunMartin(model="CCF", incoming=["fc"],
   outgoing=["fc"], qgraf_extra="true = iprop[fg, 1, 1] ;", name="quark")`,
   then `RenormaliseMartin(mode="field", kind="fermion", result="quark")`.
   This gives δZ = −C_F g²/16π².
4. **Mixing:** `RenormaliseMartin(mode="mixing", result="loop",
   tree="tree", operators={"O1": "C1", "O2": "C2"},
   legs=[{"dZ": "<δZ>", "n": 4}])`. This gives
   - M = (g²/16π²)[[2C_F + 3/N, −3], [−3, 2C_F + 3/N]],
   - Z = (g²/16π²)[[3/N, −3], [−3, 3/N]],
   - γ = (g²/16π²)[[−6/N, 6], [6, −6/N]],

   with `complete: true`.

Before trusting a new operator basis, match it at tree level: a known
heavy exchange at low momentum, decomposed onto the operators'
tree structures. For the W, `DecomposeMartinResult` gives C₂ =
−g²V_ud V*_cs/(2M_W²) and C₁ = 0.

## What the projection does not do

- **Evanescent operators:** structures that vanish in four dimensions
  project to zero. This is harmless for one-loop poles and anomalous
  dimensions. Finite parts and two-loop anomalous dimensions need a
  definition of the evanescent operators, which this does not provide.
- **Colour traces:** a trace of three generators with all indices open is
  reduced to d^{abc} and f^{abc}.
- **Bases that differ only by powers of q²** (q²g against g) are not
  separable by projection. The vector and scalar counterterms handle this
  themselves; for a basis of your own, keep its structures independent as
  tensors.
