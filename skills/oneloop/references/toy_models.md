# A toy Lagrangian as a FeynArts model

The one-loop pipeline starts from a model. For a toy theory stated as a
Lagrangian, the shortest route is **`LagrangianToFeynRules`**:

```
LagrangianToFeynRules(spec={"name": "SAA", "gauge": "qed",
  "fields": [{"name": "Sz", "spin": 0, "self_conjugate": true, "mass_value": 250},
             {"name": "Fq", "spin": "1/2", "charge": "2/3", "colour": 3, "mass_value": 150},
             {"name": "ph", "spin": 0, "charge": 1, "mass_value": 200}],
  "parameters": {"y": 0.8, "muS": 300},
  "interactions": ["-y Sz Fqbar.Fq", "-muS Sz phbar ph"]})
```

The same spec can be passed straight to `WriteFeynArtsModel` or
`FeynRulesToUFO` as `lagrangian_spec` (no `model_path`), which writes the `.fr`
and sets `lagrangian` and `load_sm` itself.

It generates the gauge group and photon, kinetic and mass terms, class keys
and colour indices, and returns the arguments for `WriteFeynArtsModel` /
`FeynRulesToUFO` and the particle names. Its output is tested to reproduce
the templates' physics.

Gauge modes:

- `qed` -- its own photon `a` and coupling e = 0.30282212.
- `qcd` -- its own SU(3): gluon `g`, ghost, g_s = 1.2177.
- `qed+qcd` -- both.
- `none` -- no gauge group.
- `sm` -- an add-on to SM.fr, with SU(2) doublets.

With `qed` alone a triplet's colour only counts N_c; there are no gluons.

- **Colour 8.** `"colour": 8` is an adjoint, available under `qcd`, `qed+qcd` or `sm`.
- **Colour is tied for you.** LagrangianToFeynRules ties colour in three cases:
  - a triplet with an anti-triplet gets a δ;
  - two octets get a δ;
  - an octet with a triplet pair gets T^a_ij. `"-Phibar Chibar.(aL PL + aR PR).bq + h.c."` is written as Φ*_i χ̄^a T^a_ij b_j, with i the barred field.
- **Coloured fermion bilinears.** A fermion bilinear with a coloured fermion is rewritten with explicit spinor indices: `Tqbar[sp1, cc] (yL ProjM[sp1, sp2] + …) lep[sp2]`. A dot chain whose fermion carries a written colour index, such as `Tqbar[cc].(…).lep`, made FeynRules drop the vertex without a word.
- **Writing indices yourself.** You may write every index yourself: `T[a, i, j]` for T^a_ij.
- **Complex couplings.** A complex coupling is `[re, im]` (or `"0.2+0.1j"`). It becomes a complex FeynRules parameter built from real parts `<name>re` and `<name>im`. "+ h.c." conjugates it. Results hold `<name>` and `conjugate(<name>)`. Give it `[re, im]` in points.
- **Symbolic charges.** `"charge": "QF"` or `"QF + QS"` (gauge `qed`, `qed+qcd`): each symbol is a model parameter (its value from `parameters`, else 1), and the results keep it, so one run covers every charge assignment. The field is named `X` / `X~` (the sign of its charge is not known). The output's `charges` lists them.
- **Massive vectors.** `"spin": 1` is a real, neutral Proca vector (kinetic and mass terms generated); write its index in the interactions, `"Vx[mu] FHbar.Ga[mu].(gL PL + gR PR).f + h.c."`, `"gSV/2 S Vx[mu] Vx[mu]"`. Build the FeynArts model with `feynman_gauge=false` (it has no Goldstone); in loops its propagator is −i g/(k² − M²). A real V coupling to F̄₁F₂ + h.c. sees both loop orientations: its self-energy is twice a W's. With a `"charge"` the vector is a charged W (gauge `qed`): −½|D_μW_ν − D_νW_μ|² + M²|W|² − iκeQ F^{μν}W*_μW_ν, `"kappa"` defaulting to 1 (the Yang–Mills γWW vertex). `"goldstone": "Gp"` adds its would-be Goldstone (W's charge and mass), the γW*Gp mixing, and the Goldstone Yukawa of each `"Wp[mu] Fbar.Ga[mu].(gL PL + gR PR).f + h.c."` ([Lavoura] eq. 49): W and Gp loops are then the 't Hooft–Feynman-gauge ones wherever no ghost couples (the photon on the W and Goldstone lines of f₁ → f₂γ). S → VV through a W needs ghosts: use the SM (`model="SM"`).
- **Levi-Civita.** `Eps[mu, nu, rho, sig]` in a spec has ε^{0123} = +1 (Tr[γ^μγ^νγ^ργ^σγ₅] = −4iε^{μνρσ}), e.g. S F F̃ as `"-gT/8 Sz Eps[mu, nu, rho, sig] FS[A, mu, nu] FS[A, rho, sig]"`. FeynRules and the UFO have ε^{0123} = −1, so the `.fr` carries `(-Eps[...])` and `notes` says so; the UFO (MadGraph) and the FeynArts model (FeynCalc) both describe the stated operator. In a `.fr` written by hand, `Eps` is FeynRules'.
- **Mass names.** FeynArts' SM mass symbols (`MS`, `MB`, `MZ`, `ME`, ...) are refused: FeynCalc renames them (`SMP["m_s"]`), and the result comes back in another symbol.
- **FeynCalc's shorthand heads.** `QP`, `GP`, `SP`, `FV`, `MT`, `GA`, `CA`, `CF` and the like are refused as field, mass, parameter and charge names: FeynCalc reads them as its own objects (a charge `QP` comes back as `QuarkPropagator`).

Under gauge `sm` a field couples to the photon and the Z only through
SM.fr's covariant derivative, which reads the hypercharge Y (Q = T3 + Y).
A charged field that is not in a doublet is an SU(2) singlet, so Y = Q:
`LagrangianToFeynRules` sets it when `hypercharge` is left out and says so in
`notes`, and refuses a `hypercharge` that contradicts the charge. (A
"charge −1" singlet without Y has no photon or Z vertex at all.) A
hand-written `.fr` on SM.fr needs `QuantumNumbers -> {Q -> q, Y -> q}` for
a singlet; `WriteFeynArtsModel`'s `photon` lint fails any charged field
with no photon vertex.

By hand, write a **standalone** FeynRules `.fr` and pass it to
`WriteFeynArtsModel` with `load_sm=false`. Start from a template, each
tested end to end. Copy it, rename the fields, and keep the structure.

| Template | For | WriteFeynArtsModel |
|---|---|---|
| [`toy_model.fr`](toy_model.fr) | QED-charged new fields: a neutral scalar, a charged fermion with scalar and pseudoscalar Yukawas, a light charged fermion with an off-diagonal chiral Yukawa, a coloured charged scalar (loop-induced decays, dipoles) | `load_sm=false`, `lagrangian="LToy"` |
| [`scalar_model.fr`](scalar_model.fr) | scalars with no gauge group | `load_sm=false`, `lagrangian="LScal"` |
| [`sm_addon_doublet.fr`](sm_addon_doublet.fr) | a new SU(2) doublet added to the SM (W, Z self-energies, oblique parameters) | `load_sm=true`, `lagrangian="LSM + LPhi2"` |

A self-energy at zero momentum is computed with that value in
`OneLoopAmplitude`'s `invariants` (`{"p1.p1": 0}`). Substituting `pp -> 0`
afterwards is refused: the PV reduction divides by p².

```
WriteFeynArtsModel(model_path="mytoy.fr", lagrangian="LToy", load_sm=false, name="MyToy")
OneLoopAmplitude(model="<name>.manifest.json", process="X0 > a a", ...)
```

Use the manifest's particle names in `process`: the `ParticleName` /
`AntiParticleName` values, e.g. `X0`, `Lv-`, `a`.

## What FeynRules needs, and silently misreads

| Write | Not | Why |
|---|---|---|
| `M$ModelName = "MyToy";` | `$ModelName`, `Declare[...]` | not FeynRules syntax (`WriteFeynArtsModel` refuses it) |
| `S[1] == {ClassName -> X, ...}` | `X == {ClassName -> X, ...}` | the key is the field type plus a number; without it FeynRules drops the class and only SM.fr's fields remain (`WriteFeynArtsModel` refuses it) |
| class names like `X`, `Lv`, `Sq`, `phi` | `S`, `F`, `V`, `U`, `T`; `E`, `I`, `N`, `C`, `D`, `O`, `K` | FeynArts' field heads; Mathematica built-ins (`E` is e = 2.718..., and the field vanishes) |
| `Mass -> {MX, 300.}` in the class | a separate mass parameter only | the class needs its mass symbol and a value |
| `QuantumNumbers -> {Q -> -1}` and `DC[...]` in the kinetic term | a charge alone | the photon vertices come from the covariant derivative |
| `Indices -> {Index[Colour]}` with `IndexRange[Index[Colour]] = NoUnfold[Range[3]]` | a hand-written factor 3 | the colour sum is done by FeynArts/FeynCalc |
| `X Lvbar.(cL ProjM + cR ProjP).lf + HC[X Lvbar.(cL ProjM + cR ProjP).lf]` for a coupling between two different fields | the term alone | the hermitian conjugate is not added for you; `ProjM` = P_L, `ProjP` = P_R |
| `Lvbar.Ga[mu].DC[Lv, mu]`, `Lvbar.Lv`, `Lvbar.Ga[5].Lv`, `Lvbar.ProjP.Lv` | `Phibar[F] . F`, `Fbar[s] F[s]` | `Lvbar` is the automatic conjugate of `Lv`; `.` joins spinor indices |
| a coloured fermion with **every** index written, no dot: `Sc[c] Tqbar[s1, c] (yL ProjM[s1, s2] + yR ProjP[s1, s2]) lep[s2]` | `Sc[c] Tqbar[c].(yL ProjM + yR ProjP).lep` | an index written on a dot chain is misread: FeynRules drops the vertex (`interactions` lint) and writes an empty generic coupling (`generic` lint) |
| `Sqbar[cc] Sq[cc]`, `DC[Sqbar[cc], mu] DC[Sq[cc], mu]` for a scalar with indices | `Sqbar Sq`, `Sq^dag Sq` | FeynRules contracts a fermion's indices inside `Lvbar.Lv` but not a scalar's: the colour is left untied at every vertex (N_c per vertex; the `index_deltas` lint) |
| `LToy := L1 + L2 + ...` and `lagrangian="LToy"` | terms left out of the sum | a field in no vertex is reported by the `model` lint |
| `L := a +` (newline) `b;` | `L := a` (newline) `+ b;` | a line starting with `+`/`-` begins a new statement and the rest of the sum is lost (refused) |
| `load_sm=false` with your own photon | `load_sm=true` | SM.fr would add a second photon |

## When the lint fails

- `index_deltas`: a vertex leaves a field's index untied. Write the
  scalar's indices out (`Sqbar[cc] Sq[cc]`); the UFO has the same defect.
- `model`: a declared field is missing from the model or sits in no
  vertex. Check the class key, the field's spelling in the Lagrangian, and
  that the term is part of the total.
- `vertices`: FeynArts and the UFO written from the same Lagrangian
  disagree. Usually a misread interaction term (see `interactions`), else a
  FeynRules-side problem; report it.
- `interactions` (a LagrangianToFeynRules `.fr`): a coupling of the interaction
  terms is in no vertex -- FeynRules dropped the term. Rewrite it as above.
- `generic`: a generic coupling with an empty Lorentz structure, the trace
  of a vertex FeynRules could not express.
- `gauge`: Feynman gauge needs a ghost for every massive or self-interacting
  vector. A QED-only toy needs none.
- `loads`: FeynCalc's FeynArts could not load the model. The messages say
  which coupling.

## Gluons, or an add-on to the SM

Gluons alone (colour octets, a chromo-dipole): `LagrangianToFeynRules` gauge `qcd`
or `qed+qcd`. Electroweak bosons, or new fields coupled to SM
fermions, are easier as an add-on (`sm_addon_doublet.fr`): `load_sm=true` and
`lagrangian="LSM + LNew"`. Use SM.fr's class names (`l`, `uq`, `dq`, `H`, `G`,
`Phi` ...) and do not redeclare them; number new classes past SM.fr's (the
template lists them). SM.fr's couplings appear in results as `e`, `sw`, `cw`,
`gs`. Never `Get[...]` SM.fr from the .fr: `load_sm=true` loads it.

For the new fields' contribution alone (an oblique parameter, a BSM
correction to an SM process), keep SM particles out of the loop with
`OneLoopAmplitude`'s `exclude_particles` -- for a new scalar doublet
`["S[1|2|3]", "F[_]", "V[_]", "U[_]"]`, as the template's test does --
otherwise every SM loop (with CKM entries, all fermion masses) comes along.
