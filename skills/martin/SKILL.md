---
name: martin
bundle: martin
description: Compute one- and two-loop amplitudes with MaRTIn (QGRAF + FORM) from a UFO model — writing the MaRTIn model (four-fermion operators included), choosing how a diagram is evaluated (UV poles, a small-momentum expansion, tree level), reading the result, checking it, and turning poles into MS-bar counterterms, beta functions and operator anomalous dimensions. Use whenever the user mentions MaRTIn, QGRAF model files, a FORM model file (model_NAME), UV poles, counterterms, renormalisation, beta functions, anomalous dimensions, operator mixing, Wilson coefficients, matching or threshold corrections at one or two loops, effective four-fermion operators, or loop calculations from a UFO. Also use before trusting any MaRTIn number — several of its failure modes produce a result rather than an error.
---

# MaRTIn: loop amplitudes you can trust

MaRTIn (arXiv:2401.04033) generates diagrams with QGRAF, inserts Feynman
rules from a FORM model file, and integrates — but only **vacuum**
integrals. Everything with external momenta is first expanded into them.
Its model files are read by position, with nothing checked, and a run
that fails can look like one that succeeded. The heptapod tools close
those gaps; this skill covers the judgment calls they cannot make.

```
UFO ──[WriteMartinModel]──▶ models/{qgraf,form} ──[RunMartin]──▶ diasum.sav ──┬─[CompareMartinResults]──▶ equal / different
             └─[LintMartinModel]─┘   (hand-written models)                     ├─[DecomposeMartinResult]─▶ coefficients in a basis
                                                                              └─[RenormaliseMartin]─────▶ δZ, β, γ
```

`WriteMartinModel` and `LintMartinModel` need nothing installed. The
others are in the `martin_run` bundle, which needs `martin_path`,
`qgraf_path` and `form_path` (and GNU awk).

## 1. The model: generate it, don't edit it

**From a Lagrangian** (a toy theory stated in a task): `LagrangianToFeynRules` writes
the `.fr` from the fields and interaction terms (gauge group, kinetic and mass
terms generated); compile it with `FeynRulesToUFO` using the `next`
arguments it returns (or pass the spec to `FeynRulesToUFO` as `lagrangian_spec`), then `WriteMartinModel` on the UFO. To write the
`.fr` by hand, start from a tested template:
`references/toy_model.fr` (QED with its own photon, a neutral scalar, a
charged fermion, a coloured charged scalar), `scalar_model.fr` (no gauge
group), `sm_addon_doublet.fr` (a doublet added to SM.fr, `load_sm=true`,
`lagrangian="LSM + LPhi2"`). Class keys are `S[1] == {ClassName -> X, ...}`, never
`X == {...}`, and never class names `S`, `F`, `V`, `E`, `I`, `N`, `C`, `D`:
FeynRules drops such classes silently, and `FeynRulesToUFO` refuses the file.

**Write the model from the UFO** with `WriteMartinModel`. Every vertex
gets its own explicit rule, so the position-paired lists that make
hand-written MaRTIn models silently wrong (`FF`/`VERTICES`, the generic
coupling lists) do not exist. The output's `fields` map gives the QGRAF
names to use for legs (`t~` → `ftbar`, `W+` → `fWp`, `g` → `fg`).

What a generated model is, and is not:

- **Feynman gauge only**, with the UFO's ghosts. MaRTIn's `GAUGE*`
  variables do nothing to it. A gauge-parameter-independence check needs a
  hand-written model with ξ (MaRTIn's own SM has them).
- **Never name it `SM`** (refused). MaRTIn falls back to the directories in
  `~/.martin.conf` for a model it cannot find, and they usually hold its own
  `model_SM`. `RunMartin` refuses to run if a model the problem names is
  not in the given models directory, for the same reason.
- **Refused:** Majorana fermions, spin > 1, colour beyond triplets and
  octets, tensor four-fermion operators (σ^{μν}⊗σ_{μν}). These need MaRTIn
  features the writer does not use.
- **Four-fermion operators are written** (see §2b), scalar and vector
  ones, any colour, identical fermions included.
- **Fermion-number violation** (a leptoquark's `ū^c e` coupling, a
  diquark) is refused by default. `drop_unsupported=True` writes the model
  without those vertices and lists each one as `DROPPED` in `notes`.
  **Before using such a model, check every dropped vertex against your
  process:** if its fields can run in your loop, the result is missing
  diagrams and is wrong *without any error*. Example: dropping the S1
  leptoquark's `[u, e-, S1~]` is harmless for the gluon self-energy, and
  makes the up-quark self-energy wrong.
- **Coloured external scalars** have no external-leg rule (the linter
  warns). As internal lines they are fine.

**Editing a hand-written model** (MaRTIn's SM, a model from a paper): run
`LintMartinModel` after *every* edit. It checks the positional lists,
declarations, rule coverage and line lengths, and returns no findings on a
generated model. It cannot see two vertices of the same kind swapped, or
a wrong coupling value. Only a physics check (§4) can.

## 2. The run: what MaRTIn can compute, and how to ask

`quantity` chooses how diagrams become vacuum integrals:

| `quantity` | What you get | Valid when | Defaults |
|---|---|---|---|
| `uv` | **1/ε poles**, exact at one loop. Infrared rearrangement: every line gets mass `mIRA`. | Any kinematics. At **two loops** the poles also need IRA's mIRA counterterms (Chetyrkin–Misiak–Münz), which are **not added**. | `order` = superficial degree of divergence; `eplim` −1 |
| `expansion` | Poles **and finite parts**, as a Taylor series in the external momenta: the **hard region**. | External momenta ≪ the heavy masses. With only heavy lines in the loop it is the full amplitude; with light or massless lines it is the **matching coefficient** (IR regions dropped, IR divergences as 1/ε poles — they match the EFT's UV poles). Massless loop lines are fine. | `order` 2, `eplim` 0 |

`order` is the number of powers of external momenta kept. The `uv`
default is the most powers a renormalisable one-loop pole can have, e.g. 2
for a boson self-energy (the p² pole) and 0 for a fermion–boson vertex.
Raise it for non-renormalisable operators.

**Choose the γ5 scheme up front.** NDR (the default) stops on a γ5 in a
closed fermion trace. Any W or Z coupling to a fermion loop, or an open
line through a W vertex, needs `scheme="sNDR"` (or HV, LARIN). The
failure hint says so, but it costs a run.

**Select diagrams with QGRAF**, not by post-processing:
`qgraf_extra="true = iprop[fS1, 1, 2] ;"` keeps diagrams with one or two
S1 propagators. This is how you isolate one particle's contribution.
Keep `qgraf_options="onepi"`: IRA and the expansion both need 1PI
diagrams.

**Colour.** MaRTIn's `docolour` stops on a colour trace with open
adjoint indices. That is any quark or scalar loop with three or more
external gluons, `tr(TᵃTᵇTᶜ)`. Project the colour structure before it
runs, in the `PRECOLOUR` fold. External legs are still negative numbers
there:

```
repeat;
  id Tcol(?a,-1,?b) = Tcol(?a,18,?b);   id Fcol(?a,-1,?b) = Fcol(?a,18,?b);
  id Tcol(?a,-2,?b) = Tcol(?a,19,?b);   id Fcol(?a,-2,?b) = Fcol(?a,19,?b);
  id Tcol(?a,-3,?b) = Tcol(?a,20,?b);   id Fcol(?a,-3,?b) = Fcol(?a,20,?b);
endrepeat;
multiply Fcol(18,19,20);
```

This projects onto f^{abc}. The result is then multiplied by
f^{abc}f^{abc} = N(N²−1), which shows up as `nc^3 - nc`.

**Tree level** is `loops=0` with `quantity="expansion"` (`order=0` for
the leading term). It gives an operator's tree structure, the basis for
the projections in §5, and the matching of a heavy exchange at low
momentum. A tree diagram is not 1PI, so no `onepi` is applied.

**A failed run is `status: "failed"`**, with each failing diagram's FORM
message and a hint. Never read results from a run that did not return
`ok`. `martin.py` itself exits 0 on failure, so its exit code tells you
nothing.

## 2b. Four-fermion operators

QGRAF cannot generate a local four-fermion vertex. `WriteMartinModel`
therefore writes each one the way MaRTIn's manual prescribes: two
bilinear vertices joined by an **auxiliary contact line** (`aux1`, `aux2`,
…). The line carries a metric for V⊗V or 1 for S⊗S, an adjoint index for
octet⊗octet colour, and no denominator. Crossed colour is rewritten
exactly by SU(N) completeness.

- **`insertions`** in `RunMartin` counts operator insertions: 0 by
  default, so an SM process in an EFT model has no operator diagrams;
  1 for a single insertion. With operators in the model, `onepi` is
  replaced by "no bridge of a physical field". An operator's contact line
  can be a bridge of a diagram that is 1PI in the real theory.
- **The default `uv` order adds 2 per insertion**: a dimension-six
  coefficient has mass dimension −2.
- **Identical fermions:** the UFO carries every pairing of the legs, each
  i·S·C, MadGraph's convention. The writer keeps one, divides by S, and
  refuses a vertex whose pairings are not images of each other. QGRAF
  then supplies the contractions and their Fermi signs.
- **The sign convention is checked by physics:** the tree-level W
  exchange at low momentum equals C₂·O₂ with the textbook
  C₂ = −g²V_ud V*_cs/(2M_W²). Do the same matching for a new operator
  basis before trusting it.

## 3. Reading the result

See `references/reading_results.md` for every object in the output. In
short:

- The result is the **sum of diagrams with the model's Feynman rules,
  i's included**: i × (amputated 1PI function), contracted with external
  wavefunctions. For example, the top loop in the gluon self-energy is
  `+1/24 i π⁻² G² ε⁻¹ (ε·q ε*·q − q² ε·ε*)`, which is iΠ^{μν}ε_με*_ν
  with Π = −g²T_F/(12π²ε).
- `1/(16π²)` per loop is already included (the `pi^-2`); d = 4 − 2ε, and
  ε is `ep`.
- `eM(M)` is (μ/M)^{2ε}. Expand it with MaRTIn's recommended FOLD5 rule,
  or set it to 1 for poles. `RunMartin` sets `eM(mIRA) = 1` for `uv`.
- `mIRA²` terms in a `uv` result are IRA artifacts, cancelled by its
  counterterms. They are not physics.
- Couplings are the UFO's parameters (`G`, `eex` for the UFO's `ee`,
  `sw`, `yt`, `I2x33`, …). The output's `symbols` map gives every rename.

## 4. Checking it

A result being produced is not evidence that it is right. Check every new
model, and every model after a change:

1. **Against an independent model**, with `CompareMartinResults`. A
   generated SM reproduces MaRTIn's hand-written SM term by term (the
   regeneration test). To compare two models you need: field names inside
   arguments mapped (`wp` → `fWp`); masses set to **distinct rationals**,
   because symbolic `1/(M1²−M2²)` never cancels the other side's
   `−1/(M2²−M1²)`; light-fermion masses aligned (a massive light-quark
   loop keeps a log that a massless one does not); and rules given **in
   order** (`vev → …eex…` before `eex → e`). `opposite_sign` for every
   process is a convention difference. For some processes only, it is a
   bug.
2. **Against gauge invariance**, when no other model exists (BSM):
   transversality of a gauge-boson self-energy; no M² g^{μν} pole (a wrong
   seagull leaves one); ratios fixed by symmetry. A complex scalar
   triplet gives exactly ¼ of a Dirac triplet in both the gluon
   self-energy and the three-gluon vertex, in the same run.
3. **Pick processes that can fail.** A self-energy contains each
   momentum-dependent vertex twice. Flipping the sign of every vertex
   momentum leaves every SM and leptoquark self-energy unchanged. A vertex
   function with an odd number of momentum-dependent vertices (t̄tg, bW→t,
   three-gluon) catches it. Make at least one check a vertex
   function.

## 5. Counterterms and running

`RenormaliseMartin` reads MS-bar counterterms off `uv` runs, and
`DecomposeMartinResult` writes any result in a basis of tree-level runs.
Both project in **four dimensions**, through traces taken leg by leg. So
Fierz-related structures are recognised, evanescent ones drop out, and
anything outside the basis is reported (`complete: false`). Never read
coefficients from an incomplete decomposition.

| Want | Runs | Mode |
|---|---|---|
| field/mass counterterm | self-energy, `uv` | `field`, `kind` fermion/vector/scalar |
| coupling β | vertex `uv` + its tree (`loops=0`), legs' δZ | `vertex` with `coupling`, `legs` |
| operator mixing γ | insertion `uv` (`insertions=1`, all coefficients symbolic) + its tree, legs' δZ | `mixing` with `operators`, `legs` |
| matching coefficient | heavy exchange (tree or loop) + operator trees | `DecomposeMartinResult` |

- **Give the legs as `legs`**: one entry per kind of external field,
  `[{"dZ": <its field dZ>, "n": <how many legs>}]`. Four quarks are
  `[{"dZ": dZq, "n": 4}]`, and φψ̄ψ is `[{"dZ": dZφ, "n": 1}, {"dZ": dZψ, "n": 2}]`.
  The tool forms ½ Σ n δZ and returns it as `legs_dZ`. (`legs_dZ` written
  out by hand is still accepted, but the ½ is easy to misapply.) Take each
  δZ from a `field` run in the same model and gauge. Field counterterms are gauge dependent; only the
  combinations (β, γ) are not.
- **Restrict to the interaction you are renormalising** with QGRAF:
  `true = iprop[fg, 1, 1] ;` for one-gluon QCD corrections, or exclude
  the electroweak bosons with `iprop[...,0,0]`.
- **One loop only.** Finite parts and two-loop anomalous dimensions depend
  on the evanescent operators, which the four-dimensional projection
  discards. Two-loop `uv` poles also lack IRA's counterterms.
- **β and γ assume x₀ = μ^{kε} Z x** with k = 1 for gauge and Yukawa
  couplings. Pass `weights={"lam": 2}` for a quartic.
- **Pinned by tests:**
  - quark δZ = −C_F g²/16π²ε and δm = −3C_F m g²/16π²ε;
  - QCD β₀ = 11 − 2n_f/3, from the generated SM;
  - current–current γ = (α_s/4π)[[−6/N, 6], [6, −6/N]];
  - ΔS=2 γ = (α_s/4π)(6 − 6/N).

  Reproduce the closest of these in your model before a new calculation.

See `references/renormalisation.md` for the conventions and a worked
example.

## Before a calculation

1. Which **fields** run in the loop? Are any of their vertices `DROPPED`?
2. **Poles or finite parts?** Poles → `uv`. Finite parts → `expansion`:
   are the external momenta small against the heavy masses, and do you
   want the full amplitude (all loop lines heavy) or the hard part (a
   matching coefficient)? A loop of light lines alone gives 0 here.
3. Does a **γ5** reach a trace or an open W line? → `sNDR`.
4. **Three or more external gluons** on a quark or scalar loop? → project
   the colour in `PRECOLOUR`.
5. **Two loops with `uv`?** The IRA counterterms are yours to add.
6. **Operators?** How many `insertions`, and has the basis been matched
   at tree level (a known exchange, §2b)?
7. **Counterterms?** Is the QGRAF selection the interaction you mean, are
   the legs' δZ from the same model and gauge, and is the decomposition
   `complete`?
8. Which **check** (§4) will this result face, and can it fail?

## Reference files

- **`references/reading_results.md`**: every object in MaRTIn's output
  (spinors, `DIRAC` strings, polarisations, `eM`, colour), and how the
  generated model's names map to the UFO's.
- **`references/renormalisation.md`**: counterterm conventions, the β and
  γ formulas, and the current–current operators worked end to end.
