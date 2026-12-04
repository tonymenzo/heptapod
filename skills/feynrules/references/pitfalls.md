# Pitfalls catalog (feynrules)

Pitfalls that bite while writing the `.fr` and compiling the UFO.
For failures that appear once MG5 is running, see the `mg5` skill.

## P1. Duplicate mass/width parameter

**Symptom (MG5):** `name MX define multiple time. Please correct the UFO model!`

**Cause:** Particle class `Mass -> {MX, val}` auto-declares `MX`. Adding another entry in `M$Parameters` with the same name produces a duplicate.

**Fix:** Remove from `M$Parameters`. Only add to `M$Parameters` with `ParameterType -> Internal` if the mass is a derived quantity (e.g., `MZprime = gx * vx`).

The same error has a second cause: two indexed External parameters on one `BlockName`. FeynRules writes the components of the second one twice (`name zS1 define multiple time` for `yS` and `zS`, both `Indices -> {Index[Generation]}`, both in block `NPYUK`). Give each indexed parameter its own `BlockName`. An SM parameter redeclared External does the same: `lam` in your `M$Parameters` gives `name lam define multiple time`. Use a new name.

## P2. Coupling with no interaction order

**Symptom (MG5):** `Some couplings have '1' order. This is not allowed in MG.`

**Cause:** A coupling expression contains only BSM parameters (no `ee`, `gs`, SM Yukawas) and FeynRules has no order to assign. Falls back to a placeholder `{'1':1}`.

**Fix:** Two changes in the `.fr`:

1. Declare an `NP` order block:
   ```mathematica
   M$InteractionOrderHierarchy = {{QCD,1},{QED,2},{NP,1}};
   M$InteractionOrderLimit     = {{QCD,99},{QED,99},{NP,99}};
   ```

2. Tag every BSM external parameter:
   ```mathematica
   gNew == { ParameterType -> External, ..., InteractionOrder -> {NP, 1} }
   ```

Mixed BSM×SM couplings (like `eps * ee`) inherit the right combined order automatically.

**Verification:** After regenerating UFO, `grep "'1':1" UFO/couplings.py` must return nothing.

## P5. Lorentz index `mu` collides with muon name

**Symptom:** Compilation OK but Feynman rules contain wrong propagator structures, or runtime errors deep in FeynRules.

**Cause:** FR's `Ga[mu]`, `del[psi, mu]`, and `FS[A, mu, nu]` all use `mu` as a Lorentz index symbol. The SM particle class also defines `mu` as the muon field. FR resolves by context, but you can construct ambiguous expressions.

**Defensive pattern:** Use distinct Lorentz index letters in BSM Lagrangian terms, e.g.
```mathematica
LphiAA := gphiAA phid Aprime[lor1] Aprime[lor1];
LFmunu := -1/4 FS[Aprime, lor1, lor2] FS[Aprime, lor1, lor2];
```
or just rebind the Lorentz indices inside `Block[{...}, ...]`.

## P6. Self-conjugate vector — Stuckelberg vs broken U(1)'

**Symptom:** Hidden U(1)' models compiled without the dark Higgs scalar give massless dark photon (or weird unitarity violations at high energy in cross sections).

**Cause:** A massive vector field needs a Higgs (or Stückelberg field) for its longitudinal mode. FR `Mass -> {MA, val}` simply gives the vector a Proca mass term, which is fine for tree-level cross sections but unphysical at high energies. Also the goldstone doesn't appear automatically.

**Practical guidance:** For LHC-scale processes with $\sqrt{s} \gg M_{A'}$, the longitudinal mode must be present. For low-energy ($\tau$ decays, $B$-meson decays) the Proca mass is fine. If in doubt, write the dark Higgs explicitly.

## P7. ChiralProjector convention

**Symptom:** Wrong sign on chiral coefficient or coupling appears as $g_L$ when you wanted $g_R$.

**Reference:**
- `ProjM = (1 - γ⁵)/2 = P_L`
- `ProjP = (1 + γ⁵)/2 = P_R`

For a scalar bilinear $\bar\psi_L \chi_R = \bar\psi\,P_R\,\chi$ → `psibar.ProjP.chi`.
For a current $\bar\psi_L\,\gamma^\mu\,\chi_L = \bar\psi\,\gamma^\mu\,P_L\,\chi$ → `psibar.Ga[mu].ProjM.chi`.

## P9. FR_PATH not propagating to MCP server

**Symptom:** Heptapod `FeynRulesToUFO` errors with `FeynRulesPath must be a directory. Got: /path/to/FeynRules_v2.X.X` despite the env var being set in your shell.

**Cause:** The MCP server runs in its own process and doesn't inherit shell env vars set after server startup.

**Fix:** Set `FR_PATH` in the MCP server's launch environment (e.g., in `~/.claude/mcp.json` or a wrapper script). An agent that hits this reports it as a blocked step rather than running wolframscript around the tool.

## P10. Lagrangian name assumed, or the SM added when it shouldn't be

**Symptom:** A UFO directory is produced and the tool reports success, but it holds only `__init__.py`, `function_library.py`, `object_library.py`, `propagators.py` and `write_param_card.py` — no `particles.py`, `vertices.py`, `couplings.py` or `parameters.py`. MG5 then fails to import it, or imports a model with no physics in it.

**Cause:** `LBSM` is a convention of one model, not of FeynRules. The generator used to hardcode `WriteUFO[LSM + LBSM, ...]`, so any model naming its total Lagrangian something else (`LNP`, `LTot`, `LLeptoQuark`, or only defining the pieces) left `LBSM` as a free symbol. `WriteUFO` writes its boilerplate regardless of whether vertex extraction found anything, and the script exited 0.

**Fix:** Pass the Lagrangian explicitly — `lagrangian="LSM + LNP"`, or `"LSM + LkinS1 + L1YukRR"` if the model never sums its pieces. Omit it and the tool reports the Lagrangian-like symbols the model actually defines rather than guessing. For a model that does not extend the Standard Model, also set `load_sm=false`; `LSM` is otherwise loaded and added unconditionally.

## P11. Two FeynRules checks that fail for the Standard Model

**Symptom:** `quadratic_diagonal` fails and `kinetic_norm` is inconclusive on a model that looks fine.

**Cause:** Neither is about your model. `CheckDiagonalQuadraticTerms` runs over `GetQuadraticTerms` — kinetic + mass + mixing — *without* the scalar–vector `DeleteCases` that `CheckDiagonalKineticTerms` applies, so it reports the R_ξ gauge–Goldstone mixing term (`∂_μ G^± W^∓μ`) present in any spontaneously broken gauge theory. `CheckKineticTermNormalisation` expects a ∓1 coefficient (∓1/2 for a real field), which does not apply to a Weyl fermion, so it trips on the SM's massless neutrinos `{ve, vm, vt}` and on any model with new chiral matter.

**Fix:** Nothing to fix, and nothing to see — both are off by default. The default set is `hermiticity`, `kinetic_diagonal`, `mass_diagonal`, `mass_spectrum`, each of which passes for the SM alone, so a failure from any of them is about your model. If you do want the other two, pass `checks="all"` and set `baseline_compare=true`: that runs the whole set against `LSM` alone as well and marks shared results as inherited, so `new_failures` still lists only what your model introduced. It costs a second pass of every check.

## P12. Wolfram 14+ needs FeynRules patched

**Symptom:** `SetDelayed::write ... is Protected`, then `Table::iterb: IndexRange[Index[Spin]] ...` and malformed `ISUMObject` names. The UFO export hangs or produces broken output.

**Cause:** Wolfram 14 made `Commutator` and `MatrixSymbol` Protected built-ins. FeynRules 2.3.49 (2021) redefines both.

**Fix:** Apply FeynRules upstream PR #6 (unprotect/reprotect around the redefinitions in `Core/ExtractVertexTools.m`), or run on Wolfram ≤ 13.x. The generator warns on ≥ 14 and defaults `add_decays` off there, since the 1→2 partial-width routine is also broken — let MadGraph compute widths from the UFO instead.

## P13. Diagonality checks fail for a model with a mixing angle

**Symptom:** `mass_diagonal` (sometimes `kinetic_diagonal`) fails and `mass_spectrum` comes back inconclusive. The detail names a cross term between two mass eigenstates whose coefficient contains mixing-angle parameters:

```
Non diagonal mass term found: ca H H2 lamHS sa vev^2 + ...
```

**Cause:** The checks are not symbolic. `CheckDiagonalMassTerms` and `CheckDiagonalKineticTerms` evaluate each cross term's coefficient at the model's declared parameter values and fail when it is not zero there. They do not know how the angle is related to the potential. When the angle and the potential's couplings are all External, nothing ties them together, so the cross term is non-zero at almost every parameter point, and the UFO's "mass eigenstates" are not mass eigenstates.

**Fix:** Write the potential in the *inverted* parametrisation. Make the physical masses and the angle External, and make the potential's couplings Internal functions of them. For a singlet `Ss = vs + sa H + ca H2` mixed with the doublet, with `V = -muh2 |Phi|^2 + lamh |Phi|^4 - muS2/2 Ss^2 + lamS/4 Ss^4 + lamHS/2 |Phi|^2 Ss^2`:

```mathematica
lamh  == { ParameterType -> Internal, Value -> (ca^2 MH^2 + sa^2 MH2^2)/(2 vev^2), InteractionOrder -> {QED, 2} },
lamS  == { ParameterType -> Internal, Value -> (sa^2 MH^2 + ca^2 MH2^2)/(2 vs^2),  InteractionOrder -> {QED, 2} },
lamHS == { ParameterType -> Internal, Value -> sa ca (MH^2 - MH2^2)/(vev vs),      InteractionOrder -> {QED, 2} },
muh2  == { ParameterType -> Internal, Value -> lamh vev^2 + lamHS vs^2/2 },
muS2  == { ParameterType -> Internal, Value -> lamS vs^2 + lamHS vev^2/2 }
```

The cross term is then zero at every parameter point, and `kinetic_diagonal`, `mass_diagonal` and `mass_spectrum` pass. If a cross term survives this, it is a real defect: most often a replacement rule that did not match, or a field with two kinetic terms.

Do not tune the default angle until the check passes. It passes at that one point, and the UFO is wrong for every other parameter card.

**Do not disable the whole check family over this.** `mass_spectrum` compares the declared mass of each state against the one the Lagrangian produces. Do not fall back to `checks="hermiticity"`: a sign error in a scalar mass matrix leaves the model hermitian, compiling and with the right interactions, and only `mass_spectrum` finds that the declared mass differs from the Lagrangian's pole.

## P14. Gauge is inherited silently from `SM.fr`

**Symptom:** The compiled UFO carries far more vertices than the model has interactions, and the extra ones involve fields nobody declared:

```
ghWp ghWp~ Zp        G0 G0 Hd        Zp G- G+        Gd Gd H
```

One model reviewed 97 "new physics" vertices this way, could not tell physics from bookkeeping because the inventory presented them intermixed, and discovered the gauge only after the fact. Its real split was 122 physical against 138 gauge artefacts.

**Cause:** `FeynmanGauge` is a plain global assigned inside `SM.fr` itself (`FeynmanGauge = True;`, the default there since FeynRules v1.4.2). An add-on loaded alongside it inherits Feynman gauge without deciding to, and inherits a Goldstone and ghost sector with it. Nothing in FeynRules announces this, and it is invisible in the `.fr` the author wrote.

Because `SM.fr`'s Lagrangians are all `SetDelayed`, they read `FeynmanGauge` when they are *used*, not when they are read — so the value in force is whatever it is at the moment the total Lagrangian is evaluated. `LHiggs` and `LYukawa` drop the Goldstones through their own `feynmangaugerules`, and `LGhost` collapses to the QCD ghost term, so one symbol governs the whole SM side.

**Fix:** Decide it explicitly. `FeynRulesToUFO` and `ValidateLagrangian` take `feynman_gauge`; setting it false gives unitary gauge, which is conventional for a tree-level UFO, and MadGraph ignores the Goldstone and ghost vertices either way. Measured on a bare `SM.fr` add-on, the total Lagrangian goes from 272 terms to 150.

Setting `FeynmanGauge = False;` at the top of your own `.fr` also works with these tools. They load `SM.fr` first and your file second, so your assignment comes after `SM.fr`'s, and the Lagrangians read it when they are evaluated. `feynman_gauge`, when you pass it, is applied after both files and wins over either.

Whatever you choose, the gauge actually used now comes back in the result as `gauge`, and `vertex_inventory` splits its counts into `physical` and `gauge_artifact`, so this is visible rather than inferred.

## P15. The Levi-Civita sign differs between FeynRules/UFO and FeynCalc

**Symptom:** A CP-odd interference (an `Eps` operator against a γ⁵ coupling) has opposite signs in MadGraph and in a FeynCalc calculation of the same model.

**Cause:** FeynRules' `Eps` and the UFO's `Epsilon` (ALOHA, MadGraph) have ε^{0123} = −1; FeynCalc with `$LeviCivitaSign = −1` (its default, which every heptapod FeynCalc program sets) has ε^{0123} = +1, with Tr[γ^μγ^νγ^ργ^σγ⁵] = −4iε^{μνρσ}. FeynArts passes `Eps` through unconverted, so one `.fr` written to both describes operators of opposite sign.

**Fix:** Nothing to do with heptapod's tools. `WriteFeynArtsModel` writes each four-index `Eps` of the `.fr` negated into the FeynArts model (the manifest's `levi_civita` says so), and an `Eps` in a `LagrangianToFeynRules` spec has ε^{0123} = +1 and is written to the `.fr` as `(-Eps[...])`. A `.fr` written by hand is in FeynRules' convention: write `Eps` there with ε^{0123} = −1 in mind.

## P16. A fermion written with some but not all of its indices

**Symptom:** The model compiles. Then one of these: hermiticity fails, MadGraph refuses the UFO, a vertex you wrote is missing, or every check passes and the UFO has vertices your term does not have. `yS Sx lbar[ff].l[ff]` gave nine `Sx l l` vertices, six of them lepton-flavour violating, with all four checks green and a clean MadGraph import. `yS Sx lbar.l` gives the three diagonal ones.

**Cause:** FeynRules fills a fermion's indices from the left, and the spin index comes first. `l` and `vl` are `(spin, generation)`; `uq` and `dq` are `(spin, generation, colour)`. So `l[ff]` puts `ff` in the spin slot and leaves the generation free.

**Fix:** In a `Dot` chain, write the fermion with no index (`lbar.l`, `Nbar.Ga[mu].ProjM.l`) or with all of them (`lbar[sp, ff].l[sp, ff]`).

## P17. A line that starts with `+` or `-`

**Symptom:** Every check passes and MadGraph imports the UFO, but a whole piece of the Lagrangian is not in it. A new particle can end up in no vertex.

**Cause:** Mathematica ends a statement at a line end when the line is already a complete expression. In

```mathematica
LTotal := LSM + LSkin
  + LSint;
```

`LTotal` is `LSM + LSkin`, and `+ LSint;` is a separate statement that is evaluated and discarded.

**Fix:** End the continued line with the operator (`LTotal := LSM + LSkin +`), or put the right-hand side in parentheses. `FeynRulesToUFO` lists such lines in its `warnings`; `ValidateLagrangian` does not.

## P18. An SM class redeclared outside `M$ClassesDescription`

**Symptom:** The change you made to an SM field (a new state in `Phi`, say) has no effect. The model is the same as without it, and the log has no `Doubly defined particle classes` line.

**Cause:** FeynRules reads classes from the `M$ClassesDescription = { ... }` list. `S[11] == { ClassName -> Phi, ... };` written as its own statement after the list is evaluated and discarded.

**Fix:** Put the class inside the list, with SM.fr's key. When it applies, the log has `Doubly defined particle classes`. `FeynRulesToUFO` refuses an SM class name outside the list; `ValidateLagrangian` does not.

## P19. A new particle in no vertex

**Symptom:** The model compiles and MadGraph imports it, but a new particle has only its kinetic and mass terms. `ValidateUFOModel` fails `new_particles_interact` and names the particle; `FeynRulesToUFO` gives the same message in `warnings`.

**Cause:** Usually one of P16 to P18, or a term that was never added to the total Lagrangian.

**Fix:** `InspectUFO(ufo_dir=..., what="vertices", names=["X"])` lists the vertices of `X`. If one is missing, compile the pieces one at a time and see which one has lost its terms.

