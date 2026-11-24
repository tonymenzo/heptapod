# ufoform — tree-level amplitudes from any UFO, in FORM

Give it a UFO model (MadGraph's `sm` or `MSSM_SLHA2`, or anything
FeynRules writes) and a process. It generates the tree diagrams from the
model's own vertices and computes the squared amplitude exactly in
[FORM](https://github.com/form-dev/form). The result is symbolic in the
model's parameters (`ee`, `sw`, `cw`, `G`, `MT`, …) and, for 2 → 2, in
s, t, u. The model supplies every Feynman rule; nothing is specified by
hand. No Mathematica, and no MadGraph at run time.

## Tools

| Tool | Returns |
|---|---|
| `ComputeUFOSquaredAmplitude` | The summed \|M\|², optionally evaluated at a 2 → 2 point |
| `ComputeUFORate` | A 1 → 2 width or a 2 → 2 cross section |
| `ComputeUFODecayTable` | Every two-body channel of a particle: widths (number and closed form), branching ratios, an SLHA DECAY block, and a comparison with FeynRules' `decays.py`; a vector boson below 2 GeV gets measured hadronic channels in place of quarks (`tools/hadrons`); the table is written to `result_file` (`<output_dir>/<stem>_table.json`, `scripts/` by default; cite it there rather than moving it), which `DecayTableToLaTeX` reads widths from |
| `CheckUFOGaugeInvariance` | Ward identities for external photons and gluons, and unitary vs Feynman gauge, through one process |

`ValidateUFOModelTool` (the `feynrules` bundle) uses the decay tables for
its optional `decay_crosscheck`.

## Setup

Needs FORM and nothing beyond the standard library:

```bash
brew install form                       # or a release binary on Linux
tb config set heptapod form_path "$(which form)"
tb config set heptapod mg5_path /path/to/MG5_aMC   # optional: name models like 'sm'
```

## Quick start

```python
from tools.form import FormRunner
from tools.ufoform import Model, SquaredAmplitude
from tools.ufoform.rates import decay_width

model = Model("/path/to/MG5_aMC/models/sm")            # unitary gauge, restrict_default
amp = SquaredAmplitude(model, "e+ e- > mu+ mu-", exclude=["Z"])
result = amp.compute(FormRunner(), "scratch")
result.msq      # '8*Den[s,0,0]^2*ee^4*u^2 + 8*Den[s,0,0]^2*ee^4*t^2'

top = SquaredAmplitude(model, "t > b w+")
decay_width(top, top.compute(FormRunner(), "scratch").msq)   # (1.4915 GeV, factors)
```

Particles are named as the UFO writes them (case folded when unambiguous,
as in MadGraph), or by signed PDG code: `1000011 > 1000022 11`. MadGraph
renames some particles when it applies a restriction (its MSSM `el-` is
this UFO's `sl1-`), and a PDG code names a particle either way.

---

## Conventions

Every convention the translator uses. Where one was established rather
than chosen, the evidence is given; where it was chosen, the reason is.
Each is pinned by a test, listed under [Verification](#verification).

### Reading a UFO

**Vertex legs are outgoing, names and momenta both.** Equivalently, the
UFO specification's "all incoming" applies to the antiparticles of the
listed names.

- *Names.* `[t~, b, W+]` with `Gamma(3,2,-1)*ProjM(-1,1)` is the Standard
  Model's left-handed `b̄ γ^μ P_L t W⁻` only if the legs are outgoing.
- *Momenta.* `P(mu,n)` is the momentum flowing **out** of the vertex along
  leg n. Read as incoming, every triple-gauge vertex flips sign. g g > g g
  cannot see that, since every diagram has two such vertices or none. But
  q q~ > g g, g g > q q~ and q g > q g interfere a diagram with one such
  vertex against diagrams with none, and come out wrong.

**Goldstones and ghosts** are recognised by the UFO's own flags, through
`tools.ufo.is_goldstone` / `is_ghost`: `GoldstoneBoson` in MadGraph's sm,
`goldstone` in FeynRules output, name prefixes as a fallback.

**Coupling orders** are each coupling's `order` dict. A vertex whose terms
carry different orders is split into one vertex per order.

**Restrictions.** A restriction card sets structural zeros, as MadGraph
does on `import model` (`restrict_default.dat` when the model has one).
Without a card, nothing is zero but the UFO's own `ZERO`: a coupling or
mass that merely defaults to zero may be set by a param_card.

**Couplings** are translated into FORM over the model's own parameters.
A complex parameter gets a separate conjugate symbol (`CKM3x3c`), and
`cmath.sqrt(x)` becomes a symbol `sqrtx` with `sqrtx² = x`. A coupling
that does not translate is kept as an opaque symbol (`GC12`, `GC12c`) and
reported.

### Gamma matrices, γ5 and ε

- Metric (+,−,−,−). Tr(1) = 4. Four dimensions throughout (tree level).
- γ5 = i γ⁰γ¹γ²γ³, P_L = (1 − γ5)/2, P_R = (1 + γ5)/2. In FORM these are
  `g5_`, `g7_ = 1 − γ5` and `g6_ = 1 + γ5`.
- The Levi-Civita tensor left by a γ5 trace is FORM's `e_`, output as
  `Eps[...]`. It is fixed by Tr(γ5 a̸ b̸ c̸ d̸) = 4 Eps[a,b,c,d] and
  evaluated numerically by that trace with the γ5 above, so
  Eps[e0,e1,e2,e3] = i. MadGraph confirms the sign: in a process that
  keeps T-odd Eps terms, flipping it breaks agreement.
- In terms containing ε, the last momentum is eliminated by momentum
  conservation, so any ε of four dependent momenta vanishes. For 2 → 2
  and decays that is every ε.

### Fermion flow

The rules are those of Denner, Eck, Hahn and Küblbeck, Nucl. Phys. B387
(1992) 467. Fermion chains follow a **fermion flow**, not fermion number.
That is what makes Majorana fermions (neutralinos, gluinos) and
fermion-number-violating vertices (a leptoquark coupling to q̄ᶜ ℓ) work.
When fermion number is conserved it reduces to the usual Dirac rules.

**Charge conjugation matrix.** C = i γ²γ⁰, with Cᵀ = −C,
C γ^μᵀ C⁻¹ = −γ^μ and C γ5ᵀ C⁻¹ = γ5, so C P_{L,R}ᵀ C⁻¹ = P_{L,R}.
For a product, C (A B)ᵀ C⁻¹ = (C Bᵀ C⁻¹)(C Aᵀ C⁻¹). In practice,
Γᶜ = C Γᵀ C⁻¹ reverses the order of the Dirac objects and gives −1 per γ
matrix, a slashed momentum included; γ5 and the projectors are unchanged.

**A vertex's native flow** is read from its UFO spinor indices. The
Lorentz structure is a matrix element (Γ)_{row,col}: the flow *leaves*
through the row leg and *enters* through the column leg. For a Dirac
vertex that conserves fermion number, that is the particle's leg and the
antiparticle's leg. For the leptoquark's `[u, e-, S1~]` with `ProjM(2,1)`
it is (e⁻, u), which no particle/antiparticle rule could give. The first
Lorentz term with a spinor chain fixes the native flow; a term written the
other way round, (Γ)_{col,row}, is converted to Γᶜ in the native
orientation.

**Traversal.** A chain that meets a vertex against its native flow uses Γᶜ.

**Orientation.** Each chain may be read either way. The orientation that
meets more vertices in their native flow is taken; on a tie, the lower
external label is the row end. For a fermion-number-conserving Dirac chain
every vertex is then native, so the Dirac rules come out unchanged.

**External spinors** depend only on their place on the flow:

| place on the flow        | outgoing | incoming |
|--------------------------|----------|----------|
| row end (flow exits)     | ū(p)     | v̄(p)     |
| column end (flow enters) | v(p)     | u(p)     |

The spin sums are u ū = p̸ + m and v v̄ = p̸ − m. Whether the particle is
a particle or an antiparticle, Dirac or Majorana, does not enter.

**Propagator.** i (k̸ + m) / (k² − m²), with k the momentum along the
chosen flow. This holds for a Dirac line traversed against fermion number
and for a Majorana line alike, since C S(p)ᵀ C⁻¹ = S(−p).

**Signed masses.** An SLHA spectrum may give a Majorana mass a sign. The
signed value enters spin sums and propagator numerators (u ū = p̸ + m with
m < 0). Kinematics uses |m|, and so does a propagator's width term.

**Relative sign of diagrams.** The parity of the order in which a
diagram's chains list its external fermions (row, column, row, column, …),
relative to sorted order.

**Reversing a chain.** ū_a Γ v_b = −ū_b Γᶜ v_a (from Cᵀ = −C), so each
reversal gives −1. Reversal is needed when two diagrams pair the external
fermions differently, which Majorana fermions make unavoidable. In
M_d M_d'*, each fermion loop alternates chains of the two diagrams, and a
chain is reversed where needed so that every external sits at the same
place on the flow in both. The union of two perfect matchings is a set of
even cycles, so this always closes.

### Color

- Tr(TᵃTᵇ) = δᵃᵇ/2, [Tᵃ,Tᵇ] = i fᵃᵇᶜ Tᶜ, dᵃᵇᶜ = 2 Tr({Tᵃ,Tᵇ}Tᶜ).
- Reduced by `tools.algebra.color`: f and d are rewritten as traces, then
  removed with the Fierz identity. N_C = 3 unless `nc` is set.
- Each diagram is split into components, one per choice of color
  structure at each vertex. The color matrix Σ_colors C_i C_j* is computed
  separately from the Lorentz algebra, and must be a Gram matrix
  (Hermitian, positive semidefinite).
- Internal color index names carry their representation, because a line
  id can be a gluon in one diagram and a quark in another.

### Polarisation sums

- Massive vector: −g^{μν} + k^μ k^ν / M².
- Massless vector: the physical (axial) sum
  −g + (k n + n k)/(k·n) − n² k k/(k·n)², with n another external
  momentum, preferring a massless one. The exception is the **first**
  massless vector, which takes −g. That is exact by the Ward identity once
  every other gauge boson is physically polarised.

### Propagators and widths

- `Den[q2,M,W]` = 1/(q2 − M² + i |M| W), and `DenC` is its conjugate. A
  line with no width uses `Den` in both the amplitude and its conjugate.
- **Fixed width in every propagator**, s- and t-channel alike. MadGraph can
  treat t-channel widths differently, so comparisons with it zero the
  widths, except for processes with only s-channel propagators.
- Unitary gauge (the default): a massive vector is −i (g − k k/M²) Den.
  Feynman gauge: −i g Den, plus Goldstones as i Den. A massless vector is
  −i g Den in either gauge. There are no ghosts at tree level.

### What a result is

- `msq` is **summed** over all spins, polarisations and colors, initial and
  final. The averaging is reported separately:
  - initial states = Π (spin states × color states), with 1 spin state
    for a scalar, 2 for a fermion or massless vector, 3 for a massive
    vector;
  - identical final particles: 1/Π nᵢ!.
- All tree diagrams are kept by default, i.e. the complete leading-order
  amplitude. `madgraph_order_selection` keeps MadGraph's default instead,
  the lowest weighted coupling order: u u~ > d d~ then has 1 diagram
  instead of 4.
- Momenta p1..pn are physical, incoming first, with
  Σ incoming = Σ outgoing. For 2 → 2, s = (p1+p2)², t = (p1−p3)² and
  u = (p1−p4)²; u is not eliminated.

---

## Verification

Each convention above is pinned by a test that compares against something
this package does not share code with. Each also fails when the rule is
changed: reverting the momentum convention, the chain-reversal sign, the
C-transform or the color-index naming each breaks the tests that cover it.

| What | Checked against | Tests |
|---|---|---|
| Diagram generation | MadGraph's diagram counts | `test_model_and_diagrams.py` |
| UFO legs and momenta outgoing; QED and QCD | Textbook closed forms | `test_textbook.py` |
| Electroweak, widths, the ε sign, both gauges | MadGraph standalone \|M\|² | `test_madgraph.py` |
| Fermion flow: leptoquark and MSSM | MadGraph standalone \|M\|², both gauges | `test_madgraph.py::test_fermion_flow_matches_madgraph` |
| The flow rules one at a time | Their definitions | `test_fermion_flow.py` |
| Color matrix | Hermitian and positive semidefinite | `test_color_matrix.py` |
| Widths, cross sections | Closed forms; heptapod's EDA (FeynCalc) | `test_rates.py`, `test_eda_crosscheck.py` |
| Decay tables, Majorana and signed masses | FeynRules' `decays.py` (SM, leptoquark, MSSM) | `test_decays.py` |
| Ward identities, gauge comparison | Copies of the SM with a gauge coupling's sign flipped | `test_gauge.py` |

The comparisons with MadGraph and EDA run as the test runner's
`ufoform_mg` component, which `--skip-slow` skips; everything else is the
`ufoform` component.

## Limits

Refused with a reason: four-fermion vertices, spin 3/2 and 2, color
sextets and ε tensors, and Lorentz structures with `Epsilon` or `Sigma`.

Tree level only. Large 2 → 3 processes with several fermion lines or
massive vectors can take tens of minutes in FORM.
