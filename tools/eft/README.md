# EFT tools: WCxf, wilson and SMEFTsim cards

Wilson-coefficient bookkeeping built around one object, the WCxf set
(`wilson.wcxf.WC`; format: Aebischer et al., arXiv:1712.05298). Every tool
reads or writes WCxf files, so later pieces (MuonBridge, UV matching with
matchmakereft or Matchete through the Wolfram tools, smelli/flavio
likelihoods) can take and return the same files.

Running, matching and the basis definitions come from
[`wilson`](https://github.com/wilson-eft/wilson) (Aebischer, Kumar, Straub,
arXiv:1804.05033), which ships the WCxf definitions as `wilson.wcxf`. The
SMEFTsim card mapping is this package's own, from the sources listed below.

**Dependency:** the `eft` bundle in `toolkit.yaml`, `deps: [wilson>=2.5]`
(2.5 is the first release with the `SMEFTsim_U35` basis). Pure Python; no
config keys.

## Tools

| Tool | Inputs | Output |
|------|--------|--------|
| `InspectWCxfTool` | `wcxf_path` (optional), `max_listed` | validity, EFT, basis, scale, non-zero coefficients by size and sector, bases reachable by translation; without a path, every EFT, basis, translator and matcher |
| `WriteWCxfTool` | `eft`, `basis`, `scale_gev`, `values` (JSON `{name: x or {"Re","Im"}}`), `output_path` | a validated `.json`/`.yaml` WCxf file |
| `TranslateWCxfTool` | `wcxf_path`, `to_basis`, `output_path`, `parameters` (optional JSON) | the file in the new basis and the chain of bases used; for `SMEFTsim_U35`, the projection report |
| `RunWCxfTool` | `wcxf_path`, `scale_out_gev`, `output_path`, `eft_out`, `basis_out`, `accuracy`, `qcd_order`, `qed_order` | the evolved (and matched) set, the 20 largest coefficients, wilson's options, warnings |
| `WCxfToSMEFTsimCardTool` | `wcxf_path`, `lambda_gev` (required), `output_path`, `sm_inputs` (optional JSON) | a complete param_card (all 118 external parameters), the card values, the dropped non-U(3)^5 part, undetermined and degenerate parameters |
| `SMEFTsimCardToWCxfTool` | `card_path`, `scale_gev` (required), `output_path`, `basis_out` (default `Warsaw up`) | the WCxf set implied by the card |
| `CompareSMEFTsimCardWCxfTool` | `card_path`, `wcxf_path`, `rtol`, `atol` | `agree`, mismatching Warsaw-up entries, and a per-parameter table (card value vs. the WCxf set's U(3)^5 projection) |

Validation checks that the EFT and basis exist, that every name is in the
basis, that coefficients the basis marks real are real (wcxf's own
`validate` does not check this), and that the scale is positive. Files are
written with rounding-level imaginary parts (below 1e-10 of the largest
coefficient) of real coefficients removed.

Translation chains wilson's translators by shortest path (e.g.
`SMEFTsim_U35 -> Warsaw up -> Warsaw`). With an identity CKM, `Warsaw` and
`Warsaw up` are the same basis and the step is a relabelling, because
wilson's CKM builder (`ckmutil.ckm_tree`) returns NaN at zero mixing angles.

Running uses `wilson.Wilson.match_run` in Warsaw (SMEFT) or JMS (WET), with
wilson's defaults: integrated one-loop SMEFT RGEs (arXiv:1308.2627,
1310.4838, 1312.2014), tree-level matching at 91.1876 GeV
(arXiv:1709.04486), WET QCD and QED running at first order.

## SMEFTsim U35, {m_W, m_Z, G_F}

Target: `SMEFTsim_U35_MwScheme_UFO`, SMEFTsim 3.0 (I. Brivio,
arXiv:2012.11343). The UFO was not on this machine; the conventions below
were read from the paper and from the UFO and FeynRules sources in the
SMEFTsim repository, tag v3.0.2 (commit `db7d4a8`,
github.com/SMEFTsim/SMEFTsim), and are not from memory.

### Normalisation and Lambda

| Convention | Value | Source |
|------------|-------|--------|
| Lagrangian | `L_6 = (1/Lambda^2) sum_a c_a Q_a`, c_a dimensionless card values | 2012.11343 eq. (1.10); `SMEFTsim_d6_lagrangian.fr` (every class divided by `LambdaSMEFT^2`) |
| Lambda | `LambdaSMEFT`, block `SMEFTcutoff` code 1, default 1000 GeV | 2012.11343 Sec. 8.1; UFO `parameters.py` |
| WCxf Warsaw | `L = sum_i C_i O_i` over non-redundant operators, C in GeV^-2 | WCxf, arXiv:1712.05298 |
| Map | `C_i = c_a X_a / Lambda^2`, summed over all flavour indices, reduced to WCxf's non-redundant entries by wilson's `arrays2wcxf_nonred` | 2012.11343 eqs. (3.6)-(3.7), (3.16)-(3.17) |
| WCxf `SMEFTsim_U35` basis | card values at a fixed `LambdaSMEFT = 1 TeV` | `wilson/wcxf/bases/smeft.smeftsim-u35.basis.json` (its description) |

`WCxfToSMEFTsimCard` never reads Lambda from the WCxf file: it is a
required input, and the card's `c_a` scale as Lambda^2 for a fixed WCxf
set. The WCxf scale is copied into the card header; SMEFTsim does not run.

### Flavour basis and structures

SMEFTsim's fields are in the mass basis of the up quarks and charged
leptons, `Y_d = Y_d^(d) V^dagger`, `Y_u = Y_u^(d)`, `Y_l = Y_l^(d)`
(2012.11343 eq. (3.1)): WCxf's `Warsaw up`, the basis wilson's own
`SMEFTsim_general` translator identifies with SMEFTsim
(`wilson/translate/smeft_smeftsim.py`).

| Structure X | Coefficients | Source |
|-------------|--------------|--------|
| 1 | 15 bosonic (`cG` ... `cHWBtil`) | Table 17 |
| `Y_l^(d)`, `Y_u^(d)`, `V Y_d^(d)` | classes 5, 6 (`ceH`, `cuG`, `cdB`, ...) | eq. (3.18), Table 10 |
| `delta_pr` | class 7 currents (`cHl1` ... `cHd`) | Sec. 3.2, Table 11 |
| `Y_u^(d) V Y_d^(d)` | `cHud` | eq. (3.19), Table 11 |
| `delta_pr delta_st`; `delta_pt delta_sr` | `cll`, `cqq1`, `cqq3`, `cuu`, `cdd`; the primed `cll1`, `cqq11`, `cqq31`, `cuu1`, `cdd1`; all of 8b, 8c | eq. (3.20), Tables 12-14 |
| `(delta_pr delta_st + delta_pt delta_sr)/2` | `cee` | Table 13 |
| `(Y_l)_pr (Y_d^(d) V^dagger)_st`, `(Y_u)_pr (V Y_d)_st`, `(Y_u)_sr (V Y_d)_pt`, `(Y_l)_pr (Y_u)_st` | `cledq`; `cquqd1`, `cquqd8`; `cquqd11`, `cquqd81`; `clequ1`, `clequ3` | eq. (3.21), Table 15 |

Yukawas: `Y^(d) = sqrt(2) ym / vhat`, `vhat = (sqrt(2) G_F)^(-1/2)`, with
`ym*` from block `YUKAWA` (2012.11343 Table 16; `SMEFTsim_parameters.fr`
`yu`, `yd`, `yl`, `vevhat`; UFO `yt = ymt*sqrt(2)/vevhat`). CKM:
SMEFTsim's Wolfenstein form (eq. (3.5)) from block `CKMBLOCK`.

Parameter names, blocks and codes (60 in `SMEFT`, 25 in `SMEFTcpv`) and the
SM layout are those of the UFO's `parameters.py` and
`restrict_SMlimit_massless.dat`. In this scheme `SMINPUTS` holds
`MW` (1), `Gf` (2), `aS` (3), and `MZ` is `MASS 23` (2012.11343 Sec. 8.1).
SM defaults are that restriction's: MW 80.387, Gf 1.166379e-5, aS 0.1179,
MZ 91.1876, MH 125.09, MT = ymt 172.76, MB = ymb 4.18, every other fermion
mass and Yukawa 0, CKM = 1; widths WT 1.33, WZ 2.4952, WW 2.085, WH 4.07e-3.
`sm_inputs` overrides them by UFO name.

The map is checked in the tests against hand-derived entries and against a
second route: the general-model tensors (2012.11343 Appendix C, U35 rows)
written into wcxf's `SMEFTsim_general` basis and translated by wilson,
whose multiplicity table is independent of `arrays2wcxf_nonred`.

### What a card cannot hold

- **Non-U(3)^5 parts.** WCxf -> card is a least-squares projection onto the
  85 U35 parameters; the rest is reported as `residual` (in card units) and
  named entry by entry. RG running breaks U(3)^5 through the Yukawas, so
  sets run from Lambda carry a residual.
- **Invisible coefficients.** With the massless restriction, coefficients
  weighted by the lepton Yukawas (`ceH`, `ceW`, `ceB`, `cledq`, `clequ1`,
  `clequ3`) produce nothing and are listed as `undetermined` (written as 0).
- **Degenerate pairs.** With only the b and t Yukawas, `cquqd1` and
  `cquqd11` (and the 8 pair) fill the same entry `quqd_3333`; only the sum is
  fixed, and the unprimed parameter takes it. Physics is unchanged, but a
  card -> WCxf -> card round trip moves the value between the two.
- **CKM != 1 with down-type class-5/6 coefficients.** The mapping follows
  the paper (`X_dH = V Y_d^(d)`, eq. (3.18)); the UFO implements these
  operators with the unrotated doublet `QLmbar`
  (`FeynRules_source/SMEFTsim_operators.fr`), which agrees only for V = 1.
  The tools warn in that case. The shipped restrictions set V = 1.
- **Scheme.** Only MwScheme cards are read; a `SMINPUTS 1` outside 50-110
  (an alphaScheme `aEWM1`) or a `SMEFT` block longer than 60 entries is
  refused.

## Running: a numerical problem in wilson

With `qed_order=1` (wilson's default), the WET QED evolution matrix is
built from the eigenvectors of the QCD anomalous-dimension matrix. For the
323-dimensional dF=0 sector that matrix is defective (eigenvector condition
number ~1e18 here, numpy on Accelerate, macOS arm64), and four-quark
coefficients come out wrong by up to ~10^14. Seen with wilson 2.4, 2.5 and
2.5.2. QCD-only running (`qed_order=0`) is stable. `RunWCxfTool` reports
the ratio of the largest output to the largest input as `wilson.growth`
and warns above 1e3; it does not change wilson's default silently.

## Tests

```bash
pytest tools/eft/                      # 13 tests, ~3 s
python test_runner.py --only eft
```

They cover: hand values of the U35 map; agreement with wilson's
`SMEFTsim_general` route; card -> WCxf -> card with every fermion massive and
the CKM on; WCxf -> card -> WCxf through the tools; the card's 118-entry
layout; Warsaw <-> Warsaw up and SMEFTsim_U35 <-> Warsaw round trips; the
projection's residual; C_G running against
`C_G(mu)/C_G(Lambda) = (g_s(mu)^2/g_s(Lambda)^2)^(-15/14)` from its one-loop
anomalous dimension `(12 c_A,3 - 3 b_0,3) g_s^2` (arXiv:1312.2014); tree-level
matching `L^{V,LR}_{ee} = L^{V,LR}_{nu e} = C_le` (arXiv:1709.04486); errors.
