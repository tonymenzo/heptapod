# Second-reader audit: hadronic matrix-element records

Branch `design/hadronic-matrix-elements` at `cfc2537`, worktree `/Users/user/code/worktrees/heptapod-hadrons`.
49 records, `data/hadrons/pdg_masses.json`, saved sources, and `tools/hadrons/{records,meson_decays,bremsstrahlung,nuclear}.py`.
No repository file was edited. The audit scripts are in this directory:

- `summarize.py`: dumps the records.
- `pdgcheck.py`: every PDG pdgid quoted, checked against the saved summary JSONs.
- `quotes.py`: checks, independently of `records.check`, each quote, hash, unused citation and local path.
- `proton_check.py`: re-solves Borah's sum rules, applies the μ_p scaling to Ye's coefficients, and checks the radii.
- `helm_check.py`: recomputes the Helm radii and compares the rms radii with measured values.
- `chi_check.py`: an independent χ integral for n = 1 and n = 2, against the digitised Fig. 10.
- `rates_check.py`: an independent Kroll–Wada and Landsberg integration of every claimed rate.

Severity scale: **wrong value**, **convention**, **justification**, **fine**.

## Verdicts

| Set | Records | Verdict |
|---|---|---|
| Meson TFFs | pi0 ×3, eta ×4, eta' ×3, omega ×3, phi ×1 | **Pass on values.** Every parameter, error, unit and convention matches its source. There are justification fixes: validation strength, domain text, the φ record being unusable by the tool, and missing alternatives. |
| PDG | 22 `pdg-*` records + `pdg_masses.json` | **Pass.** All 41 quoted pdgids match the saved summaries exactly (value_text, error, OUR FIT/AVERAGE label). The π0 width derived from τ is correct. |
| Proton | Ye G_E, G_M; Borah G_E, G_M; FKM/FAR timelike F1 | **Pass on values.** All coefficients reproduce exactly, and so does the μ_p scaling and Borah's sum-rule solve. Validation is mostly circular. The timelike domain crosses the N N̄ threshold. The tool's default splitting departs from LITERATURE.md without a reason. |
| Nuclear | Tsai G2; Helm ×10 | **One wrong value** (m_p in `nuclear-g2-tsai`, numerically negligible). Everything else checks out, including the inelastic-power choice. Validation is not against measurements. |

## Findings

### Meson transition form factors

| # | Record | Claim | Found | Evidence | Severity |
|---|---|---|---|---|---|
| M1 | pi0-tff, -na62, -pdg | a_π = 30.7(6)e-3, b_π = 1.10(2)e-3 in a rational form with scale m_π0; NA62 a = 3.68(57)e-2 (stat ⊕ syst); PDG 0.0332(29) | All correct. The x = q²/m_π0² convention matches NA62's and Hoferichter's. My LO integral gives Γ(eeγ)/Γ(γγ) = 1.187540e-2, against the source's 1.18754e-2. The source says it is without radiative corrections, so it is a fair kernel check. | TFF_v2.tex l.717–733; Pi0DalitzPaper.tex; `rates_check.py` | fine |
| M2 | eta-tff (PDG), -a2, -na60, -besiii-2025 | b = Λ⁻² = 1.8714(666), 1.97(11), 1.934(84), 1.707(81) GeV⁻² | All correct. The error 2dΛ/Λ³ uses the rounded 0.013. The "1.9σ" tension figure is correct (1.92 and 1.95). The NA60 \|F\|² pole form equals the slope form. | sources; arithmetic | fine |
| M3 | eta-* validation | The 12% tolerance is said to be needed because LO Kroll–Wada is 5.5% low for ee and 3–10% high for μμ, attributed to "radiative corrections" | I reproduce −5.4% (PDG slope), −5.2% (A2), −5.3% (NA60), −5.7% (BESIII) for ee, and +7.1/+9.8/+8.8/+2.9% for μμ. The ee deficit is 2.1σ of the PDG error, and no source supports the radiative-correction attribution. Changing the slope moves the ee rate by <0.6%, so these entries validate the kernel and the normalisation, not the TFF. HEPData shape points exist (NA60 2016, A2 2017, per LITERATURE.md) and are not used. | `rates_check.py` | justification |
| M4 | etaprime-tff | m₁ = Λ = 0.802(11), Γ₁ = γ = 0.113(10), c₁ = √(1+γ²/Λ²) = 1.009877, so the vmd form reproduces BESIII \|F\|² | Correct. c₁²Λ⁴/((Λ²−q²)²+Λ²γ²) = Λ²(Λ²+γ²)/(…), and the slope 1/(Λ²+γ²) = 1.5245. The domain is the full Dalitz region, where BESIII fitted. | 2401.09136 main.tex l.92–94, 415 | fine |
| M5 | etaprime-tff validation[2] | Slope 1.524 against PDG 1.53(4) | Nearly circular: the record itself says the PDG average is dominated by this BESIII 2024 measurement. It checks the transcription, not the physics. The μμ entry has a 50% tolerance (my LO value is −15%). | record notes | justification |
| M6 | etaprime-tff-dispersive | b = 1.431(23) (v3) | The value is correct and present in the v3 TeX (l.115, 376, 402). However, the `domain_rationale` is copied from the PDG-slope record ("agrees with the BESIII multipole to 4%"), and that is false for this record: the b = 1.431 pole differs from the multipole by up to 10.9% in \|F\|² on [0, 0.36] GeV². The record is a single pole with the dispersive slope, not the dispersive TFF, so beyond O(q²) it is an assumption. | `rates_check.py` | justification |
| M7 | etaprime-tff-pdg-slope | b = 1.53(4); within 4% of the multipole below 0.36 GeV² | Correct (3.85%). | `rates_check.py` | fine |
| M8 | omega-pi0-tff (NA60), -a2, -vmd | 2.223(45), 1.99(21), 1.68 GeV⁻² | All correct. I reproduce every computed claim: NA60 integral 1.018e-4 with BR 8.28% (exact), and 1.024e-4 (−24%) with 8.33%. With A2 BR(μμ) = 0.88e-4; with VMD 0.76e-4. The ee validations pass for all three (+2.1%, −0.04%, −1.9%), so they do not discriminate. The alternatives cover the puzzle; the dispersive curve is absent, with a stated reason. | `rates_check.py` | fine |
| M9 | phi-pi0-tff | b = 2.02(11); domain q² ≤ 0.3025 | The value is correct. **The domain makes the record unusable by `meson_decays.v_to_pi0_pair`**: that function's q² grid always runs to (M_φ − m_π)² = 0.783, so for every mass it raises, and `light_state_decays` reports φ → π0χχ̄ as "skipped". I confirmed this by calling it at m = 0.01 GeV. There are no alternatives, although KLOE-2 itself quotes the dispersive 2.52–2.68 and the VMD value M_φ⁻² = 0.96 GeV⁻². `kloe2-table-last` quotes bin 14 (500–550 MeV), while the rationale refers to bin 15 (550–700). The note "The table is normalised to \|F\|² = 1 in the first bin" refers to a table the record does not carry. My checks of the record's numbers: F = 1 to 700 MeV gives 1.195e-5, and the binned table gives 1.66e-5 (record: 1.63e-5). | phip0ee_v2.tex l.312–388; run of `light_state_decays` | justification |
| M10 | all meson records | Every number cited | The parametrisation settings (`mass`, `scale`, `t_cut`, `t0`) carry no `cite`, and `records.check` does not require one. The m_π0 scale is cited only in the notes, so 18 records hold citations that no field references (`quotes.py`). | records.py `check()` | justification |
| M11 | eta-tff | The PDG Λ "includes A2, NA60 and BESIII" | It cannot be verified: the saved summary JSON has no listings. | S014.json | justification (minor) |
| M12 | meson_decays.py | Kroll–Wada, Landsberg V → P ℓℓ, V → χχ̄ ratio, the anomaly ratio, energy-table kinematics | All correct. The angular distribution 1 + cos²θ + (4m²/q²)sin²θ applies to both P → γγ* and V → Pγ* (transverse γ* in both). The rejection weight is ≤ 1. The γ* energy (M² + q² − m_rec²)/2M and the boost are right. M_E and α are hard-coded. MIXING (φ = 39.3°, f_q, f_s) is uncited, and the code flags this. | code | fine (MIXING: justification, already flagged) |

### PDG

| # | Record | Claim | Found | Evidence | Severity |
|---|---|---|---|---|---|
| D1 | 22 `pdg-*` records | value_text values and symmetric errors | All match. φ → π0ee is asymmetric (+0.07 −0.10); it takes the larger side and documents this. | `pdgcheck.py` | fine |
| D2 | pdg_masses.json | Masses, widths, Γ_π0 = ħ/τ = 7.808e-9 ± 1.20e-10 GeV; ρ0 from e⁺e⁻ (M009M0, M009W0) | All correct. | `pdgcheck.py` | fine |

### Proton

| # | Record | Claim | Found | Evidence | Severity |
|---|---|---|---|---|---|
| P1 | proton-ge-spacelike, -gm-spacelike (Ye) | The GetFF.py coefficients (G_E as is; G_M × μ_p = 2.79284356), with t_cut = 0.0779191396 and t0 = −0.7 | Correct. GetFF.py computes Σaₖzᵏ and then divides by G_D, and documents the return as G/(G(0)G_D); so the sum is G/G(0), which confirms the μ_p scaling. The z convention, √(t_cut + Q²) with Q² = −x, matches the form. All 26 coefficients agree to 0 relative difference. G(0) = 1 and 2.79284356; radii 0.87900 and 0.85100 fm. | `proton_check.py` | fine |
| P2 | proton-*-borah2020 | a₁..a₄ from the .dat; a₀ and a₅..a₈ solved from G(0) and the 4 sum rules; t0 = −0.21, t_cut = 4(0.13957)² | My independent solve reproduces every coefficient exactly. r_E = 0.840887 fm (paper: 0.84089(39)); r_M = 0.73923 fm (paper: 0.739(41)). b̃ₖ = G_M(0)bₖ is handled correctly. | `proton_check.py`; supplementary_material.tex | fine |
| P3 | Ye and Borah validation | Radii and G(0) | Circular. Ye forces r_E = 0.879, r_M = 0.851 and G(0) in the fit, and Borah's r_E is driven by the μH constraint (0.84087(39), l.331). These entries check the transcription, not a measurement the record was not fitted to (design principle 5). | sources | justification |
| P4 | proton-f1-timelike-vmd | Coefficients from FAR, masses and widths from FKM, residue check, F(0) | Correct. My residues are 0.6165, 0.2232, −0.3397 (ρ) and 1.0118, −0.8817, 0.3699 (ω); each sums to 1/2. F(0) = 1.0090 − 0.0133i, and \|F\| peaks at 94.41 at q² = 0.593 GeV². | own computation | fine |
| P5 | proton-f1-timelike-vmd | "extended VMD below the N N̄ threshold", domain 0 ≤ q² ≤ 4 GeV² | 4 GeV² lies above 4m_p² = 3.521 GeV², which contradicts the process string. FAR state the fit is good "away from the threshold". | pBrem.tex l.455 | justification |
| P6 | proton-f1-timelike-vmd validation | deNiverville curve, FAR Fig. 5 and Fig. 1 curves | These are the same model reproduced from other papers' figures, not measurements. There are no alternatives, although LITERATURE.md asks for the Λ_p variation, Lin–Hammer–Meißner, and BB/FWW/elastic variants. No uncertainty is attached. | LITERATURE.md §2 | justification |
| P7 | bremsstrahlung.py | Default splitting `blumlein_brunner` (modified WW, pT < 1 GeV) | LITERATURE.md names FAR 2022 (quasi-real, Λ_p band) as the DEFAULT prescription. The departure is not explained. | LITERATURE.md l.534 | justification |
| P8 | bremsstrahlung.py | MAT1, MAT1pt, the quasi-real bracket, F_off, σ_pp parametrisations, the isospin coupling decomposition | All transcribed correctly against 1311.3870 l.448–508 and 2108.05900 l.336–348, 423–476. G = (g_u − g_d)F^ρ + 3(g_u + g_d)F^ω with G(0) = 2g_u + g_d is right (EM: F^ρ + F^ω; B: 2F^ω = 1 at 0). Minor: BB give two s′ definitions, (M + E_p)²(1 − z) under MAT3 and 2M(E_p − E_V) at MAT5, and the docstring cites only MAT5. | sources | fine |

### Nuclear

| # | Record | Claim | Found | Evidence | Severity |
|---|---|---|---|---|---|
| N1 | nuclear-g2-tsai | m_p = 0.93827208816 GeV, "PDG 2026 (938.27208943 MeV)" | **Transcription error.** The quote and rationale say 938.27208943 MeV (CODATA 2022), but the value is the CODATA 2018 number. The relative difference is 1.4e-9, so there is no numerical impact. | S016M.json; record | wrong value |
| N2 | nuclear-g2-tsai | a = 111 Z^(−1/3)/m_e, d = 0.164 A^(−2/3), a′ = 773 Z^(−2/3)/m_e, μ_p = 2.79, χ, t limits | All correct, and nuclear.py implements them correctly. My independent χ (trapezoid in ln t) reproduces every digitised Fig. 10 point to ≤ 1.4% with n = 1. With n = 2 the Al 6 GeV curve falls 11% low at 1 GeV and 29% low at 1.4 GeV. So **n = 1 is justified.** There is a slip in the rationale: 1 + τ(μ²−1) ≈ (G_E² + τG_M²)/((1+τ)G_E²); the record omits the (1+τ). Tsai 1974, which LITERATURE.md lists as the DEFAULT primary source, was not read. | `chi_check.py` | fine (rationale wording: justification) |
| N3 | nuclear-g2-tsai | Form `rational` | The form evaluates only the screening factor. Its variable y (0–1e12) has two meanings, and most parameters are unused by the form. This is a workaround that should become a dedicated form. | record | justification |
| N4 | nuclear-helm-* | R from Lewin–Smith (4.10) and (4.11); s = 0.9 fm | All 10 R values reproduce to 5e-7 fm, and the isotopes are the most abundant ones. The validations, however, are a mathematical identity (the j₁ zero) and Lewin–Smith's own 1.14A^(1/3) fit, not measurements. The Helm rms radius √(3R²/5 + 3s²) agrees with measured charge radii to 1.1% for Al–Pb and is +4.6% for C. The comparison values are my recollection of Angeli–Marinova 2013 and must be transcribed with a citation; LITERATURE.md already names that source as the DEFAULT rms radii. | `helm_check.py` | justification |
| N5 | nuclear-helm-* | `ls-helm-form` locator "Eq. (4.7) and the sentence before it" | The quote is a sentence fragment and does not contain Eq. (4.7). | app6-87.txt | justification (minor) |

### Licences, local paths, documentation

| # | Item | Found | Severity |
|---|---|---|---|
| L1 | `sources/arxiv/*` | Full TeX of 14 papers under the arXiv non-exclusive licence (only 2506.08576 is CC BY); the figure PDFs FFPlot.pdf, brem_form.pdf and two FAR figures; Borah's ancillary .dat and covariance. `data_availability.md` says such files must not be vendored verbatim, yet the design releases `sources/` "as a separate asset". That is redistribution. Keep them local or fetch at install time, and ship only the hashes and quotes. | justification (licence) |
| L2 | `sources/preprint/lewin-smith-1996/` | A full-text extraction (85 kB) and page PDFs of an Elsevier article. The RAL URL path `.../papers/journal/app6-87.pdf` suggests it is the journal version. Do not redistribute. | justification (licence) |
| L3 | `sources/journal/PLB777-8-supplement/GetFF.py` | Elsevier supplementary material with unchecked terms; the record notes this. (It is also Python 2 code.) | justification (licence) |
| L4 | Local paths | None in any record, in pdg_masses.json, or in the derived files. | fine |
| L5 | Design doc | It says records are stored at `data/hadrons/<id>@<version>/` with `variables (q2_min, q2_max)`; the code uses `data/hadrons/records/…` and `variable {min, max, outside}`. | justification (minor) |

## Corrections

1. `nuclear-g2-tsai`: set `m_p` to 0.93827208943 GeV (as quoted). As a released record this means a new version.
2. `etaprime-tff-dispersive`: replace the copied `domain_rationale`. The b = 1.431 pole differs from the BESIII multipole by up to 11% in \|F\|² below 0.36 GeV². Label the record "pole with the dispersive slope".
3. `phi-pi0-tff` and `meson_decays.v_to_pi0_pair`: make φ → π0χχ̄ computable. Either integrate within the domain and report the truncation, or add a tabulated record from the KLOE-2 table. Also add alternatives (VMD M_φ⁻², and the dispersive 2.52–2.68 as a range); fix the `kloe2-table-last` locator to bin 15; drop or explain the note about the table.
4. `etaprime-tff` validation[2]: relabel it as a consistency check, because the PDG average is dominated by the same measurement.
5. η validations: add shape validation against the HEPData \|F\|² points (NA60 2016, A2 2017). Either source the "radiative corrections" explanation of the 5.4% ee deficit, or state it as an unexplained 2σ LO deficit.
6. Proton spacelike validation: relabel the forced radii and G(0) as transcription checks. Add a comparison with data the fit did not force, for example A1 2014 G_E and G_M points.
7. `proton-f1-timelike-vmd`: cap the domain at 4m_p² = 3.52 GeV², or justify going above the threshold and fix the process string. Add alternatives or an uncertainty prescription (Λ_p band, LHM).
8. `bremsstrahlung.py`: state why the default is `blumlein_brunner` rather than the FAR quasi-real prescription that LITERATURE.md recommends, or change the default. Mention BB's MAT3 s′.
9. `nuclear-helm-*`: add a validation of the Helm rms radius against the cited Angeli–Marinova radii.
10. `nuclear-g2-tsai`: fix the rationale's G_E/G_M approximation, which needs the (1+τ) denominator. Plan a dedicated G2 form instead of the `rational` workaround.
11. Schema: require `cite` or `rationale` on the numeric parametrisation settings (`mass`, `scale`, `t_cut`, `t0`, `pole_mass`) in `records.check`, so the existing but unreferenced citations become referenced.
12. Licences: do not release `sources/arxiv` (except CC BY 2506.08576), `sources/preprint/lewin-smith-1996` or the Elsevier supplement verbatim. Keep the hashes and quotes, and fetch at install time.
13. The design doc: align the storage path and the `variable` field with records.py.
