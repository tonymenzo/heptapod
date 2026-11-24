# Hadronic matrix elements: verified literature collection

Built 2026-11-11 for a planned HEPTAPOD bundle that maps quark-level couplings (UFO or EFT) to hadron-level rates.

**How the collection was checked.** Every record was fetched from the INSPIRE-HEP API (recid, texkey, arXiv id, DOI, journal, year, authors, title, abstract). `references.bib` is the INSPIRE BibTeX for each recid, not edited by hand. arXiv abstract pages were fetched to list ancillary files and the arXiv licence. HEPData was queried for every recid. PDG numbers come from the PDG API, edition 2026 (data release 2026-05-30, licence CC BY 4.0 according to `https://pdgapi.lbl.gov/info`). FLAG numbers come from the FLAG 2024 section PDFs on flag.unibe.ch. Formulae and parameters marked "arXiv source" were read from the LaTeX source.

**Value labels.** `V:` means the value was read from one of those fetched sources (abstract, source, PDG API, FLAG PDF or HEPData). `U:` means the value was not verified here and must be transcribed from the cited table before it ships. The location of a number ("Where") is given only where I read it; otherwise the entry says it was not checked.

**Counts by area.** 1: 43 · 2: 16 · 3: 10 · 4: 15 · 5: 9 · 6: 11. Total 104 references. FLAG 2024 is filed under area 4 and also used in area 5.

## Tensions and disagreements (flags)

1. **eta TFF slope.** BESIII 2025 (combined with 2024) finds Lambda^-2 = 1.707 ± 0.081 GeV^-2. A2 2017 finds 1.97 ± 0.11 and NA60 2016 finds 1.934 ± 0.084. The BESIII value is about 1.9σ below A2 and 1.9σ below NA60. The older Lepton-G and NA60 2009 values have larger errors and are consistent with both. The PDG 2026 average is Lambda = 0.731 ± 0.013 GeV (Lambda^-2 ≈ 1.87 ± 0.07 GeV^-2) and includes both. Recommendation: use the PDG average, and use the spread between A2/NA60 and BESIII as a systematic.
2. **eta' TFF slope.** PDG 2026 gives b = 1.53 ± 0.04 GeV^-2, dominated by BESIII 2024 (1.524 ± 0.041). The dispersive prediction (Holz et al. 2022) is b = 1.431(23) (arXiv:2202.05846v3; the v1 abstract gave 1.455(24)) GeV^-2, about 2.1σ lower. BESIII η'→ππll gives b = 1.30 ± 0.19.
3. **pi0 TFF slope.** This is not a significant tension today. The dispersive value is a_pi = (30.7 ± 0.6)×10^-3 (Hoferichter 2014). NA62 measures 36.8 ± 5.7, A2 30 ± 10, and the PDG 2026 average is 33.2 ± 2.9 (all ×10^-3). The PDG average still includes Fonvieille 1989 (−0.11 ± 0.09) with negligible weight. The historical discrepancy (Fischer 1978 +0.10 versus Fonvieille −0.11) is resolved by modern data. The theory value is 4–6 times more precise than any measurement, so prefer the dispersive TFF and use the data only as a check.
4. **omega → pi0 l+l- TFF ("omega TFF puzzle").** NA60 2016 measures Lambda^-2 = 2.223 ± 0.045 GeV^-2 (μμ), well above simple VMD (Lambda ≈ m_omega gives about 1.63 GeV^-2; this is my estimate, not a sourced number). The dispersive omega→pi0 gamma* calculation (Schneider et al. 2012) does not reproduce the rise near the end of phase space. A2 (ee channel) measures 1.99 ± 0.21. PDG lists separate Lambda for μμ (0.670 ± 0.006 GeV) and ee (0.71 ± 0.04 GeV).
5. **Spacelike pi0 TFF at Q^2 > 9 GeV^2.** BaBar 2009 rises above the asymptotic pQCD limit and Belle 2012 does not. This is irrelevant for light-state production but matters if large-Q^2 data are used to constrain a parametrisation.
6. **Pion vector form factor (e+e- → pi+pi-).** CMD-3 2024 is higher than KLOE (2018 combination) and BaBar (2012) in the rho region. This is the HVP tension and the source of a percent-level uncertainty on |F_pi|^2. It is irrelevant at DarkCast-level precision but should be quoted.
7. **Pion-nucleon sigma term.** Roy–Steiner gives 59.1 ± 3.5 MeV and FLAG 2024 Nf=2+1+1 gives 60.9(6.5) MeV, but FLAG 2024 Nf=2+1 gives 42.2(2.4) MeV. Gupta et al. 2021 attribute the low lattice values to Nπ excited states (41.9(4.9) MeV with the standard analysis, 59.6(7.4) MeV including Nπ/Nππ states).
8. **Proton charge radius.** A1 2010 gives 0.879(5)(4)(2)(4) fm, against PRad 0.831(7)(12) fm, the dispersive value 0.840 fm and PDG 2026 0.8407(6) fm. This is negligible for bremsstrahlung rates, but it decides which spacelike fit to call "current". Ye 2018 and Borah 2020 incorporate radius constraints.
9. **Axial radius.** Meyer et al. 2016 (ν-D, z-expansion) give r_A^2 = 0.46(22) fm^2, i.e. r_A ≈ 0.68 fm. MINERvA 2023 (ν̄-H) gives r_A = 0.73 ± 0.17 fm. These are consistent. The dipole M_A tension with nuclear-target data is not collected here.

## Could not verify / open items

- **Holz et al. full η/η′ dispersive TFF journal paper.** Only the PoS CD2024 proceedings (INSPIRE 3112770) and the 2022 η′ EPJC paper were found on INSPIRE. The proceedings cite refs [1,2] for the full analysis; those are not identified here.
- **Values not read.** Kelly 2004 parameters, the Lewin–Smith Helm parameters, the de Vries tables, the Masjuan / Escribano–Masjuan–Sanchez-Puertas slope values, and the Colangelo–Hoferichter–Stoffer fit parameters were not read (no arXiv source, or values not in the abstract). They are marked `U:` or "transcribe".
- **Equation numbers.** Equation numbers in Kroll–Wada, Landsberg and Tsai 1974 were not checked.
- **FLAG numbering.** FLAG equation and table numbers refer to the website section PDFs (charm section "updated June 2026"). Numbering in PRD 113 (2026) 014508 may differ.
- **K_l3 form-factor slopes.** The q² dependence of K→π is not collected; only FLAG f+(0) is.
- **HEPData.** The HEPData check reflects the state on 2026-11-11. BESIII 2025 (η TFF) had no record yet.
- **Licences of journal supplements.** The terms for APS (A1 2014) and Elsevier (Ye 2018) supplementary files were not checked.


## 1. Meson transition form factors and Dalitz decays (43 references)

**Defaults and why.**
- **Rate kernel.** Use the Kroll–Wada / Landsberg form, normalised to Γ(P→γγ) from PDG 2026 (S009.1, S014.1, M002.6 together with the widths S009T, S014W, M002W). For P→γX with a dark photon, use Br = 2ε²(1−m²/m_P²)³ Br(P→γγ) (Batell–Pospelov–Ritz 2009). Generalise the charge factor via VMD, as in Tulin 2014 for baryonic couplings.
- **TFF shapes.**
  - π0: the dispersive band of Hoferichter et al. 2018 (machine-readable ancillary). The slope a_π = 30.7(6)×10^-3 is far more precise than data. Cross-check against NA62/A2 and PDG.
  - η: a pole form with the PDG 2026 Λ = 0.731(13) GeV. Carry the A2/NA60 versus BESIII spread as a systematic, because no machine-readable dispersive η TFF was found.
  - η′: a pole with b = 1.53(4) GeV^-2 from PDG (BESIII 2024). Use Holz 2022 (1.431(23) (arXiv:2202.05846v3; the v1 abstract gave 1.455(24))) as the theory alternative.
  - ω→π0ℓℓ: the NA60 2016 pole (μμ, HEPData) and A2 2017 (ee, HEPData). Quote VMD and the dispersive result (Schneider 2012) as alternatives, because the "puzzle" makes this an O(30%) shape uncertainty near the endpoint (my estimate).
  - φ→π0: KLOE-2 2016 (HEPData).
- **Rational approximants.** Masjuan, Escribano and Sanchez-Puertas are the alternative parametrisation with uncertainties for η and η′.
- **Normalisation of V→XX̄.** Scale from Γ(V→e+e−) (PDG 2026 M009.4, M001.7, M004.5) with VMD charge ratios.

### PDG 2026 normalisation values (PDG API, edition 2026, CC BY 4.0)

| pdgid | quantity | PDG 2026 value |
|---|---|---|
| S009.1 | BR(π0→γγ) | (98.823 ± 0.034)% (OUR FIT) |
| S009.2 | BR(π0→e+e−γ) | (1.174 ± 0.035)×10^-2 |
| S009T | τ(π0) | (8.43 ± 0.13)×10^-17 s |
| S009A | π0 TFF linear coefficient a | 0.0332 ± 0.0029 (OUR AVERAGE) |
| S014W | Γ(η) | 1.31 ± 0.05 keV |
| S014.1 | BR(η→γγ) | (39.36 ± 0.18)% |
| S014.8 | BR(η→e+e−γ) | (6.96 ± 0.18)×10^-3 |
| S014.13 | BR(η→μ+μ−γ) | (2.98 ± 0.13)×10^-4 |
| S014LAM | Λ in η→ℓℓγ | 0.731 ± 0.013 GeV |
| M002W | Γ(η′) | 0.188 ± 0.006 MeV |
| M002.6 | BR(η′→γγ) | (2.307 ± 0.033)% |
| M002.28 | BR(η′→γe+e−) | (4.80 ± 0.15)×10^-4 |
| M002.20 | BR(η′→μ+μ−γ) | (1.13 ± 0.28)×10^-4 |
| M002FFL | η′→γℓℓ TFF slope b | 1.53 ± 0.04 GeV^-2 |
| M001W | Γ(ω) | 8.68 ± 0.13 MeV |
| M001.3 | BR(ω→π0γ) | (8.33 ± 0.25)% |
| M001.14 | BR(ω→π0e+e−) | (7.7 ± 0.6)×10^-4 |
| M001.11 | BR(ω→π0μ+μ−) | (1.34 ± 0.18)×10^-4 |
| M001.7 | BR(ω→e+e−) | (7.41 ± 0.19)×10^-5 |
| M001LAM / M001A02 | Λ in ω→π0μμ / ω→π0ee | 0.670 ± 0.006 / 0.71 ± 0.04 GeV |
| M009W0 | Γ(ρ0), e+e− | 147.4 ± 0.8 MeV |
| M009.4 | BR(ρ→e+e−) | (4.72 ± 0.05)×10^-5 |
| M009.6 | BR(ρ→μ+μ−) | (4.55 ± 0.28)×10^-5 |
| M004W | Γ(φ) | 4.249 ± 0.013 MeV |
| M004.5 | BR(φ→e+e−) | (2.963 ± 0.034)×10^-4 |
| M004.7 / M004.21 | BR(φ→π0γ) / BR(φ→π0e+e−) | (1.33 ± 0.05)×10^-3 / (1.33 +0.07 −0.10)×10^-5 |
| M004A00 | β in φ→π0e+e− | 2.02 ± 0.11 GeV^-2 |
| S016CR | proton charge radius | 0.8407 ± 0.0006 fm |
| S017AV | λ = g_A/g_V (neutron β decay) | −1.2753 ± 0.0013 |

Listings (`/listings/<pdgid>`) give each measurement with its INSPIRE id and whether it entered the average. The TFF-slope measurements above are cross-referenced in that way.

### References

#### Internal pair production associated with the emission of high-energy gamma rays
- **Ref:** Kroll, Norman M. et al., Phys.Rev. 98 1355 (1955). texkey `Kroll:1955zu`, INSPIRE [2680](https://inspirehep.net/literature/2680), arXiv —, DOI 10.1103/PhysRev.98.1355
- **Provides:** Kroll-Wada QED formula for internal pair conversion P -> gamma l+l- relative to P -> gamma gamma (pointlike; multiply by |F(q^2)|^2).
- **Where:** Distribution functions in the paper (eq. numbers not checked here).
- **Data:** none (formula)
- **Use:** default: defines the Dalitz kernel; standard form also reproduced in Landsberg 1985.

#### Investigation of $\eta$ Meson Electromagnetic Structure in $\eta \to \mu^+ \mu^- \gamma$ Decay
- **Ref:** Dzhelyadin, R.I. et al., Phys.Lett.B 94 548 (1980). texkey `Dzhelyadin:1980kh`, INSPIRE [154039](https://inspirehep.net/literature/154039), arXiv —, DOI 10.1016/0370-2693(80)90937-5
- **Provides:** eta -> mu mu gamma slope (Lepton-G).
- **Values:** V: Lambda = 0.72 +- 0.09 GeV
- **Where:** PDG listing.
- **Data:** none
- **Use:** historical; in PDG average.

#### Further Study of $\eta^\prime \to \mu^+ \mu^- \gamma$ Decay
- **Ref:** Dzhelyadin, R.I. et al., Sov.J.Nucl.Phys. 32 520 (1980). texkey `Dzhelyadin:1980ki`, INSPIRE [154040](https://inspirehep.net/literature/154040), arXiv —, DOI —
- **Provides:** eta' -> mu mu gamma slope (Lepton-G).
- **Values:** V: b = 1.7 +- 0.4 GeV^-2
- **Where:** PDG listing.
- **Data:** none
- **Use:** historical; in PDG average.

#### Study of the Electromagnetic Transition Form-factor in $\omega \to \pi^0 \mu^+ \mu^-$ Decay
- **Ref:** Dzhelyadin, R.I. et al., Phys.Lett.B 102 296 (1981). texkey `Dzhelyadin:1980tj`, INSPIRE [158442](https://inspirehep.net/literature/158442), arXiv —, DOI 10.1016/0370-2693(81)90879-0
- **Provides:** omega -> pi0 mu mu TFF (Lepton-G), first evidence of omega TFF enhancement over VMD.
- **Values:** V: Lambda = 0.65 +- 0.03 GeV
- **Where:** PDG listing.
- **Data:** none
- **Use:** historical; not in PDG 2026 average.

#### Electromagnetic Decays of Light Mesons
- **Ref:** Landsberg, L.G., Phys.Rept. 128 301 (1985). texkey `Landsberg:1985gaz`, INSPIRE [227609](https://inspirehep.net/literature/227609), arXiv —, DOI 10.1016/0370-1573(85)90129-2
- **Provides:** Review: Kroll-Wada formalism for P -> gamma l l, V -> P l l, P -> l l, P' -> P l l; TFF definitions, pole/VMD expectations.
- **Where:** Review text; eq. numbers not checked here (no arXiv source).
- **Data:** none
- **Use:** default reference for conventions (TFF normalisation F(0)=1, pole parametrisation); numbers in it are superseded by PDG 2026.

#### Nonabelian Anomaly and Vector Mesons as Dynamical Gauge Bosons of Hidden Local Symmetries
- **Ref:** Fujiwara, Takanori et al., Prog.Theor.Phys. 73 926 (1985). texkey `Fujiwara:1984mp`, INSPIRE [15927](https://inspirehep.net/literature/15927), arXiv —, DOI 10.1143/PTP.73.926
- **Provides:** Anomalous (WZW) HLS: VVP, VPPP couplings for P -> gamma gamma*, omega -> pi gamma*.
- **Where:** Paper.
- **Data:** none
- **Use:** framework reference for VMD anomalous couplings.

#### Nonlinear Realization and Hidden Local Symmetries
- **Ref:** Bando, Masako et al., Phys.Rept. 164 217 (1988). texkey `Bando:1987br`, INSPIRE [252239](https://inspirehep.net/literature/252239), arXiv —, DOI 10.1016/0370-1573(88)90019-1
- **Provides:** Hidden local symmetry (VMD as gauge theory) framework.
- **Where:** Review.
- **Data:** none
- **Use:** framework reference for VMD couplings.

#### A Measurement of the pi0, eta and eta-prime electromagnetic form-factors
- **Ref:** CELLO Collab., Behrend, H.J. et al., Z.Phys.C 49 401 (1991). texkey `CELLO:1990klc`, INSPIRE [299282](https://inspirehep.net/literature/299282), arXiv —, DOI 10.1007/BF01549692
- **Provides:** Spacelike gamma* gamma -> pi0, eta, eta' TFFs (first spacelike pi0); pole-mass fits Lambda.
- **Values:** V: PDG listing a = 0.0326 +- 0.0026 +- 0.0026 (extrapolated)
- **Where:** HEPData Tables 1-4 (Table 4: pole fit F(Q2)=const/(1+Q2/Lambda^2)).
- **Data:** HEPData 10.17182/hepdata.45172.v1 (4 tables) — tables: Table 1: No description provided.; Table 2: No description provided.; Table 3: No description provided.; Table 4: The value of CONST(N=LAMBDA) is obtained from the fitting of Q2-dependence of for
- **Use:** cross-check / input to slope extrapolation (PDG uses 0.0326(26)(26) from CELLO).

#### Measurement of the slope of the pi0 electromagnetic form-factor
- **Ref:** Farzanpay, F. et al., Phys.Lett.B 278 413 (1992). texkey `Farzanpay:1992pz`, INSPIRE [338523](https://inspirehep.net/literature/338523), arXiv —, DOI 10.1016/0370-2693(92)90577-Q
- **Provides:** pi0 TFF slope (pi- p -> pi0 n at rest).
- **Values:** V: 0.026 +- 0.024 +- 0.048
- **Where:** HEPData Table 1.
- **Data:** HEPData 10.17182/hepdata.29240.v1 — tables: Table 1: The PI0 form factor is parameterized as F(M(ee)**2) = 1 + SLOPE*(M(ee)/M(pi))**2.
- **Use:** historical; in PDG average.

#### Measurement of the pi0 electromagnetic transition form-factor
- **Ref:** SINDRUM-I Collab., Meijer Drees, R. et al., Phys.Rev.D 45 1439 (1992). texkey `SINDRUM-I:1992sse`, INSPIRE [338525](https://inspirehep.net/literature/338525), arXiv —, DOI 10.1103/PhysRevD.45.1439
- **Provides:** pi0 TFF slope (SINDRUM-I).
- **Values:** V: 0.025 +- 0.014 +- 0.026
- **Where:** PDG listing.
- **Data:** none
- **Use:** historical; in PDG average.

#### Measurements of the meson - photon transition form-factors of light pseudoscalar mesons at large momentum transfer
- **Ref:** CLEO Collab., Gronberg, J. et al., Phys.Rev.D 57 33 (1998). texkey `CLEO:1997fho`, INSPIRE [446031](https://inspirehep.net/literature/446031), arXiv hep-ex/9707031, DOI 10.1103/PhysRevD.57.33
- **Provides:** Spacelike TFFs of pi0 (1.5-9 GeV2), eta (to 20), eta' (to 30 GeV2).
- **Where:** HEPData Tables 1-10 (per decay channel, with BR assumptions stated).
- **Data:** HEPData 10.17182/hepdata.47203.v1 (10 tables) — tables: Table 1: The results of PI0 --&gt; GAMMA GAMMA analysis assuming Br(PI0--&gt;2GAMMA)=0.99.; Table 2: The results of ETA --&gt; GAMMA GAMMA analysis assuming Br(ETA--&gt;2GAMMA)=0.39.; Table 3: The results of ETA --&gt; 3PI0 analysis assuming Br(ETA--&gt;3PI0)*Br(PI0--&gt;2G; Table 4: The results of ETA --&gt; PI+ PI- PI0 analysis assuming Br(ETA --&gt; PI+ PI- PI  (arXiv licence: arxiv.org/licenses/assumed-1991-2003/)
- **Use:** input to rational-approximant / dispersive fits; not needed for light-state production.

#### Measurement of the gamma gamma* ---> pi0 transition form factor
- **Ref:** BaBar Collab., Aubert, Bernard et al., Phys.Rev.D 80 052002 (2009). texkey `BaBar:2009rrj`, INSPIRE [821653](https://inspirehep.net/literature/821653), arXiv 0905.4778, DOI 10.1103/PhysRevD.80.052002
- **Provides:** Spacelike pi0 TFF Q2 = 4-40 GeV2 (rise above asymptotic pQCD).
- **Where:** HEPData Table 1 (cross section).
- **Data:** HEPData 10.17182/hepdata.174364.v1 — tables: Table 1: Cross section for $e^+e^-\to e^+e^-\pi^0$ (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check at large Q2 only; in tension with Belle above ~9 GeV2.

#### Study of the electromagnetic transition form-factors in eta ---> mu+ mu- gamma and omega ---> mu+ mu- pi0 decays with NA60
- **Ref:** NA60 Collab., Arnaldi, R. et al., Phys.Lett.B 677 260 (2009). texkey `NA60:2009una`, INSPIRE [813357](https://inspirehep.net/literature/813357), arXiv 0902.2547, DOI 10.1016/j.physletb.2009.05.029
- **Provides:** eta -> mu mu gamma and omega -> mu mu pi0 pole slopes (In-In peripheral).
- **Values:** V: Lambda^-2 = 1.95(17)(5) eta; 2.24(6)(2) omega GeV^-2; BR(omega->mu mu pi0) = 1.73(25)(14)e-4
- **Where:** Abstract.
- **Data:** none on HEPData (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** superseded by NA60 2016 (both still in PDG average).

#### Exploring Portals to a Hidden Sector Through Fixed Targets
- **Ref:** Batell, Brian et al., Phys.Rev.D 80 095024 (2009). texkey `Batell:2009di`, INSPIRE [824478](https://inspirehep.net/literature/824478), arXiv 0906.5614, DOI 10.1103/PhysRevD.80.095024
- **Provides:** Br(pi0 -> gamma V) ~= 2 kappa^2 (1 - m_V^2/m_pi^2)^3 and three-body P -> gamma V h'; production at proton fixed targets.
- **Where:** arXiv source, section on pi0 decays (eq. for Br_{pi0->gamma V}; also Br_{K_L->V gamma}).
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** default formula for P -> gamma X (dark photon); generalise with TFF and charge factors.

#### Measurement of the $\gamma \gamma^* --> \eta$ and $\gamma \gamma* --> \eta'$ transition form factors
- **Ref:** BaBar Collab., del Amo Sanchez, P. et al., Phys.Rev.D 84 052001 (2011). texkey `BaBar:2011nrp`, INSPIRE [883525](https://inspirehep.net/literature/883525), arXiv 1101.1142, DOI 10.1103/PhysRevD.84.052001
- **Provides:** Spacelike eta and eta' TFFs Q2 = 4-40 GeV2.
- **Where:** HEPData Tables 1-2.
- **Data:** HEPData 10.17182/hepdata.174569.v1 — tables: Table 1: Cross section for $e^+e^-\to e^+e^-\eta$; Table 2: Cross section for $e^+e^-\to e^+e^-\eta^\prime$ (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** input to RA fits; not needed for light-state production.

#### Observing a light dark matter beam with neutrino experiments
- **Ref:** deNiverville, Patrick et al., Phys.Rev.D 84 075020 (2011). texkey `deNiverville:2011it`, INSPIRE [919606](https://inspirehep.net/literature/919606), arXiv 1107.4580, DOI 10.1103/PhysRevD.84.075020
- **Provides:** Light DM beam from meson decays (pi0, eta -> gamma V*, V* -> chi chibar) at neutrino experiments.
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** application/benchmark for P -> gamma chi chibar.

#### Measurement of $\gamma \gamma^* \to \pi^0$ transition form factor at Belle
- **Ref:** Belle Collab., Uehara, S. et al., Phys.Rev.D 86 092007 (2012). texkey `Belle:2012wwz`, INSPIRE [1114749](https://inspirehep.net/literature/1114749), arXiv 1205.3249, DOI 10.1103/PhysRevD.86.092007
- **Provides:** Spacelike pi0 TFF Q2 = 4-40 GeV2.
- **Where:** HEPData Table 1.
- **Data:** HEPData 10.17182/hepdata.174764.v1 — tables: Table 1: Cross section for $e^+e^-\to e^+e^-\pi^0$ (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check; disagrees with BaBar at high Q2 (see tensions).

#### $\gamma*\gamma \to \pi^0$ transition form factor at low-energies from a model-independent approach
- **Ref:** Masjuan, Pere, Phys.Rev.D 86 094021 (2012). texkey `Masjuan:2012wy`, INSPIRE [1118059](https://inspirehep.net/literature/1118059), arXiv 1206.2549, DOI 10.1103/PhysRevD.86.094021
- **Provides:** Pade-approximant fit to spacelike pi0 TFF data; slope and curvature.
- **Values:** U: slope/curvature values to be transcribed from the paper
- **Where:** Abstract (values not in abstract).
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative pi0 TFF parametrisation.

#### The $\omega -> \pi^0 \gamma^*$ and $\phi -> \pi^0 \gamma^*$ transition form factors in dispersion theory
- **Ref:** Schneider, Sebastian P. et al., Phys.Rev.D 86 054013 (2012). texkey `Schneider:2012ez`, INSPIRE [1118267](https://inspirehep.net/literature/1118267), arXiv 1206.3098, DOI 10.1103/PhysRevD.86.054013
- **Provides:** Dispersive omega -> pi0 gamma* and phi -> pi0 gamma* TFFs.
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** theory alternative for omega -> pi0 X Xbar; fails to reproduce NA60 at high Mll (omega TFF puzzle).

#### New determination of the $\eta$ transition form factor in the Dalitz decay $\eta \to e^+e^−\gamma$ with the Crystal Ball/TAPS detectors at the Mainz Microtron
- **Ref:** A2 Collab., Aguar-Bartolome, P. et al., Phys.Rev.C 89 044608 (2014). texkey `A2:2013wad`, INSPIRE [1255071](https://inspirehep.net/literature/1255071), arXiv 1309.5648, DOI 10.1103/PhysRevC.89.044608
- **Provides:** eta -> e+e-gamma slope (2014 A2 analysis).
- **Values:** V (truncated abstract): Lambda^-2 = (1.95 +- 0. ...) GeV^-2 -- remainder not read
- **Where:** Abstract.
- **Data:** none on HEPData (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** superseded by A2 2017 (not in PDG 2026 Lambda listing).

#### Dispersive analysis of the pion transition form factor
- **Ref:** Hoferichter, Martin et al., Eur.Phys.J.C 74 3180 (2014). texkey `Hoferichter:2014vra`, INSPIRE [1322719](https://inspirehep.net/literature/1322719), arXiv 1410.4691, DOI 10.1140/epjc/s10052-014-3180-0
- **Provides:** Dispersive singly-virtual pi0 TFF (timelike from e+e- -> 3pi, continued to spacelike); slope.
- **Values:** V: a_pi = (30.7 +- 0.6) x 10^-3
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** theory value of the slope; superseded for the full TFF by Hoferichter 2018.

#### \eta and \eta' transition form factors from rational approximants
- **Ref:** Escribano, R. et al., Phys.Rev.D 89 034014 (2014). texkey `Escribano:2013kba`, INSPIRE [1241848](https://inspirehep.net/literature/1241848), arXiv 1307.2061, DOI 10.1103/PhysRevD.89.034014
- **Provides:** eta and eta' spacelike TFFs from rational approximants; slopes, curvatures.
- **Values:** U: values to transcribe
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative.

#### New weakly-coupled forces hidden in low-energy QCD
- **Ref:** Tulin, Sean, Phys.Rev.D 89 114008 (2014). texkey `Tulin:2014tya`, INSPIRE [1291127](https://inspirehep.net/literature/1291127), arXiv 1404.4370, DOI 10.1103/PhysRevD.89.114008
- **Provides:** Leptophobic B-boson (baryon number) in light-meson decays: eta, eta', omega, phi -> X + ..., X -> pi0 gamma.
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** reference for non-dark-photon couplings in meson decays (charge factors via VMD).

#### Observation of the Dalitz Decay $\eta' \to \gamma e^+e^-$
- **Ref:** BESIII Collab., Ablikim, M. et al., Phys.Rev.D 92 012001 (2015). texkey `BESIII:2015zpz`, INSPIRE [1364494](https://inspirehep.net/literature/1364494), arXiv 1504.06016, DOI 10.1103/PhysRevD.92.012001
- **Provides:** First observation eta' -> gamma e+e-; ratio to gamma gamma; |F|^2 in 8 Mee bins.
- **Values:** V: Gamma(gee)/Gamma(gg) = 2.13(9)(7)e-2; B = 4.69(20)(23)e-4; PDG listing b = 1.60(17)(8) GeV^-2
- **Where:** Abstract; HEPData Table 2 (|F|^2 per bin).
- **Data:** HEPData 10.17182/hepdata.73672.v1 — tables: Table 1: Fitted ($n^{\text{obs}}_i$) and efficiency-corrected ($n^{\text{corr}}_i$) signal; Table 2: Values of $|F|^2$ in each $M(e^+e^-)$ bin. (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** superseded by BESIII 2024 (PDG 2026 excludes it from average).

#### The $\eta $ transition form factor from space- and time-like experimental data
- **Ref:** Escribano, R. et al., Eur.Phys.J.C 75 414 (2015). texkey `Escribano:2015nra`, INSPIRE [1365299](https://inspirehep.net/literature/1365299), arXiv 1504.07742, DOI 10.1140/epjc/s10052-015-3642-z
- **Provides:** eta TFF from space- and timelike data (incl. A2 2014) via rational approximants; slope/curvature.
- **Values:** U: values to transcribe
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative eta TFF with uncertainties (predates BESIII 2025).

#### Precision study of the $\eta\to\mu^+\mu^-\gamma$ and $\omega\to\mu^+\mu^-\pi^0$ electromagnetic transition form-factors and of the $\rho\to\mu^+\mu^-$ line shape in NA60
- **Ref:** NA60 Collab., Arnaldi, R. et al., Phys.Lett.B 757 437 (2016). texkey `NA60:2016nad`, INSPIRE [1452485](https://inspirehep.net/literature/1452485), arXiv 1608.07898, DOI 10.1016/j.physletb.2016.04.013
- **Provides:** eta -> mu mu gamma and omega -> mu mu pi0 TFFs (p-A, 10x stats), pole fit |F|^2=(1-M^2/Lambda^2)^-2.
- **Values:** V: Lambda_eta^-2 = 1.934(67)(50); Lambda_omega^-2 = 2.223(26)(37) GeV^-2; BR(omega->mu mu pi0) = 1.41(9)(15)e-4
- **Where:** Abstract; HEPData Table 1 (eta), Table 2 (omega).
- **Data:** HEPData 10.17182/hepdata.175354.v1 — tables: Table 1: Differential $\eta\to \mu^+\mu^-\gamma$ decay; Table 2: Differential $\omega\to \mu^+\mu^-\pi^0$ decay (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** default data for omega -> pi0 l l shape; default eta mu-channel.

#### Measurement of the $\phi \to \pi^0 e^+e^-$ transition form factor with the KLOE detector
- **Ref:** KLOE-2 Collab., Anastasi, A. et al., Phys.Lett.B 757 362 (2016). texkey `KLOE-2:2016pnx`, INSPIRE [1416825](https://inspirehep.net/literature/1416825), arXiv 1601.06565, DOI 10.1016/j.physletb.2016.04.015
- **Provides:** phi -> pi0 e+e- TFF |F_phi pi0(q^2)| and slope.
- **Values:** V: PDG listing beta = 2.02 +- 0.11 GeV^-2
- **Where:** HEPData Table 1.
- **Data:** HEPData 10.17182/hepdata.77046.v1 — tables: Table 1: KLOE measurement of the transition form factor $| F_{\phi \, \pi^0}(q^2) |$ of th (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** default for phi -> pi0 X Xbar shape.

#### Measurement of the $\pi^0$ electromagnetic transition form factor slope
- **Ref:** NA62 Collab., Lazzeroni, C. et al., Phys.Lett.B 768 38 (2017). texkey `NA62:2016zfg`, INSPIRE [1506406](https://inspirehep.net/literature/1506406), arXiv 1612.08162, DOI 10.1016/j.physletb.2017.02.042
- **Provides:** pi0 TFF slope a_pi from K+- -> pi+- pi0_D, pi0_D -> e+e-gamma (timelike, x=(Mee/Mpi)^2).
- **Values:** V: a = (3.68 +- 0.51 stat +- 0.25 syst) x 10^-2 (PDG listing; abstract: 3.68 +- 0.57)
- **Where:** Abstract; HEPData Table 1 (data and MC event counts vs x).
- **Data:** HEPData 10.17182/hepdata.77001.v1 (1 table) — tables: Table 1: Number of reconstructed data events and MC events as a function of the Dalitz kin (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check of the slope; most precise timelike measurement.

#### Measurement of the $\pi^{0}\to e^{+}e^{-}\gamma$ Dalitz decay at the Mainz Microtron
- **Ref:** A2 Collab., Adlarson, P. et al., Phys.Rev.C 95 025202 (2017). texkey `A2:2016sjm`, INSPIRE [1498079](https://inspirehep.net/literature/1498079), arXiv 1611.04739, DOI 10.1103/PhysRevC.95.025202
- **Provides:** pi0 TFF slope from gamma p -> pi0 p, pi0 -> e+e-gamma; differential |F|^2 in Mee.
- **Values:** V: a_pi = 0.030 +- 0.010 (total)
- **Where:** Abstract; HEPData Table 1 (differential decay).
- **Data:** HEPData 10.17182/hepdata.175450.v1 — tables: Table 1: Differential $\pi^0\to e^+e^-\gamma$ decay (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check.

#### Measurement of the $\omega \to \pi^0 e^+e^-$ and $\eta \to e^+e^- \gamma$ Dalitz decays with the A2 setup at MAMI
- **Ref:** Adlarson, P. et al., Phys.Rev.C 95 035208 (2017). texkey `Adlarson:2016hpp`, INSPIRE [1486671](https://inspirehep.net/literature/1486671), arXiv 1609.04503, DOI 10.1103/PhysRevC.95.035208
- **Provides:** eta -> e+e-gamma slope Lambda_eta^-2 and omega -> pi0 e+e- slope Lambda_omega^-2 (timelike) with differential |F|^2.
- **Values:** V: Lambda_eta^-2 = 1.97 +- 0.11 GeV^-2; Lambda_omega^-2 = 1.99 +- 0.21 GeV^-2 (PDG: Lambda = 0.712(20), 0.709(37) GeV)
- **Where:** Abstract; HEPData Table 1 (eta), Table 2 (omega).
- **Data:** HEPData 10.17182/hepdata.175401.v1 — tables: Table 1: Differential $\eta\to e^+e^-\gamma$ decay; Table 2: Differential $\omega\to e^+e^-\pi^0$ decay (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** default data for omega -> pi0 e+e- (only e+e- measurement); cross-check eta.

#### Pseudoscalar-pole contribution to the $(g_{\mu}-2)$: a rational approach
- **Ref:** Masjuan, Pere et al., Phys.Rev.D 95 054026 (2017). texkey `Masjuan:2017tvw`, INSPIRE [1510073](https://inspirehep.net/literature/1510073), arXiv 1701.05829, DOI 10.1103/PhysRevD.95.054026
- **Provides:** Rational-approximant (Canterbury) description of pi0, eta, eta' TFFs (space- and timelike data).
- **Values:** V: a_mu^{HLbL;P} = 94.3(5.3)e-11
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative TFF parametrisation with systematic error.

#### Pion-pole contribution to hadronic light-by-light scattering in the anomalous magnetic moment of the muon
- **Ref:** Hoferichter, Martin et al., Phys.Rev.Lett. 121 112002 (2018). texkey `Hoferichter:2018dmo`, INSPIRE [1671783](https://inspirehep.net/literature/1671783), arXiv 1805.01471, DOI 10.1103/PhysRevLett.121.112002
- **Provides:** Dispersive doubly-virtual pi0 TFF (letter).
- **Values:** V: a_mu^{pi0-pole} = 62.6^{+3.0}_{-2.5} x 10^-11
- **Where:** Abstract.
- **Data:** see JHEP companion (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cite together with the JHEP paper.

#### Dispersion relation for hadronic light-by-light scattering: pion pole
- **Ref:** Hoferichter, Martin et al., JHEP 10 141 (2018). texkey `Hoferichter:2018kwz`, INSPIRE [1687430](https://inspirehep.net/literature/1687430), arXiv 1808.04823, DOI 10.1007/JHEP10(2018)141
- **Provides:** Dispersive doubly-virtual pi0 TFF with full uncertainty band, space- and timelike at low energy.
- **Where:** arXiv ancillary files TFF_full_band_ind_half.dat + readme.txt.
- **Data:** arXiv ancillary (arXiv non-exclusive licence; JHEP article CC-BY via SCOAP3) — arXiv anc: TFF_full_band_ind_half.dat, readme.txt (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT pi0 TFF shape (machine-readable band).

#### Lattice calculation of the pion transition form factor with $N_f=2+1$ Wilson quarks
- **Ref:** Gérardin, Antoine et al., Phys.Rev.D 100 034520 (2019). texkey `Gerardin:2019vio`, INSPIRE [1726418](https://inspirehep.net/literature/1726418), arXiv 1903.09471, DOI 10.1103/PhysRevD.100.034520
- **Provides:** Lattice (Nf=2+1) doubly-virtual pi0 TFF.
- **Where:** arXiv ancillary TFF.dat.
- **Data:** arXiv ancillary (arXiv non-exclusive licence) — arXiv anc: TFF.dat (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** independent cross-check of the dispersive TFF.

#### Precision measurement of the neutral pion lifetime
- **Ref:** PrimEx-II Collab., Larin, I. et al., Science 368 506 (2020). texkey `PrimEx-II:2020jwd`, INSPIRE [1832996](https://inspirehep.net/literature/1832996), arXiv —, DOI 10.1126/science.aay6641
- **Provides:** Gamma(pi0 -> gamma gamma) from Primakoff photoproduction.
- **Values:** V: 7.798(56)(109) eV; PrimEx-I+II average 7.802(52)(105) eV
- **Where:** Abstract.
- **Data:** none
- **Use:** cross-check of pi0 width normalisation (PDG 2026 lifetime average includes PrimEx).

#### A dispersive analysis of $\eta'\to\pi^+\pi^-\gamma$ and $\eta'\to \ell^+\ell^-\gamma$
- **Ref:** Holz, Simon et al., Eur.Phys.J.C 82 434 (2022). texkey `Holz:2022hwz`, INSPIRE [2032003](https://inspirehep.net/literature/2032003), arXiv 2202.05846, DOI 10.1140/epjc/s10052-022-10247-7
- **Provides:** Dispersive eta' TFF incl. rho-omega mixing; prediction for eta' -> l l gamma slope.
- **Values:** V: b_eta' = 1.431(23) (arXiv:2202.05846v3; the v1 abstract gave 1.455(24)) GeV^-2
- **Where:** Abstract.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative/theory cross-check for eta' slope.

#### Improved measurements of the Dalitz decays $\eta/\eta'\rightarrow\gamma e^{+}e^{-}$
- **Ref:** BESIII Collab., Ablikim, M. et al., Phys.Rev.D 109 072001 (2024). texkey `BESIII:2024pxo`, INSPIRE [2747714](https://inspirehep.net/literature/2747714), arXiv 2401.09136, DOI 10.1103/PhysRevD.109.072001
- **Provides:** Improved eta, eta' -> gamma e+e- BRs and TFF slopes (10^10 J/psi).
- **Values:** V: B(eta->gee)=7.07(5)(23)e-3; B(eta'->gee)=4.83(7)(14)e-4; PDG listing b_eta' = 1.524(41) GeV^-2, Lambda_eta = 0.749(27)(8) GeV
- **Where:** Abstract; HEPData tables eta2gee, etaprime2gee (binned Mee spectra).
- **Data:** HEPData 10.17182/hepdata.157334.v1 — tables: eta2gee: The binned invariant mass spectrum of $e^+e^-$ pairs produced from the $\eta\to \; etaprime2gee: The binned invariant mass spectrum of $e^+e^-$ pairs produced from the $\eta (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** default eta' slope (dominates PDG 2026 average); eta slope superseded by BESIII 2025 combination.

#### Study of η′ → π$^{+}$π$^{−}$l$^{+}$l$^{−}$ decays at BESIII
- **Ref:** BESIII Collab., Ablikim, Medina et al., JHEP 07 135 (2024). texkey `BESIII:2024awu`, INSPIRE [2755429](https://inspirehep.net/literature/2755429), arXiv 2402.01993, DOI 10.1007/JHEP07(2024)135
- **Provides:** eta' -> pi+pi- l+l- BRs and slope b_eta'.
- **Values:** V: b_eta' = 1.30 +- 0.19 GeV^-2
- **Where:** Abstract.
- **Data:** none on HEPData (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check of eta' slope (not in PDG average).

#### Review of particle physics
- **Ref:** Particle Data Group Collab., Navas, S. et al., Phys.Rev.D 110 030001 (2024). texkey `ParticleDataGroup:2024cfk`, INSPIRE [2817040](https://inspirehep.net/literature/2817040), arXiv —, DOI 10.1103/PhysRevD.110.030001
- **Provides:** Review of Particle Physics 2024.
- **Where:** PDG listings.
- **Data:** PDG API (CC BY 4.0)
- **Use:** superseded by PDG 2026 for normalisation.

#### Measurement of the $\eta$ transition form factor through $\eta' \rightarrow \pi^+\pi^-\eta$ decay
- **Ref:** BESIII Collab., Ablikim, Medina et al., Phys.Rev.D 112 052007 (2025). texkey `BESIII:2025ivm`, INSPIRE [2932552](https://inspirehep.net/literature/2932552), arXiv 2506.08576, DOI 10.1103/5k2q-zgyz
- **Provides:** eta TFF slope via eta' -> pi pi eta, eta -> gamma l l (e and mu), combined with 2024; dark-photon limits in eta -> gamma A'.
- **Values:** V: combined Lambda^-2 = 1.707 +- 0.076 stat +- 0.029 syst GeV^-2; B(eta->gee) = 6.93(28)e-3; B(eta->g mu mu) = 2.97(11)(7)e-4
- **Where:** Abstract.
- **Data:** none on HEPData at time of check (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** current BESIII eta slope; in tension with A2/NA60 (see tensions).

#### The anomalous magnetic moment of the muon in the Standard Model: an update
- **Ref:** Aliberti, R. et al., Phys.Rept. 1143 2397 (2025). texkey `Aliberti:2025beg`, INSPIRE [2925594](https://inspirehep.net/literature/2925594), arXiv 2505.21476, DOI 10.1016/j.physrep.2025.08.002
- **Provides:** Muon g-2 Theory Initiative 2025 update: consolidated pseudoscalar TFF evaluations (pi0, eta, eta' poles).
- **Where:** Review.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** secondary: use to locate the latest primary TFF papers; do not cite its numbers as primary.

#### Dispersive determination of the $\eta$ and $\eta^\prime$ transition form factors
- **Ref:** Holz, Simon et al., PoS CD2024 036 (2026). texkey `Holz:2025sgv`, INSPIRE [3112770](https://inspirehep.net/literature/3112770), arXiv —, DOI 10.22323/1.479.0036
- **Provides:** Dispersive eta and eta' TFFs (proceedings; summarises the full analysis).
- **Values:** V: a_mu^{eta-pole} = 14.7(9)e-11, a_mu^{eta'-pole} = 13.5(7)e-11
- **Where:** Abstract (PoS CD2024).
- **Data:** none found
- **Use:** pointer only; full journal paper(s) for the eta/eta' dispersive TFF not located on INSPIRE in this search -- cite the full paper once identified.

#### Review of Particle Physics
- **Ref:** Particle Data Group Collab., Takahashi, F. et al., Int.J.Mod.Phys.A 41 2630011 (2026). texkey `ParticleDataGroup:2026mpi`, INSPIRE [3193100](https://inspirehep.net/literature/3193100), arXiv —, DOI 10.1142/s0217751x26300115
- **Provides:** Review of Particle Physics 2026: BRs, widths, TFF slope averages used for normalisation.
- **Values:** V: see PDG table in LITERATURE.md
- **Where:** PDG API edition 2026 (data release 2026-05-30); pdgids listed in data_availability.md.
- **Data:** PDG API https://pdgapi.lbl.gov (licence CC BY 4.0 per /info)
- **Use:** DEFAULT normalisation source (record pdgid with every number).


## 2. Proton electromagnetic form factors and proton bremsstrahlung (16 references)

**Defaults and why.**
- **Spacelike G_E, G_M.** Ye et al. 2018: a global z-expansion with two-photon exchange (TPE) and uncertainty bands in the supplement. For low Q² with full correlations, use Borah et al. 2020. Kelly 2004 is the simple, generator-friendly alternative. Bernauer 2014 (A1) is the data cross-check.
- **Timelike F1^p below the N N̄ threshold**, which bremsstrahlung of m_V ≲ 2 GeV needs. Use the extended-VMD fit of Faessler, Krivoruchenko and Martemyanov 2010 with the per-resonance coefficients written out in Foroughi-Abari–Ritz 2022 (f_ρ = {0.616, 0.223, −0.339}, f_ω = {1.011, −0.881, 0.369}). It is the de facto standard: deNiverville et al. 2017 (BdNMC, MIT) and FAR 2022 use it, so results stay comparable. Its known weakness is that ρ and ω are degenerate in the fit (deNiverville 2017 notes this).
- **Uncertainty for the timelike F1^p.** Vary (i) the off-shell form-factor scale Λ_p over 1–2 GeV (FAR 2022), (ii) FKM against the dispersive Lin–Hammer–Meißner FFs, and (iii) FWW against Blümlein–Brunner against the elastic Gorbunov–Kriukova treatments.
- **Scalar-nucleon timelike FF.** Use f_{f0} = {0.28, 1.8, −0.99} as quoted by FAR from Batell et al. 2021. This is a model, not data.

### References

#### Dilepton spectra from decays of light unflavored mesons
- **Ref:** Faessler, Amand et al., Phys.Rev.C 61 035206 (2000). texkey `Faessler:1999de`, INSPIRE [498191](https://inspirehep.net/literature/498191), arXiv nucl-th/9904024, DOI 10.1103/PhysRevC.61.035206
- **Provides:** VMD dilepton spectra from light-meson decays (TFF models for Dalitz decays).
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/assumed-1991-2003/)
- **Use:** alternative VMD TFFs (eta, omega Dalitz); not a proton FF source (note: the bremsstrahlung literature cites FKM 2010, not this).

#### Simple parametrization of nucleon form factors
- **Ref:** Kelly, J.J., Phys.Rev.C 70 068202 (2004). texkey `Kelly:2004hm`, INSPIRE [669316](https://inspirehep.net/literature/669316), arXiv —, DOI 10.1103/PhysRevC.70.068202
- **Provides:** Simple rational parametrisation of G_Ep, G_Mp, G_Mn (4 params each) and G_En (2, Galster-like), spacelike.
- **Values:** U: parameters to transcribe
- **Where:** Table of fit parameters (not verified here; no arXiv source).
- **Data:** transcribe from table
- **Use:** alternative spacelike FF (widely used in generators).

#### Dispersion analysis of the nucleon form-factors including meson continua
- **Ref:** Belushkin, M.A. et al., Phys.Rev.C 75 035202 (2007). texkey `Belushkin:2006qa`, INSPIRE [725103](https://inspirehep.net/literature/725103), arXiv hep-ph/0608337, DOI 10.1103/PhysRevC.75.035202
- **Provides:** Dispersive nucleon FFs with 2pi, KKbar, rho-pi continua.
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/assumed-1991-2003/)
- **Use:** historical dispersive alternative.

#### High-precision determination of the electric and magnetic form factors of the proton
- **Ref:** A1 Collab., Bernauer, J.C. et al., Phys.Rev.Lett. 105 242001 (2010). texkey `A1:2010nsl`, INSPIRE [863641](https://inspirehep.net/literature/863641), arXiv 1007.5076, DOI 10.1103/PhysRevLett.105.242001
- **Provides:** A1 high-precision e p cross sections (Q2<1 GeV2); G_E, G_M; radii.
- **Values:** V: r_E = 0.879(5)(4)(2)(4) fm; r_M = 0.777(13)(9)(5)(2) fm
- **Where:** Abstract.
- **Data:** see 2014 paper supplement (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** superseded by Bernauer 2014.

#### Once more on electromagnetic form factors of nucleons in extended vector meson dominance model
- **Ref:** Faessler, Amand et al., Phys.Rev.C 82 038201 (2010). texkey `Faessler:2009tn`, INSPIRE [835513](https://inspirehep.net/literature/835513), arXiv 0910.5589, DOI 10.1103/PhysRevC.82.038201
- **Provides:** Extended VMD (rho, rho', rho''; omega, omega', omega'') nucleon FFs F1, F2 in space- and timelike regions.
- **Values:** V: parameters as listed in 'where' (from arXiv source)
- **Where:** arXiv source: multiplicative form eq. for F1^N(Q2); masses 0.770/1.250/1.450 GeV (rho=omega degenerate); c^p=0.463, c^n=-0.297 GeV^-2; widths 0.150, 0.0085, 0.300, 0.500 GeV; f1^{rhoNN}=3.02, f1^{omegaNN}=17.2 with g_rho=5.03, g_omega=17.1.
- **Data:** transcribe from text (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT timelike F1^p for proton bremsstrahlung (as used by deNiverville 2017 and Foroughi-Abari-Ritz 2022).

#### Electric and magnetic form factors of the proton
- **Ref:** A1 Collab., Bernauer, J.C. et al., Phys.Rev.C 90 015206 (2014). texkey `A1:2013fsc`, INSPIRE [1244346](https://inspirehep.net/literature/1244346), arXiv 1307.6227, DOI 10.1103/PhysRevC.90.015206
- **Provides:** Full A1 analysis: ~1400 cross sections, world-data FF fits (spline/polynomial), TPE.
- **Where:** Paper + supplemental material.
- **Data:** PRC supplemental material (cross sections, FF fits) -- licence: APS (check before redistribution) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check spacelike FF at low Q2.

#### New Exclusion Limits on Dark Gauge Forces from Proton Bremsstrahlung in Beam-Dump Data
- **Ref:** Blümlein, Johannes et al., Phys.Lett.B 731 320 (2014). texkey `Blumlein:2013cua`, INSPIRE [1264642](https://inspirehep.net/literature/1264642), arXiv 1311.3870, DOI 10.1016/j.physletb.2014.02.029
- **Provides:** Proton bremsstrahlung of dark photons via Fermi-Weizsacker-Williams splitting; nu-Cal I reinterpretation.
- **Where:** arXiv source: production-cross-section section (FWW radiator).
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** reference calculation (modified WW; FAR 2022 compares with it). No timelike proton form factor found in its source.

#### Light dark matter in neutrino beams: production modelling and scattering signatures at MiniBooNE, T2K and SHiP
- **Ref:** deNiverville, Patrick et al., Phys.Rev.D 95 035006 (2017). texkey `deNiverville:2016rqh`, INSPIRE [1485563](https://inspirehep.net/literature/1485563), arXiv 1609.01770, DOI 10.1103/PhysRevD.95.035006
- **Provides:** Light DM production incl. proton bremsstrahlung with FKM timelike F1^p; BdNMC simulation tool.
- **Where:** arXiv source: bremsstrahlung section cites Faessler:2009tn; supplemental material documents BdNMC.
- **Data:** BdNMC code github.com/pgdeniverville/BdNMC (MIT) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** reference implementation of FKM FF in brems; cross-check.

#### Proton and Neutron Electromagnetic Form Factors and Uncertainties
- **Ref:** Ye, Zhihong et al., Phys.Lett.B 777 8 (2018). texkey `Ye:2017gyb`, INSPIRE [1613527](https://inspirehep.net/literature/1613527), arXiv 1707.09063, DOI 10.1016/j.physletb.2017.11.023
- **Provides:** Global fit of p and n EM FFs with z-expansion (t_cut = 4 m_pi^2, t0 = -0.7 GeV2), TPE, uncertainty bands.
- **Values:** V: z-expansion with t_cut=4 m_pi^2, t0=-0.7 GeV^2 (from arXiv source)
- **Where:** arXiv source: z-expansion definition; coefficients and uncertainty-band parametrisations in Supplemental Material.
- **Data:** PLB supplemental material (PLB is open access CC-BY 4.0 via SCOAP3; supplement terms to check) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT spacelike p,n FFs with uncertainties.

#### A small proton charge radius from an electron–proton scattering experiment
- **Ref:** Xiong, W. et al., Nature 575 147 (2019). texkey `Xiong:2019umf`, INSPIRE [1763712](https://inspirehep.net/literature/1763712), arXiv —, DOI 10.1038/s41586-019-1721-2
- **Provides:** Proton charge radius from low-Q2 e p (PRad).
- **Values:** V: r_p = 0.831 +- 0.007 stat +- 0.012 syst fm
- **Where:** Abstract.
- **Data:** none
- **Use:** radius input only (cross-check).

#### Parametrization and applications of the low-$Q^2$ nucleon vector form factors
- **Ref:** Borah, Kaushik et al., Phys.Rev.D 102 074012 (2020). texkey `Borah:2020gte`, INSPIRE [1788630](https://inspirehep.net/literature/1788630), arXiv 2003.13640, DOI 10.1103/PhysRevD.102.074012
- **Provides:** Low-Q2 p and n vector FFs: z-expansion with uncertainties and correlations, new radiative corrections.
- **Where:** Abstract.
- **Data:** parameters/covariance in paper tables (not checked for files) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative default for Q2 <~ few GeV2 (correlations provided).

#### Dispersion-theoretical analysis of the electromagnetic form factors of the nucleon: Past, present and future
- **Ref:** Lin, Yong-Hui et al., Eur.Phys.J.A 57 255 (2021). texkey `Lin:2021umz`, INSPIRE [1868399](https://inspirehep.net/literature/1868399), arXiv 2106.06357, DOI 10.1140/epja/s10050-021-00562-0
- **Provides:** Dispersion-theoretical analysis of nucleon EM FFs: past, present, future (review with fits).
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** context for LinHM_PRL.

#### Dark Scalars and Heavy Neutral Leptons at DarkQuest
- **Ref:** Batell, Brian et al., JHEP 05 049 (2021). texkey `Batell:2020vqn`, INSPIRE [1812338](https://inspirehep.net/literature/1812338), arXiv 2008.08108, DOI 10.1007/JHEP05(2021)049
- **Provides:** Dark scalars at DarkQuest; source of timelike scalar-nucleon FF with f0 resonances cited by FAR 2022.
- **Where:** Paper.
- **Data:** none
- **Use:** provenance for the scalar FF coefficients used in FAR 2022.

#### New Insights into the Nucleon’s Electromagnetic Structure
- **Ref:** Lin, Yong-Hui et al., Phys.Rev.Lett. 128 052002 (2022). texkey `Lin:2021xrc`, INSPIRE [1928811](https://inspirehep.net/literature/1928811), arXiv 2109.12961, DOI 10.1103/PhysRevLett.128.052002
- **Provides:** Dispersive analysis of nucleon EM FFs in space- and timelike regions; radii.
- **Values:** V: r_E^p = 0.840^{+0.003}_{-0.002}{}^{+0.002}_{-0.002} fm
- **Where:** Abstract.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative for timelike/unphysical region uncertainty.

#### Dark sector production via proton bremsstrahlung
- **Ref:** Foroughi-Abari, Saeid et al., Phys.Rev.D 105 095045 (2022). texkey `Foroughi-Abari:2021zbm`, INSPIRE [1904879](https://inspirehep.net/literature/1904879), arXiv 2108.05900, DOI 10.1103/PhysRevD.105.095045
- **Provides:** Proton bremsstrahlung of dark vectors and scalars with Pomeron-exchange model; timelike vector FF (FKM-type) and scalar FF; off-shell FF with Lambda_p = 1-2 GeV.
- **Values:** V: coefficients as listed (sum of each set = 0.5, consistent with F1^p(0)=1)
- **Where:** arXiv source, Sec. 'Time-like and off-shell form factors': F_{1,V}^p = sum_{rho,omega} f m^2/(m^2 - k^2 - i m Gamma) with f_rho = {0.616, 0.223, -0.339}, f_omega = {1.011, -0.881, 0.369}; scalar f_{f0} = {0.28, 1.8, -0.99}.
- **Data:** transcribe from text (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT bremsstrahlung prescription and FF coefficients; Lambda_p variation gives the uncertainty.

#### Dark photon production via elastic proton bremsstrahlung with non-zero momentum transfer
- **Ref:** Gorbunov, Dmitry et al., JHEP 01 058 (2024). texkey `Gorbunov:2023jnx`, INSPIRE [2672599](https://inspirehep.net/literature/2672599), arXiv 2306.15800, DOI 10.1007/JHEP01(2024)058
- **Provides:** Elastic proton bremsstrahlung of dark photons with non-zero momentum transfer (pp -> pp gamma').
- **Where:** Abstract.
- **Data:** none (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** cross-check of WW approximation (agrees within 3-9%).


## 3. Nuclear and atomic form factors (10 references)

**Defaults and why.**
- **Coherent production on atoms** (e/γ beams, dark photons, ALPs). Use the Tsai/Kim–Tsai G2 = G2,el + G2,in parametrisation exactly as written in Bjorken–Essig–Schuster–Toro 2009, Appendix A (parameters verified from source). BEST itself states it is uncertain at the order-of-magnitude level at high mass. Cross-check with the exact treatment of Liu–Miller 2017.
- **Coherent DM or neutrino scattering on nuclei.** Use the Helm form factor with Lewin–Smith parameters (to be transcribed), and the rms radii of Angeli–Marinova 2013. Use the de Vries 1987 Fermi or Fourier–Bessel parameters when the momentum transfer reaches the first diffraction minimum. Klein–Nystrand is an alternative used in the CEvNS literature.

### References

#### Inelastic and Elastic Scattering of 187-Mev Electrons from Selected Even-Even Nuclei
- **Ref:** Helm, Richard H., Phys.Rev. 104 1466 (1956). texkey `Helm:1956zz`, INSPIRE [45733](https://inspirehep.net/literature/45733), arXiv —, DOI 10.1103/PhysRev.104.1466
- **Provides:** Helm nuclear charge form factor (uniform sphere folded with Gaussian surface).
- **Values:** V (abstract): radius parameter c ~= 1.08 A^1/3 fm for the nuclei studied
- **Where:** Paper.
- **Data:** none
- **Use:** DEFAULT functional form for coherent elastic scattering (with Lewin-Smith parameters).

#### IMPROVED WEIZSACKER-WILLIAMS METHOD AND ITS APPLICATION TO LEPTON AND W BOSON PAIR PRODUCTION
- **Ref:** Kim, Kwang Je et al., Phys.Rev.D 8 3109 (1973). texkey `Kim:1973he`, INSPIRE [81048](https://inspirehep.net/literature/81048), arXiv —, DOI 10.1103/PhysRevD.8.3109
- **Provides:** Improved Weizsacker-Williams method; simple elastic/inelastic G2 parametrisations used by BEST.
- **Where:** Paper.
- **Data:** none
- **Use:** primary source of the BEST G2 parametrisation (BEST: 'multiplied together the simple parametrizations used for each in [Kim:1973he]').

#### Pair Production and Bremsstrahlung of Charged Leptons
- **Ref:** Tsai, Yung-Su, Rev.Mod.Phys. 46 815 (1974); erratum Rev.Mod.Phys. 49 421 (1977). texkey `Tsai:1973py`, INSPIRE [81153](https://inspirehep.net/literature/81153), arXiv —, DOI 10.1103/RevModPhys.46.815
- **Provides:** Pair production and bremsstrahlung review: elastic/inelastic atomic and nuclear form factors, radiation lengths. Erratum Rev.Mod.Phys. 49 (1977) 421.
- **Where:** Review sections on atomic/nuclear form factors (eq. numbers not checked; no arXiv source).
- **Data:** transcribe
- **Use:** DEFAULT primary source for atomic screening and nuclear form factors in coherent production; cite with erratum.

#### Nuclear charge and magnetization density distribution parameters from elastic electron scattering
- **Ref:** De Vries, H. et al., Atom.Data Nucl.Data Tabl. 36 495 (1987). texkey `DeVries:1987atn`, INSPIRE [244602](https://inspirehep.net/literature/244602), arXiv —, DOI 10.1016/0092-640X(87)90013-1
- **Provides:** Compilation of nuclear charge-density parameters: 2pF/3pF (Fermi), 3pG, Fourier-Bessel and sum-of-Gaussians.
- **Where:** Tables I-V (per abstract).
- **Data:** transcribe (no machine-readable official release found)
- **Use:** DEFAULT Fermi/FB parameters when Helm is insufficient (e.g. high momentum transfer).

#### Nuclear form-factors for the scattering of weakly interacting massive particles
- **Ref:** Engel, J., Phys.Lett.B 264 114 (1991). texkey `Engel:1991wq`, INSPIRE [323343](https://inspirehep.net/literature/323343), arXiv —, DOI 10.1016/0370-2693(91)90712-Y
- **Provides:** Nuclear FFs for WIMP scattering (SI and SD).
- **Where:** Abstract.
- **Data:** none
- **Use:** alternative / SD structure functions.

#### Review of mathematics, numerical factors, and corrections for dark matter experiments based on elastic nuclear recoil
- **Ref:** Lewin, J.D. et al., Astropart.Phys. 6 87 (1996). texkey `Lewin:1995rx`, INSPIRE [405551](https://inspirehep.net/literature/405551), arXiv —, DOI 10.1016/S0927-6505(96)00047-3
- **Provides:** DM direct-detection formulae incl. Helm form factor parameters.
- **Values:** U: Helm parameters (commonly quoted s=0.9 fm, a=0.52 fm, c=1.23A^1/3-0.60 fm) NOT verified here -- transcribe from the paper
- **Where:** Section on nuclear form factors (exact eq./parameters not verified here).
- **Data:** transcribe
- **Use:** DEFAULT Helm parameters for DM/nu coherent scattering.

#### Exclusive vector meson production in relativistic heavy ion collisions
- **Ref:** Klein, Spencer et al., Phys.Rev.C 60 014903 (1999). texkey `Klein:1999qj`, INSPIRE [495018](https://inspirehep.net/literature/495018), arXiv hep-ph/9902259, DOI 10.1103/PhysRevC.60.014903
- **Provides:** Woods-Saxon-like nuclear FF approximation (hard sphere x Yukawa) for coherent photoproduction.
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/assumed-1991-2003/)
- **Use:** alternative FF (used in CEvNS literature).

#### New Fixed-Target Experiments to Search for Dark Gauge Forces
- **Ref:** Bjorken, James D. et al., Phys.Rev.D 80 075018 (2009). texkey `Bjorken:2009mm`, INSPIRE [822131](https://inspirehep.net/literature/822131), arXiv 0906.0580, DOI 10.1103/PhysRevD.80.075018
- **Provides:** Dark photon production in electron fixed-target: chi = int dt (t-tmin)/t^2 G2(t); G2,el and G2,in parametrisations.
- **Values:** V: G2,el = (a^2t/(1+a^2t))^2 (1/(1+t/d))^2 Z^2, a = 111 Z^-1/3/m_e, d = 0.164 GeV^2 A^-2/3; G2,in = (a'^2t/(1+a'^2t))^2 ((1+t(mu_p^2-1)/4m_p^2)/(1+t/0.71 GeV^2)^4)^2 Z, a' = 773 Z^-2/3/m_e, mu_p = 2.79
- **Where:** arXiv source, Appendix A ('A' Production Formulas').
- **Data:** transcribe (formulae) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT G2 for electron/photon-induced coherent production; BEST warns these are uncertain at the order-of-magnitude level at high mass.

#### Table of experimental nuclear ground state charge radii: An update
- **Ref:** Angeli, I. et al., Atom.Data Nucl.Data Tabl. 99 69 (2013). texkey `Angeli:2013epw`, INSPIRE [1611365](https://inspirehep.net/literature/1611365), arXiv —, DOI 10.1016/j.adt.2011.12.006
- **Provides:** Experimental rms nuclear charge radii for 909 isotopes.
- **Where:** Tables.
- **Data:** transcribe (ADNDT); IAEA hosts charge-radii tables (not checked here)
- **Use:** DEFAULT rms charge radii.

#### Validity of the Weizsäcker-Williams approximation and the analysis of beam dump experiments: Production of an axion, a dark photon, or a new axial-vector boson
- **Ref:** Liu, Yu-Sheng et al., Phys.Rev.D 96 016004 (2017). texkey `Liu:2017htz`, INSPIRE [1598132](https://inspirehep.net/literature/1598132), arXiv 1705.01633, DOI 10.1103/PhysRevD.96.016004
- **Provides:** Exact vs WW-approximated beam-dump production for spin-0/1 states.
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check of WW-based yields.


## 4. Meson-to-meson (flavour) form factors (15 references)

**Defaults and why.**
- **B→K.** HPQCD 2022 (Nf=2+1+1, full q², ancillary file and script under CC BY 4.0). It is the only fully relativistic and machine-readable set with a permissive licence. Cross-check with the FLAG 2024 Nf=2+1 combined fit (Table 43, coefficients with correlations; inputs FNAL/MILC 2015 and HPQCD 2013) and with GKvD 2019 LCSR at low q².
- **B→K\* and Bs→φ.** Gubernari–Reboud–van Dyk–Virto 2023 (dispersive bounds, LCSR plus lattice; YAML ancillary). Use BSZ 2016 as the alternative.
- **B→π.** FLAG 2024 Table 38.
- **K→π.** FLAG f+(0) = 0.9698(17) (Nf=2+1+1, Eq. 72). The q² slopes still need sourcing.
- **D→π.** FLAG f+(0) = 0.6296(50) (Nf=2+1+1, Eq. 138), with the FNAL/MILC 2022 shape.
- **Implementations.** flavio (MIT) already bundles the BSZ, GKvD and GRvDV parameter files and is the safest reference implementation to reuse. EOS is GPL-2.0, so use it only as a cross-check unless the bundle can accept copyleft.

### References

#### Rare decay $B \to K \ell^+ \ell^-$ form factors from lattice QCD
- **Ref:** HPQCD Collab., Bouchard, Chris et al., Phys.Rev.D 88 054509 (2013); erratum Phys.Rev.D 88 None (2013). texkey `Bouchard:2013eph`, INSPIRE [1238109](https://inspirehep.net/literature/1238109), arXiv 1306.2384, DOI 10.1103/PhysRevD.88.054509
- **Provides:** Lattice (Nf=2+1) B -> K FFs.
- **Where:** Paper.
- **Data:** none found
- **Use:** input to FLAG Nf=2+1 B -> K average.

#### Lattice QCD calculation of form factors describing the rare decays $B \to K^* \ell^+ \ell^-$ and $B_s \to \phi \ell^+ \ell^-$
- **Ref:** Horgan, Ronald R. et al., Phys.Rev.D 89 094501 (2014). texkey `Horgan:2013hoa`, INSPIRE [1258407](https://inspirehep.net/literature/1258407), arXiv 1310.3722, DOI 10.1103/PhysRevD.89.094501
- **Provides:** Lattice B -> K* (and Bs -> phi, K*) FFs at high q^2.
- **Where:** Paper.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** lattice input used in BSZ/GRvDV combined fits.

#### $|V_{ub}|$ from $B\to\pi\ell\nu$ decays and (2+1)-flavor lattice QCD
- **Ref:** Fermilab Lattice Collab., Bailey, Jon A. et al., Phys.Rev.D 92 014024 (2015). texkey `FermilabLattice:2015mwy`, INSPIRE [1356283](https://inspirehep.net/literature/1356283), arXiv 1503.07839, DOI 10.1103/PhysRevD.92.014024
- **Provides:** Lattice B -> pi FFs and |Vub|.
- **Where:** Paper.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** input to FLAG B -> pi average.

#### $B \to \pi \ell \nu$ and $B_s \to K \ell \nu$ form factors and $|V_{ub}|$ from 2+1-flavor lattice QCD with domain-wall light quarks and relativistic heavy quarks
- **Ref:** Flynn, J.M. et al., Phys.Rev.D 91 074510 (2015). texkey `Flynn:2015mha`, INSPIRE [1340702](https://inspirehep.net/literature/1340702), arXiv 1501.05373, DOI 10.1103/PhysRevD.91.074510
- **Provides:** Lattice B -> pi and Bs -> K FFs.
- **Where:** Paper.
- **Data:** none found (arXiv licence public domain) (arXiv licence: creativecommons.org/licenses/publicdomain/)
- **Use:** input to FLAG B -> pi average.

#### $B\to V\ell^+\ell^-$ in the Standard Model from light-cone sum rules
- **Ref:** Bharucha, Aoife et al., JHEP 08 098 (2016). texkey `Bharucha:2015bzk`, INSPIRE [1353412](https://inspirehep.net/literature/1353412), arXiv 1503.05534, DOI 10.1007/JHEP08(2016)098
- **Provides:** LCSR (and LCSR+lattice) B -> V (rho, omega, K*, Bs->K*, phi) FFs, BSZ z-expansion with correlations.
- **Where:** arXiv ancillary JSON files (BKstar_LCSR-Lattice.json etc.).
- **Data:** arXiv ancillary (arXiv non-exclusive licence); also bundled in flavio (MIT) under flavio/physics/data/arXiv-1503-05534v1 — arXiv anc: BKstar_LCSR-Lattice.json, BKstar_LCSR.json, Bomega_LCSR.json, Brho_LCSR.json, BsKstar_LCSR-Lattice.json, BsKstar_LCSR.json (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative B -> K* (superseded for B->K* by GRvDV 2023 in flavio/EOS defaults).

#### $B\to Kl^+l^-$ Decay Form Factors from Three-Flavor Lattice QCD
- **Ref:** Bailey, Jon A. et al., Phys.Rev.D 93 025026 (2016). texkey `Bailey:2015dka`, INSPIRE [1394175](https://inspirehep.net/literature/1394175), arXiv 1509.06235, DOI 10.1103/PhysRevD.93.025026
- **Provides:** Lattice (Nf=2+1) B -> K FFs f+, f0, fT.
- **Where:** Paper.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** input to FLAG Nf=2+1 B -> K average.

#### Scalar and vector form factors of $D \to \pi(K) \ell \nu$ decays with $N_f=2+1+1$ twisted fermions
- **Ref:** ETM Collab., Lubicz, V. et al., Phys.Rev.D 96 054514 (2017); erratum Phys.Rev.D 99 None (2019); Phys.Rev.D 100 None (2019). texkey `Lubicz:2017syv`, INSPIRE [1604031](https://inspirehep.net/literature/1604031), arXiv 1706.03017, DOI 10.1103/PhysRevD.96.054514
- **Provides:** Lattice D -> pi(K) scalar and vector FFs, Nf=2+1+1.
- **Where:** Paper.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** input to FLAG D -> pi average.

#### flavio: a Python package for flavour and precision phenomenology in the Standard Model and beyond
- **Ref:** Straub, David M., preprint (2018). texkey `Straub:2018kue`, INSPIRE [1699203](https://inspirehep.net/literature/1699203), arXiv 1810.08132, DOI —
- **Provides:** Python flavour package; ships BSZ, GKvD, GRvDV FF parameter files and FF implementations.
- **Where:** github.com/flav-io/flavio, flavio/physics/data/.
- **Data:** code MIT licence (data files originate from arXiv ancillaries) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** reference implementation; safe to reuse code (MIT).

#### $B\to P$ and $B\to V$ Form Factors from $B$-Meson Light-Cone Sum Rules beyond Leading Twist
- **Ref:** Gubernari, Nico et al., JHEP 01 150 (2019). texkey `Gubernari:2018wyi`, INSPIRE [1701628](https://inspirehep.net/literature/1701628), arXiv 1811.00983, DOI 10.1007/JHEP01(2019)150
- **Provides:** B-meson LCSR FFs for B -> pi, K, D, rho, K*, D* (with/without lattice), z-expansion + correlations.
- **Where:** arXiv ancillary JSON files (BK_LCSR-Lattice.json, Bpi_LCSR-Lattice.json, ...).
- **Data:** arXiv ancillary (non-exclusive); bundled in flavio — arXiv anc: BD_LCSR-Lattice.json, BD_LCSR.json, BDstar_LCSR-Lattice.json, BDstar_LCSR.json, BK_LCSR-Lattice.json, BK_LCSR.json (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative at low q^2; cross-check.

#### $|V_{us}|$ from $K_{\ell 3}$ decay and four-flavor lattice QCD
- **Ref:** Fermilab Lattice Collab., Bazavov, A. et al., Phys.Rev.D 99 114509 (2019). texkey `FermilabLattice:2018zqv`, INSPIRE [1693293](https://inspirehep.net/literature/1693293), arXiv 1809.02827, DOI 10.1103/PhysRevD.99.114509
- **Provides:** Lattice K -> pi f+(0), Nf=2+1+1.
- **Values:** V: f+(0) = 0.9696(15)(12)
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** input to FLAG f+(0).

#### EOS: a software for flavor physics phenomenology
- **Ref:** EOS Authors Collab., van Dyk, Danny et al., Eur.Phys.J.C 82 569 (2022). texkey `EOSAuthors:2021xpv`, INSPIRE [1980998](https://inspirehep.net/literature/1980998), arXiv 2111.15428, DOI 10.1140/epjc/s10052-022-10177-4
- **Provides:** EOS flavour software; FF parametrisations and parameter files.
- **Where:** github.com/eos/eos.
- **Data:** GPL-2.0 (copyleft) — arXiv anc: basics.ipynb, inference.ipynb, predictions.ipynb, simulation.ipynb (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check only unless the bundle can accept GPL-2.0 obligations.

#### Dispersive analysis of $B \to K^{(*)}$ and $B_{s} \to \phi$ form factors
- **Ref:** Gubernari, Nico et al., JHEP 12 153 (2023); erratum JHEP 01 125 (2025). texkey `Gubernari:2023puw`, INSPIRE [2658389](https://inspirehep.net/literature/2658389), arXiv 2305.06301, DOI 10.1007/JHEP12(2023)153
- **Provides:** Dispersive-bound fits of B -> K, K* and Bs -> phi FFs (theory inputs: LCSR + lattice).
- **Where:** arXiv ancillary YAML (GRvDV-parameters-N2.yaml, BSZ-parameters-N2.yaml).
- **Data:** arXiv ancillary (non-exclusive); bundled in flavio — arXiv anc: BSZ-parameters-N2.yaml, GRvDV-parameters-N2.yaml (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT B -> K* and Bs -> phi; cross-check B -> K.

#### $B\to K$ and $D\to K$ form factors from fully relativistic lattice QCD
- **Ref:** (HPQCD collaboration)§ Collab., Parrott, W.G. et al., Phys.Rev.D 107 014510 (2023). texkey `Parrott:2022rgu`, INSPIRE [2126027](https://inspirehep.net/literature/2126027), arXiv 2207.12468, DOI 10.1103/PhysRevD.107.014510
- **Provides:** Lattice (Nf=2+1+1 HISQ, heavy-HISQ) B -> K and D -> K scalar, vector, tensor FFs over full q^2.
- **Where:** arXiv ancillary BtoKandDtoKformfacs.txt + make_BK_DK_ffs.py.
- **Data:** arXiv ancillary under CC BY 4.0 — arXiv anc: BtoKandDtoKformfacs.txt, make_BK_DK_ffs.py (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** DEFAULT B -> K (full q^2, machine-readable, permissive licence).

#### D-meson semileptonic decays to pseudoscalars from four-flavor lattice QCD
- **Ref:** Fermilab Lattice Collab., Bazavov, Alexei et al., Phys.Rev.D 107 094516 (2023). texkey `FermilabLattice:2022gku`, INSPIRE [2618219](https://inspirehep.net/literature/2618219), arXiv 2212.12648, DOI 10.1103/PhysRevD.107.094516
- **Provides:** Lattice D -> pi, D -> K FFs, Nf=2+1+1.
- **Where:** Paper.
- **Data:** none found (arXiv CC BY 4.0) (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** DEFAULT D -> pi q^2 shape; input to FLAG.

#### FLAG review 2024
- **Ref:** Flavour Lattice Averaging Group (FLAG) Collab., Aoki, Y. et al., Phys.Rev.D 113 014508 (2026). texkey `FlavourLatticeAveragingGroupFLAG:2024oxs`, INSPIRE [2846474](https://inspirehep.net/literature/2846474), arXiv 2411.04268, DOI 10.1103/nfzp-p5dn
- **Provides:** FLAG Review 2024: K -> pi f+(0); B -> pi, B -> K z-expansion coefficients + correlation matrices; D -> pi f+(0); nucleon matrix elements (gA, gS, gT, sigma terms).
- **Values:** V: f+(0) = 0.9698(17) [Nf=2+1+1], 0.9677(27) [2+1]; f+^{D->pi}(0) = 0.6296(50) [2+1+1], 0.666(29) [2+1]; f+^{D->K}(0) = 0.7430(27) [2+1+1]
- **Where:** FLAG 2024 section PDFs from flag.unibe.ch (version as of June 2026 for charm): K->pi Eq. (72); D->pi Eq. (138); B->pi Table 38; B->K Table 43 (Nf=2+1); NME Eqs. (422),(426),(434)-(447).
- **Data:** transcribe; FLAG website provides figures and bib files only. FLAG citation policy: cite the original lattice papers alongside FLAG. (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT lattice averages (K->pi, D->pi f+(0), nucleon charges/sigma terms); equation numbers refer to the website PDF and may differ from the PRD version.


## 5. Nucleon couplings (DM and neutrino scattering) (9 references)

**Defaults and why.**
- **σ_πN.** 59.1 ± 3.5 MeV (Roy–Steiner, Hoferichter et al. 2015). It agrees with FLAG Nf=2+1+1 (60.9(6.5) MeV) and with lattice that includes Nπ states (Gupta 2021). Quote FLAG Nf=2+1 (42.2(2.4) MeV) as the tension and the alternative.
- **σ_s.** FLAG 2024 Nf=2+1+1: 41.0(8.8) MeV (Eq. 446). The Nf=2+1 value is 44.9(6.4) MeV (Eq. 447).
- **Higgs portal.** f_N = 0.308(18) (Hoferichter et al. 2017).
- **Isovector g_A.** PDG 2026 λ = −1.2753(13) (S017AV) for phenomenology. FLAG gives 1.263(10) (Nf=2+1+1, Eq. 422) as the lattice check.
- **Flavour-diagonal spin content.** FLAG Nf=2+1+1 g_A^{u,d,s} = 0.777(25)(30), −0.438(18)(30), −0.053(8) (Eqs. 434–436). These rest on a single study (PNDME 18A, as FLAG states), so treat them as a single-source input.
- **Tensor charges.** g_T^{u−d} = 0.981(21) (Eq. 426). The flavour-diagonal values are g_T^{u,d,s} = 0.784(28)(10), −0.204(11)(10), −0.0027(16) (Eqs. 440–442).
- **Axial form factor.** Use the z-expansion of Meyer et al. 2016 (r_A² = 0.46(22) fm²) and cross-check with MINERvA 2023 (ν̄-H).
- **Operator matching.** Use DirectDM (MIT) for operator matching. Override its hadronic inputs with the values above and record which ones were changed.

FLAG 2024 (filed under area 4) supplies the nucleon matrix elements quoted above.

### References

#### High-Precision Determination of the Pion-Nucleon σ Term from Roy-Steiner Equations
- **Ref:** Hoferichter, Martin et al., Phys.Rev.Lett. 115 092301 (2015). texkey `Hoferichter:2015dsa`, INSPIRE [1376131](https://inspirehep.net/literature/1376131), arXiv 1506.04142, DOI 10.1103/PhysRevLett.115.092301
- **Provides:** Pion-nucleon sigma term from Roy-Steiner equations + pionic-atom scattering lengths.
- **Values:** V: sigma_piN = 59.1 +- 1.9 +- 3.0 = 59.1 +- 3.5 MeV
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT sigma_piN.

#### Roy–Steiner-equation analysis of pion–nucleon scattering
- **Ref:** Hoferichter, Martin et al., Phys.Rept. 625 1 (2016). texkey `Hoferichter:2015hva`, INSPIRE [1399197](https://inspirehep.net/literature/1399197), arXiv 1510.06039, DOI 10.1016/j.physrep.2016.02.002
- **Provides:** Full Roy-Steiner pi N analysis (subthreshold parameters, sigma term).
- **Where:** Review.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** companion to the PRL.

#### Deuterium target data for precision neutrino-nucleus cross sections
- **Ref:** Meyer, Aaron S. et al., Phys.Rev.D 93 113015 (2016). texkey `Meyer:2016oeg`, INSPIRE [1427020](https://inspirehep.net/literature/1427020), arXiv 1603.03048, DOI 10.1103/PhysRevD.93.113015
- **Provides:** Nucleon isovector axial FF from nu-deuterium data with z-expansion.
- **Values:** V: r_A^2 = 0.46(22) fm^2; sigma(nu_mu n -> mu p)|1 GeV = 10.1(0.9)e-39 cm^2
- **Where:** Abstract.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT F_A shape (z-expansion) with conservative errors.

#### Improved limits for Higgs-portal dark matter from LHC searches
- **Ref:** Hoferichter, Martin et al., Phys.Rev.Lett. 119 181803 (2017). texkey `Hoferichter:2017olk`, INSPIRE [1614747](https://inspirehep.net/literature/1614747), arXiv 1708.02245, DOI 10.1103/PhysRevLett.119.181803
- **Provides:** Higgs-nucleon coupling f_N incl. two-nucleon currents.
- **Values:** V: f_N = 0.308(18)
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT f_N for Higgs/scalar portal.

#### From quarks to nucleons in dark matter direct detection
- **Ref:** Bishara, Fady et al., JHEP 11 059 (2017). texkey `Bishara:2017pfq`, INSPIRE [1611242](https://inspirehep.net/literature/1611242), arXiv 1707.06998, DOI 10.1007/JHEP11(2017)059
- **Provides:** Nonperturbative matching of quark/gluon DM operators to NR nucleon EFT (scalar, axial, tensor, ...).
- **Where:** Paper; code DirectDM.
- **Data:** code github.com/DirectDM/directdm-py (MIT) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT matching conventions; reference implementation (check its hadronic inputs against FLAG 2024).

#### Chiral Effective Theory of Dark Matter Direct Detection
- **Ref:** Bishara, Fady et al., JCAP 02 009 (2017). texkey `Bishara:2016hek`, INSPIRE [1495512](https://inspirehep.net/literature/1495512), arXiv 1611.00368, DOI 10.1088/1475-7516/2017/02/009
- **Provides:** Chiral EFT of DM direct detection (nucleon form factors incl. pion poles).
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** theory basis of DirectDM.

#### Uncertainties in WIMP Dark Matter Scattering Revisited
- **Ref:** Ellis, John et al., Eur.Phys.J.C 78 569 (2018). texkey `Ellis:2018dmb`, INSPIRE [1674710](https://inspirehep.net/literature/1674710), arXiv 1805.09795, DOI 10.1140/epjc/s10052-018-6047-y
- **Provides:** Uncertainties of light- and heavy-quark scalar densities in the nucleon.
- **Where:** Abstract.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative compilation / uncertainty treatment.

#### Pion–Nucleon Sigma Term from Lattice QCD
- **Ref:** Gupta, Rajan et al., Phys.Rev.Lett. 127 242002 (2021). texkey `Gupta:2021ahb`, INSPIRE [1864945](https://inspirehep.net/literature/1864945), arXiv 2105.12095, DOI 10.1103/PhysRevLett.127.242002
- **Provides:** Lattice sigma_piN (Nf=2+1+1) with N pi / N pi pi excited states.
- **Values:** V: standard 41.9(4.9) MeV; chiPT-motivated 59.6(7.4) MeV
- **Where:** Abstract.
- **Data:** none (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** evidence that lattice-vs-phenomenology tension is from excited states.

#### Measurement of the axial vector form factor from antineutrino–proton scattering
- **Ref:** MINERvA Collab., Cai, T. et al., Nature 614 48 (2023). texkey `MINERvA:2023avz`, INSPIRE [2628934](https://inspirehep.net/literature/2628934), arXiv —, DOI 10.1038/s41586-022-05478-3
- **Provides:** Axial FF from antineutrino-hydrogen (free proton) scattering.
- **Values:** V: r_A = 0.73 +- 0.17 fm
- **Where:** Abstract.
- **Data:** check paper data release (not checked)
- **Use:** cross-check of F_A; first free-nucleon extraction.


## 6. Pion and kaon timelike form factors; DarkCast (11 references)

**Defaults and why.**
- **Hadronic widths of new vectors.** Keep DarkCast (Ilten et al. 2018; axial extension 2022), which HEPTAPOD's hadrons bundle already uses. Note that DarkCast code and data are **GPL-2.0** (LICENSE in both gitlab.com/philten/darkcast and gitlab.com/darkcast/releases). Shipping its VMD fit files (`darkcast/data/rf.*.dat`) inside the bundle imposes GPL-2.0 on that part. Alternatively, cite and refit.
- **Pion vector form factor below 1 GeV.** Use the dispersive representation of Colangelo–Hoferichter–Stoffer 2019. For data with full covariance, use BaBar 2012 or the KLOE 2018 combination from HEPData, and CMD-3 2024 (HEPData, and an ancillary file under CC BY 4.0). Carry the CMD-3 versus KLOE/BaBar spread as a systematic.
- **Kaon form factors.** Use the dispersive analysis of Stamen et al. 2022. Bruch–Khodjamirian–Kühn 2005 and Czyż–Grzelińska–Kühn 2010 are the VMD alternatives.
- **Gounaris–Sakurai.** Use it as the standard line shape inside VMD fits.
- **DeLiVeR.** It has no licence file, so use it as a cross-check only.

### References

#### Finite width corrections to the vector meson dominance prediction for $\rho \to e^+ e^-$
- **Ref:** Gounaris, G.J. et al., Phys.Rev.Lett. 21 244 (1968). texkey `Gounaris:1968mw`, INSPIRE [53152](https://inspirehep.net/literature/53152), arXiv —, DOI 10.1103/PhysRevLett.21.244
- **Provides:** Gounaris-Sakurai rho propagator with finite-width (P-wave) corrections for the pion FF.
- **Where:** Paper.
- **Data:** none
- **Use:** standard parametrisation (used by BaBar/KLOE fits); alternative to dispersive.

#### Modeling the pion and kaon form factors in the timelike region
- **Ref:** Bruch, Christine et al., Eur.Phys.J.C 39 41 (2005). texkey `Bruch:2004py`, INSPIRE [658548](https://inspirehep.net/literature/658548), arXiv hep-ph/0409080, DOI 10.1140/epjc/s2004-02064-3
- **Provides:** VMD models (rho, omega, phi families) of pion and kaon timelike FFs.
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/assumed-1991-2003/)
- **Use:** alternative VMD parametrisation (used in generators).

#### Narrow resonances studies with the radiative return method
- **Ref:** Czyz, Henryk et al., Phys.Rev.D 81 094014 (2010). texkey `Czyz:2010hj`, INSPIRE [844289](https://inspirehep.net/literature/844289), arXiv 1002.0279, DOI 10.1103/PhysRevD.81.094014
- **Provides:** Radiative return; kaon and narrow-resonance FF models (PHOKHARA).
- **Where:** Paper.
- **Data:** none (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** alternative kaon FF model.

#### Precise Measurement of the $e^+ e^- \to \pi^+\pi^- (\gamma)$ Cross Section with the Initial-State Radiation Method at BABAR
- **Ref:** BaBar Collab., Lees, J.P. et al., Phys.Rev.D 86 032013 (2012). texkey `BaBar:2012bdw`, INSPIRE [1114155](https://inspirehep.net/literature/1114155), arXiv 1205.2228, DOI 10.1103/PhysRevD.86.032013
- **Provides:** e+e- -> pi+pi-(gamma) bare cross section threshold-3 GeV with full covariance.
- **Where:** HEPData: bare cross section (337 bins), systematic table, 337x337 statistical covariance.
- **Data:** HEPData 10.17182/hepdata.115140.v2 — tables: Bare cross-section: Bare cross-section $e^+e^-\rightarrow\pi^+\pi^-(\gamma)$ The cross sec; Bare cross-section systematic uncertainties: Bare cross-section $e^+e^-\rightarrow\pi^+\pi; Bare cross-section statistical covariance: Bare cross-section $e^+e^-\rightarrow\pi^+\pi^- (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** data for |F_pi|^2 (with covariance).

#### Combination of KLOE $\sigma\big(e^+e^-\rightarrow\pi^+\pi^-\gamma(\gamma)\big)$ measurements and determination of $a_{\mu}^{\pi^+\pi^-}$ in the energy range $0.10 < s < 0.95$ GeV$^2$
- **Ref:** KLOE-2 Collab., Anastasi, A. et al., JHEP 03 173 (2018). texkey `KLOE-2:2017fda`, INSPIRE [1634981](https://inspirehep.net/literature/1634981), arXiv 1711.03085, DOI 10.1007/JHEP03(2018)173
- **Provides:** Combined KLOE e+e- -> pi+pi- gamma cross section with covariance.
- **Where:** HEPData Tables 1-2.
- **Data:** HEPData 10.17182/hepdata.175710.v1 — tables: Table 1: $\sigma(e^+e^-\to \pi^+\pi^-)$; Table 2:  (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** data for |F_pi|^2.

#### Serendipity in dark photon searches
- **Ref:** Ilten, Philip et al., JHEP 06 004 (2018). texkey `Ilten:2018crw`, INSPIRE [1648160](https://inspirehep.net/literature/1648160), arXiv 1801.04847, DOI 10.1007/JHEP06(2018)004
- **Provides:** Data-driven VMD fits to e+e- -> hadrons for vector-coupled bosons; recasting dark-photon limits.
- **Where:** Code gitlab.com/philten/darkcast and gitlab.com/darkcast/releases (VMD fits in darkcast/data, e.g. rf.*.dat).
- **Data:** GPL-2.0 (LICENSE in both repos) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT hadronic widths of vector bosons (already used by HEPTAPOD hadrons bundle) -- note GPL-2.0 obligations if data/code are vendored.

#### Two-pion contribution to hadronic vacuum polarization
- **Ref:** Colangelo, Gilberto et al., JHEP 02 006 (2019). texkey `Colangelo:2018mtw`, INSPIRE [1696451](https://inspirehep.net/literature/1696451), arXiv 1810.00007, DOI 10.1007/JHEP02(2019)006
- **Provides:** Dispersive (Omnes, Roy-equation phases) pion vector FF fit to e+e- -> pi+pi- below 1 GeV.
- **Where:** Abstract.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT pion FF below 1 GeV (theory-constrained); parameters to transcribe.

#### Kaon electromagnetic form factors in dispersion theory
- **Ref:** Stamen, Dominik et al., Eur.Phys.J.C 82 432 (2022). texkey `Stamen:2022uqh`, INSPIRE [2036696](https://inspirehep.net/literature/2036696), arXiv 2202.11106, DOI 10.1140/epjc/s10052-022-10348-3
- **Provides:** Dispersive charged and neutral kaon EM FFs, space- and timelike.
- **Values:** V: <r^2>_c = 0.359(3) fm^2; <r^2>_n = -0.060(4) fm^2
- **Where:** Abstract.
- **Data:** none found (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** DEFAULT kaon FFs.

#### Axial vectors in DarkCast
- **Ref:** Baruch, Chaja et al., JHEP 11 124 (2022). texkey `Baruch:2022esd`, INSPIRE [2097581](https://inspirehep.net/literature/2097581), arXiv 2206.08563, DOI 10.1007/JHEP11(2022)124
- **Provides:** Axial-vector extension of DarkCast using tau-decay data and SU(3).
- **Where:** Abstract; code in DarkCast releases.
- **Data:** GPL-2.0 (DarkCast) (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** DEFAULT for axial couplings.

#### A robust description of hadronic decays in light vector mediator models
- **Ref:** Foguel, Ana Luisa et al., JHEP 04 119 (2022). texkey `Foguel:2022ppx`, INSPIRE [2005449](https://inspirehep.net/literature/2005449), arXiv 2201.01788, DOI 10.1007/JHEP04(2022)119
- **Provides:** VMD hadronic decay widths of light vector mediators (arbitrary U(1) charges).
- **Where:** Code github.com/preimitz/DeLiVeR.
- **Data:** NO licence file in the repository (all rights reserved by default) (arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/)
- **Use:** cross-check only; do not vendor.

#### Measurement of the $e^+e^-\to\pi^+\pi^-$ cross section from threshold to 1.2 GeV with the CMD-3 detector
- **Ref:** CMD-3 Collab., Ignatov, F.V. et al., Phys.Rev.D 109 112002 (2024). texkey `CMD-3:2023alj`, INSPIRE [2634277](https://inspirehep.net/literature/2634277), arXiv 2302.08834, DOI 10.1103/PhysRevD.109.112002
- **Provides:** e+e- -> pi+pi- 0.32-1.2 GeV (CMD-3); pion FF.
- **Where:** HEPData Tables 1-3; arXiv ancillary fpi_CMD3.dat, radcor_ffcmd3.dat.
- **Data:** HEPData 10.17182/hepdata.177253.v1; arXiv ancillary CC BY 4.0 — tables: Table 1: Pion form factor; Table 2: Pion form factor; Table 3: Pion form factor — arXiv anc: fpi_CMD3.dat, radcor_ffcmd3.dat (arXiv licence: creativecommons.org/licenses/by/4.0/)
- **Use:** data; in tension with KLOE/BaBar etc. (see tensions).

## 7. Weak decays: decay constants, semileptonic form factors, Standard Model inputs and heavy-neutral-lepton rates

Collected 2026-11-13 for the weak sector of the bundle (`docs/design/hadronic-weak-sector.md`).
Every value was read from a saved source and is kept, with its locator, verbatim quote, file and SHA-256, in `data/hadrons/build/weak/` (`pdg.json`, `pdgrev.json`, `flag.json`, `other.json`, `hnl.json`).
`python data/hadrons/build/weak/check_quotes.py` re-checks every quote against its file; the arXiv files are restored by `python scripts/citations.py fetch` once records cite them.
Counts: 457 values labelled V and 17 labelled U, from 27 distinct references.

**Defaults and why.**
- **Decay constants of pseudoscalars.** FLAG 2024 at Nf = 2+1+1 where it averages (f_K, f_K/f_π, f_D, f_Ds, f_B, f_Bs), with Nf = 2+1 as the alternative. f_π from experiment, since the 2+1+1 calculations use it to set the scale. f_Bc from HPQCD 2012. See 7.2 and 7.3.
- **Decay constants of vectors.** Heavy vectors as lattice ratios f_V/f_P (ETM 2017, HPQCD 2015 for B_c*) times the FLAG f_P. Light vectors from Γ(V → e⁺e⁻) and τ → Vν with the PDG 2026 widths, with lattice values as cross-checks. Every source uses ⟨0|q̄γ^μq′|V⟩ = f_V m_V ε^μ. See 7.3.
- **Semileptonic form factors.** FLAG 2024 BCL fits for D → K, B → π, B_s → K and B → D; FNAL/MILC 2022 for the D → π shape (FLAG gives none); HPQCD 2019 for B_s → D_s, with FLAG's correlations; GKvD 2018 (BSZ, ancillary JSON) for B → D*; BESIII 2026 for D → K*; the dispersive Bernard–Oertel–Passemar–Stern form with the FlaviaNet 2010 parameters for the K → π shape, normalised to the FLAG f₊(0). See 7.2 and 7.3.
- **Standard Model inputs.** CKM magnitudes from the PDG 2026 unitarity fit, Eq. (12.27), with the individual determinations as alternatives; a validation of an exclusive B decay states which it uses, since the exclusive |V_cb| and |V_ub| come from the same decays. G_F and α from the PDG Physical Constants. Masses, lifetimes and branching fractions from the PDG 2026 API. See 7.1.
- **Short-distance corrections.** S_EW = 1.0223(5) for leptonic decays as written by Cirigliano et al. 2012, and 1.0232(3) with the channel-dependent δ_EM for K_ℓ3 as FlaviaNet uses it; the two are not reconciled in any source read. See 7.3.
- **Rate formulas for a heavy neutral lepton.** Bondarenko, Boyarsky, Gorbunov and Ruchayskiy 2018, with the inputs taken from the records above rather than from their tables, except for the neutral-vector couplings below. See 7.4.

**Decisions made here, and tensions carried as alternatives.**
1. **Neutral-vector couplings κ_V in N → Vν.** BBGR (Table 9) give κ_ω = (4/3)s_W² and κ_φ = (4/3)s_W² − 1; Coloma et al. 2021 give −(2/3)s_W² and −√2(1/2 − (2/3)s_W²). The vector part of the Z coupling of a quark is proportional to T₃ − 2Q s_W², so ρ⁰ = (uū − dd̄)/√2 has (1 − 2s_W²)/√2, ω = (uū + dd̄)/√2 has −(2/3)s_W²/√2, and φ = ss̄ has −(1/2 − (2/3)s_W²). Relative to the ρ⁰ normalisation these are Coloma et al.'s values; BBGR's are larger by 2 (ω) and √2 (φ), which is consistent with a different, unstated normalisation of the couplings they import. This derivation is ours, not a quoted source. The tools derive κ_V from the quark content and the collection's own f_V, and take neither table.
2. **f_ρ.** 209 MeV (τ, as BBGR adopt) against 221 MeV (e⁺e⁻, and χQCD 2015 from τ after removing the non-ρ part). The record states the choice.
3. **Γ(ω → e⁺e⁻).** The PDG evaluation 0.60(2) keV differs by about 7% from Γ_ω × BR(ω → e⁺e⁻); Γ(φ → e⁺e⁻) has the same issue at the 1% level. The record states which defines f_ω and f_φ.
4. **K → π shape.** λ₊ differs between K⁺ and K⁰_L in the PDG fits, and ln C by 1σ between FlaviaNet and NA48/2 2018.
5. **D → π shape.** ETM 2017 and FNAL/MILC 2022 disagree (FLAG finds χ²/dof ~ 100 and gives no shape).
6. **f_D*.** ETM 2017, 223.5(8.7) MeV, against χQCD 2020, 234(6) MeV.
7. **D → K*.** BESIII 2026 r_V = 1.444(26)(10) against the LCSR value 1.78(13).
8. **K*(892)⁺ mass.** Hadroproduced 891.88(23) MeV against τ-produced 895.5(8) MeV.
9. **Inclusive–exclusive |V_cb| and |V_ub|.** Carried by the choice of CKM input (item above).
10. **FLAG App. B.3 typos.** The t₀ of B → π and B → D is printed without the square that Eq. (522) has, and z^N stands for z^{N+}. The records follow the main text and are checked against FLAG's quoted f₊(0).
11. **Not read (U).** Sirlin 1982, Marciano–Sirlin 1993 and the Gorbunov–Shaposhnikov erratum (no arXiv version), the quenched D → K* lattice result, the GKvD meson masses in t±, and the BESIII pole masses (supplemental material). The full list of open items is in each part below.


### 7.1 PDG 2026: masses, lifetimes, branching fractions, CKM and constants

Collected 2026-11-13 from the PDG REST API (`https://pdgapi.lbl.gov/summaries/<pdgid>`, edition 2026, data release 2026-05-30, CC BY 4.0). Every pdgid was confirmed by the `description` field of the saved JSON; pdgids were found in the `pdgid` table of the PDG 2026.0 SQLite file (the REST API has no search endpoint). Values below are `value_text` as the PDG displays it; `pdg.json` also carries the unrounded `value` and errors.

**Defaults and why** (choices to confirm when the records are built).

- **|V_cb| and |V_ub|.** The API does not give them. Proposed default: the PDG 2026 CKM-review global-fit magnitudes, not the exclusive determinations. Exclusive |V_cb| and |V_ub| are extracted from the same B -> D(*) l nu and B -> pi l nu branching fractions the records are validated against, so using them would make the check circular. Carry the inclusive-exclusive spread as a systematic. If a record must avoid unitarity input, use the inclusive value for |V_cb| and state it.
- **|V_ud|, |V_us|, |V_cd|, |V_cs|.** Use the same global fit for consistency. The PDG f_+(0)|V_cs|, f_+(0)|V_cd| and f_Ds|V_cs| products are recorded as cross-checks of form-factor and decay-constant records, independent of any |V| choice.
- **G_F, alpha.** From the PDG Physical Constants table (label U here: not in the API).
- **K0L, K0S mass.** PDG gives only the K0 mass (S011M); use it for both.
- **K0S lifetime.** Use the CPT-assuming fit (S012T, first value).
- **K*(892)+- mass.** For tau -> K* nu use the tau-produced value 895.5+-0.8 MeV (M018MCT); elsewhere the hadroproduced value 891.88+-0.23 MeV (M018M1). Neutral: 895.56+-0.20 MeV (M018M2).
- **rho mass.** Use the charged value (M009M5, 775.11+-0.34 MeV, from tau decays and e+e-) for charged-current rho+ modes and the neutral e+e- value (M009M0) for rho0.
- **K_l3 slopes.** Use the 'assuming mu-e universality' fits (first pdg_value). The quadratic parametrisation (lambda'_+, lambda''_+, lambda_0) is the one PDG fits for both K+ and K0L; the linear lambda_+ and dispersive Lambda_+, ln C are also recorded.
- **Gamma(V -> e+e-).** Use the PDG partial widths as returned (rho 7.04+-0.06 keV OUR FIT; omega 0.60+-0.02 keV and phi 1.27+-0.04 keV OUR EVALUATION). See the open items for the omega and phi alternatives.
- **tau -> rho nu.** Validate against tau -> pi pi0 nu (S035.16); the non-rho part (S035.24) is consistent with zero.

#### References

##### Review of Particle Physics (PDG 2026)
- **Ref:** Particle Data Group, Takahashi, F. et al., Int. J. Mod. Phys. A 41 (2026) 2630011. texkey `ParticleDataGroup:2026mpi`, INSPIRE [3193100](https://inspirehep.net/literature/3193100), arXiv —, DOI 10.1142/s0217751x26300115
- **Provides:** masses, mean lives, leptonic and semileptonic branching fractions, K_l3 form-factor slopes, Gamma(V -> e+e-), |V_cb| products and f|V| products.
- **Where:** PDG REST API summaries, edition 2026; each value is located by its pdgid.
- **Data:** JSON summaries saved in `data/hadrons/sources/pdg/` (list below). CC BY 4.0.
- **Use:** default for every mass, lifetime and branching fraction used to validate the weak-sector records.

##### Masses and mean lives

| pdgid | quantity | PDG 2026 value | unit | PDG type / comment | label |
|---|---|---|---|---|---|
| S008M | pi+- mass | 139.57039+-0.00018 | MeV | OUR FIT | V |
| S008T | pi+- mean life | (2.6033+-0.0005)E-8 | s | OUR AVERAGE | V |
| S010M | K+- mass | 493.677+-0.015 | MeV | OUR FIT | V |
| S010T | K+- mean life | (1.2380+-0.0020)E-8 | s | OUR FIT | V |
| S031M | D+- mass | 1869.66+-0.05 | MeV | OUR FIT | V |
| S031T | D+- mean life | (1.033+-0.005)E-12 | s | OUR AVERAGE | V |
| S032M | D0 mass | 1864.84+-0.04 | MeV | OUR FIT | V |
| S032T | D0 mean life | (4.103+-0.010)E-13 | s | OUR AVERAGE | V |
| S034M | D_s+- mass | 1968.35+-0.07 | MeV | OUR FIT | V |
| S034T | D_s+- mean life | (5.012+-0.022)E-13 | s | OUR AVERAGE | V |
| S041M | B+- mass | 5279.41+-0.07 | MeV | OUR FIT | V |
| S041T | B+- mean life | 1637+-4E-15 | s | OUR EVALUATION; (Produced by HFLAV) | V |
| S042M | B0 mass | 5279.72+-0.08 | MeV | OUR FIT | V |
| S042T | B0 mean life | 1511.3+-2.7E-15 | s | OUR EVALUATION; (Produced by HFLAV) | V |
| S086M | B_s0 mass | 5366.93+-0.10 | MeV | OUR FIT | V |
| S086T | B_s0 mean life | 1.515+-0.006E-12 | s | OUR EVALUATION; (Produced by HFLAV) | V |
| S091M | B_c+ mass | 6274.47+-0.32 | MeV | OUR AVERAGE | V |
| S091T | B_c+ mean life | 0.510+-0.009E-12 | s | OUR EVALUATION; (Produced by HFLAV) | V |
| S035M | tau mass | 1776.93+-0.09 | MeV | OUR AVERAGE | V |
| S035T | tau mean life | (2.903+-0.005)E-13 | s | OUR AVERAGE | V |
| S004M | mu mass | 105.6583755+-0.0000023 | MeV | OUR AVERAGE | V |
| S004T | mu mean life | (2.1969811+-0.0000022)E-6 | s | OUR AVERAGE | V |
| S011M | K0 mass (use for K0L and K0S; PDG gives no separate K0L/K0S mass) | 497.611+-0.013 | MeV | OUR FIT | V |
| S013T | K0L mean life | (5.116+-0.021)E-8 | s | OUR FIT | V |
| S012T | K0S mean life, assuming CPT | (8.954+-0.004)E-11 | s | OUR FIT; Assuming CPT | V |
| S012T [1] | K0S mean life, not assuming CPT | (8.9564+-0.0033)E-11 | s | OUR FIT; Not assuming CPT | V |
| M062M | D*(2010)+- mass | 2010.27+-0.04 | MeV | OUR FIT | V |
| M061M | D*(2007)0 mass | 2006.86+-0.05 | MeV | OUR FIT | V |
| S074M | D_s*+- mass | 2112.2+-0.4 | MeV | OUR FIT | V |
| M018M1 | K*(892)+- mass, charged only, hadroproduced | 891.88+-0.23 | MeV | OUR AVERAGE | V |
| M018MCT | K*(892)+- mass, charged only, produced in tau decays | 895.5+-0.8 | MeV | OUR AVERAGE | V |
| M018M2 | K*(892)0 mass, neutral only | 895.56+-0.20 | MeV | OUR AVERAGE | V |
| M009M0 | rho(770)0 mass, neutral only, e+e- | 775.26+-0.23 | MeV | OUR AVERAGE | V |
| M009M5 | rho(770)+- mass, charged only, tau decays and e+e- | 775.11+-0.34 | MeV | OUR AVERAGE | V |
| M009W0 | rho(770)0 width, neutral only, e+e- | 147.4+-0.8 | MeV | OUR AVERAGE | V |
| M009W5 | rho(770)+- width, charged only, tau decays and e+e- | 149.1+-0.8 | MeV | OUR FIT | V |
| M001M | omega(782) mass | 782.66+-0.13 | MeV | OUR AVERAGE | V |
| M001W | omega(782) width | 8.68+-0.13 | MeV | OUR AVERAGE | V |
| M004M | phi(1020) mass | 1019.460+-0.016 | MeV | OUR AVERAGE | V |
| M004W | phi(1020) width | 4.249+-0.013 | MeV | OUR AVERAGE | V |

##### Branching fractions

| pdgid | quantity | PDG 2026 value | unit | PDG type / comment | label |
|---|---|---|---|---|---|
| S008.1 | BR(pi+ -> mu+ nu_mu) | (99.98770+-0.00004)E-2 |  | OUR EVALUATION | V |
| S008.2 | BR(pi+ -> e+ nu_e) | (1.230+-0.004)E-4 |  | OUR AVERAGE | V |
| S010.1 | BR(K+ -> mu+ nu_mu) | (63.56+-0.11)E-2 |  | OUR FIT | V |
| S010.11 | BR(K+ -> e+ nu_e) | (1.582+-0.007)E-5 |  | OUR AVERAGE | V |
| S010.6 | BR(K+ -> pi0 e+ nu_e) (Ke3+) | (5.07+-0.04)E-2 |  | OUR FIT | V |
| S010.5 | BR(K+ -> pi0 mu+ nu_mu) (Kmu3+) | (3.352+-0.034)E-2 |  | OUR FIT | V |
| S013.4 | BR(K0L -> pi+- e-+ nu_e) (Ke3 0) | (40.55+-0.11)E-2 |  | OUR FIT | V |
| S013.3 | BR(K0L -> pi+- mu-+ nu_mu) (Kmu3 0) | (27.04+-0.07)E-2 |  | OUR FIT | V |
| S031.20 | BR(D+ -> mu+ nu_mu) | (4.02+-0.09)E-4 |  | OUR AVERAGE | V |
| S034.7 | BR(D_s+ -> mu+ nu_mu) | (5.37+-0.11)E-3 |  | OUR AVERAGE | V |
| S034.89 | BR(D_s+ -> tau+ nu_tau) | (5.39+-0.09)E-2 |  | OUR AVERAGE | V |
| S032.46 | BR(D0 -> K- e+ nu_e) | (3.537+-0.017)E-2 |  | OUR FIT | V |
| S032.49 | BR(D0 -> pi- e+ nu_e) | (2.91+-0.04)E-3 |  | OUR FIT | V |
| S041.184 | BR(B+ -> tau+ nu_tau) | (1.12+-0.19)E-4 |  | OUR AVERAGE | V |
| S042.37 | BR(B0 -> D- l+ nu_l) (PDG mode with lepton+ = e or mu) | (2.12+-0.06)E-2 |  | OUR AVERAGE | V |
| S042.181 | BR(B0 -> D*(2010)- l+ nu_l) | (4.90+-0.12)E-2 |  | OUR EVALUATION | V |
| S042.150 | BR(B0 -> pi- l+ nu_l) | (1.50+-0.05)E-4 |  | OUR AVERAGE | V |
| S035.12 | BR(tau- -> pi- nu_tau) | (10.82+-0.05)E-2 |  | OUR FIT | V |
| S035.7 | BR(tau- -> K- nu_tau) | (6.97+-0.10)E-3 |  | OUR FIT | V |
| S035.16 | BR(tau- -> pi- pi0 nu_tau) (rho channel; PDG has no separate tau -> rho nu summary value) | (25.49+-0.09)E-2 |  | OUR FIT | V |
| S035.24 | BR(tau- -> pi- pi0 non-rho(770) nu_tau) | (3.0+-3.2)E-3 |  | OUR AVERAGE | V |
| S035.21 | BR(tau- -> K*(892)- nu_tau) | (1.20+-0.07)E-2 |  | OUR AVERAGE | V |
| M009.4 | BR(rho(770) -> e+ e-) | (4.72+-0.05)E-5 |  | OUR FIT | V |
| M001.7 | BR(omega(782) -> e+ e-) | (7.41+-0.19)E-5 |  | OUR FIT | V |
| M004.5 | BR(phi(1020) -> e+ e-) | (2.963+-0.034)E-4 |  | OUR FIT | V |

##### K_l3 form-factor parameters

| pdgid | quantity | PDG 2026 value | unit | PDG type / comment | label |
|---|---|---|---|---|---|
| S010L+E | lambda_+ linear slope, K_e3+- | 0.02959+-0.00025 |  | OUR FIT; Assuming mu-e universality | V |
| S010L+M | lambda_+ linear slope, K_mu3+-, assuming mu-e universality | 0.02959+-0.00025 |  | OUR FIT; Assuming mu-e universality | V |
| S010L+M [1] | lambda_+ linear slope, K_mu3+-, not assuming mu-e universality | 0.0309+-0.0025 |  | OUR FIT; Not assuming mu-e universality | V |
| S010L0 | lambda_0 linear slope, K_mu3+-, assuming mu-e universality | 0.0176+-0.0025 |  | OUR FIT; Assuming mu-e universality | V |
| S010L0 [1] | lambda_0 linear slope, K_mu3+-, not assuming mu-e universality | 0.0173+-0.0027 |  | OUR FIT; Not assuming mu-e universality | V |
| S010LPE | lambda'_+ (quadratic fit), K_e3+- | 0.0259+-0.0004 |  | OUR AVERAGE | V |
| S010LQE | lambda''_+ (quadratic fit), K_e3+- | 0.00186+-0.00021 |  | OUR AVERAGE | V |
| S010LPM | lambda'_+ (quadratic fit), K_mu3+- | 0.024+-0.004 |  | OUR AVERAGE | V |
| S010LQM | lambda''_+ (quadratic fit), K_mu3+- | 0.0018+-0.0015 |  | OUR AVERAGE | V |
| S010LAM | Lambda_+ dispersive vector FF, K_e3+- | 0.02460+-0.00017 |  | OUR AVERAGE | V |
| S010LMM | Lambda_+ dispersive vector FF, K_mu3+- | 0.0254+-0.0009 |  | OUR AVERAGE | V |
| S010LLM | ln(C) dispersive scalar FF, K_mu3+- | 0.182+-0.016 |  | OUR AVERAGE | V |
| S010MVE | M_V vector pole mass, K_e3+- | 890.3+-2.8 | MeV | OUR AVERAGE | V |
| S010MVM | M_V vector pole mass, K_mu3+- | 878+-12 | MeV | OUR AVERAGE | V |
| S010MSM | M_S scalar pole mass, K_mu3+- | 1210+-50 | MeV | OUR AVERAGE | V |
| S013L+E | lambda_+ linear slope, K_e3 0 (K0L) | 0.0282+-0.0004 |  | OUR FIT; Assuming mu-e universality | V |
| S013L+M | lambda_+ linear slope, K_mu3 0 (K0L), assuming mu-e universality | 0.0282+-0.0004 |  | OUR FIT; Assuming mu-e universality | V |
| S013L+M [1] | lambda_+ linear slope, K_mu3 0 (K0L), not assuming mu-e universality | 0.0271+-0.0010 |  | OUR FIT; Not assuming mu-e universality | V |
| S013L0 | lambda_0 linear slope, K_mu3 0 (K0L), assuming mu-e universality | 0.0138+-0.0018 |  | OUR FIT; Assuming mu-e universality | V |
| S013L0 [1] | lambda_0 linear slope, K_mu3 0 (K0L), not assuming mu-e universality | 0.0142+-0.0023 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LPE | lambda'_+ (quadratic fit), K_e3 0, assuming mu-e universality | 0.0240+-0.0012 |  | OUR FIT; Assuming mu-e universality | V |
| S013LPE [1] | lambda'_+ (quadratic fit), K_e3 0, not assuming mu-e universality | 0.0249+-0.0013 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LQE | lambda''_+ (quadratic fit), K_e3 0, assuming mu-e universality | 0.0020+-0.0005 |  | OUR FIT; Assuming mu-e universality | V |
| S013LQE [1] | lambda''_+ (quadratic fit), K_e3 0, not assuming mu-e universality | 0.0016+-0.0005 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LPM | lambda'_+ (quadratic fit), K_mu3 0, assuming mu-e universality | 0.0240+-0.0012 |  | OUR FIT; Assuming mu-e universality | V |
| S013LPM [1] | lambda'_+ (quadratic fit), K_mu3 0, not assuming mu-e universality | 0.0189+-0.0024 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LQM | lambda''_+ (quadratic fit), K_mu3 0, assuming mu-e universality | 0.0020+-0.0005 |  | OUR FIT; Assuming mu-e universality | V |
| S013LQM [1] | lambda''_+ (quadratic fit), K_mu3 0, not assuming mu-e universality | 0.0037+-0.0012 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LZ | lambda_0 (with quadratic f_+ fit), K_mu3 0, assuming mu-e universality | 0.0116+-0.0009 |  | OUR FIT; Assuming mu-e universality | V |
| S013LZ [1] | lambda_0 (with quadratic f_+ fit), K_mu3 0, not assuming mu-e universality | 0.0107+-0.0014 |  | OUR FIT; Not assuming mu-e universality | V |
| S013LAM | Lambda_+ dispersive vector FF, K_mu3 0 | 0.0251+-0.0006 |  | OUR AVERAGE | V |
| S013MVE | M_V pole mass, K_e3 0 | 878+-6 | MeV | OUR FIT; Assuming mu-e universality | V |
| S013MVM | M_V pole mass, K_mu3 0, assuming mu-e universality | 878+-6 | MeV | OUR FIT; Assuming mu-e universality | V |
| S013MVM [1] | M_V pole mass, K_mu3 0, not assuming mu-e universality | 900+-21 | MeV | OUR FIT; Not assuming mu-e universality | V |
| S013MSM | M_S scalar pole mass, K_mu3 0, assuming mu-e universality | 1250+-90 | MeV | OUR FIT; Assuming mu-e universality | V |
| S013MSM [1] | M_S scalar pole mass, K_mu3 0, not assuming mu-e universality | 1220+-80 | MeV | OUR FIT; Not assuming mu-e universality | V |
| S010L+E | convention: definition label of lambda_+ (PDG) | description: `lambda(+) (LINEAR ENERGY DEPENDENCE OF f(+) IN K_e3+- DECAY)` | | PDG labels lambda_+ as the linear energy dependence of f_+; the formula f_+(t)=f_+(0)[1+lambda_+ t/m_pi+^2] (and the quadratic form with lambda'_+, lambda''_+/2) is in the PDG 'K_l3 form factors' note, not in the API. | V |
| S010LPE | convention: definition label of lambda'_+ (PDG) | description: `lambda'(+) (LINEAR K_e3+- FORM FACTOR FROM QUADRATIC FIT)` | | Quadratic parametrisation; formula not in the API (see U entry). | V |
| S013LZ | convention: definition label of lambda_0 from quadratic fit (PDG) | description: `lambda(0)(LINEAR f_0 K_mu30 FORM FACTOR FROM QUADRATIC FIT)` | | Formula not in the API (see U entry). | V |
| — | Defining formulae of lambda_+, lambda'_+, lambda''_+, lambda_0, Lambda_+, ln C (normalisation t/m_pi+^2, which pion mass, dispersive form) | not in API | | PDG 2026, K+- and K0L Particle Listings, mini-review 'K_l3 form factors' and the 'Vud, Vus, Cabibbo angle' review | U |

##### Vector-meson leptonic widths

| pdgid | quantity | PDG 2026 value | unit | PDG type / comment | label |
|---|---|---|---|---|---|
| M009W4 | Gamma(rho(770) -> e+ e-) | 7.04+-0.06 | keV | OUR FIT | V |
| M001W7 | Gamma(omega(782) -> e+ e-) | 0.60+-0.02 | keV | OUR EVALUATION | V |
| M004W8 | Gamma(phi(1020) -> e+ e-) | 1.27+-0.04 | keV | OUR EVALUATION | V |

##### CKM-related values and constants

| pdgid | quantity | PDG 2026 value | unit | PDG type / comment | label |
|---|---|---|---|---|---|
| S052CB1 | \|V_cb\| * F(1) from B0 -> D*- l+ nu (HFLAV) | 35.22+-0.37E-3 |  | OUR EVALUATION; (Produced by HFLAV) with rho^2=1.139+-0.020 and a correlation 0.268. The fitted chi^2 is 63.2 for 27 degrees of freedom. | V |
| S052CB2 | \|V_cb\| * G(1) from B -> D l nu (HFLAV) | 0.04121+-0.00100 |  | OUR EVALUATION; (Produced by HFLAV) with rho^2=1.128+-0.033 and a correlation 0.747. The fitted chi^2 is 4.8 for 8 degrees of freedom. | V |
| S052A00 | \|V_cb\| from D_s*- mu+ nu_mu (individual determination) | 0.0414+-0.0016 |  | OUR AVERAGE | V |
| S032FK0 | f_+(0)\|V_cs\| from D0 -> K- l+ nu | 0.7176+-0.0018 |  | OUR AVERAGE | V |
| S031FK0 | f_+(0)\|V_cs\| from D+ -> Kbar0 l+ nu | 0.7163+-0.0033 |  | OUR AVERAGE | V |
| S032FP0 | f_+(0)\|V_cd\| from D0 -> pi- l+ nu | 0.1436+-0.0026 |  | OUR AVERAGE | V |
| S031FP0 | f_+(0)\|V_cd\| from D+ -> pi0 l+ nu | 0.1407+-0.0025 |  | OUR AVERAGE | V |
| S034A25 | f_Ds \|V_cs\| from D_s+ -> mu+ nu | 242.7+-3.0 | MeV | OUR AVERAGE | V |
| S034A29 | f_Ds \|V_cs\| from D_s+ -> tau+ nu | 247.5+-2.3 | MeV | OUR AVERAGE | V |
| — | \|V_ud\| (superallowed 0+ -> 0+ beta decays, individual determination) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | \|V_us\| (K_l3 with FLAG f_+(0), and \|V_us/V_ud\| from K_l2/pi_l2) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | \|V_cd\| (individual determination) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | \|V_cs\| (individual determination) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | \|V_cb\| inclusive and exclusive (individual determinations) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | \|V_ub\| inclusive and exclusive (individual determinations) | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | CKM global fit: Wolfenstein lambda, A, rhobar, etabar and fitted magnitudes \|V_ij\| | not in API | | PDG 2026 review "CKM Quark-Mixing Matrix" (section and equation numbers not checked) | U |
| — | G_F/(hbar c)^3 (Fermi coupling constant) | not in API | | PDG 2026 "Physical Constants" table (table number not checked) | U |
| — | alpha = e^2/(4 pi epsilon_0 hbar c) at Q=0 (and alpha(m_Z) if used) | not in API | | PDG 2026 "Physical Constants" table (table number not checked); alpha(m_Z) in the Electroweak model review | U |

[1] second `pdg_values` entry of that pdgid.

##### Files

- **Saved 2026-11-13 (new):** `M001W7.json`, `M004W8.json`, `M009W4.json`, `M018.json`, `M061.json`, `M062.json`, `S008.json`, `S010.json`, `S011.json`, `S012.json`, `S013.json`, `S031.json`, `S032.json`, `S034.json`, `S035.json`, `S041.json`, `S042.json`, `S052.json`, `S074.json`, `S086.json`, `S091.json`
- **Reused (already present, not modified):** `M001.json`, `M004.json`, `M009.json`, `S004.json`

##### Open items

- CKM magnitudes (|V_ud|, |V_us|, |V_cd|, |V_cs|, |V_cb|, |V_ub|, global fit), G_F and alpha are not PDG REST API summary quantities (checked against the pdgid table of the PDG 2026.0 SQLite file: the only CKM node is S052, which carries |V_cb|F(1), |V_cb|G(1) and |V_cb| from D_s* mu nu). All are label U; transcribe from the PDG 2026 CKM review and the Physical Constants table.
- Gamma(phi -> e+e-): the summaries endpoint returns only the OUR EVALUATION 1.27+-0.04 keV (M004W8). The PDG 2026 database also holds an average 1.251+-0.021 keV for the same pdgid that the API does not return (not saved; seen only in the SQLite file). Gamma(phi)*BR(phi->ee) = 4.249 MeV x 2.963E-4 = 1.259 keV (computed here, not quoted).
- Gamma(omega -> e+e-): OUR EVALUATION 0.60+-0.02 keV (M001W7), whereas Gamma(omega)*BR(omega->ee) = 8.68 MeV x 7.41E-5 = 0.643 keV (computed here, not quoted), about 7% higher. The record states which defines f_omega.
- Gamma(rho -> e+e-): OUR FIT 7.04+-0.06 keV (M009W4); Gamma(rho0, e+e-)*BR = 147.4 MeV x 4.72E-5 = 6.96 keV (computed here, not quoted), 1% lower.
- K*(892)+- mass: hadroproduced 891.88+-0.23 MeV vs produced in tau decays 895.5+-0.8 MeV (about 4 sigma apart, computed here). PDG gives no single charged mass.
- rho(770): PDG gives separate neutral (775.26+-0.23) and charged (775.11+-0.34, tau and e+e-) masses; widths 147.4+-0.8 vs 149.1+-0.8 MeV.
- K_l3 slopes: K+- lambda_+ = 0.02959+-0.00025 vs K0L 0.0282+-0.0004; lambda_0 = 0.0176+-0.0025 (K+-, S=2.65) vs 0.0138+-0.0018 (K0L, S=2.23). PDG scale factors above 2 for lambda_0 signal the known Kmu3 disagreement. Each slope has two PDG fits (assuming / not assuming mu-e universality); both are recorded.
- The defining formulae of the K_l3 slopes (normalisation t/m_pi^2, dispersive forms) are not in the API; only description strings are quoted. Read them from the PDG K_l3 form-factor note before shipping slopes.
- tau -> rho nu: PDG has no tau- -> rho- nu_tau summary mode. Recorded tau- -> pi- pi0 nu_tau (S035.16, (25.49+-0.09)E-2) and tau- -> pi- pi0 non-rho(770) nu_tau (S035.24, (3.0+-3.2)E-3).
- B0 -> D(*)- l+ nu and pi- l+ nu: PDG summary values are for lepton+ = e or mu (S042.37, S042.181, S042.150). The separate e and mu modes (S042.625, S042.626, S042.83) have no summary value.
- K0S lifetime has two PDG fits: assuming CPT (8.954+-0.004)E-11 s and not assuming CPT (8.9564+-0.0033)E-11 s. Both recorded.
- PDG value_text notation for B lifetimes is '1637+-4E-15' (S041T), '1511.3+-2.7E-15' (S042T), '1.515+-0.006E-12' (S086T): the exponent applies to both value and error (the JSON value field confirms 1.637E-12 s).
- |V_cb|F(1) (S052CB1, HFLAV) has chi^2 = 63.2 for 27 dof, as stated in its PDG comment.
- PDG 2026 data release 2026-05-30; files fetched 2026-11-11 (existing) and 2026-11-13 (new). The summaries endpoint serves the latest version, so a later erratum could change a re-fetch; the saved files are the reference.

#### CKM magnitudes, G_F and α

The PDG API does not serve these, so they are read from the 2026 reviews, saved as PDF in `sources/pdg/` with their text extracted by pdftotext 25.12.0 (`-layout`): Sec. 12, CKM Quark-Mixing Matrix, Eqs. (12.7)–(12.12) and the unitarity fit (12.27); Sec. 1, Physical Constants, for G_F and α. The values are in `pdgrev.json`. They replace the entries this part lists as U for the same quantities.

### 7.2 FLAG 2024: decay constants and semileptonic form factors

Collected 2026-11-13 from the arXiv v3 TeX e-print of FLAG Review 2024 (arXiv:2411.04268v3, submitted 2026-02-06). The quoted TeX files are saved under `sources/arxiv/2411.04268/` (`Vudus/VudVus.tex`, `HQ/HQSubsections/{DL,BL,DSL,BSL_B_to_light,BSL_B_to_heavy}.tex`, `Glossary/app_zParameterization.tex`, `defs.tex`). Equation and table numbers come from the arXiv v3 PDF. They match the numbering that LITERATURE.md already cites from the flag.unibe.ch section PDFs (for example B→π Table 38, B→K Table 43). The PRD numbering was not checked. Every value is in `flag.json` with a verbatim TeX quote and the file's SHA-256. `verify.py flag` reports 97 V, 0 U, 0 problems.

#### Defaults and why

- **Nf = 2+1+1 wherever FLAG gives an average.** These averages include the dynamical charm quark and are the most precise. For the inputs where they overlap (the decay constants, K→π f+(0), D→π/K f+(0)), they agree with the Nf = 2+1 averages within errors. Use Nf = 2+1 only where no 2+1+1 average exists, and quote 2+1 as the alternative everywhere else.
  - f_K±/f_π± = 1.1934(19) (Eq. 76). The alternative is 2+1: 1.1916(34) (Eq. 77).
  - f_K± = 155.7(0.3) MeV (Eq. 80). The alternative is 2+1: 155.7(0.7) MeV (Eq. 81). The 2+1+1 average uses f_π to set the scale.
  - f_π± = 130.2(0.8) MeV, Nf = 2+1 only (Eq. 79). FLAG gives no 2+1+1 f_π, because those calculations use f_π as the scale input. For phenomenology, f_π from experiment (PDG) is the natural choice. The FLAG value checks scale setting.
  - f_D = 212.0(0.7) MeV, f_Ds = 249.9(0.5) MeV, f_Ds/f_D = 1.1783(16) (Eqs. 129–131). The f_D error was rescaled by 1.22. The 2+1 averages are 210.4(1.5), 247.7(1.2) and 1.174(7) (Eqs. 126–128).
  - f_B = 190.0(1.3) MeV, f_Bs = 230.3(1.3) MeV, f_Bs/f_B = 1.209(5) (Eqs. 168–170). f_B is isospin-averaged. FLAG gives no f_B+ or f_B0 average, and estimates f_B+ − f_B ≈ 0.5 MeV (FNAL/MILC 17).
  - K→π f+(0) = 0.9698(17) (Eq. 72). The alternative is 2+1: 0.9677(27) (Eq. 73).
  - D→π f+(0) = 0.6296(50) and D→K f+(0) = 0.7430(27) (Eq. 138). The alternatives are 2+1: 0.666(29) and 0.747(19) (Eq. 137).
- **Shapes (z-expansions).** Use the FLAG fit with exactly FLAG's ancillary inputs, as App. B.3 requires.
  - D→K: Tab. 30, Nf = 2+1+1, BCL with N+ = N0 = 4. The constraint f+(0) = f0(0) eliminates a^0_3, so there are 7 free parameters. The poles are m_Ds* = 2.1122 GeV and m_Ds0* = 2.317 GeV. t_+ = (m_D+m_K)², t_0 = t_+ − sqrt(t_+(t_+−t_−)), m_D = 1.87265 GeV and m_K = 0.495644 GeV. The errors are already scaled by about 1.55 (χ²/dof ≈ 2.39).
  - D→π: FLAG gives **no** shape, because the ETM 17D vs FNAL/MILC 22 tension gives χ²/dof ~ 100. Take the shape from FNAL/MILC 22 (2212.12648), as LITERATURE.md already does, normalised to f+(0) above.
  - B→π: Tab. 38, Nf = 2+1 only (no 2+1+1 average exists). BCL with N+ = N0 = 3 and 5 parameters: a_0^+, a_1^+, a_2^+, a_0^0, a_1^0. a_3^+ follows from Eq. (523) and a_2^0 from f+(0) = f0(0). The f+ pole is m_B* = 5.32471 GeV and f0 has no pole. m_B = 5.27934 GeV, m_π = 0.1349768 GeV, t_+ = (m_B+m_π)². The errors were rescaled by 1.9 (χ²/dof = 43.6/12).
  - B_s→K: Tab. 40, Nf = 2+1. BCL with N+ = N0 = 4 and 7 parameters; a_3^0 is eliminated by f+(0) = f0(0). t_+ = (M_B+M_π)², t_0 = t_+ − sqrt(t_+(t_+−t_−)) with t_− = (M_Bs−M_K)². The poles are B* and B*(0+) = 5.68 GeV. The errors were rescaled by 1.95. FLAG warns that the f0 tension between collaborations is significant.
  - B→D: Tab. 45, Nf = 2+1. BCL with N+ = N0 = 3, **no pole factors** and 5 parameters; a_2^0 is eliminated. χ²/dof = 0.77.
  - B_s→D_s: Tab. 46, Nf = 2+1+1. This is HPQCD 19 Table VIII reproduced. FLAG does not restate the parametrisation; it gives only the poles M_Bc* = 6.329 GeV and M_Bc0 = 6.704 GeV.
  - B→D*: lower priority. F(1) = h_A1(1) = 0.903(14) for Nf = 2+1+1 (HPQCD 23, Eq. 218) and 0.894(10) for Nf = 2+1 (Eq. 219). The Nf = 2+1 BGL fit is Tab. 47 with (N_g, N_f, N_F1, N_F2) = (2, 3, 3, 2) and 8 parameters; a_0^F1 and a_0^F2 are eliminated. The outer functions and poles are those of FNAL/MILC 21 and are not in FLAG.
- **Citation.** FLAG asks users to cite the original lattice papers alongside FLAG. The inputs to each average are listed in `flag.json` under `inputs` and in the value names.

#### Open items

1. App. B.3.2 (B→π) prints t_0 = (m_B+m_π)(√m_B−√m_π) **without the square**, while Eq. (522) gives t_opt = (m_B+m_π)(√m_B−√m_π)². This is very likely a typo, but FLAG does not say so. Before shipping, confirm which t_0 makes f+(0) = f0(0) hold with the Tab. 38 coefficients.
2. App. B.3.5 (B→D) also prints t_0 without the square, while the main text gives (M_B0+M_D±)(√M_B0−√M_D±)² ≈ 6.19 GeV² with t_+ ≈ 51.12 GeV². The two also use different masses: B0/D± in the main text, and m_B = 5.27931 GeV with the isospin-averaged m_D in the appendix.
3. The B_s→K B* pole is 5.32465 GeV in the main text (Sec. 8.3.3) and 5.3251 GeV in App. B.3.3.
4. The App. B.3 formulas write z^N where z^{N+} is meant.
5. B_s→D_s: t_+, t_0 and the exact form must come from HPQCD 19 (1906.00701). The a_0^0 and a_0^+ rows of Tab. 46 are identical (correlation 1), so the 6×6 matrix is singular.
6. The B→D* BGL inputs (outer functions, Blaschke poles, Tables 9–10) must come from FNAL/MILC 21 (2105.14019).
7. The TeX `% REFS` comments for D→π/K at Nf = 2+1+1 omit FNAL/MILC 22. The printed equations include it, and the printed reference lists were used here.
8. Not collected: D→K lattice+experiment fit (Tab. 32), B→K (Tab. 43), B→π f_T (Tab. 42), and the individual f_B+ / f_B0 results (Tab. 33).

#### References

##### FLAG Review 2024
- **Ref:** Flavour Lattice Averaging Group (FLAG) Collab., Aoki, Y. et al., Phys.Rev.D 113 014508 (2026). texkey `FlavourLatticeAveragingGroupFLAG:2024oxs`, INSPIRE [2846474](https://inspirehep.net/literature/2846474), arXiv 2411.04268 (v3 used), DOI 10.1103/nfzp-p5dn
- **Provides:** lattice averages of f_π, f_K, f_K/f_π, K→π f+(0), f_D, f_Ds, f_Ds/f_D, f_B, f_Bs, f_Bs/f_B, and D→π/K f+(0). Also z-expansion fits with correlation matrices: D→K (BCL, 2+1+1), B→π, B_s→K, B→D (BCL, 2+1), B_s→D_s (HPQCD 19, 2+1+1) and B→D* (BGL, 2+1). Also gives F^{B→D*}(1) and the BCL/BGL conventions (App. B.2) with explicit fit inputs (App. B.3).
- **Values:**
  - Decay constants:
    - V: f_K±/f_π± = 1.1934(19) [2+1+1], 1.1916(34) [2+1]
    - V: f_K± = 155.7(0.3) MeV [2+1+1], 155.7(0.7) MeV [2+1]
    - V: f_π± = 130.2(0.8) MeV [2+1]
    - V: f_D = 212.0(0.7), f_Ds = 249.9(0.5) MeV, f_Ds/f_D = 1.1783(0.0016) [2+1+1]
    - V: f_D = 210.4(1.5), f_Ds = 247.7(1.2) MeV, f_Ds/f_D = 1.174(0.007) [2+1]
    - V: f_B = 190.0(1.3), f_Bs = 230.3(1.3) MeV, f_Bs/f_B = 1.209(0.005) [2+1+1]
    - V: f_B = 192.0(4.3), f_Bs = 228.4(3.7) MeV, f_Bs/f_B = 1.201(0.016) [2+1]
  - Form factors at q² = 0:
    - V: K→π f+(0) = 0.9698(17) [2+1+1], 0.9677(27) [2+1]
    - V: D→π f+(0) = 0.6296(50) [2+1+1], 0.666(29) [2+1]
    - V: D→K f+(0) = 0.7430(27) [2+1+1], 0.747(19) [2+1]
    - V: F^{B→D*}(1) = 0.903(14) [2+1+1], 0.894(10) [2+1]
  - z-expansion fits:
    - V: D→K BCL a_0^+…a_3^+ = 0.7953(53), −1.0090(87), 0.22(59), 0.14(10); a_0^0…a_2^0 = 0.7026(21), 0.773(39), 0.54(40); 7×7 correlation matrix
    - V: B→π BCL a_0^+…a_2^+ = 0.423(21), −0.507(93), −0.75(34); a_0^0, a_1^0 = 0.561(24), −1.42(11); 5×5 correlation matrix
    - V: B_s→K BCL a_0^+…a_3^+ = 0.370(21), −0.68(10), 0.55(48), 2.11(83); a_0^0…a_2^0 = 0.234(10), 0.135(86), 0.20(35); 7×7 correlation matrix
    - V: B→D BCL a_0^+…a_2^+ = 0.896(10), −7.94(20), 51.4(3.2); a_0^0, a_1^0 = 0.7821(81), −3.28(20); 5×5 correlation matrix
    - V: B_s→D_s a_0^0…a_2^0 = 0.666(12), −0.26(25), −0.1(1.8); a_0^+…a_2^+ = 0.666(12), −3.24(45), −0.1(2.0); 6×6 correlation matrix
    - V: B→D* BGL (8 coefficients) with an 8×8 correlation matrix
  - Conventions:
    - V: f_π± ≃ 130 MeV normalisation, ⟨0|d̄γ_μγ_5u|π+(p)⟩ = i p_μ f_π+
    - V: ⟨0|A^μ|D_q/B_q⟩ = i f p^μ
    - V: D→P form-factor definition
    - V: the BCL equations, the threshold constraint, f0 and t_opt
- **Where:**
  - Decay constants and K→π: Eqs. (66)–(67), (72)–(73), (76)–(77), (79)–(81) (Sec. 5); Eqs. (125)–(131) (Sec. 7.1); Eqs. (160), (165)–(170) (Sec. 8.1).
  - D semileptonic: Eqs. (134), (137)–(138), Tab. 30 (Sec. 7.2).
  - B semileptonic: Tab. 38 (Sec. 8.3.1); Tab. 40 (Sec. 8.3.3); Tabs. 45–46 (Sec. 8.4.1); Eqs. (212), (218)–(219), Tab. 47 (Sec. 8.4.2).
  - Conventions and fit inputs: App. B.2, Eqs. (514)–(525); App. B.3.1–B.3.7, Eqs. (535)–(545).
- **Data:** transcribe from the saved TeX. There is no machine-readable file. arXiv licence: arxiv.org/licenses/nonexclusive-distrib/1.0/.
- **Use:** default for every quantity above (Nf = 2+1+1 where available). The averages are built on these inputs:
  - Decay constants:
    - f_K/f_π 2+1+1: HPQCD 13A 1303.1670, ETM 14E 1411.7908, FNAL/MILC 17 1712.09262, CalLat 20 2005.04795, ETM 21 2104.06747.
    - f_K/f_π 2+1: HPQCD/UKQCD 07 0706.1726, MILC 10 1012.0868, BMW 10 1001.4692, RBC/UKQCD 14B 1411.7017, BMW 16 1601.05998, QCDSF/UKQCD 16 1612.04798, CLQCD 23 2310.00814.
    - f_π, f_K 2+1: HPQCD/UKQCD 07, MILC 10, RBC/UKQCD 14B, CLQCD 23.
    - f_K 2+1+1: HPQCD 13A, FNAL/MILC 14A 1407.3772, ETM 14E, ETM 21.
    - f_D(s) 2+1+1: FNAL/MILC 17, ETM 14E.
    - f_D, f_Ds/f_D 2+1: ALPHA 23 2309.14154, HPQCD 12A 1206.4936, FNAL/MILC 11 1112.3051, RBC/UKQCD 17 1701.02644.
    - f_Ds 2+1: the same, with HPQCD 10A 1008.4018 in place of HPQCD 12A, plus χQCD 14 1410.3343.
    - f_B(s) 2+1+1: HPQCD 13 1302.2644, ETM 16B 1603.04306, HPQCD 17A 1711.09981, FNAL/MILC 17.
    - f_B, f_Bs 2+1: FNAL/MILC 11, HPQCD 11A 1110.4510, HPQCD 12 1202.4914, RBC/UKQCD 14A 1406.6192, RBC/UKQCD 14 1404.4670.
    - f_Bs/f_B 2+1: the same without HPQCD 11A, plus RBC/UKQCD 18A 1812.08791.
  - K→π:
    - f+(0) 2+1+1: ETM 16 1602.04113, FNAL/MILC 18 1809.02827.
    - f+(0) 2+1: FNAL/MILC 12I 1212.4993, RBC/UKQCD 15A 1504.01692.
  - D semileptonic:
    - D→π f+(0) 2+1+1: ETM 17D 1706.03017, FNAL/MILC 22 2212.12648.
    - D→K f+(0) and BCL 2+1+1: ETM 17D, HPQCD 21A 2104.09883, FNAL/MILC 22.
    - D→π and D→K 2+1: HPQCD 11 1109.1501 and HPQCD 10B 1008.4562.
  - B semileptonic:
    - B→π: FNAL/MILC 15 1503.07839, RBC/UKQCD 15 1501.05373, JLQCD 22 2203.04938.
    - B_s→K: HPQCD 14 1406.2279, RBC/UKQCD 23 2303.11280, FNAL/MILC 19 1901.02561.
    - B→D: FNAL/MILC 15C 1503.07237, HPQCD 15 1505.03925.
    - B_s→D_s: HPQCD 19 1906.00701.
    - B→D*: FNAL/MILC 21 2105.14019 and JLQCD 23 2306.05657 (2+1); HPQCD 23 2304.03137 (2+1+1).

### 7.3 Inputs FLAG does not average: f_Bc, vector decay constants, K→π shape, B_s→D_s, B→D*, D→K*, radiative corrections

Collected 2026-11-13. These are the decay constants, form-factor shapes and radiative corrections that FLAG 2024 does not average: f_Bc, the vector decay constants, the K→π shape, B_s→D_s, B→D* in the BSZ form, D→K*, and the short-distance electroweak and long-distance electromagnetic corrections. Every value was read from the arXiv TeX e-print or ancillary file of the version named below. The quoted files are saved under `sources/arxiv/<id>/`, with old-style ids nested, for example `sources/arxiv/hep-ph/0402299/`. Each value is in `other.json` with a verbatim quote and the file's SHA-256. `verify.py other` reports 112 V, 6 U, 0 problems. BibTeX is the INSPIRE record (`other.bib`). Licences were read from the arXiv abstract pages. FLAG averages and PDG widths and branching fractions are collected in the "flag" and "pdg" areas, and are only referred to here.

#### Defaults and why

- **f_Bc.** Use HPQCD 2012 (McNeile et al., HISQ b quarks): f_Bc = 0.427(6)(2) GeV, quoted as 427(6) MeV in the conclusions. HPQCD 2015 (NRQCD b, Nf = 2+1+1) gives 0.434(15) GeV and is the cross-check. No later numerical lattice f_Bc was found.
- **Heavy vector decay constants.** Use the ratios f_V/f_P and multiply them by the FLAG 2024 f_P, so that the vector constants inherit the FLAG averages.
  - **b quarks.** HPQCD 2015 gives f_B*/f_B = 0.941(26), f_Bs*/f_Bs = 0.953(23) and f_Bc*/f_Bc = 0.988(27). ETM 2017 gives 0.958(22) and 0.974(10). Default: ETM for B and B_s (smaller errors), with HPQCD as the alternative. HPQCD is the only source for B_c*.
  - **c quarks.** ETM 2017 gives f_D*/f_D = 1.078(36) and f_Ds*/f_Ds = 1.087(20). HPQCD 2014 gives f_Ds*/f_Ds = 1.10(2) and f_Ds* = 274(6) MeV. χQCD 2020 gives f_D* = 234(6), f_Ds* = 274(7) MeV and f_Ds*/f_Ds = 1.101(27)(22). Default: ETM, the only Nf = 2+1+1 set covering both D* and D_s*. HPQCD and χQCD are cross-checks.
  - **Absolute values as published.** ETM: f_D* = 223.5(8.7), f_Ds* = 268.8(6.5), f_B* = 186.4(7.1), f_Bs* = 223.1(5.6) MeV. HPQCD: f_B* = 0.175(6), f_Bs* = 0.213(7), f_Bc* = 0.422(13) GeV.
- **Light vector decay constants from data.** Every lattice source here uses ⟨0|q̄γ^μq′|V(p,λ)⟩ = f_V m_V ε^μ(p,λ). BBGR 2018 uses g_V = f_V m_V in GeV², which is the form the HNL rates take.
  - **f_ρ, f_ω, f_φ from Γ(V→e⁺e⁻).** Use Γ(V→e⁺e⁻) = (4π/3) α² c_V f_V²/m_V, with the PDG 2026 widths from the pdg area. The φ case (c_φ = e_s² = 1/9) is written in HPQCD 2014 and in χQCD 2020, the second as 4πα²f_φ²/(27 m_φ). The ρ case is BBGR's Γ(ρ→e⁺e⁻) = e⁴g_ρ²/(24π m_ρ³), which is c_ρ = 1/2. c_ω = 1/18 follows from the same quark charges, but no collected source writes it (open item).
  - **f_ρ and f_K* from τ→Vν.** Use BBGR's Γ(τ→νρ) = G_F² g_ρ² m_τ³ |V_ud|²/(16π m_ρ²) (1+2m_ρ²/m_τ²)(1−m_ρ²/m_τ²)², with |V_us| and m_K* in place of |V_ud| and m_ρ for the K*.
  - **Which to use.** BBGR adopt the τ value of f_ρ (209 MeV) over the e⁺e⁻ value (221 MeV). χQCD 2015 instead finds 221.1(1.6) MeV from τ after removing the non-ρ part of τ→ππ⁰ν. The difference is a choice about the ρ width and the non-resonant background, and it must be stated in the record.
  - **Lattice cross-checks.** f_φ = 241(18) MeV (HPQCD 2014) and 241(9)(2) MeV (χQCD 2020). f_ρ(q q̄) = 208.5(5.5)(0.9) MeV (χQCD 2015), which the authors relate to experiment through √Z_ρ ≈ 1.06. No physical-point lattice f_K* or f_ω was found.
- **K→π shape.** Use the dispersive parametrisation of Bernard–Oertel–Passemar–Stern, f̄₊(t) = exp[t/m_π² (Λ₊ + H(t))] and f̄₀(t) = exp[t/Δ_Kπ (ln C − G(t))], normalised to the FLAG f₊(0).
  - **G and H.** Evaluate them with the BOPS polynomials, also stated by NA48/2: G = x·D + (1−x)·d + x(1−x)·k with d = 0.0398(44), D = 0.0209(21), k = 0.0045(4); H = H₁x + H₂x² with H₁ = 1.92(+0.63,−0.32)×10⁻³, H₂ = 2.63(+0.28,−0.15)×10⁻⁴. NA48/2 defines x = t/(m_K − m_π⁰)².
  - **Parameters.** Default: the FlaviaNet 2010 average Λ₊ = (25.66 ± 0.41)×10⁻³, ln C = 0.2004 ± 0.0091, ρ = −0.33. Add the common representation errors of 0.30×10⁻³ (Λ₊) and 0.0040 (ln C).
  - **Alternatives.** Moulson 2017 (with NA48/2 preliminary): Λ₊ = (25.75 ± 0.36)×10⁻³, ln C = 0.1985(70), ρ = −0.202. NA48/2 2018 final: Λ₊ = (24.99 ± 0.65)×10⁻³, ln C = (183.65 ± 15.43)×10⁻³, ρ = 0.354. ETM lattice: Λ₊ = (24.22 ± 1.16)×10⁻³, ln C = 0.1998(138).
  - **Quadratic–linear averages.** FlaviaNet λ′₊ = 25.02(1.12), λ″₊ = 1.57(48), λ₀ = 13.34(1.41) (×10⁻³) are given for comparison only, because those fits are mutually inconsistent.
- **B_s→D_s.** Use HPQCD 2019 (McLean et al.), App. A, which is the only place the full set-up is given.
  - **Form.** BCL with N = 3, t₀ = 0 and t₊ = (M_Bs + M_Ds)² with M_Bs = 5.3669 and M_Ds = 1.9683 GeV. The poles are M_Bc0 = 6.704 GeV (f₀) and M_Bc* = 6.329 GeV (f₊).
  - **Coefficients.** a₀⁰ = a₀⁺ = 0.66574 (constrained), a₁⁰ = −0.25944, a₂⁰ = −0.10636, a₁⁺ = −3.23599, a₂⁺ = −0.07478, with the covariance of Table VIII.
  - **Relation to FLAG.** FLAG Tab. 46 reproduces the same fit as a 5-digit correlation matrix, and that is the better source for the correlations (flag area).
- **B→D* in the BSZ form.** Use GKvD 2018, ancillary `anc/BDstar_LCSR-Lattice.json`. The alternative is `anc/BDstar_LCSR.json`. Both are saved with their SHA-256 and not transcribed.
  - **Form.** F = (1 − q²/m_R²)⁻¹ Σ_{k=0}^{2} α_k (z − z(0))^k, with t± = (m_B ± m_D*)² and t₀ = t₊(1 − √(1 − t₋/t₊)).
  - **Poles (B_c column).** A₀: 6.275 GeV. V and T₁: 6.330 GeV. A₁, A₁₂, T₂ and T₂₃: 6.767 GeV.
  - **File structure.** Each file holds `central`, `uncertainty` (1σ) and `correlation` blocks, the last keyed `<F1><F2>` → `<a_i><a_j>`. There are 19 coefficients: a₀–a₂ for A0, A1, V, T1 and T23, and a₁, a₂ for A12 and T2.
  - **Derived coefficients.** A12.a₀ and T2.a₀ are fixed by A₁₂(0) = (m_B² − m_V²)/(8 m_B m_V) A₀(0) and T₂(0) = T₁(0). These relations follow from the paper's A₀(0) = A₃(0) and its A₁₂ definition, and they are the derived-parameter case in the `/2` design.
  - **Masses.** The m_B and m_D* that enter t± are not stated (U).
- **D→K\*.** No usable lattice calculation exists; the only one is quenched (Abada et al. 2002, proceedings). Use the BESIII 2026 measurement: r_V = 1.444(26)(10), r₂ = 0.752(20)(4) with correlation −0.17, and A₁(0) = 0.618(2)(4), obtained with |V_cs| = 0.97435. The q² shape is single-pole, but its pole masses are in the supplemental material (U). The LCSR of Lin et al. 2025 is the theory alternative: z-series coefficients without errors, and r_V = 1.78(13), 2.5σ above BESIII.
- **Short-distance electroweak and electromagnetic corrections.**
  - **S_EW, written form.** S_EW = 1 + (2α/π)(1 − α_s/4π) ln(M_Z/M_ρ) = 1.0223 ± 0.0005, as written in Cirigliano et al. 2012 (citing Sirlin 1977/1982 and Marciano–Sirlin 1993). Use it for P_ℓ2 together with that paper's inclusive-rate formula.
  - **S_EW for K_ℓ3.** FlaviaNet uses S_EW = 1.0232(3), with the channel-dependent δ_EM^{Kℓ} from Cirigliano 2008 (K⁰e3 0.495(110)%, K±e3 0.050(125)%, K⁰μ3 0.700(110)%, K±μ3 0.008(125)%).
  - **K_ℓ2/π_ℓ2.** δ_EM = −0.0070(18) (FlaviaNet, ChPT). The alternative is the Marciano 2004 radiative factor 0.9930(35), with C_π − C_K = 3.0 ± 1.5.
  - **e/μ ratios.** R_e/μ^(π) = 1.2352(1)×10⁻⁴ and R_e/μ^(K) = 2.477(1)×10⁻⁵ (Cirigliano–Rosell 2007).
  - **Not read.** Sirlin 1982 and Marciano–Sirlin 1993 have no arXiv version and are recorded as U.
- **Normalisation of f_P.** McNeile 2012 and Marciano 2004 use f_π ≈ 130 MeV (Γ ∝ f²/(8π)). Cirigliano–Rosell and the 2012 review use F_π ≈ 92 MeV (Γ⁽⁰⁾ ∝ F²/(4π)). A record that takes a radiative-correction formula from one and f_P from FLAG (130 MeV convention) must convert, and must say so.

#### Open items

1. f_B*/f_B: HPQCD 0.941(26) and ETM 0.958(22) agree. The absolute f_B* depends on the f_B it is multiplied by, so use FLAG 2024.
2. The ETM 2017 abstract and body differ. The abstract gives f_D* 223.5(8.4), f_Ds* 268.8(6.6), f_B* 185.9(7.2) and f_Bs* 223.1(5.4) MeV. The body gives 223.5(8.7), 268.8(6.5), 186.4(7.1) and 223.1(5.6) MeV. The body values are recorded as the result.
3. f_D*: ETM 223.5(8.7) MeV and χQCD 234(6) MeV differ by 1.0σ. χQCD uses one lattice spacing and Nf = 2+1.
4. f_φ: the lattice values (241 MeV) are about 1.5σ above the e⁺e⁻ extractions (227–229 MeV). Default to the e⁺e⁻ extraction with the PDG 2026 width.
5. f_ρ: the τ and e⁺e⁻ extractions differ by about 5% in BBGR (209 vs 221 MeV) but not in χQCD 2015 (221.1 from τ). The extraction method must be fixed and stated in the record.
6. f_K* and f_ω have no lattice value. χQCD 2020 has f_K* = 224(9) MeV only in an `\iffalse` block. c_ω = 1/18 in the e⁺e⁻ formula was not quoted from a collected source.
7. BBGR's g_D* and g_Ds* are quark-model averages. Replace them with lattice f_V m_V.
8. K→π: FlaviaNet gives ln C = 0.2004(91) and NA48/2 2018 gives 0.18365(1543), a 1σ difference. No post-2017 world average was found (see the PDG V_us review in the pdg area). The pion mass that normalises t differs between sources: m_π± in FlaviaNet and NA48/2, m_π⁰ in BOPS numerics and in NA48/2's x.
9. 2m_π²H′(0) is 5.79(97)×10⁻⁴ in FlaviaNet and 5.79(+1.91,−0.97)×10⁻⁴ in BOPS.
10. The two S_EW values (1.0223(5) for P_ℓ2 in the review, 1.0232(3) for K_ℓ3 in FlaviaNet) are not reconciled in the sources read.
11. B_s→D_s: the McLean covariance has two significant digits on var(a₀). FLAG's 5-digit correlations are consistent with it (for example 0.620 against 0.62004). Both are singular, because a₀⁰ = a₀⁺.
12. B→D* (GKvD): the JSON has no header lines, so the meaning of each field comes from the paper and the BSZ 2015 format. The masses in t± are not stated. The a₂ uncertainties are large (σ(A0.a₂) = 45.9). The only lattice input is h_A1(1) at zero recoil; newer full-q² lattice B→D* (FNAL/MILC 21, HPQCD 23, JLQCD 23) postdates it.
13. D→K*: the BESIII pole masses are in the supplement only. The r_V systematic is 0.010 in the abstract and 0.011 in Table I. Lin 2025 numbers its coefficients a₁–a₃ while summing α_k from k = 0, and calls its BSZ form "BCL". a₁ is F(0), as checked against r_V.

#### References

##### Heavy meson masses and decay constants from relativistic heavy quarks in full lattice QCD
- **Ref:** McNeile, C. et al. (HPQCD), Phys.Rev.D 86 074503 (2012). texkey `McNeile:2012qf`, INSPIRE [1121133](https://inspirehep.net/literature/1121133), arXiv 1207.0994 (v1), DOI 10.1103/PhysRevD.86.074503
- **Provides:** f_Bc from HISQ b quarks. f_P is normalised through B(P→ℓν) ∝ f_P²/(8π), so f_π ≈ 130 MeV.
- **Values:** V: f_Bc = 0.427(6)(2) GeV (fit, systematics); conclusions 427(6) MeV.
- **Where:** arXiv source, Sec. "m_Bc and f_Bc" (equation after the error budget), Eq. (gamma), Conclusions. File `sources/arxiv/1207.0994/hisqpaper.tex`.
- **Data:** none (arXiv non-exclusive licence)
- **Use:** default f_Bc.

##### B-meson decay constants: a more complete picture from full lattice QCD
- **Ref:** HPQCD Collab., Colquhoun, B. et al., Phys.Rev.D 91 114509 (2015). texkey `Colquhoun:2015oha`, INSPIRE [1353548](https://inspirehep.net/literature/1353548), arXiv 1503.05762 (v2), DOI 10.1103/PhysRevD.91.114509
- **Provides:** f_Bc (NRQCD b) and the vector/pseudoscalar ratios for B, B_s and B_c, with the derived f_B*, f_Bs* and f_Bc*. Definitions ⟨0|A₀|H⟩ = f_H M_H and ⟨0|V_i|H*_j⟩ = f_H* M_H* δ_ij.
- **Values:** V: f_Bc = 0.434(15) GeV; f_B*/f_B = 0.941(26); f_Bs*/f_Bs = 0.953(23); f_Bc*/f_Bc = 0.988(27); f_B* = 0.175(6), f_Bs* = 0.213(7), f_Bc* = 0.422(13) GeV.
- **Where:** arXiv source, Eq. (fdef), Eq. (fbcval), Conclusions. File `sources/arxiv/1503.05762/hlvectors.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** alternative for f_B*/f_B and f_Bs*/f_Bs; only source for f_Bc*; cross-check for f_Bc.

##### Masses and decay constants of D*(s) and B*(s) mesons with Nf = 2+1+1 twisted mass fermions
- **Ref:** ETM Collab., Lubicz, V. et al., Phys.Rev.D 96 034524 (2017). texkey `Lubicz:2017asp`, INSPIRE [1610020](https://inspirehep.net/literature/1610020), arXiv 1707.04529 (v1), DOI 10.1103/PhysRevD.96.034524
- **Provides:** f_V/f_P and f_V for D*, D_s*, B* and B_s*, defined by ⟨0|V_μ|H*(p,λ)⟩ = f_H* M_H* ε_μ^λ.
- **Values:** V: f_D*/f_D = 1.078(36); f_Ds*/f_Ds = 1.087(20); f_B*/f_B = 0.958(22); f_Bs*/f_Bs = 0.974(10); f_D* = 223.5(8.7), f_Ds* = 268.8(6.5), f_B* = 186.4(7.1), f_Bs* = 223.1(5.6) MeV. The abstract values differ (open item 2).
- **Where:** arXiv source, Eqs. (fV), (fDstar), (fDstars), (fBstar), (fBstars), and the equations that follow them. File `sources/arxiv/1707.04529/fVPS.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** default for the heavy vector ratios.

##### Prediction of the D_s* width from a calculation of its radiative decay in full lattice QCD
- **Ref:** Donald, G.C. et al. (HPQCD), Phys.Rev.Lett. 112 212002 (2014). texkey `Donald:2013sra`, INSPIRE [1272692](https://inspirehep.net/literature/1272692), arXiv 1312.5264 (v1), DOI 10.1103/PhysRevLett.112.212002
- **Provides:** f_Ds* and f_Ds*/f_Ds (Nf = 2+1, HISQ). The matrix element is not written; the paper defers to its refs.
- **Values:** V: f_Ds*/f_Ds = 1.10(2); f_Ds* = 274(6) MeV.
- **Where:** arXiv source, Abstract and Results. File `sources/arxiv/1312.5264/ds-star.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** cross-check.

##### V_cs from D_s → φℓν semileptonic decay and full lattice QCD
- **Ref:** HPQCD Collab., Donald, G.C. et al., Phys.Rev.D 90 074506 (2014). texkey `Donald:2013pea`, INSPIRE [1266267](https://inspirehep.net/literature/1266267), arXiv 1311.6669 (v1), DOI 10.1103/PhysRevD.90.074506
- **Provides:** lattice f_φ and the formula Γ(φ→e⁺e⁻) = (4π/3) α² e_s² f_φ²/m_φ.
- **Values:** V: f_φ = 241(18) MeV (lattice); f_φ = 229(4) MeV from Γ = 1.27(4) keV.
- **Where:** arXiv source, section on the φ meson. File `sources/arxiv/1311.6669/dsphi.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** formula (f_V normalisation from e⁺e⁻); lattice cross-check for f_φ.

##### Charmed and φ meson decay constants from 2+1-flavor lattice QCD
- **Ref:** χQCD Collab., Chen, Ying et al., Chin.Phys.C 45 023109 (2021). texkey `Chen:2020qma`, INSPIRE [1811377](https://inspirehep.net/literature/1811377), arXiv 2008.05208 (v3), DOI 10.1088/1674-1137/abcd8f
- **Provides:** f_D*, f_Ds* and f_φ at the physical pion mass (one lattice spacing), defined by ⟨0|ψ̄₁γ_μψ₂|V⟩ = m_V f_V ε_μ. Also the Γ(φ→e⁺e⁻) formula.
- **Values:** V: f_D* = 234(6), f_Ds* = 274(7), f_φ = 241(9)(2) MeV; f_Ds*/f_Ds = 1.101(27)(22); f_φ^exp = 227(2) MeV.
- **Where:** arXiv source, Eq. (fv), Table (tab:final1), Eqs. (fphi), (rDs_hqs). File `sources/arxiv/2008.05208/decay_constants.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** cross-check.

##### Anatomy of the ρ resonance from lattice QCD at the physical point
- **Ref:** χQCD Collab., Sun, Wei et al., Chin.Phys.C 42 063102 (2018). texkey `Sun:2015enu`, INSPIRE [1382153](https://inspirehep.net/literature/1382153), arXiv 1507.02541 (v2), DOI 10.1088/1674-1137/42/6/063102
- **Provides:** f_ρ of the q q̄ component, and f_ρ^exp from τ and e⁺e⁻ (PDG 2016 inputs).
- **Values:** V: f_ρ± = 208.5 ± 5.5 ± 0.9 MeV (lattice); f_ρ^exp = 221.1 ± 1.6 MeV (τ), 221(1) MeV (e⁺e⁻).
- **Where:** arXiv source, Eqs. (rho_decay_constant), (prediction), and the text that follows. File `sources/arxiv/1507.02541/paper.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** cross-check; shows the τ extraction depends on the treatment of non-ρ ππ⁰.

##### Phenomenology of GeV-scale Heavy Neutral Leptons (vector-meson constants)
- **Ref:** Bondarenko, Kyrylo et al., JHEP 11 032 (2018). texkey `Bondarenko:2018ptm`, INSPIRE [1674321](https://inspirehep.net/literature/1674321), arXiv 1805.08567 (v3), DOI 10.1007/JHEP11(2018)032
- **Provides:** the definitions ⟨0|J^μ_UD|h_V⟩ = i g_h ε^μ with g_h = f_h m_h, and the neutral-current κ_h. Formulas for Γ(τ→νρ) and Γ(ρ→e⁺e⁻). The table of g_V.
- **Values:** V: g_ρ,τ = 0.162 GeV² (f_ρ,τ = 209 MeV), g_ρ,ee = 0.171 GeV² (221 MeV); g_ω = 0.153, g_φ = 0.234, g_D*+ = 0.535, g_Ds*+ = 0.650 GeV², all without errors.
- **Where:** arXiv source, App. Eqs. (vectorgh), (vectorgh0), section "Decay constant of ρ meson", Table (tab:g_meson). File `sources/arxiv/1805.08567/HNLatSHiP_appendices.tex`. The same file is used by the hnl area.
- **Data:** none (arXiv non-exclusive; journal CC-BY-4.0)
- **Use:** formula for f_V from τ and e⁺e⁻ and the g_V normalisation; numbers are cross-checks only.

##### An evaluation of |V_us| and precise tests of the Standard Model from world data on leptonic and semileptonic kaon decays
- **Ref:** FlaviaNet Working Group on Kaon Decays, Antonelli, M. et al., Eur.Phys.J.C 69 399 (2010). texkey `FlaviaNetWorkingGrouponKaonDecays:2010lot`, INSPIRE [855741](https://inspirehep.net/literature/855741), arXiv 1005.2323 (v2), DOI 10.1140/epjc/s10052-010-1406-3
- **Provides:** the K_ℓ3 rate formula with S_EW, the K→π matrix element and f₀, the Taylor and dispersive parametrisations, the world averages of the shape parameters, δ_EM^{Kℓ}, and the K_ℓ2/π_ℓ2 ratio with δ_EM.
- **Values:** V: S_EW = 1.0232(3); G(0) = 0.0398(44); −2m_π⁴G′(0)/Δ_Kπ = 4.16(56)×10⁻⁴; 2m_π²H′(0) = 5.79(97)×10⁻⁴; Λ₊ = (25.66 ± 0.41)×10⁻³, ln C = 0.2004 ± 0.0091, ρ = −0.33 (plus common 0.30×10⁻³ and 0.0040); λ′₊ = 25.02(1.12), λ″₊ = 1.57(48), λ₀ = 13.34(1.41) ×10⁻³; δ_EM(K_ℓ2/π_ℓ2) = −0.0070(18); δ_EM^{Kℓ} (%) 0.495(110), 0.050(125), 0.700(110), 0.008(125).
- **Where:** arXiv source, Eqs. (eq:Mkl3), (eq:element), (eq:f0def), (eq:Taylor), (eq:Dispf), (eq:Dispfp), (eq:Mkl2); Tables (tab:ffdis), (tab:Kl3ffdata), (tab:Kl3radcorr). File `sources/arxiv/1005.2323/flavia_vus.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** default K→π shape (dispersive averages) and K_ℓ3 master formula.

##### Dispersive representation and shape of the K_ℓ3 form factors: robustness
- **Ref:** Bernard, Veronique et al., Phys.Rev.D 80 034034 (2009). texkey `Bernard:2009zm`, INSPIRE [815062](https://inspirehep.net/literature/815062), arXiv 0903.1654 (v1), DOI 10.1103/PhysRevD.80.034034
- **Provides:** the dispersive forms of f̄₀ and f̄₊, the kinematics (t₀ = (m_K − m_π)², Δ_Kπ; the numerics use m_K+ and m_π⁰), and the polynomial approximations G_P and H_P. The I_K polynomial table was seen but not collected.
- **Values:** V: d = 0.0398(44), D = 0.0209(21), k = 0.0045(4); H₁ = 1.92(+0.63,−0.32)×10⁻³; H₂ = 2.63(+0.28,−0.15)×10⁻⁴.
- **Where:** arXiv source, Eqs. (hadronic element), (defffactor), (defnffactor), (Dispf), (Dispfp), Fig. 1 caption, App. A, Tables (table:ddk), (table:h1h2). File `sources/arxiv/0903.1654/papier3ff31.tex`. The file is not valid UTF-8; the quotes avoid the bad bytes.
- **Data:** none (arXiv non-exclusive)
- **Use:** formula; defines the dispersive parametrisation and its G, H inputs.

##### Experimental determination of V_us from kaon decays
- **Ref:** Moulson, Matthew, PoS CKM2016 033 (2017). texkey `Moulson:2017ive`, INSPIRE [1591531](https://inspirehep.net/literature/1591531), arXiv 1704.04104 (v1), DOI 10.22323/1.291.0033
- **Provides:** the dispersive averages updated with preliminary NA48/2, and the ETM lattice shape.
- **Values:** V: Λ₊ = (25.75 ± 0.36)×10⁻³, ln C = 0.1985(70), ρ = −0.202; ETM Λ₊ = (24.22 ± 1.16)×10⁻³, ln C = 0.1998(138), ρ = +0.376.
- **Where:** arXiv source, Sec. 2. File `sources/arxiv/1704.04104/CKM16_proc.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** alternative K→π shape.

##### Measurement of the form factors of charged kaon semileptonic decays
- **Ref:** NA48/2 Collab., Batley, John Richard et al., JHEP 10 150 (2018). texkey `NA482:2018rgv`, INSPIRE [1691824](https://inspirehep.net/literature/1691824), arXiv 1808.09041 (v1), DOI 10.1007/JHEP10(2018)150
- **Provides:** the final K±_ℓ3 Taylor, pole and dispersive fits, the parametrisation table, and the G(t), H(t) polynomials with x = t/(m_K − m_π⁰)².
- **Values:** V: Λ₊ = (24.99 ± 0.65)×10⁻³, ln C = (183.65 ± 15.43)×10⁻³, ρ = 0.354 (joint Ke3+Kμ3).
- **Where:** arXiv source, Table (parameterizations), Eq. (eq:gh), Table (tab:jointfit). Files `sources/arxiv/1808.09041/introduction.tex`, `jointfit.tex`.
- **Data:** HEPData not checked (CC BY 4.0 on arXiv)
- **Use:** alternative / cross-check for the shape.

##### B_s → D_s ℓν form factors for the full q² range from lattice QCD with non-perturbatively normalized currents
- **Ref:** McLean, E. et al. (HPQCD), Phys.Rev.D 101 074513 (2020). texkey `McLean:2019qcx`, INSPIRE [1737717](https://inspirehep.net/literature/1737717), arXiv 1906.00701 (v2), DOI 10.1103/PhysRevD.101.074513
- **Provides:** the B_s→D_s matrix element, the constraint f₊(0) = f₀(0), the BCL form with the poles, t₊ and t₀ = 0, and the coefficients with their covariance.
- **Values:** V: a₀⁰ = a₀⁺ = 0.66574, a₁⁰ = −0.25944, a₂⁰ = −0.10636, a₁⁺ = −3.23599, a₂⁺ = −0.07478; covariance (6×6, upper triangle); f₊(0) = 0.666(12), f₊(q²_max) = 1.209(42), f₀(q²_max) = 0.917(15); M_Bc0 = 6.704, M_Bc* = 6.329, M_Bs = 5.3669, M_Ds = 1.9683 GeV.
- **Where:** arXiv source, Eqs. (vectorcurrent), (q20constraint), App. A Eq. (BCLappendix), Table VIII (tab:coeffs). File `sources/arxiv/1906.00701/paper.tex`.
- **Data:** none (arXiv non-exclusive); FLAG 2024 Tab. 46 reproduces it.
- **Use:** default B_s→D_s, with FLAG's correlations.

##### B→P and B→V form factors from B-meson light-cone sum rules beyond leading twist
- **Ref:** Gubernari, Nico et al., JHEP 01 150 (2019). texkey `Gubernari:2018wyi`, INSPIRE [1701628](https://inspirehep.net/literature/1701628), arXiv 1811.00983 (v2), DOI 10.1007/JHEP01(2019)150
- **Provides:** the B→V form factors (V, A₀, A₁, A₂/A₁₂, T₁, T₂, T₃/T₂₃; ε₀₁₂₃ = +1), the BSZ parametrisation with t± and t₀, the resonance masses, and the ancillary JSON fits.
- **Values:** V: B_c poles 6.275 (0⁻), 6.330 (1⁻), 6.767 (1⁺), 6.420 (0⁺) GeV; R₀ = 1.117 ± 0.061, R₁ = 1.151 ± 0.114, R₂ = 0.856 ± 0.076 at q² = 0. Spot values from the files: A0.a₀ = 0.6759274184148141 ± 0.0808876366190005 (LCSR+lattice), A1.a₀ = 0.599986664237791 (LCSR). U: the m_B and m_D* used for t±.
- **Where:** arXiv source, Eqs. (BtoV:vector)–(BtoV:tensor5), (BSZ-param), Table (tab:resonances). Files `sources/arxiv/1811.00983/draft.tex`; `anc/BDstar_LCSR-Lattice.json` (sha256 4f9591c1f2273848d5d2add996b600e91d4c541088ddcb95f71f884329d418d8); `anc/BDstar_LCSR.json` (sha256 a2e611ebef2070f3a839c62c2174acedf5d333f6aa27a09d957198a52f71fd1e). Neither JSON file has header lines. The keys are `central` and `uncertainty` → {form factor: {a_i}}, and `correlation` → {"<F1><F2>": {"<a_i><a_j>": ρ}}.
- **Data:** arXiv ancillary (non-exclusive); also in flavio and EOS.
- **Use:** default B→D* (BSZ, LCSR+lattice).

##### Precise measurement of the form factors in D⁰→K*(892)⁻ℓ⁺ν and observation of D⁰→K₂*(1430)⁻ℓ⁺ν
- **Ref:** BESIII Collab., Ablikim, Medina et al., Phys.Rev.D 114 L071101 (2026). texkey `BESIII:2026txt`, INSPIRE [3125677](https://inspirehep.net/literature/3125677), arXiv 2603.04136 (v1), DOI 10.1103/9mzg-5jvr
- **Provides:** r_V, r₂ and A₁(0) for D→K*.
- **Values:** V: r_V = 1.444 ± 0.026 ± 0.010 (Table I: ± 0.011); r₂ = 0.752 ± 0.020 ± 0.004; ρ(r_V, r₂) = −0.17; A₁(0) = 0.618 ± 0.002 ± 0.004 (τ_D0 = 410.3 fs, |V_cs| = 0.97435). U: the pole masses of the q² dependence (supplement).
- **Where:** arXiv source, Abstract, Table I, Summary, the comparison figure caption. File `sources/arxiv/2603.04136/Draft.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** default D→K*.

##### Semileptonic decays of D→ρℓν and D(s)→K*ℓν from light-cone sum rules
- **Ref:** Lin, Wang et al., Phys.Rev.D 111 113005 (2025). texkey `Lin:2025cmn`, INSPIRE [2917782](https://inspirehep.net/literature/2917782), arXiv 2505.01329 (v2), DOI 10.1103/jp8y-j9g8
- **Provides:** the D→V definitions and z-series coefficients (BSZ-type form, three terms) for D→K*, D_s→K* and D→ρ. Also a compilation of r_V and r₂.
- **Values:** V: D→K* coefficients (a₁, a₂, a₃): V 0.89, −3.57, 29.9; A₀ 0.58, −2.05, −4.01; A₁ 0.50, 0.61, −22.1; A₂ 0.34, −1.45, 4.14. Poles (c→s): 1.97, 2.12, 2.46, 2.46 GeV. r_V = 1.78 ± 0.13, r₂ = 0.68 (+0.11, −0.09). Quenched lattice (Abada 2002) r_V = 1.47 (+0.14, −0.13), r₂ = 0.60 ± 0.07.
- **Where:** arXiv source, Eq. (FFs-def1), Tables (tab:ff-ratios), (tab:mDVR). File `sources/arxiv/2505.01329/Ds2Vlnu.tex`.
- **Data:** none (CC BY 4.0)
- **Use:** theory alternative for D→K*; has no coefficient errors.

##### Heavy to light vector meson semileptonic decays
- **Ref:** Abada, A. et al., Nucl.Phys.B Proc.Suppl. 119 625 (2003). texkey `Abada:2002ie`, INSPIRE [594847](https://inspirehep.net/literature/594847), arXiv hep-lat/0209116 (v1, not downloaded), DOI —
- **Provides:** quenched lattice D→K* (proceedings).
- **Values:** U (the ratios are read through Lin 2025).
- **Use:** shows that no unquenched lattice D→K* exists.

##### Large m_W, m_Z behaviour of the O(α) corrections to semileptonic processes mediated by W
- **Ref:** Sirlin, A., Nucl.Phys.B 196 83 (1982). texkey `Sirlin:1981ie`, INSPIRE [166593](https://inspirehep.net/literature/166593), arXiv —, DOI 10.1016/0550-3213(82)90303-0
- **Provides:** the universal short-distance log of S_EW.
- **Values:** U (no arXiv source; formula read as restated in Cirigliano et al. 2012).
- **Use:** origin of S_EW; cite together with the review.

##### Radiative corrections to π_ℓ2 decays
- **Ref:** Marciano, William J. and Sirlin, A., Phys.Rev.Lett. 71 3629 (1993). texkey `Marciano:1993sh`, INSPIRE [359732](https://inspirehep.net/literature/359732), arXiv —, DOI 10.1103/PhysRevLett.71.3629
- **Provides:** the π_ℓ2 radiative corrections (C_π, F(x), leading-log resummation).
- **Values:** U (no arXiv source). Its R_e/μ^(π) = 1.2352(5)×10⁻⁴ is read as quoted by Cirigliano–Rosell (JHEP).
- **Use:** origin of the P_ℓ2 parametrisation.

##### Precise determination of |V_us| from lattice calculations of pseudoscalar decay constants
- **Ref:** Marciano, William J., Phys.Rev.Lett. 93 231803 (2004). texkey `Marciano:2004uf`, INSPIRE [645325](https://inspirehep.net/literature/645325), arXiv hep-ph/0402299 (v1), DOI 10.1103/PhysRevLett.93.231803
- **Provides:** Γ(P→μν(γ)) with [1 + (α/π)C_P] (f_π ≈ 130 MeV), the +2.4% universal short-distance correction, C_π − C_K and the K_μ2/π_μ2 radiative factor.
- **Values:** V: +2.4%; C_π − C_K = 3.0 ± 1.5; factor 0.9930(35).
- **Where:** arXiv source, Eqs. (9), (10), (12), (13). File `sources/arxiv/hep-ph/0402299/precise.tex`.
- **Data:** none (arXiv licence assumed-1991-2003)
- **Use:** alternative for δ_EM in K_ℓ2/π_ℓ2.

##### Two-loop effective theory analysis of π(K)→eν̄_e[γ] branching ratios
- **Ref:** Cirigliano, Vincenzo and Rosell, Ignasi, Phys.Rev.Lett. 99 231801 (2007). texkey `Cirigliano:2007xi`, INSPIRE [756516](https://inspirehep.net/literature/756516), arXiv 0707.3439 (v1), DOI 10.1103/PhysRevLett.99.231801
- **Provides:** R_e/μ for π and K to O(e²p⁴), and the parametrisation R = R⁽⁰⁾[1 + Δ…].
- **Values:** V: R_e/μ^(π) = (1.2352 ± 0.0001)×10⁻⁴; R_e/μ^(K) = (2.477 ± 0.001)×10⁻⁵.
- **Where:** arXiv source, Abstract and Eq. (eq:R0). File `sources/arxiv/0707.3439/letter.tex`.
- **Data:** none (arXiv licence assumed-1991-2003)
- **Use:** default R_e/μ.

##### π/K→eν̄_e branching ratios to O(e²p⁴) in chiral perturbation theory
- **Ref:** Cirigliano, Vincenzo and Rosell, Ignasi, JHEP 10 005 (2007). texkey `Cirigliano:2007ga`, INSPIRE [756946](https://inspirehep.net/literature/756946), arXiv 0707.4464 (v1), DOI 10.1088/1126-6708/2007/10/005
- **Provides:** Γ⁽⁰⁾(π→ℓν) with F_π²/(4π) (F_π ≈ 92 MeV), and the earlier R_e/μ predictions.
- **Values:** V: Marciano–Sirlin R_e/μ^(π) = 1.2352(5)×10⁻⁴; Finkemeier R^(π) = 1.2354(2)×10⁻⁴, R^(K) = 2.472(1)×10⁻⁵.
- **Where:** arXiv source, Sec. 1, Eq. (gamma0). File `sources/arxiv/0707.4464/paper.tex`.
- **Data:** none (arXiv licence assumed-1991-2003)
- **Use:** companion; normalisation of F_π.

##### Kaon decays in the Standard Model
- **Ref:** Cirigliano, Vincenzo et al., Rev.Mod.Phys. 84 399 (2012). texkey `Cirigliano:2011ny`, INSPIRE [921514](https://inspirehep.net/literature/921514), arXiv 1107.6001 (v3), DOI 10.1103/RevModPhys.84.399
- **Provides:** S_EW = 1 + (2α/π)(1 − α_s/4π) ln(M_Z/M_ρ) = 1.0223 ± 0.0005, and the inclusive P_ℓ2 rate with F(m_ℓ/M_P) and c_i^(P).
- **Values:** V: S_EW = 1.0223 ± 0.0005.
- **Where:** arXiv source, Eqs. (SEW), (GPl2full), (GPL20). File `sources/arxiv/1107.6001/kaons_archive_v4.tex`.
- **Data:** none (arXiv non-exclusive)
- **Use:** formula for S_EW and P_ℓ2 radiative corrections.

### 7.4 Heavy-neutral-lepton production and decay rates

Collected 2026-11-13. The formulas were read from the arXiv TeX sources: 1805.08567v3, 0705.1729v2 and 2007.03701v5. These are saved under `sources/arxiv/<id>/`. Equation, table and section numbers were read from the arXiv PDFs of the same versions. Every formula in `hnl.json` is a verbatim TeX quote with its locator and the file's SHA-256. BibTeX is in `hnl.bib`, fetched from INSPIRE.

**Defaults and why.**
- **Rate formulas.** Implement Bondarenko, Boyarsky, Gorbunov and Ruchayskiy (BBGR 2018), for these reasons:
  - It is the most recent complete set and keeps all final-state masses.
  - Production is given in integrated form in the f₊/f₀ and g, f, a± bases (Eqs. (A.11), (A.17)–(A.32)), with an explicit map to V, A₀, A₁, A₂ (Eqs. (C.24)–(C.27)).
  - Two later rederivations agree with it: Coloma et al. 2021 for all channels except ω and φ, and GS 2007 for P → ℓN, N → Pℓ, N → P⁰ν (formula) and the leptonic three-body widths.
  - GS 2007 gives production only as dBr/dE_N, and Eq. (B2) has visible typos. Its vector-meson widths are a factor 2 high according to Coloma et al. Its erratum could not be read.
- **Channels:**
  - P → ℓN: Eq. (A.11).
  - P → P′ℓN: Eqs. (A.17)–(A.22), with C_K = 1/√2 for π⁰.
  - P → V′ℓN: Eqs. (A.23)–(A.32), with C_K = 1/√2 for ρ⁰.
  - N → ℓP: Eq. (3.6).
  - N → νP⁰: Eq. (3.7).
  - N → ℓV: Eq. (3.8).
  - N → νV⁰: Eq. (3.9). Do not use Eq. (B.37), which has the g_ρ typo.
  - N → ℓUD̄ and N → ℓℓ′ν: Eq. (3.1) with the full I(x_u, x_d, x_l) of Eq. (3.2), not the GS max-mass approximation.
  - N → νff̄: Eq. (3.4) with Table 3.
  - N → 3ν: Eq. (3.5).
- **Neutral-vector couplings (exception).** Do not ship BBGR's κ_ω and κ_φ (Table 9) until they are settled. Coloma et al. find −2s_w²/3 for ω and −√2(1/2 − 2s_w²/3) for φ. That changes Γ(N → ων) by about 4 and Γ(N → φν) by about 2 (computed here, not quoted). Settled in item 1 of the decisions at the head of area 7: the factors are derived from the quark content. κ_ρ⁰ = 1 − 2s_w² is common to both papers.
- **Inclusive region.** Use the quark-level widths (Eqs. (3.1), (3.4), with N_W = N_c|V_ij|², N_Z = N_c) times 1 + Δ_QCD from Eqs. (3.10)–(3.11), evaluated at α_s(M_N), for both CC and NC. BBGR give no sharp switch mass:
  - single-meson channels are enough below 1 GeV;
  - they saturate the hadronic width until about 1.5 GeV;
  - multimeson states dominate above about 2 GeV.

  Coloma et al. and arXiv:2405.07330 switch at 1.0 GeV. The tool must state its switch mass.
- **Inputs.** Take decay constants, form factors and CKM elements from the collection's own records (FLAG 2024, PDG 2026, BSZ). BBGR Tables 7–14 and the GS constants are cross-checks only, because they date from 2007–2017.
- **Majorana.** Both papers give widths without charge-conjugated modes and multiply by 2 for a Majorana N. Branching ratios are unchanged. Each tool output states its convention.

#### References

##### Phenomenology of GeV-scale Heavy Neutral Leptons
- **Ref:** Bondarenko, Kyrylo et al., JHEP 11 (2018) 032. texkey `Bondarenko:2018ptm`, INSPIRE [1674321](https://inspirehep.net/literature/1674321), arXiv 1805.08567v3, DOI 10.1007/JHEP11(2018)032.
- **Provides:**
  - Lagrangian and currents (Eqs. (1.3)–(1.4), (A.2)–(A.7)).
  - Production: P → ℓN (A.11); P → P′ℓN (A.17)–(A.22); P → V′ℓN (A.23)–(A.32); τ → N + X (2.6)–(2.9).
  - Decays: Eqs. (3.1)–(3.9), N → ππ via F_π (B.42)–(B.43), QCD correction (3.10)–(3.11).
  - Definitions: f_h (A.10), neutral f_h (B.32), g_h (B.34), κ_h (B.36), form factors (A.13)–(A.16), (C.24)–(C.30), BCL (C.16)–(C.19), η/η′ mixing (C.8)–(C.12), f_ηc (C.13), g_ρ (C.14)–(C.15).
  - Tables 3 and 7–14.
- **Where:** `HNLatSHiP_{intro,production,decay,appendices,summary}.tex`.
- **Values:** 81 entries, all V: 48 formula and convention entries, plus 33 cross-check numbers and tables (Tables 7–14, Eqs. (C.10)–(C.12)).
- **Data:** none (formulas). The arXiv licence is arxiv.org/licenses/nonexclusive-distrib/1.0/. The journal version is CC-BY-4.0 (Springer), according to INSPIRE.
- **Errata:** none on INSPIRE. The v3 comment is "journal version". The v2→v3 TeX diff shows fixes to Eq. (2.7) (sign of y_h² term) and Eq. (3.9) (g_ρ → g_h). Eq. (B.37) keeps the typo.
- **Use:** default for the rate formulas, except κ_ω and κ_φ (open). The constants and form-factor tables are cross-checks only.

##### How to find neutral leptons of the νMSM?
- **Ref:** Gorbunov, Dmitry and Shaposhnikov, Mikhail, JHEP 10 (2007) 015; Erratum JHEP 11 (2013) 101. texkey `Gorbunov:2007ak`, INSPIRE [750433](https://inspirehep.net/literature/750433), arXiv 0705.1729v2, DOI 10.1088/1126-6708/2007/10/015.
- **Provides:**
  - App. A (unnumbered): two-body and three-body HNL decay widths, f_η = 1.2 f_π, f_η′ = −0.45 f_π, g_ρ = 0.102 GeV², and an f_H table.
  - App. B: dBr/dE_N for H → ℓN (B1), H → H′ℓN (B2) and H → VℓN (B3), and τ → N + X.
- **Where:** `rev-lepton_1.tex`.
- **Values:** 24 entries V (14 formula and convention entries, 10 cross-check numbers). 1 entry U: the erratum content, which was not read because it is not on arXiv and Springer blocked access.
- **Data:** none. The arXiv licence is arxiv.org/licenses/assumed-1991-2003/.
- **Use:** cross-check only.
- **Comparison with BBGR, formula by formula:**
  - **Agrees:**
    - P → ℓN: algebraically identical.
    - N → Pℓ.
    - N → P⁰ν: same 1/(32π) formula, but different f_η and f_η′.
    - N → νℓℓ: same C₁–C₄.
    - N → 3ν: summed over flavours.
  - **Differs:**
    - N → ρ⁺ℓ and τ → ρN: prefactor 1/(8π) against 1/(16π), and g_ρ 0.102 against 0.162 GeV².
    - N → ρ⁰ν: 1/(16π) with no κ, against κ²/(32π).
    - N → ℓℓ′ν: GS keeps only the heavier lepton mass.
  - **Not checked algebraically:** P → P′ℓN and P → V′ℓN.

##### GeV-scale neutrinos: interactions with mesons and DUNE sensitivity
- **Ref:** Coloma, Pilar et al., Eur. Phys. J. C 81 (2021) 78. texkey `Coloma:2020lgy`, INSPIRE [1805773](https://inspirehep.net/literature/1805773), arXiv 2007.03701v5, DOI 10.1140/epjc/s10052-021-08861-y.
- **Provides:**
  - Γ(N → Vν) (5.5) and g_V for ρ⁰, ω, φ (Table 4).
  - Γ(N → Pν) (5.1).
  - f_V from V → e⁺e⁻ (C.1)–(C.4), and the Table 1 constants.
  - Sec. 5.4, which lists the discrepancies with BBGR (ω, φ) and with GS (factor 2 in vector rates, f_η and f_η′).
- **Where:** `CFMGLHGP.tex`. FeynRules models are in the arXiv ancillary files, which were not saved.
- **Values:** 11 entries, all V (5 formula and convention entries, 6 cross-check numbers).
- **Data:** FeynRules models (ancillary). The arXiv licence is arxiv.org/licenses/nonexclusive-distrib/1.0/.
- **Use:** alternative and cross-check. It is the candidate source for the ω and φ neutral-current couplings, pending an independent derivation.

#### Open items (hnl)

- **GS erratum (JHEP 11 (2013) 101) not read.** Read it before any GS cross-check is relied on.
- **κ_ω and κ_φ disagree.** BBGR Table 9 and Coloma et al. Table 4 differ. The normalisation of BBGR's g_ω (from Atre et al.) and g_φ (from Ebert et al.) relative to Eq. (B.36) is not stated. An independent derivation is needed.
- **f_η and f_η′ differ by large factors between GS and BBGR.** Γ changes by ×3.6 for η and ×0.38 for η′. Derive them from the η–η′ mixing source rather than copying either paper.
- **Vector rates in GS are about a factor 2 high** relative to BBGR and Coloma. BBGR's statement that its τ results "fully agree" with GS is not true for τ → ρN.
- **P → P′ℓN and P → V′ℓN not cross-checked algebraically against GS** (GS Eq. (B2) has typos). Validate them in the tool tests: the SM limit, and the B → Dℓν and K → πℓν spectra.
- **Minor BBGR inconsistencies:**
  - f_h flavour ordering, (A.10) against (A.3).
  - The Table 10 caption mislabels K → π parameters as D → π, D → K.
  - M_P against M_V in (C.29).
  - f₀^{Dsη} = f₊^{Dsη} is assumed.
  - C_K must not be double-counted.
- **Switch mass and accuracy of Δ_QCD.** BBGR give no exact switch mass from single-meson to inclusive widths, and no accuracy for Δ_QCD beyond "smaller than 30%".
- **The GS f_H table lists B_s with V_us.** This looks like an error.
