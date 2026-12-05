# Data availability and licences

Checked 2026-11-11. HEPData was queried at `hepdata.net/record/ins<recid>` for all 104 INSPIRE recids: 16 have records and 87 return 404. Kim–Tsai 1973 was added later and not checked; it is a theory paper. arXiv abstract pages were checked for ancillary files and licence. Code repositories were checked through the GitHub and GitLab APIs.

A note on licences: numerical results are facts, and citing and re-deriving them needs attribution, not a licence. The licence matters when a **file** (table, JSON, code) is redistributed verbatim inside the bundle. In the tables below, "ship" means the file can be vendored with attribution, and "transcribe" means the numbers must be typed in from the paper with a citation to the table or equation.

## A. Machine-readable and shippable

| Source | What | Location | Licence |
|---|---|---|---|
| PDG 2026 | All BRs, widths, TFF slope averages, radii and λ in the LITERATURE.md table, plus per-measurement listings with INSPIRE ids | `https://pdgapi.lbl.gov/summaries/<pdgid>` and `/listings/<pdgid>` (edition 2026; also the `pdg` Python package) | CC BY 4.0 (stated by `/info`) |
| HEPData: NA62 2017 (π0 slope) | Data/MC counts versus x | 10.17182/hepdata.77001.v1 | CC0* |
| HEPData: A2 2017 (π0 Dalitz) | Differential π0→e+e−γ | 10.17182/hepdata.175450.v1 | CC0* |
| HEPData: A2 2017 (η, ω Dalitz) | Differential η→e+e−γ, ω→π0e+e− | 10.17182/hepdata.175401.v1 | CC0* |
| HEPData: NA60 2016 | Differential η→μμγ, ω→μμπ0 | 10.17182/hepdata.175354.v1 | CC0* |
| HEPData: BESIII 2015 | η′→γe+e− \|F\|² in 8 bins | 10.17182/hepdata.73672.v1 | CC0* |
| HEPData: BESIII 2024 | Binned Mee spectra, η and η′→γe+e− | 10.17182/hepdata.157334.v1 | CC0* |
| HEPData: KLOE-2 2016 | \|F_φπ0(q²)\| | 10.17182/hepdata.77046.v1 | CC0* |
| HEPData: CELLO 1991 | Spacelike π0, η, η′ TFF and pole fit | 10.17182/hepdata.45172.v1 | CC0* |
| HEPData: CLEO 1998 | Spacelike TFFs (10 tables) | 10.17182/hepdata.47203.v1 | CC0* |
| HEPData: BaBar 2009 / Belle 2012 / BaBar 2011 | Spacelike π0 / π0 / η, η′ cross sections | 174364.v1 / 174764.v1 / 174569.v1 | CC0* |
| HEPData: Farzanpay 1992 | π0 slope | 10.17182/hepdata.29240.v1 | CC0* |
| HEPData: BaBar 2012 ππ | Bare σ(ππ(γ)), 337 bins, systematics and 337×337 statistical covariance | 10.17182/hepdata.115140.v2 | CC0* |
| HEPData: KLOE 2018 combination | σ(ππ) and covariance | 10.17182/hepdata.175710.v1 | CC0* |
| HEPData: CMD-3 2024 | Pion form factor (3 tables) | 10.17182/hepdata.177253.v1 | CC0* |
| arXiv anc: HPQCD 2022 B→K, D→K (2207.12468) | `BtoKandDtoKformfacs.txt`, `make_BK_DK_ffs.py` | arXiv ancillary | CC BY 4.0 (paper licence) |
| arXiv anc: CMD-3 2024 (2302.08834) | `fpi_CMD3.dat`, `radcor_ffcmd3.dat` | arXiv ancillary | CC BY 4.0 |
| flavio | BSZ 2016, GKvD 2019 and GRvDV 2023 parameter files plus FF code | github.com/flav-io/flavio, `flavio/physics/data/arXiv-*` | MIT (code). The data files are copies of arXiv ancillaries (see B) |
| DirectDM | DM operator matching to the nucleon EFT | github.com/DirectDM/directdm-py | MIT |
| BdNMC | Meson-decay and proton-brems DM production (FKM form factor) | github.com/pgdeniverville/BdNMC | MIT |

\* CC0 is what I understand to be HEPData's default data licence. The record JSON carries no licence field and I could not confirm it from a fetched page, so check it before release.

## B. Machine-readable, but the licence restricts verbatim redistribution

| Source | Files | Licence | Recommendation |
|---|---|---|---|
| Hoferichter et al. 2018 π0 TFF (1808.04823) | `TFF_full_band_ind_half.dat`, `readme.txt` | arXiv non-exclusive distribution licence (the JHEP article itself is CC BY via SCOAP3) | Default π0 TFF. Ask the authors for permission to vendor, or download at install time with a checksum |
| Gérardin et al. 2019 lattice π0 TFF (1903.09471) | `TFF.dat` | arXiv non-exclusive | Fetch at runtime; cross-check only |
| BSZ 2016 (1503.05534) | 8 JSON files, Mathematica files | arXiv non-exclusive (also redistributed in MIT-licensed flavio) | Prefer reading through flavio, or fetch |
| GKvD 2019 (1811.00983) | 11 JSON files | arXiv non-exclusive | Same as BSZ |
| GRvDV 2023 (2305.06301) | `GRvDV-parameters-N2.yaml`, `BSZ-parameters-N2.yaml` | arXiv non-exclusive | Same as BSZ |
| EOS (2111.15428 and the code) | Notebooks; FF parameter files in the repository | GPL-2.0 | Cross-check only, unless the bundle accepts GPL |
| DarkCast (philten/darkcast, darkcast/releases) | VMD fits `darkcast/data/rf.*.dat`, code | **GPL-2.0** | Already used by HEPTAPOD hadrons. Confirm that the HEPTAPOD licence is compatible, or keep DarkCast as an external dependency |
| DeLiVeR (preimitz/DeLiVeR) | Code and models | **No licence file**, so all rights are reserved by default | Cross-check only |
| Ye et al. 2018 supplement | z-expansion coefficients and uncertainty-band parametrisations | PLB supplementary material (terms not checked) | Transcribe the coefficients (they are short), or confirm the terms |
| Bernauer et al. 2014 supplement | Cross sections and FF fits | APS supplemental material (terms not checked) | Transcribe what is needed; cross-check only |

## C. Must be transcribed from tables or text (no machine-readable source found)

| Quantity | Source and location | Status |
|---|---|---|
| Kroll–Wada kernel | Kroll–Wada 1955; Landsberg 1985 | Standard formula; equation numbers not checked |
| Br(π0→γV) formula | Batell–Pospelov–Ritz 2009, section on π0 decays | Verified from arXiv source |
| η, ω, η′ slopes (single numbers) | Abstracts and PDG 2026 (machine-readable through the PDG API) | Verified |
| Rational-approximant slopes and curvatures | Masjuan 2012; Escribano et al. 2014, 2015; Masjuan–Sanchez-Puertas 2017 | Not read (`U:`) |
| η′ dispersive slope | Holz et al. 2022 (abstract: b = 1.455(24) GeV^-2) | Verified; full TFF not machine-readable |
| Kelly 2004 parameters | Kelly 2004, parameter table | Not read (`U:`) |
| FKM eVMD nucleon FF | FKM 2010: masses, widths, c^p, c^n and couplings in the text | Verified from arXiv source |
| Timelike F1^p and scalar FF coefficients | Foroughi-Abari–Ritz 2022, Sec. "Time-like and off-shell form factors" | Verified from arXiv source |
| Borah 2020 z-expansion with covariance | Paper tables | Not read |
| Lin–Hammer–Meißner dispersive FFs | Paper | No files found |
| Tsai / Kim–Tsai / BEST G2 | BEST 2009 Appendix A | Verified from arXiv source |
| Helm parameters | Lewin–Smith 1996 | Not read (`U:`) |
| Fermi / FB / SOG charge densities | de Vries et al. 1987, Tables I–V | Not read; large tables, so consider scripted OCR with spot checks |
| rms charge radii | Angeli–Marinova 2013 | Not read; IAEA may host a machine-readable version (not checked) |
| FLAG 2024: f+(0), D→π/K f+(0), nucleon charges, sigma terms | FLAG PDFs: Eqs. 72, 137–138, 422–427, 434–447 | Verified (values in LITERATURE.md) |
| FLAG 2024: B→π (Table 38), B→K (Table 43) z coefficients and correlations | FLAG HQB PDF | Located, not transcribed. FLAG asks that the original papers be cited too |
| σ_πN, f_N, r_A | Hoferichter 2015, 2017; Meyer 2016; MINERvA 2023 abstracts | Verified |
| CHS 2019 pion-FF fit parameters | Paper tables | Not read |
| Stamen 2022 kaon-FF fit parameters | Paper | Radii verified; parameters not read |

## D. Gaps

- **K_l3 form-factor slopes.** The q² dependence of K→π (experimental λ+, λ0 or dispersive) is not in this collection.
- **η/η′ dispersive TFFs.** No machine-readable dispersive TFF was found. The full journal paper behind PoS CD2024 036 was not identified.
- **Timelike proton FF.** No machine-readable timelike proton FF exists below the N N̄ threshold. The FKM eVMD model is the community default, and its uncertainty is not data-driven.
- **BESIII 2025 η TFF.** No HEPData record yet.
