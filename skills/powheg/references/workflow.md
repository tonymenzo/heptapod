# The workflow, tool by tool

1. **PowhegBoxFromInputTool** runs a POWHEG-BOX-V2 process from a
   `powheg.input` template through the four parallel stages over `n_seeds`
   concurrent `pwhg_main` processes. It returns the LHE files, the combined
   NLO cross section and the negative-weight fraction.
2. **InspectLHETool** (`lhe_paths=["…/pwgevents-*.lhe"]`,
   `pythia_card=<shower card>`) reads the LHE files in place. It reports the
   echoed `powheg.input`, the weight normalisation and each resonance's mass
   median and IQR, which estimate m0 and Γ. It warns when Pythia would use a
   different mass: Pythia's default `6:m0 = 173` against POWHEG's
   `qmass 172.5` is the usual case.
3. **ValidatePythiaRunCardTool** on the shower card checks the POWHEG
   matching settings ([matching-card.md](matching-card.md)).
4. **PythiaCPPFromRunCardTool** showers all the files at once:
   `lhe_paths=["…/pwgevents-*.lhe"]` with a card that sets
   `POWHEG:veto = 1`.
   - One worker process per file, `n_jobs` at a time, each with its own seed.
   - `chunk_size` is shared by the workers. With `store="full"` a batched
     event costs about 2 MB, so on a laptop pass `chunk_size=1600` (100 each).
   - Its C++ driver attaches `Pythia8Plugins/PowhegHooks.h`. The summed veto
     counts come back as `powheg_hooks` ([veto-counts.md](veto-counts.md)).
   - With `rivet_analyses` and `store="full"`, each job histograms while it
     showers. The jobs are then merged as equivalent runs (`rivet-merge -e`)
     into one YODA.
5. **RivetPlotTool** draws the merged YODA against another sample. For an
   `MC_` analysis there is no data, so `ratio_reference` (default: the first
   label) is the ratio denominator. `normalize="area"` compares shapes when
   the cross sections differ (NLO against LO); see
   [comparison.md](comparison.md).
