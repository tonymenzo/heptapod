# POWHEG + Pythia pitfalls

Each entry: symptom, cause, fix. The quiet ones come first.

| # | Symptom | File |
|---|---|---|
| P1 | none; jets too hard | [POWHEG card showered without PowhegHooks](pitfalls/P1-no-hooks.md) |
| P2 | veto counts print 0 | [counters reset every event](pitfalls/P2-veto-counters.md) |
| P3 | `wrong number of final state particles`, or nothing | [nFinal and decays in the LHE](pitfalls/P3-nfinal.md) |
| P4 | `no matching constructor ... AnalysisHandler` | [Pythia8Rivet.h with Rivet 4](pitfalls/P4-rivet4.md) |
| P5 | none; included settings missing (8.312) | [capitalized `Include` is ignored](pitfalls/P5-include.md) |
| P6 | merged σ is n_seeds times too large | [rivet-merge without -e](pitfalls/P6-merge-xsec.md) |

Build failures (`library 'System' not found`, undefined `std::__1::`
symbols) are in [build.md](build.md#macos-link-fixes).
