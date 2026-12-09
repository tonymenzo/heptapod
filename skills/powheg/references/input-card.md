# The powheg.input template

[hvq_ttbar_lhc.input](hvq_ttbar_lhc.input) is a validated hvq card: 13.6 TeV,
NNPDF3.1 (`lhans1/2 303600`), mt = 172.5, `hdamp 237.875`, inclusive
spin-correlated decays (`topdecaymode 22222`), `withnegweights 1`.

PowhegBoxFromInputTool owns `manyseeds`, `parallelstage`, `xgriditeration`
and `numevts`. Set the physics; leave the stage keys alone.

- The PDF set must be on `LHAPDF_DATA_PATH` (pass `lhapdf_data_path`). A
  missing set stops stage 1.
- `powheginput WARNING: unused variable tdec/...` in stages 1–3 is normal. The
  decay parameters are read in stage 4, where the log prints
  `keyword tdec/wmass set to ...`.
- `withnegweights 1` keeps negative events. The LHE then has IDWTUP = −4, and
  every histogram must use the event weight (Rivet does).
- The combined cross section is in each file's `<init>` block. The per-seed
  `pwg-NNNN-stat.dat` values are single-seed estimates.

Reference numbers for that card: σ = 761.5 ± 0.4 pb, negative-weight
fraction 0.44%. With 16 seeds on 16 cores, all stages and 1M events took
about 35 s of wall time. hvq is cheap; other processes are not.
