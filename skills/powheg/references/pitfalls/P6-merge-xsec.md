# P6: merged cross section is n_seeds times too large

**Symptom.** After merging the per-LHE-file YODA outputs, `/_XSEC` and every
histogram are 16 times the per-job value (16 jobs). Nothing warns.

**Cause.** Bare `rivet-merge` (Rivet 4.1.4) assumes "different files contains
different processes" unless given `-e`, so it adds the cross sections.
Splitting one POWHEG run across seeds produces equivalent runs.

**Fix.** `RivetMergeTool` defaults to `equivalent=True` (it passes `-e`); keep
that. On the command line, use `rivet-merge -e`. Check that the merged
`/_XSEC` equals the LHE `<init>` cross section.
