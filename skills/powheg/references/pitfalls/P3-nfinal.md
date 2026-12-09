# P3: nFinal and decays in the LHE

**Symptom.** Either `ABORT ... wrong number of final state particles` and
`exit(1)`, or nothing at all.

**Cause.** `nFinal > 0` is checked against the trailing final-state
particles of the record the hook sees. For LHE input with resonance decays
(hvq `topdecaymode != 0`), Pythia adds the decays after this hook, so the
count is the Born count (+1).

**Fix.** For hvq, `nFinal = 2`. For any new process, list the record in a
`doVetoMPIStep` override once (see [nfinal.md](../nfinal.md)) before
trusting either `nFinal > 0` or `-1`.
