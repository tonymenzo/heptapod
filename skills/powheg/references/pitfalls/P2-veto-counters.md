# P2: veto counts read 0 from a working hook

**Symptom.** `getNISRveto()`/`getNFSRveto()` print 0 at the end of a run.

**Cause.** `doVetoMPIStep` resets both counters for every event.

**Fix.** Sum them after each `pythia.next()`. See
[veto-counts.md](../veto-counts.md).
