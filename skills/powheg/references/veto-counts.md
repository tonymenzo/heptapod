# Reading the veto counts

PythiaCPPFromRunCardTool's result holds `powheg_hooks` with `isr_vetoes`,
`fsr_vetoes` and `events_with_veto`, summed over all jobs. For hvq at
13.6 TeV about 68% of events have at least one veto, overwhelmingly ISR.
Zero vetoes over many events means the hook is inert: check
`pTmaxMatch = 2`.

PowhegHooks resets its counters in `doVetoMPIStep` for every event:

```cpp
accepted   = false;
nAcceptSeq = nISRveto = nFSRveto = 0;
```

so `getNISRveto()` read once at the end of a run returns the last event's
count, usually 0. A main program of your own must sum the counters after
every event, as heptapod's driver does.

FSR inside the top decays is not vetoed (`if (iSys != 0) return false;` in
both `doVetoISREmission` and `doVetoFSREmission`). That is correct, because
hvq does not radiate in the decays.
