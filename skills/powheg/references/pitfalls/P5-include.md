# P5: a capitalized `Include` is silently ignored (Pythia 8.312)

**Symptom.** None. A standalone Pythia 8.312 run lacks the settings of an
included card: with `Include = common.cmnd` setting `6:m0 = 172.5`, the top
mass stays at Pythia's 173.0. `readFile` returns true and prints nothing.

**Cause.** `Pythia::readFile` (Pythia.cc, 8.312) reads another card only for
a line starting with lower-case `include` (`include common.cmnd` or
`include = common.cmnd`). Any other case falls through to the `include`
setting itself, so no file is read. Pythia 8.318 accepts any case.
heptapod's card reader inlines either spelling, so the same card works under
the tools.

**Fix.** Write `include` in lower case. Pythia looks for the file in the
working directory, then in `$PYTHIA8CMND`, then in its settings directory;
not next to the card.
