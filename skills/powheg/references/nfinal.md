# POWHEG:nFinal for processes with decays in the LHE

`nFinal` is the Born final-state multiplicity that PowhegHooks counts in
`doVetoMPIStep`. It walks back from the end of the record until it meets a
non-final particle (PowhegHooks.h, 8.312):

```cpp
for (int i = e.size() - 1; i > 0; i--) {
  if (e[i].isFinal()) { count++; ... } else break;
}
if (count != nFinal && count != nFinal + 1) {
  loggerPtr->ABORT_MSG("wrong number of final state particles in event");
  exit(1);
```

An hvq LHE event lists the W and b decays after the tops, so the count looks
wrong. It is not: at this hook the record holds only t, t̄ and the POWHEG
parton; the LHE decays come later. A `PowhegHooks` subclass lists:

```
5   6  t     22 ...
6  -6  tbar  22 ...
7   1  d     23 ...      <- POWHEG emission; "trailing finals=3"
```

So `nFinal = 2` is right for hvq. `nFinal = -1` (default since 8.309) takes
the last final parton with a parton mother as the emission; tops are not
partons (`isParton()` stops at id 5), so for hvq it is right too, also in the
97 Born-only events of 10^6, while dijet-like Born states fool it. Either way
`pThard = 1, 2` need `nFinal > 0`. For a new process, list the record first.
