# Showering: the matching card

[powheg_py8.cmnd](powheg_py8.cmnd) is the validated card, with a reason on
every line. The essentials:

```
POWHEG:veto = 1             ! PowhegHooks on: veto shower emissions above pThard
POWHEG:pThard = 0           ! pThard = SCALUP (POWHEG's emission scale)
POWHEG:pTemt = 0            ! hardness relative to the radiator only
POWHEG:pTdef = 1            ! POWHEG pT definition
POWHEG:nFinal = 2           ! Born final state: t tbar
SpaceShower:pTmaxMatch = 2  ! showers start at the kinematic limit ...
TimeShower:pTmaxMatch  = 2  ! ... and the hook vetoes what POWHEG covered
```

Keep the generator inputs consistent: set Pythia's `6:m0`/`6:mWidth` (and the
W) to the POWHEG `qmass`/`tdec/*` values. Pythia's defaults (mt = 173.0,
Γt = 1.40) differ. InspectLHETool with `pythia_card` reports the mismatch.

ValidatePythiaRunCardTool checks these settings together: a veto with the
default `pTmaxMatch` (inert), `pTmaxMatch = 2` without a veto (double
counting), and `pThard` or `QEDveto` choices that need `nFinal > 0`.

For `nFinal` with decays in the LHE see [nfinal.md](nfinal.md); for the veto
counts the tool returns see [veto-counts.md](veto-counts.md).
