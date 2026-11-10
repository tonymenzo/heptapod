# P1: POWHEG card showered without PowhegHooks

**Symptom.** None. The run succeeds, but jets are too hard. On hvq at 13.6
TeV, l+jets ⟨H_T⟩ is about +40% and ⟨top pT⟩ +20%.

**Cause.** `POWHEG:veto` is an ordinary Pythia setting, so any Pythia accepts
it. The veto itself is done by the `PowhegHooks` user hook, and that only
runs if the main program calls `addUserHooksPtr`. Without it,
`pTmaxMatch = 2` showers start at the kinematic limit unvetoed and
double-count the POWHEG emission.

**Fix.** Use PythiaCPPFromRunCardTool (its driver attaches the hook) and
check that `powheg_hooks.events_with_veto` in the result is not 0. In your
own main program: `if (pythia.settings.mode("POWHEG:veto") > 0)
pythia.addUserHooksPtr(make_shared<PowhegHooks>());`

PythiaFromRunCardTool (the Python interface) refuses such a card with
"POWHEG Hooks Unavailable": the Python bindings do not expose PowhegHooks.
