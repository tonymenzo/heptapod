---
name: powheg
bundle: powheg
description: 'Generate NLO events with POWHEG-BOX-V2 (hvq for t tbar, or any V2 process with a built pwhg_main) through PowhegBoxFromInputTool, then shower the pwgevents-*.lhe files with Pythia 8 through PythiaCPPFromRunCardTool using the POWHEG vetoed-shower settings (POWHEG:veto, POWHEG:nFinal, pTmaxMatch = 2, PowhegHooks). Use whenever the user mentions POWHEG, POWHEG-BOX, powheg.input, pwhg_main, hvq, parallelstage, manyseeds, pwgseeds.dat, pwgevents.lhe, hdamp, withnegweights, PowhegHooks or main152, or wants to compare a POWHEG sample with plain Pythia in Rivet (MC_TTBAR, rivet-merge, rivet-mkhtml). Use it proactively before showering any POWHEG LHE file: a POWHEG card run without the PowhegHooks user hook does not fail, it silently double-counts the hardest emission.'
---

# POWHEG-BOX-V2 + Pythia 8: NLO events and a matched shower

PowhegBoxFromInputTool → InspectLHETool → ValidatePythiaRunCardTool →
PythiaCPPFromRunCardTool → RivetPlotTool. Step by step:
[references/workflow.md](references/workflow.md).

**Do not shower POWHEG events with PythiaFromRunCardTool** (the Python
interface). Its bindings do not expose `PowhegHooks`, so it refuses a card
with `POWHEG:veto > 0` ("POWHEG Hooks Unavailable"). Unvetoed, a 20k-event hvq
`pTmaxMatch = 2` shower raised l+jets ⟨H_T⟩ by ~40% and ⟨top pT⟩ by 20%.

Read the reference that matches the step:

| Step | Reference |
|---|---|
| build POWHEG-BOX once | [build.md](references/build.md) |
| powheg.input template | [input-card.md](references/input-card.md), [hvq_ttbar_lhc.input](references/hvq_ttbar_lhc.input) |
| shower card | [matching-card.md](references/matching-card.md), [powheg_py8.cmnd](references/powheg_py8.cmnd) |
| POWHEG:nFinal with LHE decays | [nfinal.md](references/nfinal.md) |
| powheg_hooks veto counts | [veto-counts.md](references/veto-counts.md) |
| matching systematics | [systematics.md](references/systematics.md) |
| NLO vs plain Pythia in Rivet | [comparison.md](references/comparison.md) |
| symptom → cause → fix | [pitfalls.md](references/pitfalls.md) |
