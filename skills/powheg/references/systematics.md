# Matching systematics

| Variation | Card change | Meaning |
|---|---|---|
| nominal | [powheg_py8.cmnd](powheg_py8.cmnd) | vetoed shower |
| shower starts at SCALUP | `POWHEG:veto = 0`, `pTmaxMatch = 1` (both) | the simple "wimpy" match; a few % softer jets |
| pThard definition | `POWHEG:pThard = 2` (needs `nFinal = 2`) | recomputed POWHEG hardness |
| hdamp | rerun POWHEG with `hdamp` ×0.5, ×2 | high-pT real-emission split |

Never use `POWHEG:veto = 0` with `pTmaxMatch = 2`. That is the double-counting
configuration, not a systematic. ValidatePythiaRunCardTool flags it.
