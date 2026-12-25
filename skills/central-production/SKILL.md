---
name: central-production
bundle: central_production
description: Reproduce an existing CMS central Monte Carlo dataset's full production chain locally — find it on GrASP/McM/DAS, pull each step's cmsDriver command from the McM chained request, and run GEN-SIM → DIGI-HLT-RECO (Premix pileup) → MiniAOD → NanoAOD end to end, usually crossing two different CMSSW releases partway through. Use whenever the user mentions McM, GrASP, DAS/dasgoclient, a "chained request", Premix pileup, voms-proxy-init, NANOEDMAODSIM vs NANOAODSIM, or wants to regenerate/reproduce an official/central dataset by name rather than build a private UFO gridpack. Also use to run a private gridpack or Pythia 8 fragment with a Run 3 period's conditions (2022, 2022EE, 2023, 2023BPix, 2024), where MCMChainTool's run_period picks the LHE (wmLHEGS) or GEN (GS) chain from the fragment. Also use proactively before running a multi-step cmsDriver chain copied from McM — the release boundary between steps and the root fragment's built-in filters both fail silently if copied verbatim.
---

# Reproducing a central CMS MC dataset: McM chain → cmsDriver → cmsRun

This is a different starting point from the `cmssw` skill. That one builds a
gridpack from a **private/BSM** UFO model and stops at GEN/LHE/NanoGEN — there
is no officially registered dataset to compare against. Here you start from an
**existing, officially produced** dataset (found by name or by browsing) and
walk its *entire* chain through full detector simulation to NanoAOD, using
CMS's own McM production requests as the source of truth for every
`cmsDriver` command. If your goal is a private model's events, use `cmssw`. If
your goal is "make me events that look like dataset X" or "run the full
central-production chain", this is the one.

```
GrASP (dataset search) ──▶ McM chained request ──▶ per-step cmsDriver command
                                                          │
       root fragment (get_fragment REST API) ────────────┤
                                                          ▼
   cmsDriver.py × N  ──▶  cmsRun × N     (often 2+ CMSSW releases)
   GEN-SIM → DIGI-HLT-RECO (Premix) → MiniAOD → NanoAOD
```

Written against the [CMS PPD short exercise](https://gitlab.cern.ch/cmsdas-hamburg-2025/ppd-short-exercise)
(`ppd-short-exercise/exercise.pdf`, `ppd-short-exercise/mc_prod.sh`). The
exercise's assigned target dataset is
`TTto2L2Nu_HT-500_NJet-7_TuneCP5_13p6TeV_powheg-pythia8`; the `mc_prod.sh`
script it ships is a worked example for a **different** dataset
(`TOP-Run3Summer22EEwmLHEGS-00001`), meant to show the *shape* of the answer,
not to be copied literally — its release names, conditions strings, and where
the release boundary falls are specific to that one chain. Treat every value
below the same way: verified for this worked example, not universal (the
`cmssw` skill's `--conditions`/`--era`/`--geometry` caveat applies here too).

## 1. Find the chain on GrASP, don't hand-assemble it

The index is [GrASP](https://cms-pdmv-prod.web.cern.ch/grasp/) — search by
process-name wildcard (`TTto2L2Nu*`, `DYJetsTo*`, ...). Each result row has
**Root Request**, **MiniAOD Request**, **NanoAOD Request**, and **Chained
Request** columns; the chained request is the one that lists every step in
order. Before touching McM, sanity-check you found the right sample from the
dataset name itself — it's a structured string:

```
/TTto2L2Nu_HT-500_NJet-7_TuneCP5_13p6TeV_powheg-pythia8/RunIISummer20UL18MiniAODv2-106X_upgrade2018_realistic_v16_L1v1-v2/MINIAODSIM
   \___________________ process + cuts __________________/ \_______ campaign _______/ \___ global tag ___/ \version/ \_format_/
```

DAS (`https://cmsweb.cern.ch/das`, or `dasgoclient` from the shell) confirms
the dataset actually exists and lists its files — useful once you have a name
from GrASP/McM and want to check it independently.

Inside McM, open each request and use **Select View → tick "Fragment"** to
get the exact CMSSW config snippet used, and the request's Actions icon to
get the ready-made `cmsDriver` command — don't retype `--conditions`/`--era`
from memory or from a different campaign's exercise notes.

### Your own process, a run period's conditions: `run_period`

To produce a *new* process (a private gridpack, a Pythia 8 fragment) with the
conditions of a Run 3 period, no dataset or request is needed:
`MCMChainTool(run_period="2022EE", fragment_path="fragments/X_cff.py")`.
Periods: `2022`, `2022EE`, `2023`, `2023BPix`, `2024` (or the campaign name,
`Run3Summer22EE`, ...).

Within a period every request of one type follows the same McM *chained
campaign*, e.g.
`chain_Run3Summer22EEwmLHEGS_flowRun3Summer22EEDRPremix_flowRun3Summer22EEMiniAODv4_flowRun3Summer22EENanoAODv12`.
So the tool walks one finished NanoAOD request of the period, live from McM, of the type
the generator needs:

| Fragment | Chain | First step |
|---|---|---|
| `ExternalLHEProducer` (MadGraph or Powheg gridpack) | `...wmLHEGS` | `LHE,GEN,SIM` |
| no `ExternalLHEProducer` (Pythia 8 alone, Sherpa, Herwig) | `...GS` | `GEN,SIM` |

The type is read from the fragment, or given as `lhe=True/False`. Only the
first step differs between the two; DIGI-RECO, MiniAOD and NanoAOD are shared.
The CMSSW release is set per request, so a different request of the same
campaign can use another patch release (in 2022EE the example GS chain starts
in 12_4_14_patch3, the LHE chain in 12_4_11_patch3). `CMSDriverChainTool`
refuses a fragment whose type does not match the chain's first step: cmsDriver
would otherwise fail later, inside the container, without saying why.

`MCMChainTool` also writes its result to `chains/<request>.json` and returns
the path as `chain_file`. Pass that, `CMSDriverChainTool(chain_file=...)`,
rather than copying the `steps` list: the list runs to hundreds of lines, and a
mistyped copy fails as invalid JSON or, worse, as a quietly different chain.

`CMSDriverChainTool` also refuses a gridpack built for a newer OS than the
chain's first step. The job runs the gridpack's `runcmsgrid.sh`, which sets up
the gridpack's own release under its own SCRAM_ARCH (genproductions
`runcmsgrid_LO.sh`: `export SCRAM_ARCH=${scram_arch_version}`, `scramv1
project CMSSW ${cmssw_version}`). At LPC an `el9_amd64_gcc11` / `CMSSW_13_2_9`
gridpack in a 2022EE (`el8`) job made no events: `python3: error while loading
shared libraries: libcrypt.so.2`, exit 102. Build the gridpack for the OS of
the chain's first step: `GridpackBuildTool(run_period=...)` with `scram_arch`
left out builds with genproductions' own arch for that OS (`el8_amd64_gcc10`
for every Run 3 period). The first step's exact arch is not always buildable:
2023 starts on `el8_amd64_gcc11`, which genproductions would pair with
CMSSW_12_4_8, a release that does not exist for it.

### Writing the fragment, trimming the chain, running it

- **`GenFragmentTool`** writes the first step's fragment: from Pythia 8
  settings (with optional generator filters ending in
  `ProductionFilterSequence`), from a gridpack showered by Pythia 8
  (`lhe_scheme="plain"` for MadGraph LO, `"powheg"` for Powheg's emission veto,
  which needs `POWHEG:nFinal`), or fetched from an official request
  (`mcm_prepid`). The settings are checked against Pythia's own settings and
  particle databases (heptapod's Pythia run-card linter), so `HardQCD:al` is
  refused with "did you mean HardQCD:all?" here, not by cmsRun on a batch node.
  With a gridpack, an unknown particle id is only a warning (BSM particles come
  with the events). MLM/FxFx matching is not written: fetch a matched sample's
  fragment and edit it. Show the fragment to the user before a production.
  A gridpack on this filesystem must have passed `GridpackTestEventsTool`
  (its record in `gridpack_tests.jsonl`, for that very file): pass the tarball
  the test reported, not one typed from memory. A tarball rebuilt after its
  test, or whose latest test failed, is refused.
- **Pythia alone, BSM process:** before writing the settings, look the process
  up with **`PythiaSettingsSearchTool`** ("leptoquark", "Z prime", "hidden
  valley"). Besides the switches it returns the particle ids the process
  makes (`page_particles`: the leptoquark is 42, `LQ_ue`) and the manual's
  paragraphs on them, e.g. how to change the leptoquark's flavours with
  `42:0:products`. Set masses and decays on those ids; an invented id
  (`9000005:m0`) is refused. **With a gridpack this does not apply:** MadGraph
  makes the hard process and Pythia only showers and decays it, so the
  particles are the ones the MadGraph model defines, with the model's PDG ids
  and names, whatever Pythia's own table calls them.
- **`CMSDriverChainTool(final_tier=...)`** stops the chain at GEN (generator
  only: filter efficiency and cross section in minutes), GEN-SIM, AOD, MINIAOD
  or NANOAOD. **`pileup="none"`** removes the premix from every DIGI step:
  DATAMIX, `--datamix`, the `premix_stage2` modifier, and `--pileup_input`,
  which cmsDriver would otherwise read as CLASSIC-mixing input once DATAMIX is
  gone (ConfigBuilder); it writes `--pileup NoPileUp`. Faster and needs no
  proxy, but not comparable to data where pileup matters. **`pileup` has no
  default:** `run` and `background` are refused without it. Pass it on every
  call, following a run included. Seen at LPC: an agent rebuilt a no-pileup
  chain without it, and the old default (`premix`) went into the cfgs the
  production then ran.
- **Cfgs made with other settings are not replaced.** A run records its
  settings (pileup, fragment and its content, final_tier, events, prefix,
  the chain) in `make_cfgs.settings.json`. A later `run`/`background` call
  whose settings differ, while that run's cfgs are in `work_dir`, is refused
  and says what differs ("pileup: 'none' -> 'premix'"). Runs from before the
  record existed are compared by signature. Cfgs changed after the recorded
  run ended (the command run by hand, or a call of an earlier version) are
  refused the same way: what made them is not known. Pass `replace_cfgs=True`
  only when replacing them is the point; then write any job directory made
  from the old cfgs again. Seen at LPC: a premix run overwrote a no-pileup
  run's cfgs without updating its record, and later calls reported the
  premix cfgs as the no-pileup run's, so `replace_cfgs=True` ran nothing.
- **A no-pileup chain is checked in the cfgs.** With `pileup="none"`, a
  finished run whose cfgs still contain `mixData` or `premix_stage2` lists
  them in `cfgs_with_premix`, with a warning. Do not submit such cfgs.
  `run_state: "finished"` straight after a call means no new run: the cfgs
  are those of the recorded run with this exact script. A new run reports
  `started`, then `running`; grep its cfgs only after `finished`.
- **Submit the chain as one job.** The result's `job_submit` holds
  `CMSSWJobSubmitTool`'s `steps` (one per cfg, each with its release and
  arch, and the file it reads) and `output_files` (the last step's). Pass both
  as they are, first with `test_events=10, submit=True`, then for the
  production without `test_events`. Do not submit one cluster per release
  group: each job starts in an empty scratch directory, so the later group's
  jobs have no input. Chains whose groups need different OSes are the
  exception, and no tool here runs them yet.
- **`run=True`** writes the cfgs and waits; **`background=True`** starts the
  same detached and returns. Call again with the same arguments to get
  `run_state` running or finished (with the cfgs counted); a different chain
  while one runs is refused. Follow it from the node that started it: the
  pid file records the host, and from another node (`cmslpc-el8` and
  `lxplus` are aliases over many) the state is `elsewhere`, with that host.
  While a run is live, every call with other arguments is refused, with or
  without `background`: bash reads `make_cfgs.sh` as it runs, and at LPC a
  call that only rewrote the script (no `background`, no `fragment_path`)
  killed the run after two cfgs of five (`ded: command not found`). Follow a
  run with exactly the arguments that started it, `fragment_path` included.
  A run that ended with cfgs missing is reported, with the log's tail, each
  time it is followed; fix the cause and call again with `rerun=True` to run
  it again. Never delete the pid file by hand.
- **`fragment_path`** is required to run a chain whose root step needs a
  fragment (`LHE,GEN,SIM` or `GEN,SIM`): pass GenFragmentTool's
  `output_path`. Without it the command would name McM's own fragment file,
  `Configuration/GenProduction/python/<prepid>-fragment.py`, which is not in
  the release area, so `run` and `background` are refused. An import error
  from cmsDriver naming `Configuration.GenProduction.<prepid>-fragment` means
  that file is missing; the hyphens in the name are not the problem.

## 2. One chained request is not one cmsDriver call

> "There are 4 requests and 5 cmsDrivers" — `ppd-short-exercise/exercise.pdf`, slide 30

The DIGI-RECO ("DRPremix") request alone expands into **two** separate
`cmsDriver` invocations, not one — confirmed in `mc_prod.sh`:

```bash
## cmsDriver command step 2 — DIGI/L1/HLT
cmsDriver.py --step DIGI,DATAMIX,L1,DIGI2RAW,HLT:2022v14 --procModifiers premix_stage2,siPixelQualityRawToDigi ...

## cmsDriver command step 3 — RECO, same request
cmsDriver.py --step RAW2DIGI,L1Reco,RECO,RECOSIM --procModifiers siPixelQualityRawToDigi ...
```

So: open **every** request in the chain and read its own generated command
rather than assuming request-count equals cmsDriver-count.

## 3. The root fragment carries the original request's filters — strip them for an unfiltered reproduction

The fragment is fetched from McM's public REST API, not written by hand:

```bash
curl -s -k https://cms-pdmv-prod.web.cern.ch/mcm/public/restapi/requests/get_fragment/<request-id> \
  -o Configuration/GenProduction/python/<request-id>-fragment.py
```

`mc_prod.sh` marks the next line with a literal `# HERE YOU NEED TO MODIFY
THE FRAGMENT!` — the script leaves this as a manual step because which filter
to remove is dataset-specific. If the assignment is to reproduce the process
**without** the original selection (as in the PPD exercise's own target:
"Produce 50 NanoAOD v12 events looking like [dataset] **without the cuts
from the central sample**"), you must open the fetched fragment and delete
the kinematic/decay filter block yourself — leaving it in place silently
reproduces the exact original selection instead of a generic sample.

## 4. The chain can cross CMSSW releases mid-way — check every step's own release, and re-point `--filein`

`mc_prod.sh` sets up two releases:

```bash
scram p CMSSW CMSSW_12_4_11_patch3   # GEN-SIM, DIGI, RECO, MiniAOD
...
scram p CMSSW CMSSW_12_6_0_patch1    # NanoAOD only
```

and the NanoAOD step's `--filein` reaches back across that boundary with a
relative path into the *other* release's `src/`:

```bash
--filein file:../../CMSSW_12_4_11_patch3/src/TOP-Run3Summer22EEMiniAODv3-00001.root
```

The general failure mode this guards against: McM's auto-generated command
for a downstream step is written assuming its input comes from a **DBS**
dataset (i.e. official central production reading another official dataset),
not from a file you just produced locally. When chaining your own local
output, `--filein` in the command McM hands you needs to be overridden to
`file:<your local output>.root` — `ppd-short-exercise/exercise.pdf` slide 32
calls this out explicitly for the MiniAOD step of its target chain
("Warning: different CMSSW version! ... change to `--filein
file:yourAODFile.root`"). Note that where exactly the release boundary falls
differs between the exercise's assigned dataset (MiniAOD) and the `mc_prod.sh`
worked example (NanoAOD) — check each request's own recorded CMSSW release in
McM rather than assuming the boundary is always at the same step.

## 5. Premix pileup needs a grid proxy — and fails at run time, not config time

```bash
--pileup_input "dbs:/Neutrino_E-10_gun/Run3Summer21PrePremix-Summer22_124X_mcRun3_2022_realistic_v11-v2/PREMIX" \
--procModifiers premix_stage2,siPixelQualityRawToDigi
```

`cmsDriver.py` happily writes this string into the DIGI config with no proxy
at all — it's just text at that point. The read only happens when `cmsRun`
tries to actually open the DBS-registered pileup files over xrootd, so a
missing proxy surfaces as a file-open failure partway through the DIGI step,
not as a config-time error. Run `voms-proxy-init -rfc -voms cms -valid 192:00`
(check with `voms-proxy-info -all`) **before** starting the DIGI step, not after
it fails. The default lifetime is 12 h, shorter than a premix production's
queue wait plus run time. Without `-valid`, jobs that are already running
start failing their pileup reads once it expires. `CMSSWJobSubmitTool` checks
the proxy's remaining life and that of its VOMS attributes against
`min_proxy_hours` (default 72 h), and refuses `submit=True` if either is too
short.

## 6. NanoAOD step: EDM wrapper vs. flat ntuple is a deliberate choice

`ppd-short-exercise/exercise.pdf` slide 32: "Change `NANOEDMAODSIM` to
`NANOAODSIM` to get flat ntuples." McM's auto-generated command for a
NanoAOD request will hand you `--eventcontent NANOEDMAODSIM --datatier
NANOEDMAODSIM` by default — the EDM-wrapped variant, meant for further
CMSSW-side processing. For analysis-ready flat ntuples (uproot/RDataFrame),
swap both flags to `NANOAODSIM`, as `mc_prod.sh`'s own NanoAOD step already
does. `CMSDriverChainTool` does this by default and says so in a warning; pass
`eventcontent_overrides={'NanoAOD': 'NANOEDMAODSIM'}` to keep the campaign's
EDM format:

```bash
cmsDriver.py --eventcontent NANOAODSIM --datatier NANOAODSIM --step NANO ...
```

## 7. From flat NanoAOD to a resonance mass, with the tools

The chain, for X X~ → (l j)(l j) (e.g. a leptoquark pair):

1. `NanoAODToJSONLTool(input_files=[all jobs], output_path=ev.jsonl,
   gen_output_path=gen.jsonl)`. The reco leptons and photons are also listed
   in `data.particles` with an integer `id`; jets stay in `data.jets`.
   `gen.jsonl` holds `GenPart` as `data.particles`.
2. `CutflowTool(events_path=ev.jsonl, cuts=[...])` for the cut flow.
   `ApplySelectionTool` reads generator records and Delphes ROOT, not this
   JSONL. Cutflow writes no filtered file. Events without two leptons and two
   jets fail in step 5 and are counted in `n_failed`.
3. `GetHardestNTool(n_hardest=2, pdgids=[11, -11])`, which gives the leptons.
4. `GetHardestNJetsTool(n_hardest=100)`, which makes a jets-only file;
   `FilterByDeltaRTool([leptons, jets], delta_r_threshold=0.4,
   filter_mode="remove_second", apply_to_arrays=[1])`; then
   `GetHardestNJetsTool(n_hardest=2)` on the cleaned jets.
5. `ResonanceReconstructionTool([leptons, jets], template="two_body_symmetric",
   pairing=..., reference_mass=...)` with `pairing` `"leading"`,
   `"min_delta_r"`, or `"balanced"` (with `min_delta_r=0.4`). Its `summary`
   gives the median, the 68% width and the fraction within 10% of
   `reference_mass`.
6. Truth: `CalculateInvariantMassTool(input_file=gen.jsonl, pdgids=[X],
   particle_indices=[-1], reference_mass=...)`, whose `summary` is computed
   the same way.

Quiet failures seen at LPC (2026-12-25, 1 TeV S1 → e u, 10 000 events):

- **NanoAOD's jets include the electrons.** Without step 4, the two
  "leading jets" are often the electrons themselves. `min_delta_r` then pairs
  each electron with its own jet: the median was 49 GeV, against 979 GeV with
  the jets cleaned (`balanced`).
- **Clean jets from a jets-only file.** `FilterByDeltaRTool` and
  `ResonanceReconstructionTool` read `data.particles` before `data.jets`, so
  `ev.jsonl` itself, which has both, reads as leptons.
- **Use the last generator copy.** NanoAOD rounds the hard-process copy's
  mass: index 0 gave 395 distinct masses in 10 000 events, the last copy
  (`[-1]`) 9656.

## Environment and checklist

On an EL9 host, don't skip the EL8 container just because an early step ran
fine unwrapped — that is not evidence the rest of the chain will. Observed on
`CMSSW_13_0_13` (Run3Summer22EE, `el8_amd64_gcc11`): GEN-SIM and DIGI-RECO
both completed unwrapped, and then the MiniAOD/PAT step pulled in a plugin
needing `libssl.so.1.1`, which EL9 doesn't ship, and died at `cmsRun` time:

```
cmsRun: error while loading shared libraries: libssl.so.1.1: cannot open shared object file
```

Which step trips first — and which library it asks for — is release-specific;
verified for this one chain, not universal. What generalizes is the shape of
the failure: it surfaces several steps in, long after an unwrapped run has
already looked safe. So wrap production commands from the start with
`cmssw-el8 --command-to-run bash <script>`
(`cmssw-el8` lives at `/cvmfs/cms.cern.ch/common/cmssw-el8`).

```bash
# 0. EL8 container + grid proxy — needed before anything else
cmssw-el8
voms-proxy-init -rfc -voms cms -valid 192:00   # long enough for the whole production

# 1. Per release: cmsrel + cmsenv (repeat at each release boundary, §4)
source /cvmfs/cms.cern.ch/cmsset_default.sh
export SCRAM_ARCH=el8_amd64_gcc10
cmsrel CMSSW_X_Y_Z && cd CMSSW_X_Y_Z/src && cmsenv

# 2. Fetch + edit the root fragment (§3), place it, build
mkdir -p Configuration/GenProduction/python
curl -s -k https://cms-pdmv-prod.web.cern.ch/mcm/public/restapi/requests/get_fragment/<id> \
  -o Configuration/GenProduction/python/<id>-fragment.py
$EDITOR Configuration/GenProduction/python/<id>-fragment.py   # strip filters if needed
scram b

# 3. Run every request's cmsDriver command in chain order (§2), --nThreads 8 for speed
cmsDriver.py Configuration/GenProduction/python/<id>-fragment.py ... --step LHE,GEN,SIM ...
cmsRun <cfg>.py
# then DIGI/HLT, RECO, MiniAOD, NanoAOD in turn, watching for the release
# boundary (§4) and re-pointing --filein when it happens

# 4. Sanity-check each output before moving to the next step
edmDumpEventContent file:<output>.root
python3 -c "import ROOT; f=ROOT.TFile('<output>.root'); print(f.Events.GetEntries())"
```

## Reference files

- **`references/mc_prod_example.sh`** — the full `ppd-short-exercise/mc_prod.sh`
  worked example, annotated with which pitfall (§1–§6 above) each block
  demonstrates. Reproduces `TOP-Run3Summer22EEwmLHEGS-00001`, a *different*
  dataset from the exercise's own assigned target — use it for chain shape
  and flag patterns, not literal values.
