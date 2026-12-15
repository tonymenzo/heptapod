# CMS production by hand: a Pythia-only process

`pythia_only_by_hand.py` takes a process that Pythia 8 generates by itself, with no MadGraph or Powheg gridpack, to Run 3 NanoAOD. It calls the tools directly as Python objects, with no agent involved. Each numbered section is one step and can be pasted into Python on its own:

1. `GenFragmentTool` checks the Pythia settings against Pythia's own databases and writes the fragment. The fragment adds the CMS common settings, the CP5 tune and the parton-shower weights. It has no `ExternalLHEProducer`.
2. `PythiaFromRunCardTool` runs the process locally with heptapod's Pythia, as a cross-section and sanity check. It uses Pythia's default tune and PDF, not CP5. This step is optional.
3. `MCMChainTool(run_period=...)` reads the steps from McM. The fragment selects the period's GEN,SIM chain (the GS campaign) rather than the LHE,GEN,SIM one.
4. `CMSDriverChainTool` writes the cmsDriver cfgs in the el8 container.
5. `CMSSWJobSubmitTool` submits one HTCondor cluster, and each job runs GEN-SIM through NanoAOD. Nothing is transferred, and `events_per_job` sets the GEN,SIM step's `maxEvents`. An optional one-job test (`--test N`) runs first.
6. `CondorJobStatusTool` follows the jobs and adds up their GenXSecAnalyzer cross section. With no gridpack, this is the sample's cross section.
7. `NanoAODToJSONLTool` and `NormalizedHistogramTool` histogram m(l,l) of the two leading leptons, normalized to 100 fb⁻¹.

The default process is Z/γ* → e⁺e⁻ with m(ee) > 50 GeV. To run your own, pass `--settings` with a file of Pythia settings, one per line:

```bash
export PYTHONPATH=/path/to/heptapod
source /cvmfs/cms.cern.ch/cmsset_default.sh        # not cmsenv
voms-proxy-init -rfc -voms cms -valid 192:00
python pythia_only_by_hand.py --test 20                       # Z -> ee, one test job first
python pythia_only_by_hand.py --work work_zmm --name DYto2Mu_M50 --settings zmm.cmnd --lepton muons
```

The script stops while the jobs run. Run it again with the same options and it continues from where it stopped, without submitting twice. A work directory keeps its process and numbers in `run_settings.json` and refuses different ones.

Sections 1–3 run on a laptop. Sections 4–7 need a CMS node (cmslpc-el8 or lxplus) with cvmfs and HTCondor. `python pythia_only_by_hand.py --help` lists every option.

`tools/central_production/test_pythia_only_chain.py` runs sections 1, 3, 4 and 5 offline, against McM's recorded 2022EE GEN,SIM chain.
