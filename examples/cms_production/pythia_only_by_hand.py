# A Pythia-only process (no gridpack) to Run 3 NanoAOD, calling the heptapod tools directly.
#
# Run it as `python pythia_only_by_hand.py`, or paste the numbered sections into
# python one at a time. Options (all optional):
#     --work work_py8   --name DYto2E_M50   --settings my_process.cmnd
#     --events 10000    --jobs 40   --seed 1000   --period 2022EE
#     --check-events 2000   (0 skips the local Pythia check of section 2)
#     --test 20   (first a one-job test of the whole chain on 20 events, then the production)
#     --pileup none   (no premixed pileup: faster jobs, not comparable to data)
#     --eos-dir root://...   --lepton muons
# --events is the total through the full chain, split evenly over --jobs; job N
# uses seed --seed + N. A second production to add statistics needs a new --work
# and a --seed at least the first one's --seed + --jobs, or it repeats events.
# Run as a whole, it stops at section 6 until the jobs finish; run it again with
# the same options and it carries on (it never submits twice). Set up:
#     export PYTHONPATH=/path/to/heptapod
#     source /cvmfs/cms.cern.ch/cmsset_default.sh   # NOT cmsenv
#     voms-proxy-init -rfc -voms cms -valid 192:00
# A tool that fails returns plain text starting with "Error:", not JSON; if a
# json.loads below fails, print the tool's output instead to see why.

import argparse, glob, json, os, re, subprocess

# Options first, so --help works before (and without) the heptapod imports.
ap = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description="""A process Pythia 8 makes by itself (no MadGraph or Powheg gridpack) to Run 3
NanoAOD, calling the heptapod tools directly: Pythia settings checked and
written into a CMSSW fragment, a quick local Pythia run for the cross section,
the run period's GEN,SIM chain from McM, cmsDriver cfgs, HTCondor production,
and a dilepton-mass histogram.

The default process is Z/gamma* -> e+ e- with m(ee) > 50 GeV. Give your own with
--settings: a file of Pythia 8 settings, one per line (# or ! starts a comment),
e.g. "Top:gg2ttbar = on". Do not set the beams, tune, PDF or seed there: the
fragment carries the CMS common settings and the CP5 tune, and every job gets
its own seed. Section 7 histograms the two leading leptons of --lepton; edit it
for a process that does not make lepton pairs.

Run it with heptapod on PYTHONPATH and /cvmfs/cms.cern.ch/cmsset_default.sh
sourced (not cmsenv). It stops while the jobs run; rerun it with the SAME
options and it carries on without submitting twice.""",
    epilog="""examples:
  python pythia_only_by_hand.py                                Z -> ee, 40 jobs x 250 events
  python pythia_only_by_hand.py --events 2000 --jobs 10        a quick 10 x 200 test
  python pythia_only_by_hand.py --test 20                      one test job on 20 events first
  python pythia_only_by_hand.py --work work_zmm --name DYto2Mu_M50 --settings zmm.cmnd --lepton muons
  python pythia_only_by_hand.py --work work_py8_nopu --pileup none   no pileup: faster, for checks

A work directory remembers its options in run_settings.json and refuses
different ones; change the process or the numbers by choosing a new --work.""")
ap.add_argument("--work", default="work_py8", help="work directory, every tool's base_directory (default work_py8)")
ap.add_argument("--name", default="DYto2E_M50", help="sample name: fragment, cfg and output file prefix (default DYto2E_M50)")
ap.add_argument("--settings", default=None,
                help="file of Pythia 8 settings for the process, one per line (default: Z/gamma* -> ee, m > 50 GeV)")
ap.add_argument("--events", type=int, default=10000, help="total events through GEN-SIM to NanoAOD (default 10000)")
ap.add_argument("--jobs", type=int, default=40, help="condor jobs; events are split evenly (default 40)")
ap.add_argument("--seed", type=int, default=1000, help="seed of job 0; job N uses seed+N (default 1000)")
ap.add_argument("--period", default="2022EE",
                help="Run 3 period whose conditions to use: 2022, 2022EE, 2023, 2023BPix, 2024 (default 2022EE)")
ap.add_argument("--check-events", type=int, default=2000, dest="check_events",
                help="events in the local Pythia run of section 2; 0 skips it (default 2000)")
ap.add_argument("--eos-dir", default=None, dest="eos_dir",
                help="send the NanoAOD to EOS instead of back to the job directory, "
                     "e.g. root://cmseos.fnal.gov//store/user/<you>/py8")
ap.add_argument("--test", type=int, default=0, metavar="N",
                help="before the production, run a one-job test of the whole chain on N events "
                     "(in jobs/<name>/test) and submit the production only if it succeeds")
ap.add_argument("--pileup", choices=("premix", "none"), default="premix",
                help="premix: the period's premixed pileup, as official samples (default); "
                     "none: no pileup, faster jobs but not comparable to data")
ap.add_argument("--lepton", choices=("electrons", "muons"), default="electrons",
                help="the lepton pair section 7 histograms (default electrons)")
args = ap.parse_args()
if min(args.events, args.jobs) < 1 or args.seed < 1 or args.test < 0 or args.check_events < 0:
    raise SystemExit("--events, --jobs and --seed must be positive, --test and --check-events not negative.")
if not re.fullmatch(r"[A-Za-z0-9_]+", args.name):
    raise SystemExit("--name may hold only letters, digits and _ (it becomes a python module name).")
EOS = re.match(r"^root://([^/]+)/(/.+?)/?$", args.eos_dir or "")
if args.eos_dir and not EOS:
    raise SystemExit("--eos-dir must be an xrootd URL, e.g. root://cmseos.fnal.gov//store/user/<you>/py8")
if args.settings:
    SETTINGS = [re.split(r"[#!]", line, maxsplit=1)[0].strip() for line in open(args.settings)]
    SETTINGS = [s for s in SETTINGS if s]
    if not SETTINGS:
        raise SystemExit(f"{args.settings} holds no settings.")
else:
    SETTINGS = ["WeakSingleBoson:ffbar2gmZ = on",   # f fbar -> Z/gamma*, with interference
                "23:onMode = off",                  # gamma* decays through the Z's channels,
                "23:onIfAny = 11",                  # so this keeps e+ e- for both
                "PhaseSpace:mHatMin = 50."]
PER_JOB = -(-args.events // args.jobs)              # ceil: every job gets the same number
print(f"{args.jobs} jobs x {PER_JOB} events = {args.jobs * PER_JOB}, seeds {args.seed}-{args.seed + args.jobs - 1}")

from tools.central_production.gen_fragment import GenFragmentTool
from tools.central_production.mcm_chain import MCMChainTool
from tools.central_production.cmsdriver_chain import CMSDriverChainTool
from tools.condor.cmssw_condor import CMSSWJobSubmitTool, CondorJobStatusTool, SUBMISSION_RECORD
from tools.analysis.nano_to_jsonl import NanoAODToJSONLTool
from tools.analysis.histogram import NormalizedHistogramTool

W = os.path.realpath(args.work)                     # every tool's base_directory
PROC = args.name
os.makedirs(W, exist_ok=True)
# Sections 4 and 5 skip work whose output already exists in W, so a rerun with a
# different process or numbers would silently reuse the old cfgs and cluster. Refuse.
settings = {"name": PROC, "pythia8_settings": SETTINGS, "events_per_job": PER_JOB, "jobs": args.jobs,
            "seed": args.seed, "period": args.period, "eos_dir": args.eos_dir, "pileup": args.pileup}
if os.path.exists(f"{W}/run_settings.json"):
    old = json.load(open(f"{W}/run_settings.json"))
    if old != settings:
        raise SystemExit(f"{W} was set up with {old}, not {settings}: use a new --work.")
else:
    json.dump(settings, open(f"{W}/run_settings.json", "w"), indent=1)

# 1. The fragment. The settings are checked against Pythia's own settings and particle
#    databases first, so a misspelt key stops here, not in cmsRun on a batch node. The
#    fragment adds the CMS common settings, the 13.6 TeV CP5 tune and the parton-shower
#    weights. It has no ExternalLHEProducer: Pythia makes the events, nothing to transfer.
frag = GenFragmentTool(base_directory=W).execute(
        output_path=f"fragments/{PROC}_cff.py", pythia8_settings=SETTINGS)
if frag.startswith("Error"):
    raise SystemExit(frag)
frag = json.loads(frag)
print(frag["fragment_path"], frag["generator"], frag["settings_checked_against"], frag.get("warnings", []))
if not frag["settings_checked_against"]:
    # The linter lives in tools.pythia, whose package imports need heptapod's environment
    # (tqdm, ...). Without it the fragment is still written, but nothing checked the settings.
    print("  WARNING: the Pythia settings were NOT checked (see the warning above); a typo "
          "will only show up when cmsRun starts. `python3 -m pip install --user tqdm` usually fixes it.")
print(frag["text"])                                 # read it: a wrong decay is cheap to fix now

# 2. (Optional) A quick local run of the same process with heptapod's own Pythia, for its
#    cross section and a look at the events. It is a check, not the reference: it runs
#    Pythia's default tune and PDF, not CP5 (NNPDF3.1 through LHAPDF), so expect sigma to
#    differ by several per cent from the jobs' GenXSecAnalyzer figure in section 6.
local_xs = None
try:   # tools.pythia needs heptapod's environment (tqdm, pythia8mc); without it, skip
    from tools.pythia.generate import PythiaFromRunCardTool
except ImportError as exc:
    PythiaFromRunCardTool = None
    print(f"2. local Pythia check not run: {exc} (install it, e.g. `python3 -m pip install --user "
          f"{exc.name or 'tqdm'}`, or pass --check-events 0)")
if args.check_events and PythiaFromRunCardTool:
    os.makedirs(f"{W}/pythia_check", exist_ok=True)
    open(f"{W}/pythia_check/check.cmnd", "w").write(
        "\n".join(["Beams:eCM = 13600.", *SETTINGS, "Next:numberCount = 0"]) + "\n")
    out = PythiaFromRunCardTool(base_directory=W).execute(
            data_dir="pythia_check/run", cmnd_path="pythia_check/check.cmnd",
            n_events=args.check_events, seed=args.seed, output_format="jsonl")
    if out.startswith("Error"):                     # e.g. no pythia8mc in this python
        print("2. local Pythia check not run:", out.splitlines()[0][:300])
    else:
        r = json.loads(out)
        local_xs = r["xsec"]["sigmaGen_pb"]
        print(f"local Pythia ({r['backend']}): {r['accepted']} events, sigma = "
              f"{local_xs:.4g} +- {r['xsec']['sigmaErr_pb']:.2g} pb", r.get("warnings", []))
        print([(s["name"], round(s["per_event"], 2)) for s in r["summary"]["top_species"]])
elif not args.check_events:
    print("2. skipped (--check-events 0)")

# 3. The run period's production steps, from McM. The fragment picks the chain: with no
#    ExternalLHEProducer, the period's GEN,SIM chain (the GS campaign), whose first step
#    is GEN,SIM. Every GS request of the period follows the same chain, so the tool
#    walks one of them; its own generator is replaced by our fragment in section 4.
c = json.loads(MCMChainTool(base_directory=W).execute(run_period=args.period,
                                                       fragment_path=frag["fragment_path"]))
if c.get("status") != "ok":
    raise SystemExit(f"MCMChainTool: {c.get('reason')}")
print(c["run_period"], c["campaign"], "conditions from", c["example_request"])
for st in c["steps"]:
    print(st["mcm_prepid"], st.get("parse_status"), st.get("step"), st.get("cmssw_release"),
          st.get("scram_arch"), st.get("parse_error", ""))
print(c.get("warnings", []))
if any(st.get("parse_status") != "ok" for st in c["steps"]):
    raise SystemExit("McM chain incomplete: see parse_error / warnings above.")

# 4. The cmsDriver cfgs for every step, written in the container (a few minutes).
#    pileup="none" drops the premix from the DIGI step and writes --pileup NoPileUp.
chain = dict(steps=c["steps"], prefix=PROC, events=PER_JOB, fragment_path=frag["fragment_path"],
             work_dir="chain", eventcontent_overrides={"NanoAOD": "NANOAODSIM"}, pileup=args.pileup)
d = json.loads(CMSDriverChainTool(base_directory=W).execute(**chain))
print(d["command"], d.get("warnings", []))
last = d["cfgs"][-1]
if not os.path.exists(f"{W}/chain/{last['cmssw_release']}/src/{last['python_filename']}"):
    d = json.loads(CMSDriverChainTool(base_directory=W).execute(**chain, run=True))
    print(f"{d['cfgs_written']} cfgs written, log {d['log']}")
    if d.get("returncode") or d.get("cfgs_missing"):
        raise SystemExit(f"cfg writing failed ({d.get('cfgs_missing')}):\n{d.get('log_tail', '')}")

# 5. One condor cluster; each job runs the whole chain, GEN-SIM to NanoAOD. Nothing to
#    transfer: the fragment is compiled into the cfg, and Pythia needs no input file.
steps = [{"cfg": f"{W}/chain/{x['cmssw_release']}/src/{x['python_filename']}",
          "cmssw_release": x["cmssw_release"], "scram_arch": x["scram_arch"],
          "output": x["fileout"]} for x in d["cfgs"]]
for st, x in zip(steps, d["cfgs"]):
    if (x.get("filein") or "").startswith("file:"):
        st["input"] = x["filein"][len("file:"):]     # deleted once the next step succeeds
submit_args = dict(steps=steps, n_jobs=args.jobs, first_seed=args.seed,
                   output_files=[d["cfgs"][-1]["fileout"]], request_memory_mb=6000,
                   events_per_job=PER_JOB,            # the GEN,SIM step's maxEvents, set per job
                   output_eos_dir=args.eos_dir, job_dir=f"jobs/{PROC}", submit=True)
# The tool records each submission in <job_dir>/heptapod_submission.json (before
# condor_submit runs) and refuses that job_dir afterwards, so a rerun cannot queue the
# same seeds twice; CondorJobStatusTool finds the cluster from job_dir alone. It also
# refuses seeds an earlier production of the same cfg in this --work used. Work
# directories from before the guard have a cluster_id file instead, still honoured.
legacy = f"{W}/jobs/{PROC}/cluster_id"
prod_submitted = os.path.exists(f"{W}/jobs/{PROC}/{SUBMISSION_RECORD}") or os.path.exists(legacy)

# 5a. Optional: one job of the whole chain on --test events, in jobs/<PROC>/test, its outputs
#     returned there (not to EOS). The production is submitted only once it has succeeded.
if args.test and not prod_submitted:
    tdir = f"jobs/{PROC}/test"
    old = f"{W}/{tdir}/cluster_id"
    if not (os.path.exists(f"{W}/{tdir}/{SUBMISSION_RECORD}") or os.path.exists(old)):
        out = CMSSWJobSubmitTool(base_directory=W).execute(**submit_args, test_events=args.test)
        if out.startswith("Error"):
            raise SystemExit(out)
        t = json.loads(out)
        print("test:", t.get("cluster_id"), t.get("warnings"))
        if not t.get("cluster_id"):
            raise SystemExit(f"condor_submit gave no cluster id for the test: {t.get('submit_stderr') or t.get('submit_stdout')}")
    out = CondorJobStatusTool(base_directory=W).execute(
            job_dir=tdir, wait_seconds=600,
            **({"cluster_id": open(old).read().strip()} if os.path.exists(old) else {}))
    if out.startswith("Error"):     # e.g. a submission that never reported its cluster id
        raise SystemExit(out)
    t2 = json.loads(out)
    print("test:", t2["cluster_id"], t2["counts"], t2.get("done"), t2.get("all_succeeded"), t2.get("generator"))
    if not t2.get("done"):
        raise SystemExit("Test job still running: run this again later.")
    if not t2.get("all_succeeded"):
        raise SystemExit(f"Test job failed; nothing submitted. Logs: {W}/{tdir}/logs\n"
                         + json.dumps(t2.get("error_log_tails", {}), indent=1)[:3000])
    print("test passed; submitting the production")

# 5b. The production.
if prod_submitted:
    print("already submitted from", f"{W}/jobs/{PROC}")
else:
    if EOS:   # the jobs' xrdcp may not create the directory, so make it once here
        subprocess.run(["xrdfs", EOS.group(1), "mkdir", "-p", EOS.group(2)], check=True)
    out = CMSSWJobSubmitTool(base_directory=W).execute(**submit_args)
    if out.startswith("Error"):     # e.g. the seeds of an earlier production of this cfg
        raise SystemExit(out)
    j = json.loads(out)
    print(j.get("cluster_id"), j.get("proxy"), j.get("warnings"))
    if not j.get("cluster_id"):
        raise SystemExit(f"condor_submit gave no cluster id: {j.get('submit_stderr') or j.get('submit_stdout')}")

# 6. Job status, the cluster read from the job_dir's record; schedd_name only if your
#    site needs it. Without a gridpack, the jobs' GenXSecAnalyzer is the sample's cross
#    section: Pythia's, with the CP5 tune and PDF.
out = CondorJobStatusTool(base_directory=W).execute(
        job_dir=f"jobs/{PROC}", wait_seconds=600,
        **({"cluster_id": open(legacy).read().strip()} if os.path.exists(legacy) else {}))
if out.startswith("Error"):
    raise SystemExit(out)
j2 = json.loads(out)
print("cluster", j2["cluster_id"], j2["counts"], j2.get("done"), j2.get("all_succeeded"))
if not j2.get("done"):
    raise SystemExit("Jobs still running: run this again later.")
g = j2.get("generator", {})   # GenXSecAnalyzer, added up over the jobs
xs = g.get("cross_section_pb")
print(f"cross section: jobs {xs} pb, local check {local_xs} pb "
      f"(filter efficiency {g.get('filter_efficiency')}, {g.get('events_generated')} events generated)")
if xs is None:
    xs = local_xs
    print("  no GenXSecAnalyzer figure in the job logs: section 7 uses the local check's.")
if xs is None:
    raise SystemExit("No cross section to normalize to: rerun with --check-events, or read the job logs.")

# 7. NanoAOD -> JSONL -> m(l, l) histogram of the two leading leptons, normalized to
#    100 fb^-1. For the default process it peaks at the Z mass.
if EOS:   # the NanoAOD is on EOS; the converter reads local files under W, so copy it back
    stem, ext = os.path.splitext(d["cfgs"][-1]["fileout"])
    for i in range(args.jobs):
        name = f"{stem}_{i}{ext}" if args.jobs > 1 else f"{stem}{ext}"   # one job keeps its name
        if not os.path.exists(f"{W}/jobs/{PROC}/{name}"):
            subprocess.run(["xrdcp", "-s", f"{args.eos_dir.rstrip('/')}/{name}", f"{W}/jobs/{PROC}/{name}"])
files = sorted(glob.glob(f"{W}/jobs/{PROC}/{PROC}_NanoAOD*.root"))
if not files:
    raise SystemExit(f"No NanoAOD files in {W}/jobs/{PROC}: check the job logs there.")
L = args.lepton
n = json.loads(NanoAODToJSONLTool(base_directory=W).execute(
        input_files=files, output_path="analysis/events.jsonl",
        collections={L: {"electrons": "Electron", "muons": "Muon"}[L]}))
h = json.loads(NormalizedHistogramTool(base_directory=W).execute(
        input_files=["analysis/events.jsonl"], variable="inv_mass",
        object=L, index=0, object2=L, index2=1,
        require={L: 2}, min_pt=25.0, bins=50, range_min=50.0, range_max=150.0,
        cross_section_pb=xs, luminosity_fb=100.0, n_generated=n["n_events"],
        output_path="analysis/histogram.json"))
for lo, hi, y in zip(h["bin_edges"], h["bin_edges"][1:], h["normalized_counts"]):
    if y:
        print(f"{lo:6.0f}-{hi:<6.0f} {y:.3g}")
