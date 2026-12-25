---
name: condor
bundle: condor
description: Run CMSSW work on HTCondor rather than interactively — the default for any cmsRun job past a quick check. Use whenever the user mentions condor, condor_submit, condor_q, batch jobs, JDL/submit files, grid/farm submission, splitting a production across jobs, or asks why a batch job is held, idle, or produced identical events. Also use proactively before running cmsRun for more than a few hundred events, before a multi-step GEN-SIM → NanoAOD chain, when the tool server runs on a laptop and condor is on a login node reached over ssh (remote_host, e.g. an ~/.ssh/config alias for cmslpc), and whenever a job needs a file from a personal work area — the worker node cannot see /uscms_data, $HOME, or POSIX EOS, which is the single most common cause of batch failures that never occur interactively.
---

# Running CMSSW on HTCondor

**Batch is the default.** For anything beyond a short interactive check, CMSSW
work belongs on HTCondor: `cmsRun` is single-threaded by default, GEN-SIM
dominates the cost of a production chain, and the work splits cleanly by random
seed. Running it interactively ties up a login node for hours and does not
scale past one sample.

Use `CMSSWJobSubmitTool` (bundle `condor`), which defaults to `use_condor=True`
and encodes the failure modes below. Setting `use_condor=False` emits an
equivalent local run script — the documented escape hatch, for a five-event
sanity check or when debugging the cfg itself.

```
cmsDriver.py --no_exec --python_filename step1_cfg.py ...
        │
        ▼
CMSSWJobSubmitTool ──▶ submit.jdl + run_cmssw.sh   (condor_submit with submit=True)
        │
        ▼
CondorJobStatusTool ──▶ counts, hold reasons, error-log tails
```

## The one fact that dictates job design

The worker node is not your shell. The job runs inside an apptainer container
started with `--contain`, which binds only `/cvmfs`, `/etc/hosts` and
`/etc/grid-security`:

| | |
|---|---|
| `/cvmfs` | present — `cmsset_default.sh`, `scram`, `cmsRun`, cvmfs gridpacks all work |
| `/uscms_data`, `$HOME`, POSIX `/eos` | **absent** |
| `$PWD` | condor scratch, empty at start, TB-scale free |
| `$X509_USER_PROXY` | present if you ship a proxy |

So a job cannot open anything in your work area. Every input arrives via
`transfer_input_files`, from `/cvmfs`, or over xrootd — and a cfg holding an
absolute path to a gridpack in your scratch area will fail on the worker
having run fine interactively. `CMSSWJobSubmitTool` scans the cfg for exactly
this and warns before you submit. The gridpack an `ExternalLHEProducer` names
is the one exception it fixes itself: a file under `/uscms_data`, `$HOME` or
POSIX `/eos` that exists on the submit host is added to `transfer_input_files`,
with a warning that says so, and the job patch points the producer at the copy.

Measured details, and a probe job for re-verifying them at another site, are in
`references/lpc_environment.md`.

## Seven silent failures the tool exists to prevent

Every one of these produces a job that exits 0 and writes a plausible file.

**1. Unseeded jobs — identical physics.** `queue 100` without per-job seeds
gives 100 identical copies of the same events. Nothing errors; the merged
sample simply has a hundredth of the statistics it appears to. The generated
wrapper derives `SEED = first_seed + $(Process)` and from it gives *every*
module registered with `RandomNumberGeneratorService` (`generator`,
`externalLHEProducer`, `VtxSmeared`, `g4SimHits`, `mix`, whatever the cfg has)
a seed of its own, hashed from the job seed, the step's process name and the
module label. The same number in every module is the quieter half of this
mistake: same-type engines then run identical random sequences, correlating the
generator, vertex smearing, Geant4 and pileup mixing within each event.
`first_seed` ranges of two productions must not overlap, or the second repeats
the first one's events. The tool logs every submission's seeds in
`base_directory/condor_submissions.jsonl` and refuses an overlap with an earlier
production of the same generation cfg, naming the first free seed.

**1b. Seeded jobs — identical event IDs.** Distinct physics is *not* enough,
and this is the half that gets missed. `EmptySource` numbers events
`(run 1, lumi 1, event 1..N)` regardless of any RNG seed, so N genuinely
different jobs still emit colliding identifiers. Nothing complains until those
files are chained into a later step, where PoolSource's duplicate check
discards all but the first — opening and closing each of the others within the
same second and saying so only at information level:

```
Duplicate Events found in entire set of input files.
The duplicate will be skipped.
some events were skipped because of duplicate checking.
```

Five 20-event jobs then yield a valid, correct-looking 20-event AODSIM. The
wrapper therefore also sets `firstLuminosityBlock` per job — unconditionally
for an `EmptySource`, because `cmsDriver` does not write that parameter and a
`hasattr` guard silently skips it.

**The check that catches both:** count events in the merged output and compare
against `n_jobs × events_per_job` *before* running anything downstream. Neither
failure shows up in a log.

**2. Unset `transfer_output_files`.** The default returns every new file in the
job's scratch directory. Since the wrapper runs `cmsrel` there, that is a
multi-GB release area copied back per job. The generated JDL always sets the
directive explicitly, and sets it *empty* rather than omitting it when staging
out to EOS.

**3. Wrong container for the release.** Default image is EL9. An
`el8_amd64_gcc10` release needs EL8, and the symptom is a missing-library error
that never mentions the image. Interactively the fix is `cmssw-el8`; in a job
it is a ClassAd, `+ApptainerImage`. The tool derives it from `scram_arch` and
refuses an arch it does not recognize rather than guessing.

**4. A submit directory the schedd cannot read.** Submission is often
load-balanced across schedd hosts separate from your login node, and the schedd
reads `transfer_input_files` itself. A submit directory on node-local disk
(`/tmp`) fails with `(errno 2) No such file or directory` — which reads as a
missing file and is not. The tool rejects such a `job_dir`;
`allow_nonshared_submit_dir=True` overrides it where the heuristic is wrong.

**5. A gridpack path that is right on both sides and wrong in the job.**
`ExternalLHEProducer`'s helper does `mkdir lheevent; cd lheevent` *before*
`tar -xaf ${path}`, so a bare filename resolves inside `lheevent/` where the
tarball is not — while a submitting-node absolute path names a filesystem the
container never mounted. Both die minutes in, during Geant4 init, as a
`FileOpenError` on `cmsgrid_final.lhe` that names neither cause. The job patch
rewrites any `externalLHEProducer.args` entry whose basename was transferred
into scratch to that file's absolute location, leaving genuine `/cvmfs` paths
alone. Do **not** "fix" such a path to a bare filename by hand.

**6. Output names that don't survive the hop between stages.** The `_<Process>`
suffix that keeps N jobs' outputs apart is wrong for a fan-of-one: the next
stage's cfg was written by `cmsDriver --filein file:X.root` and cannot open
`X_0.root`, dying at PoolSource construction with a bare "No such file or
directory". The tool suffixes only when `n_jobs > 1`, so a single-job stage
emits exactly the name cmsRun was told to write.

**7. Grepping the wrong stream for completion.** cmsRun writes
`TimeReport> Time report complete` to **stderr**. Under condor that is the
job's `.err` file, so a guard pointed at `.out` finds nothing and condemns
every healthy job. For a GEN step, the event count is the trustworthy check.

## Splitting a production chain

Costs are not uniform. Representative wall times for 100 events of a private
BSM sample: GEN-SIM ~3900 s, DIGI-HLT ~410 s, RECO ~570 s, MiniAOD and NanoAOD
negligible. Therefore:

- **Split GEN-SIM by seed** — one job per few hundred events. This is the step
  that needs the farm.
- **Chain the cheap steps inside one job** rather than paying `cmsrel` and file
  transfer five times over. One wrapper running GEN-SIM → … → NanoAOD on its
  own slice, emitting only the NanoAOD, is usually the right granularity.
  **Steps in different releases go in that one job too**, with `steps=[...]`
  (each step in its own release, in a subshell), not one cluster per release:
  a job starts in an empty scratch directory, and clusters pass no files to
  each other. Seen at LPC: a GS→AOD cluster and a MiniAOD→NanoAOD cluster,
  whose every job failed on the missing AOD. The tool now refuses a cfg whose
  source reads a relative `file:` that no earlier cfg in the job writes and
  that is not transferred in. `CMSDriverChainTool`'s `job_submit` gives the
  `steps` and `output_files` for its chain.
  In `steps` mode each step's input is deleted once the step succeeds; one
  named in `output_files` (the AOD, say) is kept and returned with the rest.
  An `ExternalLHEProducer` gridpack under a path the worker cannot see is
  added to `transfer_input_files` in this mode as in `cfg_files` mode.
- **Premix DIGI needs the network.** The pileup library is read over xrootd, so
  those jobs need a valid proxy and show wide wall-time scatter. Start at
  `request_memory_mb=8000`.
- **Merge at the end** with `hadd`, or `edmCopyPickMerge` for EDM files.

## Before submitting

1. **Does the chain run at all, on a batch node?** Pass `test_events=N` (a few
   tens of events) with otherwise the production's arguments: the tool writes a
   ONE-job cluster of the whole chain in `<job_dir>/test`, with its outputs
   returned there instead of staged to EOS, so it never mixes with the
   production. Submit it, follow it with
   `CondorJobStatusTool(job_dir="<job_dir>/test")`, then submit the production
   without `test_events`. Unlike `use_condor=False`, this tests the worker's
   environment too: file transfer, the container, the proxy. A chain bug costs
   one job instead of N.
2. **Is every input reachable from the worker?** Gridpack, fragment, and any
   input file: transferred, on `/cvmfs`, or via xrootd. Heed the tool's
   reachability warnings — they are the commonest batch-only failure.
3. **Is the arch right?** `scram_arch` must be the one the release was built
   for, and must match the gridpack's (pitfall P6 in the `cmssw` skill).
4. **Is there a proxy, of the right kind, with enough life?** A plain grid
   proxy is enough to write your own EOS area but is **rejected** for reading
   CMS central data such as the premix pileup library, which needs VOMS
   attributes. Check `voms-proxy-info -all | grep ^VO` shows `cms`, not just
   that a proxy exists — the EOS test passes either way, so the failure only
   appears once a premix job is eight minutes in. `voms-proxy-init` needs a
   TTY, so it cannot be run from an agent session:
   `voms-proxy-init -rfc -voms cms -valid 192:00`.
   The tool checks both lifetimes, the proxy's and its VOMS attributes', with
   `voms-proxy-info`, falling back to `openssl` for the proxy alone. It checks
   them against `min_proxy_hours`, which defaults to 72 h, or to
   `max_wall_time_mins` + 24 h if that is longer. It refuses `submit=True` if
   either lifetime is too short; with `submit=False` it only warns. The two can
   differ: the proxy may still be valid after its VOMS attributes have lapsed,
   and premix reads fail anyway. Each job also logs `proxy seconds left` at
   start-up, so an auth failure partway through can be matched against expiry.
5. **Where does output go?** Small outputs come back through the schedd;
   anything large should `xrdcp` to EOS via `output_eos_dir`, which also
   empties `transfer_output_files`. `output_files` defaults to what the last
   cfg's output modules write (`fileName` in each `cms.OutputModule`); a name
   no cfg in the job writes is refused. HTCondor would run each job to the
   end and then hold it ("Transfer output files failure ... No such file").
   Seen at LPC: a test job with the old `step1.root` default, and a cluster
   asking for the NanoAOD from cfgs that stopped at AOD.
6. **Do the seeds differ?** Automatic here, but verify if you hand-edit the
   wrapper. Also avoid seed 0, which Pythia8 reads as "seed from the clock".
7. **How many events does each job make?** Pass `events_per_job`: each job
   then sets its generation step's `maxEvents` and its `ExternalLHEProducer`
   `nEvents` to that number when it runs, so the cfgs need not be rewritten to
   change it and the gridpack makes exactly the events used. Without it the
   cfg's own numbers stand, and the fragment's `nEvents` must then match
   cmsDriver's `-n` by hand.

Each job also adds a `GenXSecAnalyzer` to the step that has a `generator`.
`CondorJobStatusTool` (with `job_dir`) adds its reports up over the jobs as
`generator`: events generated and passed, the filter efficiency, the cross
section before the filter, and the sample's cross section (`cross_section_pb`,
with `cross_section_err_pb`). Use these rather than combining the jobs' numbers
by hand. While some jobs have not reported, `generator` has `partial`
("partial: 1 of 2 jobs") next to `jobs_reporting` and `jobs_expected`: that
number is not yet the sample's. The jobs are weighted by the events each
generated, and so are their errors. Do not use inverse-variance weights: a job's error scales with its own
estimate, so 1/err² favours the jobs that came out low and biases the sum low.
That is the only cross section a Pythia-only sample has; for a gridpack sample
it is the one after the generator filter, not the gridpack's. CMSSW prints an
event count only for samples WITH a generator filter, so each job's own
`[heptapod] events this job: N` line supplies it otherwise. `generator` also
gives the fraction of negative-weight events and warns when it is not zero:
then every histogram must weight events by `genWeight`.

## Running

```python
# Default: HTCondor. Writes submit.jdl + run_cmssw.sh, submits nothing.
CMSSWJobSubmitTool(
    cfg_file="step1_cfg.py",
    cmssw_release="CMSSW_12_4_8",
    scram_arch="el8_amd64_gcc10",     # -> cms:rhel8 image
    n_jobs=50,
    first_seed=1000,                  # jobs get 1000..1049
    # output_files: default, the files step1_cfg.py's output modules write
    transfer_input_files=["model_gridpack.tar.xz"],
    job_dir="condor_jobs/gensim",     # must be on shared storage
    request_memory_mb=4000,
)
```

Then check the files and call again with the same arguments and
`submit=True`. Submission is left explicit because it is the step that
consumes shared resources. **Do not run `condor_submit` yourself.** Each job
takes `heptapod_submission.json` with it, and exits at once (code 87, "not
submitted by CMSSWJobSubmitTool") unless that record names its cluster. A
cluster submitted by hand would skip the seed and one-cluster-per-job_dir
checks and leave no record. Seen at LPC: an agent wrote two job directories
with `submit=False` and submitted both by hand.

A job_dir holds one cluster. Submitting leaves `heptapod_submission.json` in it,
written before `condor_submit` runs, and the tool then refuses that job_dir.
If a submit call times out or its answer is lost, do not call it again:
`CondorJobStatusTool(job_dir=...)` reads the cluster id from the record. Pass
`resubmit=True` only after `condor_q` shows the old cluster is gone. The
record also keeps the schedd that `condor_submit` names ("Attempting to
submit jobs to lpcschedd6.fnal.gov" at LPC) as `schedd_name`.

```python
CondorJobStatusTool(cluster_id="30052257", job_dir="condor_jobs/gensim")
```

An empty result is ambiguous — the cluster either finished or lives on another
schedd. With `job_dir`, the tool also reads HTCondor's own job log
(`logs/job.<cluster>.log`), written wherever the jobs run: it reports
`job_log` counts, the hold reasons, and each finished job's exit code even
after the jobs have left the queue. If `condor_q` sees nothing but the log has
jobs that never ended, `done` stays false and the note says the cluster is on
another schedd. Leave `schedd_name` out: with `job_dir`, or with only the
`cluster_id` of a cluster in `condor_submissions.jsonl`, the tool takes it
from the submission record, else from the job log's submit event
(`alias=lpcschedd5.fnal.gov`), and reports `schedd_name_from`. Either wins
over a `schedd_name` passed in, with a warning. The schedd is not the worker
node that `condor_q`'s `RemoteHost` names (`slot1_23@cmswn2204.fnal.gov`).
Given that name, LPC's `condor_q` says "All queues are empty" and exits 0. The
tool shows that as `condor_q_said` and says the name is probably a worker. This
matters at LPC, whose `condor_history` and `condor_tail` refuse to run without
`-name`: they print the refusal on stdout and exit 1. The tool reports that as
`history_error` or in `live_stdout_missing`, never as the job's output. It also
passes the cluster's job count as `condor_history -limit`, which took a query
at LPC from 22 s to 0.3 s.

`wait_seconds` is cut to fit `call_budget_seconds` (default 55, under
toolbase's 60 s), leaving room for `condor_history` and the tails; the result
then has `wait_capped`. Call again to keep waiting. `running_for_s` gives each
running job's time since it started (`JobCurrentStartDate`):
`RemoteWallClockTime` stays 0 until a run ends.

**A quiet job log is not a hung job.** HTCondor writes an image-size or
memory update to the job log only now and then, so a running job can go quiet
there for most of its run. Seen at LPC: a 10-event test chain showed nothing
new for 33 minutes and was still running. Read its live stdout first
(`tail_running=20`, which shows the step it is on) before concluding it is
stuck, and call it hung only once that stdout stops moving.

### From a laptop: `remote_host`

The tool server can run on a laptop while condor runs on a login node. Pass
`remote_host`, either `user@host` or an `~/.ssh/config` alias such as `lpc`:

- The job files are written locally, then rsynced flat into `remote_dir`,
  which defaults to `~/heptapod_jobs/<job_dir>`: one directory per job_dir.
  `submit=True` checks that directory over ssh first and refuses one that
  holds another job_dir's `submit.jdl`, because condor reads the wrapper there
  at each job start and that cluster's idle jobs would run the new one.
- `proxy_path` names a proxy **on the remote host**; the tool copies no
  credentials. Make it beforehand:
  `ssh -t lpc 'voms-proxy-init -rfc -voms cms -valid 192:00'`.
- ssh runs with `BatchMode=yes`, so any login that needs no prompt works: a
  Kerberos ticket from `kinit` on the laptop, a key, or an open ControlMaster
  connection. A password prompt is a failure, not a hang.
- `CondorJobStatusTool(job_dir=...)` takes `remote_host` and `remote_dir` from
  the submission record and rsyncs `logs/job.<cluster>.*` back into
  `job_dir/logs` before reading them, so the job log, error tails and cross
  section work as for a local cluster. Check `remote_logs.fetched`: `false`
  means the logs shown are stale or missing, not that the jobs wrote none.
- `PremixFileListTool` and `MCMChainTool` take the same `remote_host` and run
  `dasgoclient` there, after sourcing `cmsset_default.sh`.

Still local: the input-path checks (anything under `/uscms_data`, `$HOME` or
POSIX EOS) look at the laptop's disk, and the `use_condor=False` run script
needs `cmssw-el8` and cvmfs on the machine that runs it.

Debugging by hand:

```bash
condor_q -name <schedd> <cluster> -af JobStatus HoldReason
#   1 idle  2 running  3 removed  4 completed  5 held
condor_q -better-analyze -name <schedd> <cluster>   # why is it not matching?
condor_ssh_to_job <cluster>.<proc>                  # shell into a RUNNING job
condor_history <cluster>
```

`condor_ssh_to_job` is the fastest way to settle an environment question — it
drops you in the job's scratch directory inside the same container. It is not
installed everywhere (an opportunistic pool's login node may lack it); there,
use `condor_tail` for live stdout or the probe job in
`references/lpc_environment.md`.

## Reference files

- **`references/lpc_environment.md`** — the measured worker-node environment
  (what is and is not mounted, the image ClassAd, EOS stage-out with a plain
  grid proxy), the hand-written JDL and wrapper equivalents of what the tool
  generates, and a probe job for re-verifying all of it at another site.

## Related skills

- **`cmsconnect`** — the same work on an opportunistic pool reached over
  ssh: forced site/wall-time defaults, no shared filesystem, one release chain
  per job, and Premix files that must be resident at the site read from.
- **`cmssw`** — building the gridpack and writing the GEN fragment that
  produce the cfg submitted here, plus the pitfalls that make a cfg wrong
  before batch is even involved.
- **`central-production`** — reproducing an official dataset's chain; its
  per-step `cmsDriver` commands are the natural input to this skill, as one
  job of `steps` (its `job_submit`), not one cluster per step.
