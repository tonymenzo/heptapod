---
name: setup
description: Configure the external software behind heptapod's gated bundles (Mathematica, FORM, MadGraph, Pythia, Sherpa, Rivet, Delphes, MaRTIn, LoopTools, Package-X). Ask the user which they want, locate or install each with their consent, register the paths with `tb config set`, and verify. Use when the user asks to set up, install or configure heptapod, or asks why a bundle or tool is missing.
---

# Setting up heptapod's external software

`tb install` installs heptapod and its Python dependencies. The physics
software heptapod drives through the system is installed separately, and
each program unlocks a bundle whose tools stay hidden until its path is
configured. This guide is for a coding agent acting on the user's behalf.
It also serves as a checklist for doing the setup by hand.

## Rules

- Ask before installing or downloading anything. State the step and its
  duration; each program needs its own confirmation.
- Prefer an existing install. Ask where it is before offering to build one.
- Configure through `tb config` only. Never edit `~/.toolbase/` or
  `toolkit.yaml` by hand, except for the Sherpa wheel line in step 3.
- Register paths with `--user`. Inside a project, `tb config set` defaults
  to the committed project layer, where machine-specific paths do not
  belong.
- End with a summary: what is configured, what was skipped, and the
  commands the user runs next (step 6).

## 1. Inspect

```bash
tb status
tb list -v
tb config show heptapod
tb config validate heptapod
```

`tb status` shows whether heptapod is active and which harness is wired.
A bundle header ending in `⚠ needs config: <key>` is waiting on that key.
A version row ending in `[subset: ...]` lists the bundles whose Python
dependencies were installed; `tb install <source> --bundle <name>` adds
another. Report which bundles are available and which are gated.

## 2. Choose

Show the user this table and ask which rows they want. For each, ask
whether an install exists and where.

| Software | Key | Bundles |
|---|---|---|
| Mathematica with WolframScript | `wolframscript_path` | `wolfram`, `eda`, `oneloop`; with other keys, `feynrules`, `packagex`, `oneloop_martin` |
| FeynRules | `feynrules_path` | `feynrules` |
| FORM | `form_path` | `form`, `algebra`, `ufoform`; with MaRTIn, `martin_run` |
| MaRTIn and QGRAF | `martin_path`, `qgraf_path` | `martin_run`, `oneloop_martin` (also need `form_path`) |
| LoopTools | `looptools_path` | `looptools` |
| Package-X | `packagex_path` | `packagex` |
| MadGraph5_aMC@NLO | `mg5_path` | `mg5`, `process_validation` |
| Pythia 8 | `pythia_path` | `pythia_cpp` |
| Sherpa 3 | `sherpa_path` | `sherpa`, `sherpa_cpp` |
| Rivet | `rivet_path` | `rivet` |
| Delphes | `delphes_path` | `delphes` |
| CLI agent for model review | `blank_agent_cmd` | `reverse` |

The `pythia` and `event_gen` bundles need no path where PyPI publishes a
`pythia8mc` wheel for the platform (<https://pypi.org/project/pythia8mc/#files>):
it is installed with the toolkit.

## 3. Locate or install

Each entry gives the file the path must contain and the install route.
Check the file exists before registering a path. Full recipes are in the
[usage guide](../../docs/usage.md#external-dependencies).

**Mathematica.** `wolframscript_path`: the `wolframscript` command or its
absolute path (`/Applications/Mathematica.app/Contents/MacOS/wolframscript`
on macOS). Test with `wolframscript -code 1+1`; activation, if requested,
is the user's to do. `eda`, `packagex` and `oneloop` also need FeynCalc
installed in Mathematica.

**FeynRules.** `feynrules_path`: the directory holding `FeynRules.m`.
Download the current release from <https://feynrules.irmp.ucl.ac.be/>
and unpack.

**FORM.** `form_path`: the `form` executable, or the directory holding
`form` and `tform`. `brew install form` on macOS; on Linux, the release
tarball from <https://github.com/form-dev/form/releases>. Version 5.0 or
later.

**MaRTIn and QGRAF.** `martin_path`: a checkout of
<https://gitlab.com/manstam/martin>, holding `martin.py`. `qgraf_path`:
the `qgraf` executable, built from
<http://cefema-gt.tecnico.ulisboa.pt/~paulo/qgraf.html>. GNU awk must be
on `PATH`.

**LoopTools.** `looptools_path`: the install prefix, holding
`include/clooptools.h` and `lib/libooptools.a`. Needs `gfortran`.

```bash
FFLAGS="-O3 -fPIC" ./configure --prefix=/path/to/looptools-install
make && make install
```

**Package-X.** `packagex_path`: the directory holding `OneLoop.m`, which
FeynHelpers ships at `ExternalTools/OneLoopFromPackageX`.

```bash
git clone https://github.com/FeynCalc/feynhelpers.git
```

**MadGraph5_aMC@NLO.** `mg5_path`: the unpacked directory holding
`bin/mg5_aMC`. Download the current tarball from
<https://launchpad.net/mg5amcnlo> and unpack. Needs `gfortran` at run time.

**Pythia 8.** `pythia_path`: an install prefix holding `bin/pythia8-config`
(an in-source build after `make` qualifies). Download from
<https://pythia.org/>, then `./configure` and `make`; add `--with-python`
for the Python-interface tool to use this build. The C++ tools need a C++
compiler on `PATH`.

**Sherpa 3.** `sherpa_path`: an install prefix holding `bin/Sherpa` and
`bin/Sherpa-config`. Build following
<https://sherpa-team.gitlab.io/sherpa/master/getting-started.html>; this
takes up to an hour and most hadron-collider cards need LHAPDF. Where PyPI
publishes a `sherpa-mc` wheel for the platform and Python version
(<https://pypi.org/project/sherpa-mc/#files>), the wheel is an alternative:
in a source checkout, uncomment the `sherpa-mc` line under the `sherpa`
bundle in `toolkit.yaml` and run `tb install .`. Elsewhere pip would
compile Sherpa from source; leave the line alone.

**Rivet.** `rivet_path`: an install prefix holding `bin/rivet-config`.

```bash
conda create -n rivet -c conda-forge rivet   # rivet_path: <conda base>/envs/rivet
```

**Delphes.** `delphes_path`: a build directory holding `DelphesHepMC3` and
`cards/`. Build <https://github.com/delphes/delphes> with ROOT and HepMC3.

**Model review agent.** `blank_agent_cmd`: a command template for any CLI
agent, with `{output}` for the file it writes its answer to; see
`tools/reverse/README.md`. Use a different model from the one doing the
main work.

## 4. Confirm

Before registering a path, run the program it points at. This is the
check the agent can make in the current session.

| Program | Command |
|---|---|
| Mathematica | `wolframscript -code 1+1` |
| FORM | `form -v` |
| Pythia 8 | `<pythia_path>/bin/pythia8-config --version` |
| Sherpa 3 | `<sherpa_path>/bin/Sherpa-config --version` |
| Rivet | `<rivet_path>/bin/rivet-config --version` |
| MadGraph | `<mg5_path>/bin/mg5_aMC --version` |
| Delphes | `<delphes_path>/DelphesHepMC3` prints its usage |
| FeynRules, LoopTools, Package-X, MaRTIn, QGRAF | the named file exists |

## 5. Register

```bash
tb config set heptapod form_path /opt/homebrew/bin/form --user
tb config set heptapod pythia_path /path/to/pythia8 --user
tb config validate heptapod
tb list -v
```

The gated headers lose their warning.

## 6. Hand over

The new tools are not callable in this session: the server enumerates
tools when it starts. Tell the user what remains, from what `tb status`
showed:

```bash
tb activate heptapod            # if heptapod, or the bundle, is not active
tb connect claude-code          # if no harness is wired; or codex, opencode, antigravity
```

Then they restart the agent session. A tool that fails afterwards names
the path it tried; correct the key and run `tb config validate heptapod`.
