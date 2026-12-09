# The heptapod image

`container/Dockerfile` builds the environment heptapod's tools run in when it
is installed with `tb install heptapod --container`. It carries the external
software the bundles drive, already configured, so nothing has to be installed
or registered with `tb config set`. A plain `tb install heptapod` still builds a
venv and uses software you install yourself.

| Tag | Contents |
|---|---|
| `ghcr.io/tonymenzo/heptapod:<version>` | everything below (`full`) |
| `ghcr.io/tonymenzo/heptapod:<version>-core` | Python and heptapod's Python dependencies, MG5_aMC, Pythia 8, LHAPDF (with `NNPDF23_lo_as_0130_qed`, `NNPDF31_nnlo_as_0118`), HepMC3, FastJet, GCC and gfortran |
| `full` adds | ROOT, Delphes, Rivet and YODA, Sherpa, FORM, LoopTools with heptapod's driver, MaRTIn, TeX Live with LuaLaTeX, TikZ-Feynman and latexmk |

Both are built for `linux/amd64` and `linux/arm64`, so they run natively on
Linux and on Apple Silicon, and under Apptainer on clusters. The image holds
no heptapod code: toolbase mounts the installed toolkit when it serves it.

## Using it

```sh
tb install heptapod --container                    # the full image for this release
tb install heptapod --image ghcr.io/tonymenzo/heptapod:3.16.0-core   # the smaller one
tb exec heptapod -- mg5_aMC --help                 # any program in the image
tb shell heptapod                                  # a shell in the image
```

The image tells toolbase where each program is (`/etc/toolbase/config.yaml`,
from `config-core.yaml` or `config-full.yaml` here), so the bundles that need
them are available at once. A value set with `tb config set heptapod ...`
overrides the image's.

## What is not included

- **Mathematica / Wolfram Engine** (the `wolfram`, `feynrules`, `eda`,
  `packagex`, `oneloop` and `oneloop_martin` bundles). It is Wolfram's software
  and cannot be redistributed. Without it these bundles stay unavailable and
  everything else works. Two ways to add it:
  - Build `Dockerfile.wolfram` yourself. It adds the Wolfram Engine (from
    Wolfram's own image, under Wolfram's licence terms) and FeynRules, then:
    ```sh
    docker build -f container/Dockerfile.wolfram -t heptapod:wolfram .
    tb install heptapod --image heptapod:wolfram
    tb exec heptapod -- wolframscript -activate   # once, with your Wolfram ID
    ```
    Wolfram publishes the engine for `linux/amd64` only; on Apple Silicon the
    image runs under emulation.
  - On a Linux cluster with Mathematica installed, point heptapod at it:
    `tb config set heptapod wolframscript_path /path/to/wolframscript`. Paths
    you set are mounted into the container; add others the install needs with
    `TOOLBASE_CONTAINER_BINDS`.
- **QGRAF** (`martin_run`, `oneloop_martin`): its terms of use do not clearly
  permit redistribution. Set `qgraf_path` to your own copy.
- **Package-X** (`packagex`): set `packagex_path` to the directory holding
  `OneLoop.m`.

## Building and releasing

```sh
docker build -f container/Dockerfile --build-arg FLAVOR=full -t heptapod:full .
docker build -f container/Dockerfile --build-arg FLAVOR=core -t heptapod:core .
docker run --rm --user 1000:1000 -e HOME=/tmp heptapod:full heptapod-check full
```

The build ends by running `container/check.sh` (installed as
`heptapod-check`), which runs each program the flavour promises: it compiles
and runs a Pythia event, has MG5 output a process, typesets a Feynman diagram,
and so on. `.github/workflows/container.yml` builds both flavours for both
architectures on a release tag, repeats the check as an unprivileged user, and
publishes the tags above.

A release bumps the image tag in `toolkit.yaml` (`environment.container.image`)
with `version`. Conda package versions are pinned in `environment-*.yml` to a
set that solves on both architectures; bump them together and re-solve both.
