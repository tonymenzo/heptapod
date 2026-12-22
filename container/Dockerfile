# syntax=docker/dockerfile:1
#
# Dockerfile is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
#
# The environment heptapod's tools run in under toolbase
# (`tb install heptapod --container`). FLAVOR selects what it carries:
#
#   core  Python with heptapod's dependencies, MG5_aMC, Pythia 8, LHAPDF,
#         HepMC3, FastJet, and the compilers MG5 and the C++ tools build with.
#   full  core plus ROOT, Delphes, Rivet, Sherpa, FORM, LoopTools, MaRTIn and
#         TeX Live (LuaLaTeX, TikZ-Feynman, latexmk).
#
# Build from the repository root:
#
#   docker build -f container/Dockerfile --build-arg FLAVOR=full -t heptapod:full .
#
# The image holds no heptapod code; toolbase mounts the installed toolkit at
# serve. /etc/toolbase/config.yaml tells toolbase where each program is.
# Mathematica is not included (see container/README.md).

ARG FLAVOR=full
ARG MICROMAMBA_IMAGE=mambaorg/micromamba:2.10.0-debian13-slim

# ── base: system packages and the conda prefix on PATH ──────────────────────
FROM ${MICROMAMBA_IMAGE} AS base
USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# toolbase runs commands directly and Apptainer ignores entrypoints, so the
# environment cannot rely on activation: its paths are set here, the variables
# its packages' activation scripts export are mirrored below (heptapod-check
# fails the build if one is missing), and its libraries are made visible to
# the loader so programs compiled at run time (by MG5, say) find them.
ENV MAMBA_ROOT_PREFIX=/opt/conda \
    CONDA_PREFIX=/opt/conda \
    PATH=/opt/pythia8/bin:/opt/conda/bin:$PATH \
    LHAPDF_DATA_PATH=/opt/conda/share/LHAPDF \
    PYTHIA8DATA=/opt/pythia8/share/Pythia8/xmldoc
# fetch URL SHA256: a source archive on stdout, only if it is the one this
# recipe was written against. A new version needs its checksum beside it.
RUN printf '%s\n' '#!/bin/bash' 'set -euo pipefail' 'tmp="$(mktemp)"; trap "rm -f \"${tmp}\"" EXIT' \
      'curl -fsSL "$1" -o "${tmp}"' \
      'echo "$2  ${tmp}" | sha256sum -c --status - || { echo "fetch: checksum mismatch for $1" >&2; exit 1; }' \
      'cat "${tmp}"' > /usr/local/bin/fetch \
 && chmod 0755 /usr/local/bin/fetch
ENTRYPOINT []
CMD ["/bin/bash"]

# ── env-core / env-full: every conda package, before anything pip installs ─
FROM base AS env-core
COPY container/environment-core.yml /tmp/build/
RUN micromamba install -y -n base -f /tmp/build/environment-core.yml \
 && micromamba clean -afy \
 && echo /opt/conda/lib > /etc/ld.so.conf.d/00-conda.conf \
 && ldconfig

FROM base AS env-full
# TeX for notes and Feynman diagrams (TikZ-Feynman lays out with LuaLaTeX),
# installed before the conda libraries join the loader's search path.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      latexmk texlive-latex-base texlive-latex-recommended texlive-latex-extra \
      texlive-fonts-recommended texlive-luatex texlive-pictures texlive-science \
 && rm -rf /var/lib/apt/lists/*
COPY container/environment-core.yml container/environment-full.yml /tmp/build/
RUN micromamba install -y -n base \
      -f /tmp/build/environment-core.yml -f /tmp/build/environment-full.yml \
 && micromamba clean -afy \
 && echo /opt/conda/lib > /etc/ld.so.conf.d/00-conda.conf \
 && ldconfig

# FORM, built for the generic target so the image runs on any CPU.
ARG FORM_VERSION=5.0.2
ARG FORM_SHA256=90a3fbc31a31de50a181e63ce222d0224642a5916fdbb25373913558a6d6921a
RUN fetch "https://github.com/form-dev/form/releases/download/v${FORM_VERSION}/form-${FORM_VERSION}.tar.gz" \
      "${FORM_SHA256}" | tar -xz -C /tmp \
 && cd "/tmp/form-${FORM_VERSION}" \
 && CPPFLAGS=-I/opt/conda/include LDFLAGS=-L/opt/conda/lib \
      ./configure --prefix=/opt/form --disable-native \
        --with-gmp=/opt/conda --with-mpfr=/opt/conda --with-zlib=/opt/conda \
        --with-zstd=/opt/conda --with-flint=/opt/conda \
 && make -j"$(nproc)" \
 && make install \
 && rm -rf "/tmp/form-${FORM_VERSION}"

# LoopTools, position-independent as heptapod's driver needs, and the driver
# itself, built from this release's source so the tools never write here.
ARG LOOPTOOLS_VERSION=2.16
ARG LOOPTOOLS_SHA256=4113467575db3a14405d62d9e516b3b90410b73ea8d20c8eb8d70a30fc5cc9cb
COPY scripts/build_looptools_driver.sh /tmp/build/heptapod/scripts/
COPY tools/oneloop/looptools_driver.c /tmp/build/heptapod/tools/oneloop/
RUN fetch "https://www.feynarts.de/looptools/LoopTools-${LOOPTOOLS_VERSION}.tar.gz" \
      "${LOOPTOOLS_SHA256}" | tar -xz -C /tmp \
 && cd "/tmp/LoopTools-${LOOPTOOLS_VERSION}" \
 && FC=gfortran CC=gcc CXX=g++ FFLAGS=-fPIC ./configure --prefix=/opt/looptools \
 && make -j"$(nproc)" \
 && make install \
 && CC=gcc FC=gfortran /tmp/build/heptapod/scripts/build_looptools_driver.sh /opt/looptools \
 && rm -rf "/tmp/LoopTools-${LOOPTOOLS_VERSION}"

# MaRTIn, at a fixed revision. Writable: it runs in its own tree.
ARG MARTIN_REVISION=21b1b153c079d42eae4c2f660b8c221a8448ea94
RUN git init -q /opt/martin \
 && git -C /opt/martin fetch -q --depth 1 https://gitlab.com/manstam/martin.git "${MARTIN_REVISION}" \
 && git -C /opt/martin checkout -q FETCH_HEAD \
 && rm -rf /opt/martin/.git \
 && chmod -R a+rwX /opt/martin

# Delphes, built against this image's ROOT. conda-forge's Delphes is tied to
# an older ROOT and Pythia, so it would hold both back. Built in its own
# tree, which is the layout heptapod expects: DelphesHepMC3 beside cards/.
ARG DELPHES_VERSION=3.5.1
ARG DELPHES_SHA256=b60d26d2ee2c84b58fbf2cf397fabd0ef3e89d3a0546d843c4ada82cc802d787
RUN fetch "https://github.com/delphes/delphes/archive/refs/tags/${DELPHES_VERSION}.tar.gz" \
      "${DELPHES_SHA256}" | tar -xz -C /opt \
 && mv "/opt/delphes-${DELPHES_VERSION}" /opt/delphes \
 && cd /opt/delphes \
 && make -j"$(nproc)" HAS_PYTHIA8= \
 && rm -rf tmp \
 && test -x /opt/delphes/DelphesHepMC3 \
 && test -f /opt/delphes/cards/delphes_card_CMS.tcl \
 && echo /opt/delphes > /etc/ld.so.conf.d/10-delphes.conf \
 && ldconfig

# What the full environment's activation scripts export (ROOT, glib, libxml2),
# mirrored because nothing activates the environment; heptapod-check compares.
ENV ROOTSYS=/opt/conda \
    XDG_DATA_DIRS=/opt/conda/share:/usr/share \
    XML_CATALOG_FILES="file:///opt/conda/etc/xml/catalog file:///etc/xml/catalog"

# ── heptapod: Python dependencies, MG5_aMC, PDF sets, toolbase config ───────
FROM env-${FLAVOR} AS heptapod
ARG FLAVOR

# Pythia 8, built against the image's LHAPDF, HepMC3 and FastJet, with its
# Python extension. It is the Pythia heptapod uses (pythia_path, PYTHIA8DATA,
# pythia8-config first on PATH, its library first for the loader). The full
# image also holds conda-forge's older Pythia, which its ROOT links; nothing
# else should reach it. The extension is linked with /opt/conda/lib ahead of
# its own lib/ in its search path, which would bind it to that older library,
# so the path is set again after the install.
ARG PYTHIA_VERSION=8318
ARG PYTHIA_SHA256=a7fe2c2343b911376b1590b71a0125dd562aac267daa5c75d61cf6f7a77fe515
RUN fetch "https://gitlab.com/Pythia8/releases/-/archive/pythia${PYTHIA_VERSION}/releases-pythia${PYTHIA_VERSION}.tar.gz" \
      "${PYTHIA_SHA256}" | tar -xz -C /tmp \
 && cd "/tmp/releases-pythia${PYTHIA_VERSION}" \
 && export TERM=dumb \
 && ./configure --prefix=/opt/pythia8 --with-gzip=/opt/conda \
      --with-lhapdf6=/opt/conda --with-hepmc3=/opt/conda --with-fastjet3=/opt/conda \
      --with-python-config=/opt/conda/bin/python3-config \
 && make -j"$(nproc)" \
 && make install \
 && rm -rf "/tmp/releases-pythia${PYTHIA_VERSION}" \
 && test -x /opt/pythia8/bin/pythia8-config \
 && ls /opt/pythia8/lib/pythia8*.so >/dev/null \
 && for ext in /opt/pythia8/lib/pythia8*.so; do \
      patchelf --set-rpath /opt/pythia8/lib:/opt/conda/lib "${ext}"; done \
 && echo /opt/pythia8/lib > /etc/ld.so.conf.d/00-00-pythia8.conf \
 && ldconfig

# What `tb install heptapod` puts in a venv, plus the MCP SDK the toolbase
# host speaks.
COPY requirements.txt toolkit.yaml container/requirements.py /tmp/build/
RUN python /tmp/build/requirements.py /tmp/build/toolkit.yaml /tmp/build/requirements.txt \
      > /tmp/build/pip-requirements.txt \
 && pip install --no-cache-dir -r /tmp/build/pip-requirements.txt mcp

# MG5_aMC, configured for the image's LHAPDF, FastJet and compilers, and
# with nothing that would open a browser or check for updates.
ARG MG5_VERSION=3.8.1
ARG MG5_SHA256=b8cc4ce99ac9d614c32298bcb587d50e15b1bad424e569ab49c48a54ba5a1612
RUN fetch "https://github.com/mg5amcnlo/mg5amcnlo/archive/refs/tags/v${MG5_VERSION}.tar.gz" \
      "${MG5_SHA256}" | tar -xz -C /opt \
 && mv "/opt/mg5amcnlo-${MG5_VERSION}" /opt/MG5_aMC \
 && cd /opt/MG5_aMC/input \
 && sed -e 's|^# *lhapdf_py3 *=.*|lhapdf_py3 = /opt/conda/bin/lhapdf-config|' \
        -e 's|^# *fastjet *=.*|fastjet = /opt/conda/bin/fastjet-config|' \
        -e 's|^# *fortran_compiler *=.*|fortran_compiler = gfortran|' \
        -e 's|^# *cpp_compiler *=.*|cpp_compiler = g++|' \
        -e 's|^# *auto_update *=.*|auto_update = 0|' \
        -e 's|^# *automatic_html_opening *=.*|automatic_html_opening = False|' \
        -e 's|^# *notification_center *=.*|notification_center = False|' \
        .mg5_configuration_default.txt > mg5_configuration.txt \
 && for key in lhapdf_py3 fastjet fortran_compiler cpp_compiler auto_update \
               automatic_html_opening notification_center; do \
      grep -q "^${key} = " mg5_configuration.txt \
        || { echo "mg5_configuration.txt: ${key} not set" >&2; exit 1; }; \
    done

# PDF sets: MG5's LO default and a standard NNLO set.
RUN lhapdf install NNPDF23_lo_as_0130_qed NNPDF31_nnlo_as_0118

COPY container/config-${FLAVOR}.yaml /etc/toolbase/config.yaml
COPY container/check.sh /usr/local/bin/heptapod-check

# Check everything this flavour promises, then open MG5's tree and the PDF
# directory to the calling user: the tools run as that user, and MG5 writes
# into its own directory.
RUN heptapod-check "${FLAVOR}" \
 && chmod -R a+rwX /opt/MG5_aMC /opt/conda/share/LHAPDF \
 && rm -rf /tmp/build

LABEL org.opencontainers.image.title="heptapod" \
      org.opencontainers.image.description="The environment heptapod's tools run in under toolbase (${FLAVOR})" \
      org.opencontainers.image.source="https://github.com/tonymenzo/heptapod" \
      org.opencontainers.image.licenses="GPL-3.0-or-later"
