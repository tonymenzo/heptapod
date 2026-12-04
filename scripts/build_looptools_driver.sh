#!/usr/bin/env bash
# build_looptools_driver.sh is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
#
# Build tools/oneloop/looptools_driver.c against a LoopTools install.
#
#   scripts/build_looptools_driver.sh LOOPTOOLS_PREFIX [OUTPUT]
#
# LOOPTOOLS_PREFIX is the directory `make install` filled (include/clooptools.h
# and lib/libooptools.a or lib64/libooptools.a), i.e. heptapod's
# looptools_path. OUTPUT defaults to LOOPTOOLS_PREFIX/bin/heptapod-looptools,
# where the looptools bundle looks for it.
#
# LoopTools is Fortran, so gfortran links (it brings libgfortran and
# libquadmath); CC compiles the driver (default cc), FC links (default
# gfortran). Build LoopTools itself with FFLAGS=-fPIC.
set -euo pipefail

prefix="${1:?usage: $0 LOOPTOOLS_PREFIX [OUTPUT]}"
output="${2:-$prefix/bin/heptapod-looptools}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source="$here/../tools/oneloop/looptools_driver.c"

lib=""
for d in lib lib64; do
  [[ -f "$prefix/$d/libooptools.a" ]] && lib="$prefix/$d/libooptools.a" && break
done
[[ -n "$lib" ]] || { echo "no libooptools.a under $prefix/lib or $prefix/lib64" >&2; exit 1; }
[[ -f "$prefix/include/clooptools.h" ]] || { echo "no $prefix/include/clooptools.h" >&2; exit 1; }

CC="${CC:-cc}"
FC="${FC:-gfortran}"
obj="$(mktemp -t heptapod-looptools.XXXXXX).o"
trap 'rm -f "$obj"' EXIT

mkdir -p "$(dirname "$output")"
"$CC" -O2 -I"$prefix/include" -c "$source" -o "$obj"
"$FC" "$obj" "$lib" -o "$output"
echo "$output"
