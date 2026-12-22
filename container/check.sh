#!/usr/bin/env bash
# check.sh is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
#
# Check that the programs an image flavour promises run, the way heptapod's
# tools run them: without conda activation, and as any user.
#
#   heptapod-check core|full
#
# Installed in the image as /usr/local/bin/heptapod-check. The build runs it
# as root; CI runs it again as an unprivileged user.
set -euo pipefail

flavor="${1:?usage: heptapod-check core|full}"
case "${flavor}" in core|full) ;; *) echo "unknown flavour: ${flavor}" >&2; exit 2 ;; esac

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
cd "${work}"

step() { printf '== %s\n' "$*"; }

step "activation: every variable a package's activation script exports is set"
# Compilers' activation scripts set build flags for conda-build; the image
# deliberately does without them (the loader finds the conda libraries).
missing=0
for script in /opt/conda/etc/conda/activate.d/*.sh; do
  [[ -e "${script}" ]] || continue
  case "$(basename "${script}")" in
    *gcc*|*gxx*|*gfortran*|*binutils*|*clang*) continue ;;
    # conda-forge's Pythia comes only as ROOT's dependency; the image points
    # PYTHIA8DATA at the Pythia it builds instead.
    *pythia8*) continue ;;
  esac
  while IFS='=' read -r name value; do
    if [[ "${!name-}" != "${value}" ]]; then
      echo "  ${script##*/} exports ${name}=${value}; the image has '${!name-}'" >&2
      missing=1
    fi
  done < <(env -i PATH="${PATH}" CONDA_PREFIX=/opt/conda bash -c '
      before="$(env | sort)"
      . "$1" >/dev/null 2>&1 || true
      comm -13 <(printf "%s\n" "${before}") <(env | sort)' _ "${script}" \
    | grep -v -E '^(_|SHLVL|PWD|OLDPWD)=' || true)
done
[[ "${missing}" == 0 ]] || { echo "set these with ENV in container/Dockerfile" >&2; exit 1; }

step "python packages"
python - <<'PY'
import importlib.util
import sys

required = ["orchestral", "mcp", "yaml", "numpy", "lhapdf", "pylhe", "pyhepmc",
            "uproot", "awkward", "feyngraph", "sympy", "jinja2", "matplotlib"]
missing = [m for m in required if importlib.util.find_spec(m) is None]
import glob
if not (importlib.util.find_spec("pythia8mc") or glob.glob("/opt/pythia8/lib/pythia8*.so")):
    missing.append("pythia8mc, or the extension of the Pythia built in /opt/pythia8")
if missing:
    sys.exit("missing Python modules: " + ", ".join(missing))
print("  Python", sys.version.split()[0])
PY

step "Pythia's Python interface"
# PythiaFromRunCard needs the batch interface, from the Pythia built here and not ROOT's older one.
python - <<'PY'
import glob
import importlib.util
import subprocess
import sys

built = sorted(glob.glob("/opt/pythia8/lib/pythia8*.so"))
if built:
    linked = subprocess.run(["ldd", built[0]], capture_output=True, text=True).stdout
    if "/opt/pythia8/lib/libpythia8" not in linked:
        sys.exit(f"{built[0]} does not load /opt/pythia8/lib/libpythia8")
    sys.path.insert(0, "/opt/pythia8/lib")
    import pythia8 as module
elif importlib.util.find_spec("pythia8mc"):
    import pythia8mc as module
else:
    sys.exit("no Python interface to Pythia 8")
if not hasattr(module.Pythia, "nextBatch"):
    sys.exit(f"{module.__file__} has no Pythia.nextBatch")
print("  ", module.__file__)
PY

step "compilers and generator libraries"
for tool in gcc g++ gfortran make; do command -v "${tool}" >/dev/null; done
[[ "$(command -v pythia8-config)" == /opt/pythia8/bin/pythia8-config ]]
[[ "${PYTHIA8DATA}" == /opt/pythia8/share/Pythia8/xmldoc && -d "${PYTHIA8DATA}" ]]
printf '  %s\n' "pythia8 $(pythia8-config --version)" "lhapdf $(lhapdf-config --version)" \
  "fastjet $(fastjet-config --version)"
lhapdf list --installed | grep -q NNPDF31_nnlo_as_0118

step "Pythia 8: compile, link and generate one event"
cat > pythia_check.cc <<'CC'
#include "Pythia8/Pythia.h"
int main() {
  Pythia8::Pythia pythia("", false);
  pythia.readString("Beams:eCM = 13000.");
  pythia.readString("HardQCD:all = on");
  pythia.readString("PhaseSpace:pTHatMin = 20.");
  pythia.readString("Print:quiet = on");
  if (!pythia.init()) return 1;
  return pythia.next() ? 0 : 1;
}
CC
# shellcheck disable=SC2046
g++ -O1 $(pythia8-config --cxxflags) pythia_check.cc -o pythia_check $(pythia8-config --libs)
./pythia_check
# The program must have loaded the Pythia it was built against, not ROOT's.
ldd ./pythia_check | grep -q '/opt/pythia8/lib/libpythia8'

step "MG5_aMC: generate and output a process"
printf 'generate e+ e- > mu+ mu-\noutput %s/mg5_check\n' "${work}" > mg5_check.mg5
python /opt/MG5_aMC/bin/mg5_aMC mg5_check.mg5 > mg5_check.log 2>&1 \
  || { tail -n 30 mg5_check.log >&2; exit 1; }
test -d mg5_check/SubProcesses

if [[ "${flavor}" == full ]]; then
  step "ROOT, Rivet, Sherpa"
  printf '  %s\n' "root $(root-config --version)" "rivet $(rivet --version 2>&1 | head -n 1)" \
    "sherpa $(Sherpa-config --version)"
  python -c "import ROOT" >/dev/null

  step "Delphes"
  test -x /opt/delphes/DelphesHepMC3
  test -f /opt/delphes/cards/delphes_card_CMS.tcl

  step "FORM"
  printf 'Symbol x;\nLocal F = (1+x)^2;\nPrint;\n.end\n' > form_check.frm
  /opt/form/bin/form -q form_check.frm | grep -q 'x^2'
  test -x /opt/form/bin/tform

  step "LoopTools and heptapod's driver"
  test -f /opt/looptools/include/clooptools.h
  test -x /opt/looptools/bin/heptapod-looptools

  step "MaRTIn"
  test -f /opt/martin/martin.py
  command -v gawk >/dev/null

  step "TeX: a Feynman diagram with LuaLaTeX"
  cat > diagram.tex <<'TEX'
\documentclass{standalone}
\usepackage[compat=1.1.0]{tikz-feynman}
\begin{document}
\feynmandiagram [horizontal=a to b] {
  i1 -- [fermion] a -- [fermion] i2,
  a -- [photon] b,
  f1 -- [fermion] b -- [fermion] f2,
};
\end{document}
TEX
  latexmk -lualatex -interaction=nonstopmode -halt-on-error diagram.tex > tex.log 2>&1 \
    || { tail -n 30 tex.log >&2; exit 1; }
  test -s diagram.pdf
fi

step "heptapod ${flavor} image: all checks passed"
