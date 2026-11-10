# Building POWHEG-BOX (once)

POWHEG moved from svn to GitLab in July 2025; each process is a submodule:

```
git clone https://gitlab.com/POWHEG-BOX/V2/POWHEG-BOX-V2.git
cd POWHEG-BOX-V2 && git submodule update --init hvq
git -C hvq checkout ab54ac8   # 2026-07-15, the hvq these tools were validated with
make -C hvq pwhg_main COMPILER=gfortran PDF=lhapdf LHAPDF_CONFIG=<prefix>/bin/lhapdf-config
```

Check out a process commit: `--init` alone gives the one the superproject
pins, for hvq from 2024. Its Makefile does not create `obj-gfortran/`
(added 2025-09), so the first compile stops with `unable to open output
file 'obj-gfortran/pwhg_main.o'`. Then `tb config set heptapod
powheg_box_path /path/to/POWHEG-BOX-V2`.

## macOS link fixes

Build with Homebrew gfortran and no conda env active (`which gfortran` →
`/opt/homebrew/bin`); `make clean` after a failed attempt. Each failure
shows only at the final link:
- `unknown architecture arm64e.x1` in `libSystem.tbd`: the heptapod env's
  conda gfortran and linker do not read recent Xcode SDKs.
- `ld: library 'System' not found`: `export SDKROOT=$(xcrun --show-sdk-path)`.
- Undefined `std::__1::...` against a conda (clang) LHAPDF: the Makefile
  links GCC's `-lstdc++`. Add `LIBS="-Wl,-rpath,$L -L$L -lLHAPDF -lc++ -lz"`
  with `L=$(<prefix>/bin/lhapdf-config --libdir)`.
`pwhg_main` then runs from any env.
