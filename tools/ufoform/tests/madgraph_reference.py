"""
# madgraph_reference.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

MadGraph standalone matrix elements, as an independent reference.

For one process this generates MadGraph's standalone Fortran output,
compiles its `check` driver, and runs it: `check` prints a phase-space
point and |M|^2 there, AVERAGED over initial helicities and colors and
divided by the identical-final-state factor. The parameter card it reads
at run time is the one returned, so the translator can be evaluated with
exactly the same numbers.
"""

import os
import re
import subprocess
from dataclasses import dataclass
from typing import List, Tuple

FourVector = Tuple[float, float, float, float]


@dataclass
class ReferencePoint:
    momenta: List[FourVector]
    matrix_element: float
    param_card: str


def _run(cmd, cwd, timeout=900):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed in {cwd}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return proc.stdout


def zero_widths(card: str) -> None:
    """Set every DECAY width in an SLHA card to zero, in place."""
    with open(card) as fh:
        text = fh.read()
    text = re.sub(r"(?im)^(DECAY\s+-?\d+\s+)\S+", r"\g<1>0.000000e+00", text)
    with open(card, "w") as fh:
        fh.write(text)


def madgraph_point(mg5_dir: str, process: str, workdir: str,
                   widths: bool = False, model: str = "sm") -> ReferencePoint:
    """MadGraph's |M|^2 for ``process`` at its standalone check point.

    Args:
        mg5_dir: The MadGraph installation.
        process: MadGraph syntax, "e+ e- > mu+ mu-".
        workdir: Where the standalone output is written.
        widths: Keep the card's widths. Off by default: with widths, MadGraph
            and a fixed-width translator can legitimately differ on t-channel
            propagators, which says nothing about either.
    """
    os.makedirs(workdir, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9]+", "_", process).strip("_")
    out = os.path.join(workdir, name)
    script = os.path.join(workdir, f"{name}.mg5")
    with open(script, "w") as fh:
        fh.write("set automatic_html_opening False\n"
                 f"import model {model}\n"
                 f"generate {process}\n"
                 f"output standalone {out} -f\n")
    _run([os.path.join(mg5_dir, "bin", "mg5_aMC"), script], cwd=workdir)

    subdirs = [d for d in os.listdir(os.path.join(out, "SubProcesses")) if d.startswith("P")]
    if len(subdirs) != 1:
        raise RuntimeError(f"expected one subprocess for {process}, found {subdirs}")
    sub = os.path.join(out, "SubProcesses", subdirs[0])
    # check_sa.f prints momenta to 7 significant digits. That leaves a
    # massive particle off-shell by ~1e-7, and a process with strong gauge
    # cancellations amplifies it: e+ e- > w+ w- disagrees at 4e-4 unless the
    # momenta are printed in full.
    driver = os.path.join(sub, "check_sa.f")
    with open(driver) as fh:
        code = fh.read()
    with open(driver, "w") as fh:
        fh.write(code.replace("'(i2,1x,5e15.7)'", "'(i2,1x,5e25.16)'"))
    _run(["make", "-s", "check"], cwd=sub)

    card = os.path.join(out, "Cards", "param_card.dat")
    if not widths:
        zero_widths(card)
    text = _run(["./check"], cwd=sub)

    momenta = []
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", line)
        if m:
            momenta.append(tuple(float(x.replace("D", "E")) for x in m.group(2, 3, 4, 5)))
    me = re.search(r"Matrix element\s*=\s*(\S+)", text)
    if not momenta or not me:
        raise RuntimeError(f"could not read check output for {process}:\n{text[-2000:]}")
    return ReferencePoint(momenta, float(me.group(1).replace("D", "E")), card)
