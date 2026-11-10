"""
# test_lhe_inspect.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Tests for tools/analysis/lhe_inspect.py, on small synthetic LHE files laid
out the way POWHEG-BOX hvq writes them (t tbar as status-2 resonances, then
the decays).
"""

import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.analysis import lhe_inspect  # noqa: E402

INIT = """<init>
     2212     2212  6.80000E+03  6.80000E+03     -1     -1     -1     -1     -4      1
  7.60000E+02  4.00000E-01  1.00000E+00 322222
</init>
"""


def test_parse_init_reads_beams_and_processes():
    init = lhe_inspect.parse_init(INIT.splitlines())
    assert init["idwtup"] == -4 and init["xsec_pb"] == 760.0
    assert init["beams"][0] == {"id": 2212, "energy_GeV": 6800.0}
    assert init["processes"] == [
        {"id": 322222, "xsec_pb": 760.0, "xerr_pb": 0.4, "xmax": 1.0}
    ]


def test_parse_init_sums_processes_in_quadrature():
    lines = [" 2212 2212 1 1 -1 -1 -1 -1 3 2", " 3.0 0.3 1 1", " 4.0 0.4 1 2"]
    init = lhe_inspect.parse_init(lines)
    assert init["xsec_pb"] == 7.0 and init["xerr_pb"] == pytest.approx(0.5)


def test_parse_init_rejects_a_short_header():
    with pytest.raises(ValueError):
        lhe_inspect.parse_init([" 2212 2212 1 1"])


def test_quantiles_interpolate():
    q = lhe_inspect._quantiles([4.0, 1.0, 3.0, 2.0], (0.0, 0.5, 1.0))
    assert q == {"n": 4, "mean": 2.5, "p0": 1.0, "p50": 2.5, "p100": 4.0}
    assert lhe_inspect._quantiles([]) == {"n": 0}


def test_gzip_files_are_read_as_text(tmp_path):
    with gzip.open(tmp_path / "a.lhe.gz", "wt") as fp:
        fp.write("<init>\n")
    with lhe_inspect._open(str(tmp_path / "a.lhe.gz")) as fp:
        assert fp.read() == "<init>\n"
