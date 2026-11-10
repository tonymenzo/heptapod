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
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.analysis import lhe_inspect  # noqa: E402

POWHEG_HEADER = """<LesHouchesEvents version="3.0">
<!--
file generated with POWHEG-BOX-V2
Input file powheg.input contained:
qmass 172.5
tdec/wmass 80.36   ! W mass
tdec/twidth 1.32d0
tdec/wwidth 2.14
withnegweights 1
End of powheg.input content
-->
"""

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


# ---------------------------------------------------------------------- #
# Synthetic hvq-like files
# ---------------------------------------------------------------------- #

def _bw_masses(m0, gamma, n):
    """n deterministic Breit-Wigner quantiles: median m0, IQR = gamma."""
    return [m0 + 0.5 * gamma * math.tan(math.pi * ((i + 0.5) / n - 0.5))
            for i in range(n)]


def _event(weight, mt, mtb, mw, scale=50.0, lepton=True, nup_lie=0):
    lines = [
        (21, -1, 0.0, 0), (21, -1, 0.0, 0),
        (6, 2, mt, 1), (-6, 2, mtb, 1),
        (24, 2, mw, 3), (5, 1, 4.8, 3), (-24, 2, mw, 4), (-5, 1, 4.8, 4),
        (-11 if lepton else -1, 1, 0.0, 5), (12 if lepton else 2, 1, 0.0, 5),
        (1, 1, 0.0, 7), (-2, 1, 0.0, 7),
    ]
    out = [f"<event>\n{len(lines) + nup_lie} 322222 {weight:.6E} {scale:.5E} "
           "-1.0 0.118\n"]
    for pid, st, m, mo in lines:
        out.append(f" {pid} {st} {mo} {mo} 0 0 0.0 0.0 1.0 2.0 {m:.9E} 0 9\n")
    out.append("#rwgt 1 1 1312.88 1001 40 0\n</event>\n")
    return "".join(out)


def _write(path, n=400, neg_every=0, mt=172.5, gamma_t=1.32, complete=True,
           header=POWHEG_HEADER, nup_lie_at=None, gz=False):
    tops = _bw_masses(mt, gamma_t, 2 * n)
    ws = _bw_masses(80.36, 2.14, 2 * n)
    body = [header, INIT]
    for i in range(n):
        w = -760.0 if neg_every and i % neg_every == 0 else 760.0
        body.append(_event(w, tops[2 * i], tops[2 * i + 1], ws[2 * i],
                           scale=10.0 + i, lepton=i % 2 == 0,
                           nup_lie=1 if i == nup_lie_at else 0))
    if complete:
        body.append("</LesHouchesEvents>\n")
    text = "".join(body)
    if gz:
        with gzip.open(path, "wt") as fp:
            fp.write(text)
    else:
        path.write_text(text)
    return path


def _scan(path, max_events=0, acc=None):
    acc = acc or lhe_inspect.LHEAccumulator()
    return acc, lhe_inspect.scan_file(str(path), acc, max_events)


def test_scan_counts_weights_scales_and_resonances(tmp_path):
    acc, info = _scan(_write(tmp_path / "a.lhe", n=100, neg_every=25))
    assert info["n_events"] == 100 and info["complete"]
    assert info["init"]["xsec_pb"] == 760.0
    assert "powheg.input contained" in info["header"]
    assert acc.n_neg == 4 and acc.sum_w == pytest.approx(92 * 760.0)
    assert min(acc.scales) == 10.0 and max(acc.scales) == 109.0
    assert len(acc.masses[6]) == 200 and len(acc.masses[24]) == 200
    assert acc.n_leptons == {0: 50, 1: 50} and acc.n_malformed == 0


def test_scan_flags_truncation_and_bad_nup(tmp_path):
    acc, info = _scan(_write(tmp_path / "cut.lhe", n=5, complete=False))
    assert not info["complete"] and not info["stopped_early"]
    acc, _ = _scan(_write(tmp_path / "bad.lhe", n=5, nup_lie_at=2))
    assert acc.n_malformed == 1


def test_scan_stops_at_max_events_across_files(tmp_path):
    acc, first = _scan(_write(tmp_path / "a.lhe.gz", n=30, gz=True), 40)
    acc, second = _scan(_write(tmp_path / "b.lhe", n=30), 40, acc)
    assert (first["n_events"], second["n_events"]) == (30, 10)
    assert second["stopped_early"] and acc.n_events == 40


INITRWGT = """<header>
<initrwgt>
<weightgroup name='scale' combine='envelope'>
<weight id='muR2'> renscfact=2d0 </weight>
</weightgroup>
</initrwgt>
</header>
"""


def test_scan_reads_init_after_initrwgt(tmp_path):
    """<initrwgt> and </initrwgt> are not the <init> block's tags."""
    header = POWHEG_HEADER + INITRWGT
    _, info = _scan(_write(tmp_path / "w.lhe", n=3, header=header))
    assert info["init"]["xsec_pb"] == 760.0 and info["n_events"] == 3
    assert "<initrwgt>" in info["header"]
    assert lhe_inspect.starts_tag("<init>\n", "<init")
    assert not lhe_inspect.starts_tag("</initrwgt>\n", "</init")


# ---------------------------------------------------------------------- #
# Header parsing
# ---------------------------------------------------------------------- #

def test_powheg_header_card_and_masses():
    gen = lhe_inspect.parse_generator(POWHEG_HEADER)
    assert gen["name"] == "POWHEG-BOX-V2"
    assert gen["card"]["withnegweights"] == "1"
    assert gen["card"]["tdec/wmass"] == "80.36"  # trailing comment dropped
    assert gen["masses"] == {
        6: {"m0": 172.5, "width": 1.32}, 24: {"m0": 80.36, "width": 2.14}
    }


def test_madgraph_header_masses():
    header = """<MGVersion>
3.5.1
</MGVersion>
<slha>
BLOCK MASS #
      6 1.730000e+02 # mt
     23 9.118800e+01 # mz
BLOCK SMINPUTS #
DECAY   6 1.491500e+00 # wt
</slha>
<initrwgt><weightgroup><weight id='1'> mur=1 </weight>
<weight id='2'> mur=2 </weight></weightgroup></initrwgt>
"""
    gen = lhe_inspect.parse_generator(header)
    assert gen["name"] == "MadGraph5_aMC@NLO" and gen["version"] == "3.5.1"
    assert gen["masses"][6] == {"m0": 173.0, "width": 1.4915}
    assert gen["masses"][23] == {"m0": 91.188}
    assert gen["named_weights"]["count"] == 2


def test_unknown_generator():
    assert lhe_inspect.parse_generator("<header></header>") == {"name": "unknown"}
