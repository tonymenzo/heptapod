"""
# test_import_checks.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Static checks for the UFO defects that stop a MadGraph import, on UFO files
written in the test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools.ufo.import_checks import (  # noqa: E402
    duplicate_parameters,
    object_at,
    unordered_couplings,
)

PARAMETERS = """\
from object_library import all_parameters, Parameter

ZERO = Parameter(name = 'ZERO',
                 nature = 'internal',
                 type = 'real',
                 value = '0.0',
                 texname = '0')

gX = Parameter(name = 'gX',
               nature = 'external',
               type = 'real',
               value = 0.1,
               texname = 'gX',
               lhablock = 'NPINPUTS',
               lhacode = [ 1 ])

MX = Parameter(name = 'MX',
               nature = 'external',
               type = 'real',
               value = 1000.,
               texname = 'MX',
               lhablock = 'MASS',
               lhacode = [ 9000006 ])
"""

DUPLICATE = """
MX = Parameter(name = 'MX',
               nature = 'external',
               type = 'real',
               value = 1000.,
               texname = 'MX',
               lhablock = 'NPINPUTS',
               lhacode = [ 2 ])
"""

COUPLINGS = """\
from object_library import all_couplings, Coupling

GC_1 = Coupling(name = 'GC_1',
                value = '-(ee*complex(0,1))/3.',
                order = {'QED':1})

GC_2 = Coupling(name = 'GC_2',
                value = 'complex(0,1)*gX',
                order = {'NP':1})
"""


def _ufo(tmp_path, parameters=PARAMETERS, couplings=COUPLINGS):
    (tmp_path / "parameters.py").write_text(parameters)
    (tmp_path / "couplings.py").write_text(couplings)
    return str(tmp_path)


def test_duplicate_parameter_names_both_definitions(tmp_path):
    dups = duplicate_parameters(_ufo(tmp_path, PARAMETERS + DUPLICATE))
    assert list(dups) == ["MX"]
    assert [o["line"] for o in dups["MX"]] == [17, 25]


def test_unique_parameter_names_are_not_flagged(tmp_path):
    assert duplicate_parameters(_ufo(tmp_path)) == {}


def test_placeholder_order_flagged_with_parameters(tmp_path):
    couplings = COUPLINGS.replace("{'NP':1}", "{'1':1}")
    bad = unordered_couplings(_ufo(tmp_path, couplings=couplings))
    assert [(c["var"], c["order"], c["parameters"]) for c in bad] == [
        ("GC_2", {"1": 1}, ["gX"]),
    ]


def test_ordered_and_empty_order_couplings_are_not_flagged(tmp_path):
    couplings = COUPLINGS + (
        "\nGC_3 = Coupling(name = 'GC_3',\n"
        "                value = 'gX*MX',\n"
        "                order = {})\n")
    assert unordered_couplings(_ufo(tmp_path, couplings=couplings)) == []


def test_object_at_reads_a_file_that_does_not_parse(tmp_path):
    broken = PARAMETERS.replace("lhacode = [ 1 ])",
                                "lhacode = PYList[{1, 1} /. 2]<>)")
    ufo = _ufo(tmp_path, broken)
    obj = object_at(ufo, "parameters.py", 15)
    assert (obj["var"], obj["kind"], obj["line"], obj["end_line"]) == (
        "gX", "Parameter", 9, 15)
