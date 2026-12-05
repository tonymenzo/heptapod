"""
# compare.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""
Two MaRTIn results compared exactly, in FORM.

Two models of the same theory name things differently -- couplings
(MaRTIn's el, a UFO's ee), parameters a UFO keeps internal (yt rather
than MT), field names inside polarisation and spinor functions (wp, fWp)
-- so each side is first mapped onto common names, then both onto common
values, and their difference must vanish.

  side rules     name -> expression, for one side only. Applied as
                 id name^n? = (expression)^n, so that negative powers
                 are mapped too, at the top level and inside function
                 arguments, where field names live. The expression
                 should be a monomial or a number: FORM cannot take a
                 negative power of a sum. Rules apply in the order given,
                 each to what the previous ones left: a rule that
                 introduces a name goes before the rule that maps it.
  common rules   the same, applied to both sides afterwards. Masses
                 given as distinct rational numbers turn MaRTIn's
                 1/(M1^2 - M2^2) into numbers; left symbolic, one side's
                 1/(M1^2 - M2^2) does not cancel the other's
                 -1/(M2^2 - M1^2).
  statements     FORM statements per side and common, for what a rule
                 cannot say (functions with arguments: id CKM(i?,j?) =
                 delta_(i-j);). Each set opens a module of its own, after
                 that side's rules, so it may begin with declarations
                 (S i,j; CF CKMs;) -- names neither file contains must be
                 declared.

sqrt(2) is written sqrt_(2) by MaRTIn and is a symbol sqrt2 in a UFO;
both become sqrt2, reduced to power 0 or 1.

The verdict: "equal" when the difference is zero; "opposite_sign" when
the sum is -- two models can differ by a convention for i or for the
sign of a coupling and still be consistent; "different" otherwise, with
the difference. Either side being zero is reported, since two zeros
agree trivially.
"""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, Optional

_IDENT = re.compile(r"(?<![A-Za-z0-9_\[])([A-Za-z][A-Za-z0-9]*)(?![A-Za-z0-9_\]])(\s*\()?")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_POW = "cmpPow"


class CompareError(Exception):
    """Comparison inputs FORM would not accept."""


@dataclass
class Comparison:
    verdict: str                  # equal | opposite_sign | different
    left_terms: int
    right_terms: int
    difference_terms: int
    difference: str               # FORM's print of left - right, "" when equal
    note: str = ""


def _symbols_in(rules: Dict[str, str]) -> set:
    """Names a rule set introduces: keys, and identifiers of the right-hand
    sides not followed by '(' (functions must exist already)."""
    names = set()
    for key, value in rules.items():
        if not _NAME.match(key):
            raise CompareError(f"rule key {key!r} is not a plain symbol name; use statements")
        names.add(key)
        for m in _IDENT.finditer(str(value)):
            if not m.group(2):
                names.add(m.group(1))
    return names


def _rules(rules: Dict[str, str]) -> str:
    # A zero cannot be raised to a wildcard power (FORM normalises the
    # right-hand side to 0^n); a negative power of it would be an error
    # anyway.
    body = "\n".join(f"  id {k} = 0;" if str(v).strip() in ("0", "-0") else
                     f"  id {k}^{_POW}? = ({v})^{_POW};" for k, v in rules.items())
    return f"{body}\nargument;\n{body}\nendargument;\n" if body else ""


def program(left: str, right: str, left_expression: str = "diasum",
            right_expression: str = "diasum", left_rules: Optional[Dict[str, str]] = None,
            right_rules: Optional[Dict[str, str]] = None,
            common_rules: Optional[Dict[str, str]] = None, left_statements: str = "",
            right_statements: str = "", common_statements: str = "",
            print_width: int = 120) -> str:
    """The FORM program for a comparison."""
    left_rules, right_rules, common_rules = left_rules or {}, right_rules or {}, common_rules or {}
    symbols = sorted(_symbols_in(left_rules) | _symbols_in(right_rules)
                     | _symbols_in(common_rules) | {"sqrt2", _POW})
    # Each file is loaded into an expression of its own name; two sums are
    # both diasum, so storage is cleared between the loads.
    return f"""Off statistics;
Load {left} {left_expression};
G cmpL = {left_expression};
.sort
Delete storage;
.sort
S {",".join(symbols)};
{_rules(left_rules)}.sort
{left_statements}
.sort
Load {right} {right_expression};
G cmpR = {right_expression};
.sort
Delete storage;
.sort
Skip cmpL;
{_rules(right_rules)}.sort
Skip cmpL;
{right_statements}
.sort
{_rules(common_rules)}.sort
{common_statements}
.sort
id sqrt_(2) = sqrt2;
argument;
  id sqrt_(2) = sqrt2;
endargument;
repeat id sqrt2^2 = 2;
repeat id sqrt2^-2 = 1/2;
id sqrt2^-1 = sqrt2/2;
.sort
G cmpD = cmpL - cmpR;
G cmpS = cmpL + cmpR;
.sort
#$nl = termsin_(cmpL);
#$nr = termsin_(cmpR);
#$nd = termsin_(cmpD);
#$ns = termsin_(cmpS);
#write <> "CMP_TERMS %$ %$ %$ %$", $nl, $nr, $nd, $ns
Drop cmpL, cmpR, cmpS;
Format {print_width};
Print +s cmpD;
.end
"""


def compare(form: str, left: str, right: str, *, timeout: int = 300, **options) -> Comparison:
    """Compare two saved MaRTIn expressions; options as `program`."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "compare.frm")
        with open(path, "w") as fh:
            fh.write(program(left, right, **options))
        proc = subprocess.run([form, "-q", path], cwd=tmp, capture_output=True,
                              text=True, errors="replace", timeout=timeout)
    m = re.search(r"CMP_TERMS (\d+) (\d+) (\d+) (\d+)", proc.stdout)
    if not m:
        raise CompareError("FORM did not complete the comparison:\n" + proc.stdout[-3000:])
    nl, nr, nd, ns = map(int, m.groups())
    d = re.search(r"^\s+cmpD =\s*\n(.*?;)\s*$", proc.stdout, re.M | re.S)
    difference = d.group(1) if d and nd else ""
    verdict = "equal" if nd == 0 else ("opposite_sign" if ns == 0 else "different")
    note = ""
    if nl == 0 and nr == 0:
        note = "both sides are zero"
    elif nl == 0 or nr == 0:
        note = f"the {'left' if nl == 0 else 'right'} side is zero"
    return Comparison(verdict, nl, nr, nd, difference, note)
