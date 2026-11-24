"""
# test_compare.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Comparing saved FORM expressions as MaRTIn writes them. The expressions
are made here with FORM, shaped like MaRTIn's: a polarisation function
carrying a field name, a coupling in negative powers, sqrt_(2), and a
mass denominator. Needs FORM only.
"""

import json
import subprocess

import pytest

from tools.martin.compare import CompareError, compare


def _save(form, path, body, declarations):
    program = f"""{declarations}
G diasum = {body};
.store
save {path} diasum;
.end
"""
    src = path.with_suffix(".frm")
    src.write_text(program)
    proc = subprocess.run([form, "-q", str(src)], cwd=path.parent, capture_output=True, text=True)
    assert path.is_file(), proc.stdout
    return str(path)


@pytest.fixture
def pair(form_bin, tmp_path):
    """The same amplitude in two dialects: el, wp and sqrt_(2) on the left;
    eex, fWp, a symbol sqrt2 and vev = 2*MW*sw/eex on the right."""
    left = _save(form_bin, tmp_path / "left.sav",
                 "el^3*sw^-1*ee(wp,mu1)/sqrt_(2)/(MZ^2-MW^2) + el^-2*MW^2",
                 "S el,sw,MW,MZ,wp; I mu1; CF ee;")
    right = _save(form_bin, tmp_path / "right.sav",
                  "eex^3*sw^-1*ee(fWp,mu1)*sqrt2/2/(MZ^2-MW^2) + vev^2*sw^-2/4",
                  "S eex,sw,MW,MZ,fWp,vev,sqrt2; I mu1; CF ee;")
    return left, right


# In order: vev introduces eex, which the next rule maps.
RULES = dict(left_rules={"el": "e", "wp": "fWp"},
             right_rules={"vev": "2*MW*sw/eex", "eex": "e"},
             common_rules={"MW": "4", "MZ": "5"})


def test_equal_after_mapping_names_powers_arguments_and_sqrt2(form_bin, pair):
    c = compare(form_bin, *pair, **RULES)
    assert c.verdict == "equal" and c.left_terms == c.right_terms == 2
    assert c.difference == "" and c.note == ""


def test_rules_apply_in_order(form_bin, pair):
    rules = dict(RULES, right_rules={"eex": "e", "vev": "2*MW*sw/eex"})
    c = compare(form_bin, *pair, **rules)
    assert c.verdict == "different" and "eex^-2" in c.difference


def test_the_rules_inside_arguments_matter(form_bin, pair):
    rules = dict(RULES, left_rules={"el": "e"})
    c = compare(form_bin, *pair, **rules)
    assert c.verdict == "different" and "ee(wp" in c.difference


def test_symbolic_mass_denominators_are_not_matched_without_values(form_bin, pair, tmp_path):
    c = compare(form_bin, *pair, **dict(RULES, common_rules={}))
    assert c.verdict == "equal"          # same denominator on both sides here
    right = _save(form_bin, tmp_path / "flipped.sav",
                  "-eex^3*sw^-1*ee(fWp,mu1)*sqrt2/2/(MW^2-MZ^2) + vev^2*sw^-2/4",
                  "S eex,sw,MW,MZ,fWp,vev,sqrt2; I mu1; CF ee;")
    assert compare(form_bin, pair[0], right, **dict(RULES, common_rules={})).verdict == "different"
    assert compare(form_bin, pair[0], right, **RULES).verdict == "equal"


def test_opposite_sign_and_zero_are_reported(form_bin, pair, tmp_path):
    neg = _save(form_bin, tmp_path / "neg.sav",
                "-(eex^3*sw^-1*ee(fWp,mu1)*sqrt2/2/(MZ^2-MW^2) + vev^2*sw^-2/4)",
                "S eex,sw,MW,MZ,fWp,vev,sqrt2; I mu1; CF ee;")
    assert compare(form_bin, pair[0], neg, **RULES).verdict == "opposite_sign"
    zero = _save(form_bin, tmp_path / "zero.sav", "0", "S x;")
    c = compare(form_bin, pair[0], zero, **RULES)
    assert c.verdict == "different" and c.note == "the right side is zero"


def test_statements_may_declare_and_errors_surface(form_bin, pair):
    c = compare(form_bin, *pair, **RULES,
                left_statements="CF CKM;\nS i,j;\nid CKM(i?,j?) = delta_(i-j);")
    assert c.verdict == "equal"
    with pytest.raises(CompareError, match="plain symbol"):
        compare(form_bin, *pair, left_rules={"CKM(1,1)": "1"})
    with pytest.raises(CompareError, match="did not complete"):
        compare(form_bin, *pair, left_statements="id undeclared = 1;")


def test_the_tool_takes_run_names_or_paths(form_bin, pair, tmp_path):
    from tools.martin import CompareMartinResults
    run = tmp_path / "martin_runs" / "a" / "results" / "form.a"
    run.mkdir(parents=True)
    (run / "diasum.sav").write_bytes(open(pair[0], "rb").read())
    out = json.loads(CompareMartinResults(base_directory=str(tmp_path), form_path=form_bin,
                                          left="a", right=pair[1], **RULES)._run())
    assert out["verdict"] == "equal" and out["terms"]["left"] == 2
    missing = CompareMartinResults(base_directory=str(tmp_path), form_path=form_bin,
                                   left="nope", right=pair[1])._run()
    assert missing.startswith("Error: File Not Found")
