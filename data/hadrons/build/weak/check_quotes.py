"""
# check_quotes.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Checks the transcribed values of the weak-sector literature collection
(the JSON files beside this script) against their saved sources.

For every value labelled V: the file exists under data/hadrons/, its SHA-256
matches, the quote is in the file (whitespace-normalised), and the value's
significant digits appear in the quote (as do a matrix's entries). A value
labelled U has no number. Every reference's texkey is in references.bib.

The arXiv sources are not in the repository; `python scripts/citations.py
fetch` restores the ones records cite. Files that are absent are reported as
not checked, not as wrong, unless --require-sources is given.

    python data/hadrons/build/weak/check_quotes.py [--require-sources]
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HADRONS = HERE.parents[1]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def digits(v):
    s = repr(v) if isinstance(v, float) else str(v)
    m = re.match(r"-?(\d+)\.?(\d*)(?:e([+-]?\d+))?$", s.replace("E", "e"))
    if not m:
        return None
    return (m.group(1) + m.group(2)).lstrip("0") or "0"


def compact(s):
    return re.sub(r"[^0-9]", "", s)


def check(path, bibtext, require_sources):
    data = json.loads(path.read_text())
    problems, counts, cache = [], {"V": 0, "U": 0, "absent": 0}, {}
    for ref in data.get("references", []):
        key = ref.get("key")
        if ref.get("texkey") and ref["texkey"] not in bibtext:
            problems.append(f"{key}: texkey {ref['texkey']} not in references.bib")
        for i, v in enumerate(ref.get("values", [])):
            where = f"{key}[{i}] {v.get('quantity', '')[:50]}"
            if v.get("label") == "U":
                counts["U"] += 1
                if v.get("value") is not None:
                    problems.append(f"{where}: a U value has a number")
                continue
            counts["V"] += 1
            f = HADRONS / v.get("file", "")
            if not v.get("file") or not f.is_file():
                if require_sources or not v.get("file"):
                    problems.append(f"{where}: file {v.get('file')} missing")
                else:
                    counts["absent"] += 1
                continue
            if f not in cache:
                raw = f.read_bytes()
                cache[f] = (hashlib.sha256(raw).hexdigest(), norm(raw.decode("utf-8", errors="replace")))
            sha, text = cache[f]
            if v.get("sha256") != sha:
                problems.append(f"{where}: sha256 does not match {v['file']}")
            q = norm(v.get("quote", ""))
            if not q or q not in text:
                problems.append(f"{where}: quote not found in {v['file']}")
            val = v.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                d = digits(val)
                if d and d not in compact(v.get("quote", "")):
                    problems.append(f"{where}: digits {d} of {val} not in the quote")
            for row in v.get("matrix", []):
                for x in row:
                    d = digits(x)
                    if d and x not in (0, 1) and d not in compact(v.get("quote", "")):
                        problems.append(f"{where}: matrix entry {x} not in the quote")
    return counts, problems


def main():
    require = "--require-sources" in sys.argv
    bibtext = (HADRONS / "references.bib").read_text()
    total = 0
    for p in sorted(HERE.glob("*.json")):
        counts, problems = check(p, bibtext, require)
        total += len(problems)
        print(f"{p.name}: {counts['V']} V ({counts['absent']} with the source not present), "
              f"{counts['U']} U, {len(problems)} problems")
        for x in problems:
            print("   ", x)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
