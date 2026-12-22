"""
# gridpack_records.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

What a gridpack is and whether it was tested, shared by the gridpack bundle
(which writes the test records) and the central-production bundle (which
reads them), so neither bundle imports the other.

A test record is one line of <base_directory>/gridpack_tests.jsonl, appended
by GridpackTestEventsTool when a run finishes. It names the tarball by its
resolved path, size and mtime, so a gridpack rebuilt under the same name
after its test does not inherit the old result. Seen at LPC (2026-12): a
fragment was written from a tarball typed by hand, the gridpack of an
earlier build at the wrong mass, while the one just tested sat beside it.
"""

import json
import os
import re
import socket
import time
from typing import Any, Dict, Optional

TEST_LOG = "gridpack_tests.jsonl"

# <name>_<arch>_<release>_tarball.tar.xz, as gridpack_generation.sh names it.
_ARCH_IN_NAME_RE = re.compile(r"_((?:slc\d|el\d+)_amd64_gcc\d+)_")
_RELEASE_IN_NAME_RE = re.compile(r"_(CMSSW_\d+_\d+_\d+(?:_[A-Za-z0-9]+)?)_tarball\.")
# ExternalLHEProducer's first argument: the tarball run_generic_tarball_cvmfs.sh unpacks.
_LHE_PRODUCER_ARGS_RE = re.compile(
    r"""ExternalLHEProducer["']\s*,.*?\bargs\s*=\s*cms\.vstring\(\s*["']([^"']+)["']""",
    re.S)


def arch_from_name(path: str) -> Optional[str]:
    """el8_amd64_gcc10 from S1LQ_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz."""
    m = _ARCH_IN_NAME_RE.search(os.path.basename(path or ""))
    return m.group(1) if m else None


def release_from_name(path: str) -> Optional[str]:
    """CMSSW_12_4_8 from S1LQ_el8_amd64_gcc10_CMSSW_12_4_8_tarball.tar.xz."""
    m = _RELEASE_IN_NAME_RE.search(os.path.basename(path or ""))
    return m.group(1) if m else None


def os_generation(scram_arch: Optional[str]) -> Optional[int]:
    """7 for slc7_amd64_gcc700, 8 for el8_amd64_gcc10, 9 for el9_amd64_gcc11."""
    m = re.match(r"(?:slc|el|cc|cs)(\d+)_", scram_arch or "")
    return int(m.group(1)) if m else None


def gridpack_in_fragment(text: str) -> Optional[str]:
    """The tarball a fragment's ExternalLHEProducer runs, or None."""
    m = _LHE_PRODUCER_ARGS_RE.search(text or "")
    return m.group(1) if m else None


def identity(path: str) -> Dict[str, Any]:
    """Resolved path, size and mtime: what a record is matched on."""
    real = os.path.realpath(path)
    st = os.stat(real)
    return {"tarball": real, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def append_test_record(base_directory: str, record: Dict[str, Any]) -> str:
    """Append one record to the log in base_directory; returns the log's path."""
    rec = dict(record)
    rec.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    rec.setdefault("host", socket.gethostname())
    path = os.path.join(base_directory, TEST_LOG)
    # One write of one line, opened for append: concurrent writers do not
    # interleave within a line this short.
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return path


def latest_test_record(base_directory: str, tarball: str) -> Optional[Dict[str, Any]]:
    """
    The last record in base_directory's log for this tarball's resolved path,
    whatever its size and mtime (the caller compares them: a mismatch means
    the file changed after the test). None when there is none. Lines that do
    not parse, or lack the fields matched on, are skipped.
    """
    path = os.path.join(base_directory, TEST_LOG)
    real = os.path.realpath(tarball)
    found = None
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or "passed" not in rec:
                    continue
                if rec.get("tarball") == real:
                    found = rec
    except OSError:
        return None
    return found


def same_file(record: Dict[str, Any], tarball: str) -> bool:
    """Whether the tarball is still the file the record was made from."""
    try:
        now = identity(tarball)
    except OSError:
        return False
    return (record.get("size") == now["size"]
            and record.get("mtime_ns") == now["mtime_ns"])
