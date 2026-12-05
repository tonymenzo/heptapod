"""
# records_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json
import os
from pathlib import Path
from typing import List

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import records as rec


class EvaluateHadronicRecordTool(BaseTool):
    """
    Evaluate a hadronic matrix element (a form factor, decay constant,
    nucleon coupling, branching fraction or Standard Model input) from
    HEPTAPOD's cited records, formats heptapod-hadronic/1 and /2
    (data/hadrons/records/).

    With no record, lists the records available (id@version, kind, process,
    parametrisation, and the components of a record that holds several form
    factors). With a record ("<id>" for its newest version, or
    "<id>@<version>") and points in its variable (q^2 in GeV^2, or |q| in GeV
    for nuclear form factors), returns the value at each point with its
    one-sigma uncertainty from the parameters' errors and correlations, and
    the record's definition, citations, alternatives and validation. For a
    record with components (f_plus and f_zero, or V, A0, A1, A12), give one
    component, or none to get every component. A point outside the record's
    range is refused unless the record says otherwise.
    """

    record: str = RuntimeField(default="", description="Record id or id@version; empty lists the records")
    points: List[float] = RuntimeField(default=[0.0], description="Values of the record's variable")
    quantity: str = RuntimeField(default="value", description="'value' (complex values give real, imaginary and |F|) or 'abs2' for |F|^2")
    component: str = RuntimeField(default="", description="For a record with components, the one to evaluate (e.g. f_plus); empty evaluates every component")
    base_directory: str = StateField(default=".", description="Base directory for safe paths")

    def _run(self) -> str:
        try:
            if not self.record:
                return json.dumps({"records": rec.available()}, indent=1)
            r = rec.load(self.record)
            if self.component and not r.components:
                raise rec.RecordError(f"{r.id} has no components; leave component empty")
            names = [self.component] if self.component else (r.components or [None])
            values = [r.evaluate(float(x), of=self.quantity, component=n) for n in names for x in self.points]
        except (rec.RecordError, ValueError) as exc:
            return self.format_error(error="Record Error", reason=str(exc))
        d = r.data
        shape = ({"components": {n: b["parametrisation"] for n, b in d["components"].items()}}
                 if r.components else {"parametrisation": d["parametrisation"]})
        return json.dumps({"status": "ok", "record": r.id, "kind": d.get("kind"), "process": d.get("process"),
                           "definition": d.get("definition"), "variable": d.get("variable"), **shape,
                           "values": values, "alternatives": d.get("alternatives", []),
                           "validation": d.get("validation", []),
                           "citations": [{k: c.get(k) for k in ("id", "source", "locator")} for c in d["citations"]],
                           "notes": d.get("notes")}, indent=1)


class CheckHadronicRecordTool(BaseTool):
    """
    Check a hadronic record (heptapod-hadronic/1 or /2) before it is used or
    released: the schema, a citation or rationale on every value, every
    citation's quote present in its saved source file, and every file's
    SHA-256. Give a shipped record by id, or the path of a record directory
    you wrote (relative to base_directory).
    """

    record: str = RuntimeField(default="", description="A shipped record id[@version], or")
    record_path: str = RuntimeField(default="", description="a record directory (holding entry.json and sources/)")
    base_directory: str = StateField(default=".", description="Base directory for safe paths")

    def _run(self) -> str:
        try:
            if self.record_path:
                d = Path(os.path.abspath(os.path.join(self.base_directory, self.record_path)))
                if os.path.commonpath([str(d), os.path.abspath(self.base_directory)]) != os.path.abspath(self.base_directory):
                    return self.format_error(error="Invalid Path", reason="record_path leaves the base directory")
            elif self.record:
                d = rec.load(self.record).path.parent
            else:
                return self.format_error(error="Missing Input", reason="give record or record_path")
            data = json.loads((d / "entry.json").read_text())
        except (OSError, ValueError, rec.RecordError) as exc:
            return self.format_error(error="Record Error", reason=str(exc))
        problems = rec.check(data, d, require_sources=bool(self.record_path))
        missing = [c["file"] for c in data.get("citations", []) if c.get("file") and not (d / c["file"]).is_file()]
        out = {"status": "ok" if not problems else "problems",
               "record": f"{data.get('id')}@{data.get('version')}", "problems": problems}
        if missing and not self.record_path:
            out["note"] = (f"{len(missing)} saved source file(s) are not installed (release archives omit them, since most "
                           "are arXiv or publisher material that may not be redistributed; each citation keeps its "
                           "quote, locator and SHA-256), so those quotes were not checked here. In a HEPTAPOD "
                           "checkout, `python scripts/citations.py fetch` downloads the arXiv files and checks "
                           "their hashes; CITATIONS.md links every reference")
        return json.dumps(out, indent=1)
