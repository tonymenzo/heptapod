"""
# tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

SoftwareCitationsTool: the references owed for the tools that were used.
"""
import json
from typing import List, Optional

from orchestral.tools.base.field_utils import RuntimeField, StateField
from orchestral.tools.base.tool import BaseTool

from .software import owed


class SoftwareCitationsTool(BaseTool):
    """
    The references to cite for the software behind a set of HEPTAPOD tools.

    Give the names of the tools that were called (MadGraphFromRunCard,
    PythiaFromRunCard, ComputeDecayRate, ...). The answer lists each package
    those tools run (MadGraph5_aMC@NLO, Pythia 8, FeynCalc, ...), the address
    of its repository or home page, the INSPIRE
    keys of the references it asks to be cited, when a reference applies only
    in some uses, and the BibTeX of all of them. HEPTAPOD's own references
    are always included. The entries come from INSPIRE as recorded in the
    toolkit; none is composed here, and the network is not used.

    Use it before writing up any result so that the authors of the software
    are credited. Cite a reference marked with `when` only if that use applies.
    """

    tools: List[str] = RuntimeField(
        description="Names of the tools that were called, with or without the Tool suffix."
    )
    bibtex: Optional[bool] = RuntimeField(
        description="Include the BibTeX entries (default true).", default=True
    )
    base_directory: str = StateField(description="Base sandbox directory")

    def _run(self) -> str:
        names = [t for t in (self.tools or []) if isinstance(t, str) and t.strip()]
        if not names:
            return json.dumps({"status": "error", "message": "Give the names of the tools that were called."}, indent=2)
        packages = owed(names)
        known = {t for p in packages for t in p["tools"]}
        entries, seen = [], set()
        rows = []
        for p in packages:
            refs = []
            for r in p["references"]:
                refs.append({k: r[k] for k in ("key", "when") if r[k]} if r["key"] else {"missing": r["lookup"]})
                if r["key"] and r["key"] not in seen:
                    seen.add(r["key"])
                    entries.append(r["bibtex"])
            rows.append({"software": p["name"], **({"url": p["url"]} if p["url"] else {}), "used_by": p["tools"], "cite": refs})
        out = {
            "status": "ok",
            "software": rows,
            "tools_with_no_software_reference": sorted({n.removesuffix("Tool") for n in names} - known),
        }
        if self.bibtex is not False:
            out["bibtex"] = "\n\n".join(entries)
        return json.dumps(out, indent=2)
