"""
# findings.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Results Ledger — shared markdown file that tools auto-append findings to.

Each tool appends a numbered section to {base_directory}/research/findings.md
so the agent can read it at the end of a multi-step analysis and produce a
summary. The tools' own records all live under research/, beside the research
tools' call log, so the top of the sandbox holds only the user's work. A
sandbox that already has a findings.md at its top (written before 3.18) keeps
using that file.

summary_path() names the file for a tool's written summary in the same place.
"""

import os
import re
import unicodedata


RECORDS_DIR = "research"
FINDINGS_FILENAME = "findings.md"
FINDINGS_HEADER = "# Analysis Findings\n"

# Symbols common in process labels, spelled out so a file name stays ASCII.
_SPELLED = {
    "→": "to", "->": "to", "γ": "gamma", "μ": "mu", "τ": "tau", "ν": "nu", "π": "pi", "η": "eta", "ρ": "rho",
    "χ": "chi", "φ": "phi", "ϕ": "phi", "ψ": "psi", "ω": "omega", "α": "alpha", "β": "beta", "λ": "lambda",
    "σ": "sigma", "θ": "theta", "ε": "eps", "δ": "delta", "Δ": "Delta", "Λ": "Lambda", "Σ": "Sigma",
    "Ω": "Omega", "Γ": "Gamma", "±": "pm", "'": "p", "′": "p",
}


def findings_path(base_directory: str) -> str:
    """The ledger's path: research/findings.md, or an existing top-level findings.md."""
    legacy = os.path.join(base_directory, FINDINGS_FILENAME)
    current = os.path.join(base_directory, RECORDS_DIR, FINDINGS_FILENAME)
    if os.path.exists(legacy) and not os.path.exists(current):
        return legacy
    return current


def slug(label: str, default: str = "result", limit: int = 80) -> str:
    """A label as a file name: ASCII letters, digits, '.', '+', '-' and '_', nothing else."""
    text = str(label or "")
    for symbol, word in _SPELLED.items():
        text = text.replace(symbol, word)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Za-z0-9.+-]+", "_", text).strip("_.")
    return text[:limit].rstrip("_.") or default


def summary_path(base_directory: str, kind: str, label: str, default: str = "result") -> str:
    """Where a tool writes a summary: research/<kind>/<label as a file name>.md (the directory is made)."""
    directory = os.path.join(base_directory, RECORDS_DIR, kind)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, slug(label, default) + ".md")


def append_finding(base_directory: str, heading: str, entries: list) -> str:
    """Append a finding section to the shared ledger.

    Args:
        base_directory: Sandbox root directory.
        heading: Section title (e.g., "NDA: H → bb̄").
        entries: List of bullet-point strings (without leading "- ").

    Returns:
        Path to the findings file.
    """
    filepath = findings_path(base_directory)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Read existing content (or start fresh)
    existing = ""
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            existing = f.read()

    # Auto-number: count existing ## N. headers
    section_numbers = re.findall(r"^## (\d+)\.", existing, re.MULTILINE)
    next_num = max((int(n) for n in section_numbers), default=0) + 1

    # Build new section
    bullets = "\n".join(f"- {entry}" for entry in entries if entry)
    section = f"\n## {next_num}. {heading}\n{bullets}\n"

    # Write (create with header if new)
    if not existing:
        existing = FINDINGS_HEADER

    with open(filepath, "w") as f:
        f.write(existing + section)

    return filepath


def read_findings(base_directory: str) -> str:
    """Read the current findings ledger contents.

    Args:
        base_directory: Sandbox root directory.

    Returns:
        Contents of findings.md, or empty string if not found.
    """
    filepath = findings_path(base_directory)
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r") as f:
        return f.read()
