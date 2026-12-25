"""
# __init__.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
"""HEP event generator and analysis tools.

Sub-packages are imported lazily, on first use, so that loading one tool
does not import every bundle's dependencies, and a subset install
(e.g. `tb install heptapod[inspire,pdg]`) that omits heavy bundle deps
like pythia8mc, sherpa-mc, sympy, feyngraph can still load this package.
"""

# Each sub-package is wrapped: if its top-level deps are missing, the
# sub-package fails to import and we keep going. Toolbase's per-tool import
# skip handles the per-tool surfacing.
_SUBPACKAGES = (
    "algebra", "analysis", "central_production", "eda", "eft", "feyngraph", "feynrules", "form", "inspire",
    "literature", "llp", "logging", "martin", "mg5", "nda", "oneloop", "pdg", "pythia",
    "sherpa", "ufoform", "units", "wolfram",
)

# A path argument written "<sandbox>/..." (the sandbox root as harnesses and
# run records show it) resolves against base_directory, for every tool.
from .sandbox_paths import install as _install_sandbox_placeholder  # noqa: E402

_install_sandbox_placeholder()


def __getattr__(name):
    """Import a sub-package on first use (PEP 562).

    Importing them all here made loading any one tool import every bundle's
    dependencies (ROOT, wilson, sympy, ...), which pushed the toolkit host's
    start past toolbase's 60 s limit on a cold cache. A sub-package that
    cannot be imported (a subset install) raises AttributeError, as a missing
    attribute should.
    """
    if name in _SUBPACKAGES:
        import importlib
        try:
            return importlib.import_module(f"{__name__}.{name}")
        except ImportError as exc:
            raise AttributeError(f"tools.{name} is not available: {exc}") from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
