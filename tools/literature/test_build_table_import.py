"""
# test_build_table_import.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Importing tools.literature.build_table must not run pdflatex or write
tex_table.json into the working directory as a side effect.
"""

import importlib
import subprocess
import sys

import pytest

pytest.importorskip("pypdfium2")


def test_import_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, "tools.literature.build_table", raising=False)

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: calls.append(a))

    mod = importlib.import_module("tools.literature.build_table")
    assert callable(mod.main)
    assert calls == []
    assert list(tmp_path.iterdir()) == []
