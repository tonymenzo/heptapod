"""Smoke test: the legacy MCP servers can import the toolkit.

The servers are launched as ``python /abs/path/_legacy_mcp/heptapod_server_stdio.py``
from an arbitrary working directory, so ``sys.path[0]`` is ``_legacy_mcp/`` and
the repository root is only importable because ``heptapod_tools`` inserts
``REPO_ROOT``. When that pointed one directory too high, every tool group failed
with ``No module named 'tools'`` and the server came up serving 0 tools, with only
a warning on stderr.

Each check runs in a fresh, isolated interpreter (``-I``: no PYTHONPATH, no cwd
on sys.path) started outside the repository, so pytest's own sys.path handling
cannot mask the bug.
"""
import json
import subprocess
import sys
from pathlib import Path

LEGACY_DIR = Path(__file__).resolve().parent
REPO_ROOT = LEGACY_DIR.parent

PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])          # what `python _legacy_mcp/<server>.py` does
import heptapod_tools
import tools
tl = heptapod_tools.get_tools("pdg", base_dir=sys.argv[2])
print(json.dumps({"repo_root": str(heptapod_tools.REPO_ROOT),
                  "tools_pkg": tools.__file__,
                  "n_pdg_tools": len(tl)}))
"""


def _probe(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, str(LEGACY_DIR), str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No module named 'tools'" not in proc.stderr, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_repo_root_is_the_repository(tmp_path):
    out = _probe(tmp_path)
    assert Path(out["repo_root"]) == REPO_ROOT
    assert Path(out["tools_pkg"]).resolve().is_relative_to(REPO_ROOT / "tools")


def test_a_tool_group_loads(tmp_path):
    # pdg needs no config.py (gitignored), so this runs on a fresh clone.
    assert _probe(tmp_path)["n_pdg_tools"] > 0


def test_servers_insert_the_repo_root():
    # Both server scripts must add exactly one level up (the repo), not two.
    for name in ("heptapod_server_stdio.py", "heptapod_server_http.py"):
        src = (LEGACY_DIR / name).read_text()
        assert "os.path.dirname(__file__), '..')))" in src, name
        assert "os.path.dirname(__file__), '..', '..')" not in src, name
