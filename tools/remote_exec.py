"""
# remote_exec.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Run a command on this machine, or on another host over ssh.

A tool server on a laptop has no cvmfs, no dasgoclient and no condor; the
cluster's login node has all three. Tools that call such commands take a
`remote_host` and route the call through `run`, so the same tool works in
both places.

ssh runs with BatchMode: a password prompt would hang the agent. Any login
that needs no prompt works -- a key, a Kerberos ticket (GSSAPI), or an open
ControlMaster connection -- and `remote_host` may be an alias from
~/.ssh/config.
"""

import os
import shlex
import subprocess
from typing import List, Optional

# ssh's own exit status when it fails (cannot connect, authentication refused).
SSH_FAILED = 255


class RemoteUnreachable(RuntimeError):
    """ssh itself failed: the command never ran on the remote host."""


def ssh_base(host: str, key: Optional[str] = None) -> List[str]:
    """ssh argv prefix. BatchMode: a password prompt would hang the agent."""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30"]
    if key:
        cmd += ["-i", os.path.expanduser(key)]
    return cmd + [host]


def run(cmd: List[str], remote_host: Optional[str] = None,
        ssh_key: Optional[str] = None, setup: Optional[str] = None,
        proxy: Optional[str] = None, timeout: float = 120.0
        ) -> subprocess.CompletedProcess:
    """
    Run `cmd` here, or on `remote_host` over ssh, capturing text output.

    Remote only: `setup` is a script sourced first, quietly (e.g.
    /cvmfs/cms.cern.ch/cmsset_default.sh, which a non-interactive ssh shell
    has not sourced), and `proxy` is exported as X509_USER_PROXY. Locally the
    command runs in this process's environment, as before, with `proxy`
    exported if given.

    Raises FileNotFoundError (the command, or ssh, is not on PATH),
    subprocess.TimeoutExpired, and RemoteUnreachable when ssh exits 255.
    """
    if not remote_host:
        env = None
        if proxy:
            env = dict(os.environ, X509_USER_PROXY=proxy)
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env)
    parts = []
    if setup:
        parts.append(f"source {shlex.quote(setup)} >/dev/null 2>&1")
    if proxy:
        parts.append(f"export X509_USER_PROXY={shlex.quote(proxy)}")
    parts.append(" ".join(shlex.quote(c) for c in cmd))
    completed = subprocess.run(
        ssh_base(remote_host, ssh_key) + ["; ".join(parts)],
        capture_output=True, text=True, timeout=timeout)
    if completed.returncode == SSH_FAILED:
        raise RemoteUnreachable(
            f"ssh to {remote_host} failed: "
            f"{(completed.stderr or '').strip()[:300]} -- check that "
            f"`ssh {remote_host} true` works without a prompt (kinit, keys).")
    return completed
