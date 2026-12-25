"""
# background.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Whether a background run's process has ended, for the tools that start one
and follow it on later calls (GridpackBuildTool, CMSDriverChainTool).
"""

import os


def has_exited(pid: int) -> bool:
    """
    True once pid has ended, including when it is a zombie.

    The server that started the run is its parent and never waits for it, so
    the ended process stays a zombie, and `os.kill(pid, 0)` still succeeds on
    a zombie. Seen at LPC: a run that ended without writing its exit code read
    as running until the pid file was removed by hand. A child of this process
    is reaped here; any other zombie is recognized from /proc (Linux).
    """
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return True
    except ChildProcessError:          # not our child: started by another server
        pass
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            # "pid (comm) S ...": comm may hold spaces, the state follows ")".
            return fh.read().rpartition(")")[2].split()[0] == "Z"
    except (OSError, IndexError):
        return False
