"""
# cms_container.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Find the cmssw-elN wrapper a generated command calls.

The wrappers live in /cvmfs/cms.cern.ch/common, which is on PATH only after
`source /cvmfs/cms.cern.ch/cmsset_default.sh`. A tool server started from a
shell that skipped it (a non-login `ssh host cmd`, a harness config without
the source line) would run `cmssw-el8 ...` and get bash's "No such file or
directory", which reads as a missing script, not a missing wrapper.
"""

import os
import shutil
from typing import Optional

CMS_COMMON = "/cvmfs/cms.cern.ch/common"


def container_command(name: str) -> Optional[str]:
    """
    What to call for wrapper `name`: the bare name if it is on PATH, else its
    absolute path under CMS_COMMON if that exists, else None.

    The bare name is kept when it resolves, so a command (and the signature a
    background build stores of it) does not change for a server that already
    has cmsset_default.sh in its environment.
    """
    if shutil.which(name):
        return name
    path = os.path.join(CMS_COMMON, name)
    if os.access(path, os.X_OK):
        return path
    return None
