"""
# requirements.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Print the pip requirements of a full heptapod install, one per line.

    python requirements.py TOOLKIT_YAML REQUIREMENTS_TXT

That is requirements.txt plus every bundle's `deps:` in toolkit.yaml, which
is what `tb install` puts in a venv. The image installs exactly this set, so
a tool sees the same Python packages in the image as in a venv; environment
markers (the pythia8mc wheel's platform list, say) are kept for pip to
evaluate.
"""
import sys

import yaml


def main(toolkit_yaml: str, requirements_txt: str) -> int:
    specs = []
    with open(requirements_txt) as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                specs.append(line)
    with open(toolkit_yaml) as fh:
        manifest = yaml.safe_load(fh)
    for bundle in (manifest.get("bundles") or {}).values():
        specs.extend((bundle or {}).get("deps") or [])
    seen = set()
    for spec in specs:
        if spec not in seen:
            seen.add(spec)
            print(spec)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} TOOLKIT_YAML REQUIREMENTS_TXT")
    sys.exit(main(sys.argv[1], sys.argv[2]))
