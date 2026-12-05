"""
# _run_selection.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Run one signature's selection in its own interpreter: the subprocess signatures.yields starts.

    python _run_selection.py request.json result.json

request.json holds the implementation's path, its backend and function, the events path, the corrections and the
options. A Python implementation is loaded by its path and called as select(events, corrections=..., **options); a
declared selection (backend "selection", format heptapod-selection/1) is applied by HEPTAPOD's engine
(tools.selection.engine.per_event). The list of (category, observable, weight), (None, None, weight) or None per
event is written to result.json. This file imports nothing else from HEPTAPOD, so any interpreter with the selection's
own dependencies (and HEPTAPOD on its path, for a declared or truth-level selection) can run it.
"""
import importlib.util
import json
import sys


def main(request_path, result_path):
    # No __pycache__ for the implementation: a selection edited within the
    # second its cached bytecode was written, at the same size, would
    # otherwise run as the old code.
    sys.dont_write_bytecode = True
    req = json.loads(open(request_path).read())
    if req.get('backend') == 'selection':
        from tools.selection import engine
        sel = json.loads(open(req['implementation']).read())
        out, _, _ = engine.per_event(req['events'], sel)
    else:
        spec = importlib.util.spec_from_file_location('signature_selection', req['implementation'])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = getattr(mod, req['function'])(req['events'], corrections=req['corrections'], **req['options'])
    rows = [None if ev is None else [ev[0], None if ev[1] is None else float(ev[1]), float(ev[2])] for ev in out]
    with open(result_path, 'w') as fh:
        json.dump(rows, fh)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
