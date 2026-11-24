"""
# yoda.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Read the YODA files Rivet writes, without YODA.

A YODA file is a sequence of objects, each between `BEGIN <TYPE> <path>` and `END <TYPE>`: a header of
`key: value` lines, a `---` separator, and the data. `read` returns every object as a dict:

  path, type      the object's path (/ANA/d01-x01-y01, /RAW/..., /_XSEC) and its YODA type
  edges           the bin edges of a numeric axis (n+1 numbers), or the labels of a discrete one (n strings)
  values          the value of each of the n bins: sumW for a histogram, the value for an estimate
  errors          the symmetric uncertainty of each bin: sqrt(sumW2) for a histogram, the larger of the
                  quoted down and up errors for an estimate (None when the file gives none)
  value, error    for a zero-dimensional object (a counter or Estimate0D)

The underflow and overflow rows of a numeric axis, and the "otherflow" row of a discrete one, are dropped. An
estimate Rivet could not compute (an empty bin of a ratio) reads as NaN.
"""
import gzip
import json
import math
import re
import sys

_BEGIN = re.compile(r'^BEGIN (\S+) (\S+)')


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def _num(x):
    return float('nan') if x in ('nan', '---') else float(x)


def _edges(text):
    inner = text.strip()[1:-1].strip()
    if not inner:
        return [], False
    if inner.startswith('"'):
        return [s for s in json.loads('[' + inner + ']')], True
    return [float(x) for x in inner.split(',')], False


def _parse(kind, path, lines):
    obj = {'path': path, 'type': kind}
    data, edges, discrete, in_data = [], None, False, False
    for line in lines:
        s = line.strip()
        if s == '---':
            in_data = True
            continue
        if not in_data:
            if ':' in s:
                k, v = s.split(':', 1)
                obj.setdefault('header', {})[k.strip()] = v.strip()
            continue
        if not s or s.startswith('#'):
            continue
        if s.startswith('Edges('):
            edges, discrete = _edges(s.split(':', 1)[1])
            continue
        if ':' in s:
            continue
        data.append([_num(x) for x in s.split()])
    is_histo = 'HISTO' in kind or 'COUNTER' in kind or 'PROFILE' in kind
    def val(row):
        return row[0]
    def err(row):
        if is_histo:
            return math.sqrt(row[1]) if len(row) > 1 and row[1] == row[1] else None
        if len(row) >= 3:
            return max(abs(row[1]), abs(row[2])) if row[1] == row[1] and row[2] == row[2] else None
        return None
    if edges is None:
        if data:
            obj['value'], obj['error'] = val(data[0]), err(data[0])
        return obj
    rows = data[1:] if discrete else data[1:-1]
    obj['edges'] = edges
    obj['discrete'] = discrete
    obj['values'] = [val(r) for r in rows]
    obj['errors'] = [err(r) for r in rows]
    return obj


def read(path):
    """Every object of a YODA file, keyed by path."""
    out, cur, kind, lines = {}, None, None, []
    with _open(path) as fh:
        for line in fh:
            if cur is None:
                m = _BEGIN.match(line)
                if m:
                    kind, cur, lines = m.group(1), m.group(2), []
                continue
            if line.startswith('END '):
                out[cur] = _parse(kind, cur, lines)
                cur = None
                continue
            lines.append(line)
    return out


def cross_section_pb(objects):
    """The run's cross section in pb (/_XSEC), or None."""
    x = objects.get('/_XSEC') or objects.get('/RAW/_XSEC')
    return x.get('value') if x else None


def main(argv=None):
    path = (argv or sys.argv[1:])[0]
    objs = read(path)
    for p, o in objs.items():
        if 'values' in o:
            print(p, o['type'], 'bins', len(o['values']), 'sum', sum(v for v in o['values'] if v == v))
        else:
            print(p, o['type'], o.get('value'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
