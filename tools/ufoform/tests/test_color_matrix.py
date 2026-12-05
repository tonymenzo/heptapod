"""
# test_color_matrix.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The color matrix C_ij = sum over colors of C_i conj(C_j) must be Hermitian
and positive semidefinite: it is a Gram matrix.

u u~ > g g g is the case that tests it. Line ids restart in every diagram,
so an internal color index named by line id alone, `can0`, is a gluon line
(adjoint, dimension NC^2 - 1) in one diagram and a quark line (fundamental,
dimension NC) in another. Every index is declared once, so one of them is
reduced in the wrong dimension: 36 entries break C_ij = conj(C_ji), the
smallest eigenvalue is -2.4, and |M|^2 comes out 20% high -- while every
process with fewer than three gluons is exact, and the Ward identity even
holds, since each diagram's own color tensor is self-consistent.

A Gram matrix check needs no reference and catches the whole class.
"""

import math

import pytest

from tools.form import FormRunner
from tools.ufoform import SquaredAmplitude


def _matrix(sm, tmp_path, process):
    amp = SquaredAmplitude(sm, process, minimal_weighted=True)
    comps_a = [c for i in range(len(amp.diagrams)) for c in amp._components(i, "a")]
    comps_b = [c for i in range(len(amp.diagrams)) for c in amp._components(i, "b")]
    keys = {}
    for x in comps_a:
        for y in comps_b:
            keys.setdefault((x.color, y.color_conj), len(keys))
    result = FormRunner().run_code(amp.color_program(sorted(keys, key=keys.get)),
                                   save_path=str(tmp_path / "color.frm"))
    assert result.success, result.errors
    sym = result.parsed_results["symbolic"]

    def value(text):
        return complex(eval(text.replace(" ", "").replace("i_", "1j").replace("^", "**"),
                            {"__builtins__": {}}))

    n = len(comps_a)
    return [[value(sym[f"cf{keys[(comps_a[i].color, comps_b[j].color_conj)]}"])
             for j in range(n)] for i in range(n)]


def _min_eigenvalue(c):
    """Smallest eigenvalue of a Hermitian matrix, by Jacobi rotations on its
    real symmetric embedding [[Re, -Im], [Im, Re]] (stdlib only)."""
    n = len(c)
    a = [[0.0] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            a[i][j] = a[i + n][j + n] = c[i][j].real
            a[i + n][j] = c[i][j].imag
            a[i][j + n] = -c[i][j].imag
    m = 2 * n
    for _ in range(100):
        off = max(abs(a[p][q]) for p in range(m) for q in range(m) if p != q)
        if off < 1e-12:
            break
        for p in range(m):
            for q in range(p + 1, m):
                if abs(a[p][q]) < 1e-14:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                cs, sn = math.cos(theta), math.sin(theta)
                for k in range(m):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = cs * akp - sn * akq, sn * akp + cs * akq
                for k in range(m):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = cs * apk - sn * aqk, sn * apk + cs * aqk
    return min(a[i][i] for i in range(m))


@pytest.mark.parametrize("process", ["u u~ > g g g", "g g > g g", "u u~ > g g a"])
def test_the_color_matrix_is_a_gram_matrix(form_available, sm, tmp_path, process):
    c = _matrix(sm, tmp_path, process)
    n = len(c)
    for i in range(n):
        for j in range(n):
            assert c[i][j] == pytest.approx(c[j][i].conjugate(), abs=1e-9), (i, j)
    assert _min_eigenvalue(c) > -1e-9
