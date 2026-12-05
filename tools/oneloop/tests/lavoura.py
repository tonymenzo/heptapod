"""
# lavoura.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

A test oracle: the one-loop f1 -> f2 gamma dipole coefficients of
L. Lavoura, "General formulae for f1 -> f2 gamma", Eur. Phys. J. C29 (2003)
191, hep-ph/0302221, for a scalar boson B and a fermion F with

    L = B Fbar (L_i gamma_L + R_i gamma_R) f_i + h.c.     (eq. 26)

and M^mu = ubar_2 [i sigma^{mu nu} q_nu (sigma_L gamma_L + sigma_R gamma_R) + ...] u_1,
q = p1 - p2 (eqs. 1-6). sigma_L,R from eqs. (32)-(39), with the loop
integrals a, c_i, d_i, f (eqs. 11-13) and their barred partners (eqs. 17-19)
taken EXACTLY in the external masses -- Feynman parameters, integrated with
mpmath -- rather than in eqs. (20)-(25)'s m1 = m2 = 0 approximation, which
the tests check them against too. q^2 = 0.

Q_F and Q_B are the charges of F and B in units of e (Q_f = Q_F - Q_B,
eq. 31); for a gluon they are the colour factors of the gluon attached to F
and to B, and for coloured loops a photon's charges carry the colour sum.
Lavoura's sigma has e stripped and includes the loop integrals' i.
"""

import mpmath as mp


def _simplex(g):
    """int_0^1 dx int_0^(1-x) dy g(x, y)."""
    return mp.quad(lambda x: mp.quad(lambda y: g(x, y), [0, 1 - x]), [0, 1])


def integrals(m1, m2, mF, mB):
    """a, c1, c2, d1, d2, f and abar, cbar1, cbar2, dbar1, dbar2, fbar (eqs. 11-13, 17-19)."""
    m1, m2, mF, mB = (mp.mpf(v) for v in (m1, m2, mF, mB))
    p11, p22, p12 = m1 ** 2, m2 ** 2, (m1 ** 2 + m2 ** 2) / 2

    def sq(x, y):
        return x * x * p11 + y * y * p22 + 2 * x * y * p12

    def delta(x, y):          # D_B D_1F D_2F: weights 1-x-y, x, y
        return sq(x, y) - x * p11 - y * p22 + (1 - x - y) * mB ** 2 + (x + y) * mF ** 2

    def deltab(x, y):         # D_1B D_2B D_F
        return sq(x, y) - x * p11 - y * p22 + (x + y) * mB ** 2 + (1 - x - y) * mF ** 2

    pre = 1j / (16 * mp.pi ** 2)
    a = -pre * _simplex(lambda x, y: 1 / delta(x, y))
    c1 = pre * _simplex(lambda x, y: x / delta(x, y))
    c2 = pre * _simplex(lambda x, y: y / delta(x, y))
    d1 = -pre * _simplex(lambda x, y: x * x / delta(x, y))
    d2 = -pre * _simplex(lambda x, y: y * y / delta(x, y))
    f = -pre * _simplex(lambda x, y: x * y / delta(x, y))
    ab = -pre * _simplex(lambda x, y: 1 / deltab(x, y))
    cb1 = -pre * _simplex(lambda x, y: x / deltab(x, y))
    cb2 = -pre * _simplex(lambda x, y: y / deltab(x, y))
    db1 = -pre * _simplex(lambda x, y: x * x / deltab(x, y))
    db2 = -pre * _simplex(lambda x, y: y * y / deltab(x, y))
    fb = -pre * _simplex(lambda x, y: x * y / deltab(x, y))
    return (a, c1, c2, d1, d2, f), (ab, cb1, cb2, db1, db2, fb)


def integrals_massless(mF, mB):
    """eqs. (20)-(25): the same at m1 = m2 = 0, in closed form."""
    t = mp.mpf(mF) ** 2 / mp.mpf(mB) ** 2
    pre = 1j / (16 * mp.pi ** 2 * mp.mpf(mB) ** 2)
    L = mp.log(t)
    a = pre * (-1 / (t - 1) + L / (t - 1) ** 2)
    c = pre * ((t - 3) / (4 * (t - 1) ** 2) + L / (2 * (t - 1) ** 3))
    d = pre * ((-2 * t ** 2 + 7 * t - 11) / (18 * (t - 1) ** 3) + L / (3 * (t - 1) ** 4))
    ab = pre * (1 / (t - 1) - t * L / (t - 1) ** 2)
    cb = pre * ((3 * t - 1) / (4 * (t - 1) ** 2) - t ** 2 * L / (2 * (t - 1) ** 3))
    db = pre * ((11 * t ** 2 - 7 * t + 2) / (18 * (t - 1) ** 3) - t ** 3 * L / (3 * (t - 1) ** 4))
    return (a, c, c, d, d, d / 2), (ab, cb, cb, db, db, db / 2)


def sigmas(m1, m2, mF, mB, QF, QB, L1, R1, L2, R2, exact=True):
    """Lavoura's (sigma_L, sigma_R), eqs. (27)-(39)."""
    (a, c1, c2, d1, d2, f), (ab, cb1, cb2, db1, db2, fb) = (
        integrals(m1, m2, mF, mB) if exact else integrals_massless(mF, mB))
    m1, m2, mF = (mp.mpf(v) for v in (m1, m2, mF))
    k1, k2, k3 = m1 * (c1 + d1 + f), m2 * (c2 + d2 + f), mF * (c1 + c2)
    kb1, kb2, kb3 = m1 * (-cb1 + db1 + fb), m2 * (-cb2 + db2 + fb), mF * (-ab + cb1 + cb2)
    lam, rho = mp.conj(L2) * L1, mp.conj(R2) * R1
    zeta, ups = mp.conj(L2) * R1, mp.conj(R2) * L1
    sL = QF * (rho * k1 + lam * k2 + ups * k3) + QB * (rho * kb1 + lam * kb2 + ups * kb3)
    sR = QF * (lam * k1 + rho * k2 + zeta * k3) + QB * (lam * kb1 + rho * kb2 + zeta * kb3)
    return complex(sL), complex(sR)


def gauge_sigmas(m1, m2, mF, mB, QF, QB, L1, R1, L2, R2):
    """Lavoura's (sigma_L, sigma_R) for a vector boson B with its would-be
    Goldstone in the Feynman-'t Hooft gauge, eqs. (44)-(60):
    L = B_alpha Fbar gamma^alpha (L_i gamma_L + R_i gamma_R) f_i + h.c."""
    (a, c1, c2, d1, d2, f), (ab, cb1, cb2, db1, db2, fb) = integrals(m1, m2, mF, mB)
    m1, m2, mF, mB = (mp.mpf(v) for v in (m1, m2, mF, mB))
    rF, r1, r2 = mF ** 2 / mB ** 2, m1 ** 2 / mB ** 2, m2 ** 2 / mB ** 2
    y1 = m1 * (2 * a + 4 * c1 + 2 * c2 + 2 * d1 + 2 * f + rF * (-c2 + d1 + f) + r2 * (c2 + d2 + f))
    y2 = m2 * (2 * a + 2 * c1 + 4 * c2 + 2 * d2 + 2 * f + rF * (-c1 + d2 + f) + r1 * (c1 + d1 + f))
    y3 = mF * (-4 * a - 4 * c1 - 4 * c2 + rF * (c1 + c2) - r1 * (c1 + d1 + f) - r2 * (c2 + d2 + f))
    y4 = -m1 * m2 * mF / mB ** 2 * (d1 + d2 + 2 * f)
    yb1 = m1 * (2 * cb2 + 2 * db1 + 2 * fb + rF * (ab - 2 * cb1 - cb2 + db1 + fb) + r2 * (-cb2 + db2 + fb))
    yb2 = m2 * (2 * cb1 + 2 * db2 + 2 * fb + rF * (ab - cb1 - 2 * cb2 + db2 + fb) + r1 * (-cb1 + db1 + fb))
    yb3 = mF * (-4 * cb1 - 4 * cb2 + rF * (-ab + cb1 + cb2) + r1 * (cb1 - db1 - fb) + r2 * (cb2 - db2 - fb))
    yb4 = m1 * m2 * mF / mB ** 2 * (-ab + 2 * cb1 + 2 * cb2 - db1 - db2 - 2 * fb)
    lam, rho = mp.conj(L2) * L1, mp.conj(R2) * R1
    zeta, ups = mp.conj(L2) * R1, mp.conj(R2) * L1
    sL = QF * (rho * y1 + lam * y2 + ups * y3 + zeta * y4) + QB * (rho * yb1 + lam * yb2 + ups * yb3 + zeta * yb4)
    sR = QF * (lam * y1 + rho * y2 + zeta * y3 + ups * y4) + QB * (lam * yb1 + rho * yb2 + zeta * yb3 + ups * yb4)
    return complex(sL), complex(sR)
