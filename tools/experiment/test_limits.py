"""
# test_limits.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Known answers for the limits from binned yields, and the tool.
"""

import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tools.experiment import limits  # noqa: E402
from tools.experiment.tool import LimitFromYieldsTool  # noqa: E402


def test_background_free_count_is_three_events():
    out = limits.limits([{"signal": 1.0, "background": 0.0, "observed": 0}])
    assert out["method"].startswith("CLs, exact")
    assert out["observed"] == pytest.approx(2.996, abs=0.01)


def test_counting_b3_n3():
    assert limits.limits([{"signal": 1.0, "background": 3.0, "observed": 3}])["observed"] == pytest.approx(5.4, abs=0.1)


def test_large_background_is_gaussian():
    out = limits.limits([{"signal": 1.0, "background": 1e4}])
    assert out["expected"] == pytest.approx(1.96 * 100, rel=0.03)
    b = out["expected_bands"]
    assert b["-2sigma"] < b["-1sigma"] < out["expected"] < b["+1sigma"] < b["+2sigma"]


def test_uncertainty_weakens_the_limit():
    plain = limits.limits([{"signal": 1.0, "background": 100.0}])["expected"]
    unc = limits.limits([{"signal": 1.0, "background": 100.0, "background_rel_unc": 0.2}])["expected"]
    assert unc > 1.3 * plain


def test_small_bins_warn():
    out = limits.limits([{"signal": 1.0, "background": 1.0}, {"signal": 1.0, "background": 100.0}])
    assert "warning" in out


def test_discovery_matches_the_closed_form():
    d = limits.discovery([{"signal": 10.0, "background": 100.0}])
    assert d["z_at_mu_1"] == pytest.approx(math.sqrt(2 * (110 * math.log(1.1) - 10)), rel=1e-6)
    assert d["mu_3sigma"] < d["mu_5sigma"]


def test_the_tool_records_its_input(tmp_path):
    (tmp_path / "y.json").write_text(json.dumps({"bins": [{"signal": 1.0, "background": 0.0, "observed": 0}]}))
    out = json.loads(LimitFromYieldsTool(base_directory=str(tmp_path)).execute(
        yields_path="y.json", output_path="out/limit.json", discovery=True))
    assert out["observed"] == pytest.approx(2.996, abs=0.01) and len(out["yields"]["sha256"]) == 64
    assert "discovery" in out and (tmp_path / "out/limit.json").is_file()
    assert "Access Denied" in LimitFromYieldsTool(base_directory=str(tmp_path)).execute(yields_path="../y.json")


# Regressions from trial runs (3.14.9): the counting hang at large background, the method and bands in every
# mode, and inline bins.

def test_poisson_cdf_is_stable_at_large_means():
    # exp(-lam) underflows above lam ~ 745; the sums must not, and P(N <= n | n) -> 1/2 + 2/(3 sqrt(2 pi n)).
    assert limits._poisson_cdf(911, 911.5) == pytest.approx(0.50220259540573, rel=1e-10)
    assert limits._poisson_cdf(900, 1500.0) == pytest.approx(4.0532053771886505e-63, rel=1e-9)
    assert limits._poisson_cdf(0, 1000.0) == 0.0 and limits._poisson_cdf(2000, 1000.0) == 1.0
    assert limits._poisson_cdf(5, 3.0) == pytest.approx(0.9160820579686965, rel=1e-12)
    n = 10 ** 5
    assert limits._poisson_cdf(n, float(n)) == pytest.approx(0.5 + 2 / (3 * math.sqrt(2 * math.pi * n)), rel=1e-6)


def test_counting_at_large_background_returns():
    # The hnl-lhc8 inputs that hung the tool: B = 911.5 with a 100% log-normal background uncertainty, and
    # B = 94.4; the values are from an independent scipy computation with the same conventions.
    high = limits.limits([{"signal": 1, "background": 911.536303042688, "background_rel_unc": 0.9960693624565146}],
                         0.3, 0.95, "counting")
    assert high["expected"] == pytest.approx(784.8609528373435, rel=1e-6)
    assert high["expected_counts"]["median"] == 911
    central = limits.limits([{"signal": 1, "background": 94.384644922688, "background_rel_unc": 0.9627156577208392}],
                            0.3, 0.95, "counting")
    assert central["expected"] == pytest.approx(84.02139452567319, rel=1e-6)


def test_counting_beyond_its_range_is_an_error_not_a_hang():
    with pytest.raises(ValueError, match="use asymptotic"):
        limits.limits([{"signal": 1.0, "background": 5e6}], method="counting")


def test_counting_agrees_with_asymptotic_at_large_background():
    bins = [{"signal": 3835.406484832764, "background": 226.70966116854217, "background_rel_unc": 0.3}]
    c = limits.limits(bins, 0.1, method="counting")["expected"]
    a = limits.limits(bins, 0.1, method="asymptotic")["expected"]
    assert c == pytest.approx(a, rel=0.01)


@pytest.mark.parametrize("bins,method,used", [
    ([{"signal": 1.0, "background": 3.0}], "auto", "counting"),
    ([{"signal": 1.0, "background": 30.0}], "auto", "asymptotic"),
    ([{"signal": 1.0, "background": 30.0, "background_rel_unc": 0.2}], "counting", "counting"),
    ([{"signal": 1.0, "background": 3.0}], "asymptotic", "asymptotic"),
])
def test_every_mode_names_its_method_and_gives_bands(bins, method, used):
    out = limits.limits(bins, method=method)
    assert out["method_used"] == used and out["method_requested"] == method and out["method_reason"]
    b = out["expected_bands"]
    assert b["-2sigma"] <= b["-1sigma"] <= out["expected"] <= b["+1sigma"] <= b["+2sigma"]
    assert b["-1sigma"] < b["+1sigma"]


def test_counting_bands_are_the_limits_at_the_count_quantiles():
    out = limits.limits([{"signal": 1.0, "background": 3.0}], method="counting")
    c = out["expected_counts"]
    assert (c["-2sigma"], c["-1sigma"], c["median"], c["+1sigma"], c["+2sigma"]) == (0, 1, 3, 5, 7)
    assert out["expected_bands"]["-2sigma"] == pytest.approx(2.996, abs=0.01)


def test_unknown_method_and_no_signal_are_errors():
    with pytest.raises(ValueError, match="method"):
        limits.limits([{"signal": 1.0, "background": 3.0}], method="exact")
    with pytest.raises(ValueError, match="positive signal"):
        limits.limits([{"signal": 0.0, "background": 3.0}])


def test_the_tool_takes_inline_bins(tmp_path):
    tool = LimitFromYieldsTool(base_directory=str(tmp_path))
    out = json.loads(tool.execute(bins=[{"signal": 1.0, "background": 0.0, "observed": 0}], cl=0.95,
                                  output_path="lim.json"))
    assert out["observed"] == pytest.approx(2.996, abs=0.01) and out["method_used"] == "counting"
    assert out["yields"]["inline"]["bins"][0]["background"] == 0.0
    assert json.loads((tmp_path / "lim.json").read_text())["yields"]["inline"]["cl"] == 0.95


def test_the_tool_says_what_to_pass(tmp_path):
    tool = LimitFromYieldsTool(base_directory=str(tmp_path))
    assert "pass yields_path" in tool.execute()
    (tmp_path / "y.json").write_text(json.dumps({"bins": [{"signal": 1.0, "background": 1.0}]}))
    assert "not both" in tool.execute(yields_path="y.json", bins=[{"signal": 1.0, "background": 1.0}])
    assert "go in the yields file" in tool.execute(yields_path="y.json", method="counting")
    (tmp_path / "bad.json").write_text(json.dumps({"signal": 1.0, "background": 1.0}))
    assert 'non-empty "bins" list' in tool.execute(yields_path="bad.json")
    assert 'needs "signal" and "background"' in tool.execute(bins=[{"s": 1.0, "b": 1.0}])


# The asymptotic method on pyhf. The 3.14.15 coordinate descent stalled in the valley between large
# signal and background uncertainties (limits too strong); the 3.14.16 joint Newton did not reach the pulls of
# hundreds of sigma that a small k takes at mu >> limit (ProfileNotConverged in 20 trial calls). The
# references below are independent of pyhf and of each other's code.
#
# Agreement is to 1e-4 relative: iminuit's EDM goal at tolerance 1e-3 leaves -2 ln L within ~1e-6 of its
# minimum, a few 1e-5 in the limit at worst.
_REL = 1e-4

_REPRO = [{"signal": 3196.9632552539956, "background": 1000, "background_rel_unc": 0.5}]


def _nested_profile(mu, s, b, kb, ks, n):
    """An independent profile for one bin: an outer golden search in t_s over a nested one in t_b, each on
    [-30, 30] and to machine precision (each is unimodal for these inputs)."""
    def golden(f, lo, hi):
        g = (math.sqrt(5) - 1) / 2
        for _ in range(200):
            c, d = hi - g * (hi - lo), lo + g * (hi - lo)
            lo, hi = (lo, d) if f(c) < f(d) else (c, hi)
        return f(0.5 * (lo + hi))

    def nll(ts, tb):
        lam = mu * s * (1 + ks) ** ts + b * (1 + kb) ** tb
        return lam - n * math.log(lam) + 0.5 * (ts * ts + tb * tb)
    return golden(lambda ts: golden(lambda tb: nll(ts, tb), -30, 30), -30, 30)


def test_large_signal_and_background_uncertainties():
    # The 3.14.15 reproduction: 0.1989 then; the scipy BFGS multi-start reference and brentq give 0.23948534119507.
    # The nested golden profile above puts sqrt(q_A) = 1.95996 at that mu, the median expected CLs = 0.05.
    out = limits.limits(_REPRO, 0.5, method="asymptotic")
    assert out["expected"] == pytest.approx(0.23948534119507, rel=_REL)
    mu = 0.23948534119507
    b0 = _nested_profile(0.0, 3196.9632552539956, 1000.0, 0.5, 0.5, 1000.0)
    q = 2 * (_nested_profile(mu, 3196.9632552539956, 1000.0, 0.5, 0.5, 1000.0) - b0)
    assert math.sqrt(q) == pytest.approx(1.959964, abs=1e-5)
    f = out["fit"]
    assert f["engine"] == "pyhf" and f["pyhf_version"] and f["all_valid"] and f["max_edm"] < 1e-5
    assert f["refit_checks"]["expected"]["spread"] < 1e-3


def test_normsys_code1_is_the_log_normal_factor():
    # Every model checks this on construction (at alpha = -2.5 and 1.7); here at more points, both nuisances
    # pulled together. (pyhf's default code4 is a polynomial inside |alpha| < 1, off by ~1e-7 relative here.)
    pytest.importorskip("pyhf")
    hf = limits._Hf([{"signal": 2.0, "background": 10.0, "background_rel_unc": 0.4}], 0.3, 1.0)
    cfg = hf.pdf.config
    for alpha in (-3.0, -0.5, 0.3, 2.0, 6.0):
        pars = cfg.suggested_init()
        for n in hf.nps:
            pars[cfg.par_slice(n).start] = alpha
        assert hf.pdf.expected_actualdata(pars)[0] == pytest.approx(2.0 * 1.3 ** alpha + 10.0 * 1.4 ** alpha, rel=1e-12)


# Multi-bin cases with large, correlated uncertainties: the expected limit and the discovery Z at mu = 1,
# against the scipy BFGS multi-start reference.
_MULTI = [
    ([{"signal": 50.0, "background": 200.0, "background_rel_unc": 0.4},
      {"signal": 120.0, "background": 400.0, "background_rel_unc": 0.5},
      {"signal": 30.0, "background": 50.0, "background_rel_unc": 0.3}], 0.4, 0.9420312236797477, 1.8826189586836275),
    ([{"signal": 800.0, "background": 1000.0, "background_rel_unc": 0.5},
      {"signal": 400.0, "background": 3000.0, "background_rel_unc": 0.5}], 0.5, 0.9510977387469339, 1.4797135437078004),
    ([{"signal": 10.0, "background": 20.0, "background_rel_unc": 0.2},
      {"signal": 40.0, "background": 15.0, "background_rel_unc": 1.0},
      {"signal": 5.0, "background": 500.0, "background_rel_unc": 0.05},
      {"signal": 60.0, "background": 60.0}], 0.3, 0.2536035785683223, 7.2211665981291),
]


@pytest.mark.parametrize("bins,ks,expected,z", _MULTI)
def test_multibin_large_correlated_uncertainties(bins, ks, expected, z):
    out = limits.limits(bins, ks, method="asymptotic")
    assert out["expected"] == pytest.approx(expected, rel=_REL)
    d = limits.discovery(bins, ks)
    assert d["z_at_mu_1"] == pytest.approx(z, rel=_REL)
    assert d["fit"]["all_valid"] and d["mu_3sigma"] < d["mu_5sigma"]


@pytest.mark.parametrize("b,k,rel", [(1000.0, 0.1, 0.01), (500.0, 0.2, 0.025), (300.0, 0.3, 0.04)])
def test_counting_agrees_with_asymptotic_at_large_background_with_uncertainties(b, k, rel):
    # Integrated (hybrid) and profiled uncertainties differ by 0.4%, 1.7% and 3.3% at these sizes.
    bins = [{"signal": 1.0, "background": b, "background_rel_unc": k}]
    c = limits.limits(bins, k, method="counting")["expected"]
    a = limits.limits(bins, k, method="asymptotic")["expected"]
    assert a == pytest.approx(c, rel=rel)


def test_observed_limit():
    # Observed at the nominal background reproduces the median expected; an excess weakens it, a deficit
    # strengthens it.
    bins = [{"signal": 5.0, "background": 100.0, "background_rel_unc": 0.2, "observed": 100.0},
            {"signal": 20.0, "background": 30.0, "background_rel_unc": 0.3, "observed": 30.0}]
    out = limits.limits(bins, 0.1)
    assert out["observed"] == pytest.approx(out["expected"], rel=_REL)
    up = limits.limits([dict(b, observed=b["observed"] + 15) for b in bins], 0.1)["observed"]
    down = limits.limits([dict(b, observed=b["observed"] - 8) for b in bins], 0.1)["observed"]
    assert down < out["observed"] < up
    assert "observed" in out["fit"]["refit_checks"]


def test_a_fit_that_fails_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(limits, "_REFIT_TOL", -1.0)
    with pytest.raises(limits.FitFailed, match="disagree"):
        limits.limits(_REPRO, 0.5, method="asymptotic")
    with pytest.raises(limits.FitFailed):
        limits.discovery(_REPRO, 0.5)
    out = LimitFromYieldsTool(base_directory=str(tmp_path)).execute(bins=_REPRO, signal_rel_unc=0.5)
    assert "Fit Failed" in out and "disagree" in out
    monkeypatch.setattr(limits, "_REFIT_TOL", 1e-3)
    pyhf = pytest.importorskip("pyhf")
    scipy_optimize = pytest.importorskip("scipy.optimize")

    def invalid(*args, **kwargs):
        raise pyhf.exceptions.FailedMinimization(scipy_optimize.OptimizeResult(message="no valid minimum (forced)"))
    monkeypatch.setattr(pyhf.infer, "hypotest", invalid)
    with pytest.raises(limits.FitFailed, match="did not converge .no valid minimum .forced"):
        limits.limits(_REPRO, 0.5, method="asymptotic")


# Extreme pulls and the sweep (3.14.16 regression: 20 trial calls failed with ProfileNotConverged).
#
# The references are from an independent scipy computation: every stationary point of each 1-D profile is
# located by a sign-change scan of the analytic derivative on a fixed grid of pulls from -1e6 to 1e3
# (log-spaced either side of 0) and refined by brentq, the lowest kept (the background nuisances inside the
# signal-nuisance scan); the limit is the brentq root in ln mu of sqrt(q_A) = Phi^-1(0.975), bracketed by a
# geometric scan. `_scan_reference` below is that computation, run live on a subset when scipy is present.

def _scan_reference(bins, ks, cl=0.95):
    np = pytest.importorskip("numpy")
    optimize = pytest.importorskip("scipy.optimize")
    stats = pytest.importorskip("scipy.stats")

    def min_1d(fun, dfun, grid):
        d = [dfun(t) for t in grid]
        cands = [grid[0], grid[-1]]
        for i in range(len(grid) - 1):
            if d[i] == 0:
                cands.append(grid[i])
            elif d[i] < 0 < d[i + 1]:
                cands.append(optimize.brentq(dfun, grid[i], grid[i + 1], xtol=1e-14, rtol=1e-15, maxiter=500))
        vals = [fun(t) for t in cands]
        k = int(np.argmin(vals))
        return cands[k], vals[k]

    def finite(f):
        def g(t):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                v = f(t)
            return v if np.isfinite(v) else np.inf
        return g
    tgrid = np.unique(np.concatenate([-np.logspace(-4, 6, 260), [0.0], np.logspace(-4, 3, 160)]))
    sgrid = np.unique(np.concatenate([-np.logspace(-4, 4, 70), [0.0], np.logspace(-4, 3, 50)]))

    def inner(u, b, c, n):
        if c == 0 or b == 0:
            lam = u + b
            return 0.0, (lam - (n * np.log(lam) if n > 0 else 0.0)) if lam > 0 else 0.0
        h = lambda t: (u + b * np.exp(c * t)) - (n * np.log(u + b * np.exp(c * t)) if n > 0 else 0.0) + 0.5 * t * t
        hd = lambda t: t + c * b * np.exp(c * t) * (1 - n / (u + b * np.exp(c * t)))
        return min_1d(finite(h), finite(hd), tgrid)

    bins = [x for x in bins if x["background"] > 0 or x["signal"] > 0]
    s = [float(x["signal"]) for x in bins]
    b = [float(x["background"]) for x in bins]
    c = [math.log1p(x.get("background_rel_unc", 0.0)) for x in bins]
    a = math.log1p(ks)

    def profile(mu):
        F = lambda ts: 0.5 * ts * ts + sum(inner(mu * si * np.exp(a * ts), bi, ci, bi)[1] for si, bi, ci in zip(s, b, c))
        if a == 0 or mu == 0:
            return F(0.0)

        def Fd(ts):
            g = ts
            for si, bi, ci in zip(s, b, c):
                u = mu * si * np.exp(a * ts)
                lam = u + bi * np.exp(ci * inner(u, bi, ci, bi)[0])
                g += a * u * (1 - bi / lam) if lam > 0 else 0.0
            return g
        return min_1d(finite(F), finite(Fd), sgrid)[1]
    f0 = profile(0.0)
    z = stats.norm.ppf(1 - (1 - cl) / 2)
    g = lambda lm: math.sqrt(max(2 * (profile(math.exp(lm)) - f0), 0.0)) - z
    lm = math.log(1e-8 * max(1.0, sum(b)) / sum(s))
    while g(lm) < 0:
        lm += math.log(10.0)
    return math.exp(optimize.brentq(g, lm - math.log(10.0), lm, xtol=1e-13, rtol=1e-12))


_EXTREME = [
    # The two trial inputs that failed in 3.14.16.
    ([{"signal": 1, "background": 379133.96, "background_rel_unc": 0.006457553716385176}], 0.0, 4904.85631414176),
    ([{"signal": 1527525.23, "background": 1527525.23, "background_rel_unc": 0.01}], 0.0, 0.019378986549170592),
]


@pytest.mark.parametrize("bins,ks,ref", _EXTREME)
def test_extreme_pulls_give_a_limit(bins, ks, ref):
    out = limits.limits(bins, ks)
    assert out["method_used"] == "asymptotic" and out["fit"]["all_valid"]
    assert out["expected"] == pytest.approx(ref, rel=_REL)
    # Gaussian check: 1.96 sqrt(b + (k b)^2) / s, to the log-normal asymmetry.
    b, k, s = bins[0]["background"], bins[0]["background_rel_unc"], bins[0]["signal"]
    assert out["expected"] == pytest.approx(1.96 * math.sqrt(b + (k * b) ** 2) / s, rel=0.03)


# The sweep: (b, k_b, k_s, s/b, reference expected limit), one bin, method asymptotic.
_SWEEP = [
    (1, 0, 0, 0.001, 3403.020102819705),
    (1, 0, 0, 1, 3.4030201028197027),
    (1, 0, 0, 1000, 0.0034030201028197034),
    (1, 0, 0.1, 0.001, 3443.6208237885517),
    (1, 0, 0.1, 1, 3.443620823788553),
    (1, 0, 0.1, 1000, 0.003443620823788553),
    (1, 0, 0.5, 0.001, 4132.901239381082),
    (1, 0, 0.5, 1, 4.132901239381086),
    (1, 0, 0.5, 1000, 0.004132901239381087),
    (1, 0.01, 0, 0.001, 3403.0583610703516),
    (1, 0.01, 0, 1, 3.4030583610703493),
    (1, 0.01, 0, 1000, 0.0034030583610703503),
    (1, 0.01, 0.1, 0.001, 3443.659889447027),
    (1, 0.01, 0.1, 1, 3.443659889447029),
    (1, 0.01, 0.1, 1000, 0.0034436598894470286),
    (1, 0.01, 0.5, 0.001, 4132.953703070894),
    (1, 0.01, 0.5, 1, 4.132953703070896),
    (1, 0.01, 0.5, 1000, 0.004132953703070897),
    (1, 0.3, 0, 0.001, 3428.279027513352),
    (1, 0.3, 0, 1, 3.4282790275133515),
    (1, 0.3, 0, 1000, 0.0034282790275133508),
    (1, 0.3, 0.1, 0.001, 3469.4171504496626),
    (1, 0.3, 0.1, 1, 3.469417150449664),
    (1, 0.3, 0.1, 1000, 0.0034694171504496643),
    (1, 0.3, 0.5, 0.001, 4167.616008405213),
    (1, 0.3, 0.5, 1, 4.167616008405212),
    (1, 0.3, 0.5, 1000, 0.004167616008405211),
    (1, 1, 0, 0.001, 3541.2923641472494),
    (1, 1, 0, 1, 3.5412923641472482),
    (1, 1, 0, 1000, 0.003541292364147248),
    (1, 1, 0.1, 0.001, 3584.9364625322805),
    (1, 1, 0.1, 1, 3.584936462532278),
    (1, 1, 0.1, 1000, 0.003584936462532279),
    (1, 1, 0.5, 0.001, 4324.7469544622745),
    (1, 1, 0.5, 1, 4.3247469544622765),
    (1, 1, 0.5, 1000, 0.0043247469544622765),
    (100, 0, 0, 0.001, 209.00500796461418),
    (100, 0, 0, 1, 0.20900500796461544),
    (100, 0, 0, 1000, 0.00020900500796461335),
    (100, 0, 0.1, 0.001, 212.41297043069414),
    (100, 0, 0.1, 1, 0.212412970430697),
    (100, 0, 0.1, 1000, 0.00021241297043069708),
    (100, 0, 0.5, 0.001, 267.49539988180794),
    (100, 0, 0.5, 1, 0.2674953998818004),
    (100, 0, 0.5, 1000, 0.00026749539988180613),
    (100, 0.01, 0, 0.001, 209.85791398682497),
    (100, 0.01, 0, 1, 0.20985791398682427),
    (100, 0.01, 0, 1000, 0.00020985791398682712),
    (100, 0.01, 0.1, 0.001, 213.28213964842396),
    (100, 0.01, 0.1, 1, 0.2132821396484182),
    (100, 0.01, 0.1, 1000, 0.0002132821396484214),
    (100, 0.01, 0.5, 0.001, 268.619142066015),
    (100, 0.01, 0.5, 1, 0.2686191420660143),
    (100, 0.01, 0.5, 1000, 0.00026861914206601395),
    (100, 0.3, 0, 0.001, 460.9307077486052),
    (100, 0.3, 0, 1, 0.46093070774926365),
    (100, 0.3, 0, 1000, 0.00046093070774860703),
    (100, 0.3, 0.1, 0.001, 470.2224847265576),
    (100, 0.3, 0.1, 1, 0.4702224847265447),
    (100, 0.3, 0.1, 1000, 0.00047022248472655155),
    (100, 0.3, 0.5, 0.001, 612.4981103853497),
    (100, 0.3, 0.5, 1, 0.6124981103853444),
    (100, 0.3, 0.5, 1000, 0.0006124981103853451),
    (100, 1, 0, 0.001, 793.5836793441159),
    (100, 1, 0, 1, 0.7935836793439726),
    (100, 1, 0, 1000, 0.0007935836793441092),
    (100, 1, 0.1, 0.001, 816.7606571517747),
    (100, 1, 0.1, 1, 0.8167606571517845),
    (100, 1, 0.1, 1000, 0.0008167606571517751),
    (100, 1, 0.5, 0.001, 1129.2833185101301),
    (100, 1, 0.5, 1, 1.129283318510138),
    (100, 1, 0.5, 1000, 0.0011292833185101066),
    (10000, 0, 0, 0.001, 19.727897069058475),
    (10000, 0, 0, 1, 0.01972789706905671),
    (10000, 0, 0, 1000, 1.9727897069096428e-05),
    (10000, 0, 0.1, 0.001, 20.067147119184582),
    (10000, 0, 0.1, 1, 0.020067147119156366),
    (10000, 0, 0.1, 1000, 2.006714711911616e-05),
    (10000, 0, 0.5, 0.001, 25.480607693280618),
    (10000, 0, 0.5, 1, 0.025480607693196582),
    (10000, 0, 0.5, 1000, 2.5480607693332684e-05),
    (10000, 0.01, 0, 0.001, 27.62138227076391),
    (10000, 0.01, 0, 1, 0.02762138227076025),
    (10000, 0.01, 0, 1000, 2.7621382270957695e-05),
    (10000, 0.01, 0.1, 0.001, 28.099796745173617),
    (10000, 0.01, 0.1, 1, 0.028099796745188737),
    (10000, 0.01, 0.1, 1000, 2.8099796745095575e-05),
    (10000, 0.01, 0.5, 0.001, 35.7200080979282),
    (10000, 0.01, 0.5, 1, 0.0357200080979312),
    (10000, 0.01, 0.5, 1000, 3.57200080978154e-05),
    (10000, 0.3, 0, 0.001, 402.6600822928049),
    (10000, 0.3, 0, 1, 0.40266008229296507),
    (10000, 0.3, 0, 1000, 0.0004026600822940296),
    (10000, 0.3, 0.1, 0.001, 411.6463144760049),
    (10000, 0.3, 0.1, 1, 0.4116463144758027),
    (10000, 0.3, 0.1, 1000, 0.0004116463144760073),
    (10000, 0.3, 0.5, 0.001, 544.161485396834),
    (10000, 0.3, 0.5, 1, 0.5441614853979323),
    (10000, 0.3, 0.5, 1000, 0.000544161485397606),
    (10000, 1, 0, 0.001, 743.5145593073544),
    (10000, 1, 0, 1, 0.7435145593081749),
    (10000, 1, 0, 1000, 0.0007435145593072833),
    (10000, 1, 0.1, 0.001, 769.1092109497372),
    (10000, 1, 0.1, 1, 0.7691092109498227),
    (10000, 1, 0.1, 1000, 0.000769109210948579),
    (10000, 1, 0.5, 0.001, 1083.6358733972386),
    (10000, 1, 0.5, 1, 1.0836358734010398),
    (10000, 1, 0.5, 1000, 0.0010836358734001468),
    (1e+07, 0, 0, 0.001, 0.6199230882001645),
    (1e+07, 0, 0, 1, 0.0006199230881999648),
    (1e+07, 0, 0, 1000, 6.199230881943179e-07),
    (1e+07, 0, 0.1, 0.001, 0.6306486240527517),
    (1e+07, 0, 0.1, 1, 0.0006306486240542893),
    (1e+07, 0, 0.1, 1000, 6.306486240519341e-07),
    (1e+07, 0, 0.5, 0.001, 0.8015321688073197),
    (1e+07, 0, 0.5, 1, 0.0008015321688032616),
    (1e+07, 0, 0.5, 1000, 8.015321687984052e-07),
    (1e+07, 0.01, 0, 0.001, 19.32339078561884),
    (1e+07, 0.01, 0, 1, 0.019323390785618896),
    (1e+07, 0.01, 0, 1000, 1.9323390785618967e-05),
    (1e+07, 0.01, 0.1, 0.001, 19.660948831015656),
    (1e+07, 0.01, 0.1, 1, 0.019660948831015716),
    (1e+07, 0.01, 0.1, 1000, 1.9660948830942114e-05),
    (1e+07, 0.01, 0.5, 0.001, 25.025687738599807),
    (1e+07, 0.01, 0.5, 1, 0.02502568773859988),
    (1e+07, 0.01, 0.5, 1000, 2.502568773847986e-05),
    (1e+07, 0.3, 0, 0.001, 402.03649176502614),
    (1e+07, 0.3, 0, 1, 0.4020364917374772),
    (1e+07, 0.3, 0, 1000, 0.0004020364917484953),
    (1e+07, 0.3, 0.1, 0.001, 411.0214073020911),
    (1e+07, 0.3, 0.1, 1, 0.41102140733981607),
    (1e+07, 0.3, 0.1, 1000, 0.0004110214072977018),
    (1e+07, 0.3, 0.5, 0.001, 543.4412719439046),
    (1e+07, 0.3, 0.5, 1, 0.5434412719396359),
    (1e+07, 0.3, 0.5, 1000, 0.0005434412719965683),
    (1e+07, 1, 0, 0.001, 742.9656766470065),
    (1e+07, 1, 0, 1, 0.7429656766570966),
    (1e+07, 1, 0, 1000, 0.0007429656766436236),
    (1e+07, 1, 0.1, 0.001, 768.6003596537018),
    (1e+07, 1, 0.1, 1, 0.7686003596504312),
    (1e+07, 1, 0.1, 1000, 0.0007686003596313289),
    (1e+07, 1, 0.5, 0.001, 1083.167759481552),
    (1e+07, 1, 0.5, 1, 1.0831677594830795),
    (1e+07, 1, 0.5, 1000, 0.001083167759481558),
]


# At b = 1e7 a call takes 10-20 s (numerical gradients over 1e7 events), so the unit test keeps the b = 1e7
# points without a signal uncertainty; the whole grid is in the validation of the change. MIGRAD's precision
# at 1e7 events is 2.3e-4 in the limit at worst (k_b = 1, k_s = 0.5), so those points get 3e-4.
@pytest.mark.parametrize("b,kb,ks,ratio,ref", [c for c in _SWEEP if c[0] < 1e7 or c[2] == 0])
def test_sweep_agrees_with_the_scan_reference(b, kb, ks, ratio, ref):
    out = limits.limits([{"signal": ratio * b, "background": b, "background_rel_unc": kb}], ks, method="asymptotic")
    assert out["expected"] == pytest.approx(ref, rel=_REL if b < 1e7 else 3e-4)
    assert out["fit"]["all_valid"]


# Multi-bin: (signal, background, k_b) per bin, k_s, the reference.
_SWEEP_MULTI = [
    ([(1e3, 1e6, 0.01), (50, 100, 0.3), (1e4, 10, 1.0)], 0.5, 0.001501941265195302),
    ([(1e9, 1e6, 0.01), (1e9, 1e7, 0.002)], 0.0, 1.744650198714672e-05),
    ([(1, 1e7, 0.0), (1, 1e7, 0.0)], 0.1, 4459.093822917626),
    ([(10, 3, 1.0), (100, 1e5, 0.01), (1e5, 1e5, 0.3), (0.01, 10, 0.5)], 0.3, 0.37469858704793746),
    ([(3e6, 1e3, 0.6), (2e3, 2e7, 0.05)], 0.5, 0.0002830747820652502),
    ([(5, 1e4, 0.1)] * 5, 0.2, 171.70039338046996),
    ([(0, 1e3, 0.5), (100, 1e3, 0.5)], 0.5, 7.656258359721308),
    ([(1e3, 0, 0.0), (1e3, 1e3, 0.3)], 0.3, 0.00204783977777745),
]


@pytest.mark.parametrize("spec,ks,ref", _SWEEP_MULTI)
def test_multibin_sweep_agrees_with_the_scan_reference(spec, ks, ref):
    bins = [{"signal": s, "background": b, "background_rel_unc": k} for s, b, k in spec]
    assert limits.limits(bins, ks, method="asymptotic")["expected"] == pytest.approx(ref, rel=_REL)


@pytest.mark.parametrize("bins,ks,ref", _EXTREME + [
    ([{"signal": s, "background": b, "background_rel_unc": k} for s, b, k in spec], ks, ref)
    for spec, ks, ref in (_SWEEP_MULTI[0], _SWEEP_MULTI[4])])
def test_the_scan_reference_reproduces_its_table(bins, ks, ref):
    assert _scan_reference(bins, ks) == pytest.approx(ref, rel=1e-8)
