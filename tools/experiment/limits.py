"""
# limits.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Upper limits on a signal strength from binned yields, in the asymptotic approximation.

The likelihood is a product of Poisson terms, one per bin, with mean mu*s_i*(1+k_s)^t_s + b_i*(1+k_i)^t_i:
a log-normal relative uncertainty k_i on each bin's background (uncorrelated) and k_s on the signal (one
nuisance for all bins), each with a unit Gaussian constraint. The asymptotic method builds this as a pyhf
model (L. Heinrich, M. Feickert, G. Stark, K. Cranmer, JOSS 6 (2021) 2823; pyhf 0.7.6): one single-bin
channel per bin, the signal scaled by a normfactor POI, each k a normsys with hi = 1 + k, lo = 1/(1 + k) and
exponential interpolation (code1), which is (1 + k)^t exactly (checked on every model). Limits use CLs with
the asymptotic formulae of Cowan, Cranmer, Gross and Vitells (arXiv:1007.1727) and q~_mu (pyhf hypotest):
the median expected limit and its +-1 and +-2 sigma bands from the Asimov background-only data set (each
count at its nominal background), and the observed limit when every bin has an observed count. The fits
are iminuit MIGRAD, and every fit must give a valid minimum; the fit at the limit is repeated from three
starting points, which must agree, with no nuisance at its bound. A fit that fails any of this raises
FitFailed, never a limit. The result reports the check (`fit`).

The asymptotic formulae fail at small counts (they give 1.9 signal events where a background-free count
needs 3.0). A single counting bin is therefore computed exactly, with the background uncertainty
integrated over (hybrid CLs), and `method: auto` chooses it whenever the total background is below 10
events and there is one bin; a multi-bin result with a bin of fewer than 3 background events carries a
warning, since its asymptotic limit is too strong. Every result names the method used and why (`method_used`,
`method_reason`) and gives the +-1 and +-2 sigma bands of the expected limit; the counting bands are the limits
at the counts at those quantiles of the background-only count distribution, the uncertainty integrated
(`expected_counts`). The Poisson sums are taken in log space, so counts of hundreds or thousands of events
neither underflow nor stall, and every search is bounded.

An uncertainty k is the +1 sigma factor 1 + k of a median-one log-normal (log width ln(1 + k)), not the
log width itself and not mean-preserving; a calculation with exp(k t - k^2/2) instead differs by about 10% at
k = 0.3 when the uncertainty dominates.

Input (JSON):
  {"bins": [{"signal": s, "background": b, "background_rel_unc": 0.1, "observed": n}, ...],
   "signal_rel_unc": 0.0, "cl": 0.95, "method": "auto"}
`method` is "auto", "asymptotic" or "counting" (one bin, exact).
`signal` is the yield at mu = 1. Bins with zero background and zero signal are dropped.

`discovery` gives the median discovery significance of the signal at strength 1 and the strengths that give a
3 sigma and a 5 sigma excess, from the Asimov signal-plus-background data set (arXiv:1007.1727, q_0, pyhf).

CLI
  python -m tools.experiment.limits yields.json [--discovery]
"""
import argparse
import json
import math
import sys


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


class FitFailed(ValueError):
    """A pyhf fit behind an asymptotic result did not converge, or did not reproduce; no result is given."""


# The fits: iminuit MIGRAD on pyhf's numpy backend, at tolerance 1e-3 (EDM goal 2e-6) and strategy 1, MIGRAD
# repeated up to 5 times until the minimum is valid, without HESSE (q needs only the minimum; HESSE fails on the
# near-degenerate valley between the signal and background uncertainties and marks a good minimum invalid).
# On a 42-case sample of the validation sweep, pyhf's default SLSQP reported success on minima that put the limit
# off by up to a factor of 10 at 10^6 - 10^7 events with large uncertainties; MIGRAD at pyhf's default tolerance
# 0.1 was off by up to 0.4% and failed 4 cases through HESSE. MIGRAD at 1e-3 agrees with an independent
# reference to 1e-4 up to 10^6 events and 2.3e-4 at 10^7 (numerical gradients); tightening it further makes
# the fits at 10^7 events wander, which the refit check catches.
_PYHF_VERSION = '0.7.6'
_MINUIT_TOL = 1e-3
_MINUIT_STRATEGY = 1
_MIGRAD_CALLS = 5
_NP_BOUND = 10.0  # nuisance parameters in [-10, 10] sigma
_POI_MAX = 1e4  # the POI in units of the scale estimate; a limit beyond this is an error
_REFIT_TOL = 1e-3  # twice_nll from two starting points must agree to this at the limit
_PYHF = {}


def _pyhf():
    """pyhf with the numpy backend and the MIGRAD-until-valid optimizer, imported on first use."""
    if 'pyhf' in _PYHF:
        return _PYHF['pyhf'], _PYHF['opt']
    try:
        import iminuit
        import pyhf
        import scipy.optimize
    except ImportError as exc:
        raise ValueError(f'the asymptotic method needs pyhf=={_PYHF_VERSION} with iminuit and scipy '
                         f'(the experiment bundle declares them): {exc}') from exc

    class Minuit(pyhf.optimize.minuit_optimizer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.log = []

        def _minimize(self, minimizer, func, x0, do_grad=False, bounds=None, fixed_vals=None, options=None):
            options = dict(options or {})
            maxiter = options.pop('maxiter', self.maxiter)
            minimizer.strategy = options.pop('strategy', _MINUIT_STRATEGY)
            minimizer.tol = options.pop('tolerance', _MINUIT_TOL)
            for calls in range(1, _MIGRAD_CALLS + 1):
                minimizer.migrad(ncall=maxiter)
                if minimizer.valid:
                    break
            fmin = minimizer.fmin
            # A fit with every parameter fixed has nothing to minimise, and its EDM means nothing.
            self.log.append((bool(minimizer.valid), float(fmin.edm) if minimizer.nfit else 0.0, calls))
            return scipy.optimize.OptimizeResult(
                x=minimizer.values, unc=None, corr=None, hess_inv=None, success=minimizer.valid, fun=minimizer.fval,
                message=('valid minimum' if minimizer.valid else
                         f'no valid minimum after {calls} MIGRAD calls (EDM {fmin.edm:.3g})'),
                nfev=minimizer.nfcn, njev=minimizer.ngrad, minuit=minimizer)

    opt = Minuit(tolerance=_MINUIT_TOL, strategy=_MINUIT_STRATEGY)
    _PYHF.update(pyhf=pyhf, opt=opt, iminuit=iminuit.__version__)
    return pyhf, opt


class _Hf:
    """The bins as a pyhf model: one single-bin channel per bin, with a signal sample scaled by the normfactor
    POI and a background sample. The background uncertainty of a bin is a normsys on its background alone
    (uncorrelated between bins), the signal uncertainty one normsys shared by every signal sample, each with
    hi = 1 + k and lo = 1/(1 + k) and exponential interpolation (code1), so the factor is (1 + k)^alpha
    exactly, and a unit Gaussian constraint on alpha. The signal enters scaled by `scale` (the POI is in
    units of it) so the fitted POI is of order 1 however large or small the signal is."""

    def __init__(self, bins, ks, scale):
        pyhf, self.opt = _pyhf()
        self.pyhf = pyhf
        self.scale = scale
        chans = []
        for i, b in enumerate(bins):
            k = float(b.get('background_rel_unc', 0.0) or 0.0)
            sig = {'name': 'signal', 'data': [float(b['signal']) * scale],
                   'modifiers': [{'name': 'mu', 'type': 'normfactor', 'data': None}]}
            if ks:
                sig['modifiers'].append({'name': 'signal_unc', 'type': 'normsys',
                                         'data': {'hi': 1 + ks, 'lo': 1 / (1 + ks)}})
            bkg = {'name': 'background', 'data': [float(b['background'])], 'modifiers': []}
            if k:
                bkg['modifiers'].append({'name': f'background_unc_{i:05d}', 'type': 'normsys',
                                         'data': {'hi': 1 + k, 'lo': 1 / (1 + k)}})
            chans.append({'name': f'bin_{i:05d}', 'samples': [sig, bkg]})
        self.opt.log.clear()
        pyhf.set_backend('numpy', self.opt)
        self.pdf = pyhf.Model({'channels': chans}, poi_name='mu', validate=True,
                              modifier_settings={'normsys': {'interpcode': 'code1'},
                                                 'histosys': {'interpcode': 'code0'}})
        cfg = self.pdf.config
        self.order = [int(c.split('_')[1]) for c in cfg.channels]
        self.bounds = cfg.suggested_bounds()
        self.bounds[cfg.poi_index] = (0.0, _POI_MAX)
        self.nps = [n for n in cfg.parameters if n != 'mu']
        for n in self.nps:
            self.bounds[cfg.par_slice(n).start] = (-_NP_BOUND, _NP_BOUND)
        self._check_interpolation(bins, ks)

    def _check_interpolation(self, bins, ks):
        """The normsys factor must be (1 + k)^alpha at any alpha (code1); checked at alpha = -2.5 and 1.7."""
        cfg = self.pdf.config
        for alpha in (-2.5, 1.7):
            pars = cfg.suggested_init()
            for n in self.nps:
                pars[cfg.par_slice(n).start] = alpha
            got = self.pdf.expected_actualdata(pars)
            for j, i in enumerate(self.order):
                b = bins[i]
                k = float(b.get('background_rel_unc', 0.0) or 0.0)
                want = b['signal'] * self.scale * (1 + ks) ** alpha + b['background'] * (1 + k) ** alpha
                if abs(got[j] - want) > 1e-9 * max(want, 1e-300):
                    raise FitFailed(f'pyhf normsys interpolation is not (1 + k)^alpha (bin {i}: {got[j]} != {want})')

    def data(self, counts):
        return self.pyhf.tensorlib.astensor([float(counts[i]) for i in self.order] + self.pdf.config.auxdata)

    def _call(self, fn):
        if self.pyhf.get_backend()[1] is not self.opt:
            self.pyhf.set_backend('numpy', self.opt)
        try:
            return fn()
        except self.pyhf.exceptions.FailedMinimization as exc:
            why = getattr(getattr(exc, 'result', None), 'message', str(exc))
            raise FitFailed(f'a pyhf fit did not converge ({why}); no result is given') from exc

    def cls(self, r, data):
        """CLs observed and the expected set (-2..+2 sigma) at POI r, asymptotic q~_mu."""
        res = self._call(lambda: self.pyhf.infer.hypotest(float(r), data, self.pdf, test_stat='qtilde',
                                                          par_bounds=self.bounds, return_expected_set=True))
        return float(res[0]), [float(x) for x in res[1]]

    def q0(self, data):
        pdf = self.pdf
        return float(self._call(lambda: self.pyhf.infer.test_statistics.q0(
            0.0, data, pdf, pdf.config.suggested_init(), self.bounds, pdf.config.suggested_fixed())))

    def refit_check(self, r, data, allow_bound=False):
        """twice_nll at fixed POI r from the nominal start and from the nuisances at -1 and at +1 must agree, and
        no nuisance may sit at its bound (unless allow_bound). Returns the spread and the largest pull."""
        cfg = self.pdf.config
        vals, pulls = [], []
        for start in (0.0, -1.0, 1.0):
            init = cfg.suggested_init()
            for n in self.nps:
                init[cfg.par_slice(n).start] = start
            pars, nll = self._call(lambda: self.pyhf.infer.mle.fixed_poi_fit(
                float(r), data, self.pdf, init_pars=init, par_bounds=self.bounds, return_fitted_val=True))
            vals.append(float(nll))
            pulls += [abs(float(pars[cfg.par_slice(n).start])) for n in self.nps]
        spread = max(vals) - min(vals)
        pull = max(pulls, default=0.0)
        if spread > _REFIT_TOL:
            raise FitFailed(f'pyhf fits at POI {r * self.scale:.6g} from three starting points disagree by '
                            f'{spread:.3g} in -2 ln L (> {_REFIT_TOL}); no result is given')
        if pull > _NP_BOUND - 1e-6 and not allow_bound:
            raise FitFailed(f'a nuisance parameter sits at its bound ({_NP_BOUND} sigma) at POI {r * self.scale:.6g}; '
                            'no result is given')
        return spread, pull

    def status(self, checks):
        log = self.opt.log
        return {'engine': 'pyhf', 'pyhf_version': self.pyhf.__version__, 'iminuit_version': _PYHF['iminuit'],
                'backend': 'numpy', 'optimizer': (f'iminuit MIGRAD, tolerance {_MINUIT_TOL}, strategy {_MINUIT_STRATEGY}, '
                                                  f'up to {_MIGRAD_CALLS} calls'),
                'interpolation': 'normsys code1: (1 + k)^alpha, checked',
                'n_fits': len(log), 'all_valid': all(v for v, _, _ in log),
                'max_edm': max((e for _, e, _ in log), default=0.0),
                'max_migrad_calls': max((c for _, _, c in log), default=0),
                'refit_checks': checks}


def _scale(bins):
    """A Gaussian estimate of the 2 sigma signal strength from the bins (signal uncertainty ignored)."""
    inv = sum(b['signal'] ** 2 / (b['background'] + (float(b.get('background_rel_unc', 0.0) or 0.0) * b['background']) ** 2 + 1.0)
              for b in bins if b['signal'] > 0)
    return 2.0 / math.sqrt(inv)


def _root_log(f, r0=1.0):
    """The root of f, which falls through 0 as r grows, found in ln r: bracketed by doubling or halving from r0
    within (1e-8, _POI_MAX), then brentq."""
    from scipy.optimize import brentq
    step = math.log(2)
    x = math.log(r0)
    if f(r0) > 0:
        while f(math.exp(x)) > 0:
            x += step
            if x > math.log(_POI_MAX):
                raise FitFailed(f'CLs stays above 1 - cl up to {_POI_MAX:g} times the scale estimate; no limit')
        lo, hi = x - step, x
    else:
        while f(math.exp(x)) <= 0:
            x -= step
            if x < math.log(1e-8):
                raise FitFailed('CLs is below 1 - cl at a vanishing signal strength; no limit')
        lo, hi = x, x + step
    return math.exp(brentq(lambda y: f(math.exp(y)), lo, hi, xtol=1e-9, rtol=1e-9))


_MAX_COUNT = 10 ** 6
_TAIL = 1e-17


def _poisson_cdf(n, lam):
    """P(N <= n | lam), summed in log space from the term at n outward, so it neither underflows (exp(-lam) is 0
    above lam ~ 745) nor loses the terms near the mode. Bounded: at most ~40 sqrt(lam) + 40 terms."""
    if n < 0:
        return 0.0
    if lam <= 0:
        return 1.0
    if n > _MAX_COUNT:
        raise ValueError(f'a count of {n} is beyond the exact counting method (at most {_MAX_COUNT}); use asymptotic')
    log_lam = math.log(lam)
    cap = int(40 * math.sqrt(lam)) + 40
    if n <= lam:
        # Lower tail: the terms fall from k = n down to 0, by the ratio k / lam.
        log_top = n * log_lam - lam - math.lgamma(n + 1)
        if log_top < -745:
            return 0.0
        total, term = 1.0, 1.0
        for k in range(n, max(n - cap, 0), -1):
            term *= k / lam
            total += term
            if term < _TAIL * total:
                break
        return min(math.exp(log_top) * total, 1.0)
    # Upper tail: P(N > n), the terms falling from k = n + 1 by the ratio lam / k.
    log_top = (n + 1) * log_lam - lam - math.lgamma(n + 2)
    if log_top < -745:
        return 1.0
    total, term = 1.0, 1.0
    for k in range(n + 2, n + 2 + cap):
        term *= lam / k
        total += term
        if term < _TAIL * total:
            break
    return max(0.0, 1.0 - math.exp(log_top) * total)


def _root(f, lo, hi, rtol=1e-9, iters=200):
    """The root of f, which changes sign on [lo, hi], by bisection; bounded, never loops."""
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if hi - lo <= rtol * max(abs(hi), 1e-300):
            break
        fm = f(mid)
        if (fm < 0) == (flo < 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


_GRID = [(-4 + 0.2 * i) for i in range(41)]


def _nuisance(k):
    """The log-normal factors (1 + k)^t on a grid in t, with Gaussian weights; one point without an uncertainty."""
    if not k:
        return [(1.0, 1.0)]
    w = [math.exp(-0.5 * x * x) for x in _GRID]
    wsum = sum(w)
    return [((1 + k) ** x, wi / wsum) for x, wi in zip(_GRID, w)]


def _counting(b, k_b, s, k_s, n, cl):
    """Exact CLs for one bin: CLs = P(N <= n | mu s + b) / P(N <= n | b), log-normal uncertainties averaged
    over a 41-point grid in each nuisance (hybrid CLs)."""
    bs = [(b * f, w) for f, w in _nuisance(k_b)]
    ss = _nuisance(k_s)
    pb = sum(wb * _poisson_cdf(n, bb) for bb, wb in bs)
    if pb <= 0:
        raise ValueError(f'P(N <= {n} | b) is 0: the count is far below the background; no CLs limit')

    def cls(mu):
        psb = sum(wb * ws * _poisson_cdf(n, mu * s * fs + bb) for bb, wb in bs for fs, ws in ss)
        return psb / pb
    alpha = 1 - cl
    # Bracket: CLs falls from 1 at mu = 0; double the upper end until CLs < alpha, at most 200 times.
    hi = (n + 3 + 5 * math.sqrt(n + 1)) / s
    for _ in range(200):
        if cls(hi) < alpha:
            break
        hi *= 2
    else:
        raise ValueError('CLs did not fall below 1 - cl at any signal strength; no limit')
    return _root(lambda mu: cls(mu) - alpha, 0.0, hi)


def _count_quantile(b, k_b, p):
    """The smallest count n with P(N <= n) >= p, for N Poisson in b times the log-normal background factor
    (the background-only distribution of the count, the nuisance integrated). Bounded search."""
    bs = [(b * f, w) for f, w in _nuisance(k_b)]
    cdf = lambda n: sum(w * _poisson_cdf(n, bb) for bb, w in bs)
    lo, hi = -1, max(1, int(b))
    for _ in range(200):
        if cdf(hi) >= p:
            break
        lo, hi = hi, 2 * hi
    else:
        raise ValueError('could not locate the background-only count quantile')
    while hi - lo > 1:  # cdf(lo) < p <= cdf(hi); halves each pass, so at most ~64 passes
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if cdf(mid) >= p else (mid, hi)
    return hi


def _median_count(b, k_b=0.0):
    return _count_quantile(b, k_b, 0.5)


_AUTO_COUNTING_MAX_B = 10


def _bins(bins):
    kept = [b for b in bins if b['background'] > 0 or b['signal'] > 0]
    if not kept:
        raise ValueError('no bin has a signal or a background')
    return kept


def limits(bins, signal_rel_unc=0.0, cl=0.95, method='auto'):
    if method not in ('auto', 'asymptotic', 'counting'):
        raise ValueError(f'method is "auto", "asymptotic" or "counting", not {method!r}')
    kept = _bins(bins)
    ks = float(signal_rel_unc)
    total_b = sum(b['background'] for b in kept)
    s_tot = sum(b['signal'] for b in kept)
    if s_tot <= 0:
        raise ValueError('no bin has a positive signal; a limit on the signal strength needs one')
    requested = method
    if method == 'auto':
        method = 'counting' if len(kept) == 1 and total_b < _AUTO_COUNTING_MAX_B else 'asymptotic'
        why = (f'auto: one bin with total background {total_b:.4g} < {_AUTO_COUNTING_MAX_B} events, so exact counting'
               if method == 'counting' else
               f'auto: {len(kept)} bin(s) with total background {total_b:.4g}; asymptotic (exact counting is used '
               f'only for one bin with fewer than {_AUTO_COUNTING_MAX_B} background events)')
    else:
        why = f'{method}, as requested'
    if method == 'counting':
        if len(kept) != 1:
            raise ValueError('the counting method takes one bin; merge the bins or use asymptotic')
        b = kept[0]
        k_b = b.get('background_rel_unc', 0.0)
        lim = lambda n: _counting(b['background'], k_b, b['signal'], ks, n, cl)
        # The expected limit and its bands: the limit at the median count, and at the counts at the
        # +-1 and +-2 sigma quantiles of the background-only count distribution (nuisance integrated).
        counts = {q: _count_quantile(b['background'], k_b, _phi(q)) for q in (-2, -1, 0, 1, 2)}
        cache = {}
        for n in set(counts.values()):
            cache[n] = lim(n)
        out = {'cl': cl, 'method': 'CLs, exact Poisson counting, uncertainties integrated (hybrid)',
               'method_used': 'counting', 'method_requested': requested, 'method_reason': why, 'n_bins': 1,
               'expected': cache[counts[0]],
               'expected_bands': {f'{q:+d}sigma': cache[counts[q]] for q in (-2, -1, 1, 2)},
               'expected_counts': {('median' if q == 0 else f'{q:+d}sigma'): counts[q] for q in (-2, -1, 0, 1, 2)}}
        if 'observed' in b:
            out['observed'] = lim(int(b['observed']))
        return out
    alpha = 1 - cl
    hf = _Hf(kept, ks, _scale(kept))
    # Expected: the Asimov background-only data set (each count at its nominal background); pyhf's expected
    # set at each POI gives the five curves, each solved for CLs = 1 - cl.
    asimov = hf.data([b['background'] for b in kept])
    cache = {}

    def expected_set(r):
        if r not in cache:
            cache[r] = hf.cls(r, asimov)[1]
        return cache[r]
    r = {0: _root_log(lambda x: expected_set(x)[2] - alpha)}
    for n in (-2, -1, 1, 2):
        r[n] = _root_log(lambda x: expected_set(x)[n + 2] - alpha, r[0])
    checks = {'expected': dict(zip(('spread', 'max_pull'), hf.refit_check(r[0], asimov)))}
    out = {'cl': cl, 'method': 'CLs, asymptotic (arXiv:1007.1727), q~_mu, pyhf', 'method_used': 'asymptotic',
           'method_requested': requested, 'method_reason': why, 'n_bins': len(kept),
           'expected': r[0] * hf.scale,
           'expected_bands': {f'{n:+d}sigma': r[n] * hf.scale for n in (-2, -1, 1, 2)}}
    small = [i for i, b in enumerate(kept) if b['background'] < 3 and b['signal'] > 0]
    if small:
        out['warning'] = (f'{len(small)} bin(s) with fewer than 3 background events carry signal; the asymptotic '
                          'limit is too strong there. Merge them into a counting bin or check with the counting method.')
    if all('observed' in b for b in kept):
        data = hf.data([b['observed'] for b in kept])
        r_obs = _root_log(lambda x: hf.cls(x, data)[0] - alpha, r[0])
        checks['observed'] = dict(zip(('spread', 'max_pull'), hf.refit_check(r_obs, data)))
        out['observed'] = r_obs * hf.scale
    out['fit'] = hf.status(checks)
    return out


def discovery(bins, signal_rel_unc=0.0):
    """Median discovery significance at mu = 1, and the mu giving 3 and 5 sigma (Asimov s + b, q_0, pyhf)."""
    kept = _bins(bins)
    method = 'Asimov discovery significance, q_0 (arXiv:1007.1727), pyhf'
    if any(b['background'] <= 0 < b['signal'] for b in kept):
        return {'method': method, 'z_at_mu_1': None, 'mu_3sigma': None, 'mu_5sigma': None,
                'warning': 'a bin has signal and no background, so any signal is an unbounded asymptotic significance; '
                           'use the counting method on that bin'}
    hf = _Hf(kept, float(signal_rel_unc), 2.5 * _scale(kept))
    data_at = lambda mu: hf.data([mu * b['signal'] + b['background'] for b in kept])
    z = lambda mu: math.sqrt(max(hf.q0(data_at(mu)), 0.0))
    out = {'method': method, 'z_at_mu_1': z(1.0),
           'mu_3sigma': _root_log(lambda x: 3.0 - z(x * hf.scale)) * hf.scale,
           'mu_5sigma': _root_log(lambda x: 5.0 - z(x * hf.scale)) * hf.scale}
    # The background-only fits behind the 3 and 5 sigma strengths must be clean. At mu = 1 a large signal can
    # pull a background nuisance to its bound in the background-only fit: Z is then above ~_NP_BOUND, and the
    # bounded fit overstates it, which the result says rather than failing.
    checks = {f'mu_{n}sigma': dict(zip(('spread', 'max_pull'), hf.refit_check(0.0, data_at(out[f'mu_{n}sigma']))))
              for n in (3, 5)}
    spread, pull = hf.refit_check(0.0, data_at(1.0), allow_bound=True)
    checks['mu_1'] = {'spread': spread, 'max_pull': pull}
    if pull > _NP_BOUND - 1e-6:
        out['warning'] = (f'at mu = 1 the background-only fit pulls a nuisance to its {_NP_BOUND:g} sigma bound: '
                          f'z_at_mu_1 is above about {_NP_BOUND:g}, and the value given overstates it')
    out['fit'] = hf.status(checks)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('yields', help='JSON file: bins, signal_rel_unc, cl')
    ap.add_argument('--discovery', action='store_true', help='also the discovery significance')
    a = ap.parse_args(argv)
    spec = json.load(open(a.yields))
    out = limits(spec['bins'], spec.get('signal_rel_unc', 0.0), spec.get('cl', 0.95), spec.get('method', 'auto'))
    if a.discovery:
        out['discovery'] = discovery(spec['bins'], spec.get('signal_rel_unc', 0.0))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    sys.exit(main())
