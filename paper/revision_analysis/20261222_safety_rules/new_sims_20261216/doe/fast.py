"""Fast standard normal distribution function (table with step 1e-4, linear interpolation, error below 1e-9) and the two heavy loops of the exact toxicity posterior."""
import numpy as np; from numba import njit; from scipy.special import ndtr
_X0, _S = -9.0, 1e4; TAB = ndtr(_X0 + np.arange(int(18 * _S) + 2) / _S)


@njit(cache=False, fastmath=False)
def cdf_neg(mu, isd, tr, tab, out):                                           # out[r, x] = Phi(-mu[r, x] * isd[x]), or 1{mu <= 0} where tr[x]
    R, N = mu.shape; top = len(tab) - 2
    for x in range(N):
        if tr[x]:
            for r in range(R): out[r, x] = 1.0 if mu[r, x] <= 0 else 0.0
        else:
            s = isd[x]
            for r in range(R):
                t = (-mu[r, x] * s + 9.0) * 1e4
                if t <= 0: out[r, x] = 0.0
                elif t >= top: out[r, x] = 1.0
                else: i = int(t); out[r, x] = tab[i] + (t - i) * (tab[i + 1] - tab[i])
    return out


def ind(mu, v): tr = v <= 0; return cdf_neg(mu, 1 / np.sqrt(np.where(tr, 1, v)), tr, TAB, np.empty_like(mu))


@njit(cache=False)
def _cdf(x, tab):
    out = np.empty_like(x); top = len(tab) - 2
    for r in range(len(x)):
        t = (x[r] + 9.0) * 1e4
        if t <= 0: out[r] = 0.0
        elif t >= top: out[r] = 1.0
        else: i = int(t); out[r] = tab[i] + (t - i) * (tab[i + 1] - tab[i])
    return out


def cdf(x): return _cdf(np.ascontiguousarray(x), TAB)
