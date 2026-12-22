#!/usr/bin/env python3
"""One trial with low-start escalation, on any grid and limit. Generated from the primary study's engine.py
(sha256 1825f061db35853a79a01f04c23629a3a46d1ed950ecb06d55c315623b2a4de0): models, rules and final selection unchanged; new are the grid, limit and prior
as inputs, the set of open combinations and the trial loop. numpy/scipy only."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, log_ndtr, ndtr
from scipy.stats import multivariate_normal, norm

G = None; NG = 0; M0 = S0 = PHI = None          # set by configure()

SQ5 = math.sqrt(5.0)
LS_PRIOR = (3.0, 6.0)          # Gamma(concentration, rate) on each lengthscale
OS_PRIOR = (2.0, 0.15)         # Gamma on the efficacy kernel variance (standardized scale)
NZ_PRIOR = (1.1, 0.05)         # Gamma on the efficacy noise variance (standardized scale)
NZ_MIN = 1e-4
GH_T, GH_W = np.polynomial.hermite.hermgauss(64)
R_K = 2                        # cohort size


def _lgamma_pdf(x, a, b):
    return a * math.log(b) - gammaln(a) + (a - 1.0) * np.log(x) - b * x


def matern(X1, X2, ls, var):
    d = (X1[:, None, :] - X2[None, :, :]) / ls
    r = np.sqrt(np.maximum(np.sum(d * d, -1), 0.0))
    return var * (1.0 + SQ5 * r + (5.0 / 3.0) * r * r) * np.exp(-SQ5 * r)


def _dmatern_dlogls(X1, X2, ls, var):
    """Derivatives of the Matern-5/2 kernel with respect to log lengthscales (list, one per axis)."""
    d = (X1[:, None, :] - X2[None, :, :]) / ls
    r = np.sqrt(np.maximum(np.sum(d * d, -1), 0.0))
    base = var * (5.0 / 3.0) * (1.0 + SQ5 * r) * np.exp(-SQ5 * r)
    return [base * d[..., j] ** 2 for j in range(X1.shape[1])]


# ------------------------------------------------------------------ efficacy GP (Gaussian, MAP)
class EffGP:
    def __init__(self, X, y, theta0=None):
        self.X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.ybar = float(np.mean(y))
        sd = float(np.std(y, ddof=1)) if len(y) > 1 else 1.0
        self.ysd = sd if sd >= 1e-8 else 1.0
        self.ys = (y - self.ybar) / self.ysd
        if theta0 is None:   # prior modes; mean 0
            theta0 = np.array([math.log(2 / 6), math.log(2 / 6), math.log(1 / 0.15), math.log(0.1 / 0.05), 0.0])
        self.theta = self._fit(np.asarray(theta0, float))
        self._post()

    def _unpack(self, th):
        return np.exp(th[0:2]), math.exp(th[2]), max(math.exp(th[3]), NZ_MIN), th[4]

    def _negobj(self, th):
        ls, var, nz, c = self._unpack(th)
        n = len(self.ys)
        K = matern(self.X, self.X, ls, var)
        Ky = K + nz * np.eye(n)
        try:
            L = np.linalg.cholesky(Ky)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(th)
        r = self.ys - c
        alpha = cho_solve((L, True), r)
        ll = -0.5 * r @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * math.log(2 * math.pi)
        lp = (np.sum(_lgamma_pdf(ls, *LS_PRIOR)) + _lgamma_pdf(var, *OS_PRIOR) + _lgamma_pdf(nz, *NZ_PRIOR))
        Kinv = cho_solve((L, True), np.eye(n))
        Q = np.outer(alpha, alpha) - Kinv
        g = np.zeros(5)
        dls = _dmatern_dlogls(self.X, self.X, ls, var)
        for j in range(2):
            g[j] = 0.5 * np.sum(Q * dls[j]) + (LS_PRIOR[0] - 1.0) - LS_PRIOR[1] * ls[j]
        g[2] = 0.5 * np.sum(Q * K) + (OS_PRIOR[0] - 1.0) - OS_PRIOR[1] * var
        nz_raw = math.exp(th[3])
        g[3] = (0.5 * np.trace(Q) * nz + (NZ_PRIOR[0] - 1.0) - NZ_PRIOR[1] * nz) if nz_raw > NZ_MIN else 0.0
        g[4] = np.sum(alpha)
        return -(ll + lp), -g

    def _fit(self, th0):
        bounds = [(-7, 7), (-7, 7), (-12, 12), (math.log(NZ_MIN), 12), (-50, 50)]
        th0 = np.clip(th0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(self._negobj, th0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=200, ftol=1e-12, gtol=1e-8))
        return res.x

    def _post(self):
        ls, var, nz, c = self._unpack(self.theta)
        self.ls, self.var, self.nz, self.c = ls, var, nz, c
        n = len(self.ys)
        self.L = np.linalg.cholesky(matern(self.X, self.X, ls, var) + nz * np.eye(n))
        self.alpha = cho_solve((self.L, True), self.ys - c)
        KgX = matern(G, self.X, ls, var)
        V = solve_triangular(self.L, KgX.T, lower=True)
        mu_s = c + KgX @ self.alpha
        cov_s = matern(G, G, ls, var) - V.T @ V
        self.mu = self.ybar + self.ysd * mu_s                   # latent posterior mean, original units
        self.cov = (self.ysd ** 2) * cov_s                      # latent posterior covariance on the grid
        self.sd = np.sqrt(np.maximum(np.diag(self.cov), 1e-18))
        self.noise_var = (self.ysd ** 2) * nz                   # estimated outcome variance, original units


# ------------------------------------------------------------------ toxicity GP (probit, Laplace)
def _site_derivs(f, n, k):
    """Log-likelihood of k DLTs in n at latent f (probit), its gradient and negative Hessian."""
    lp = log_ndtr(f)
    lm = log_ndtr(-f)
    ll = np.sum(k * lp + (n - k) * lm)
    lpdf = -0.5 * f * f - 0.5 * math.log(2 * math.pi)
    rp = np.exp(lpdf - lp)          # phi(f)/Phi(f)
    rm = np.exp(lpdf - lm)          # phi(f)/Phi(-f)
    grad = k * rp - (n - k) * rm
    W = k * rp * (f + rp) + (n - k) * rm * (rm - f)
    return ll, grad, np.maximum(W, 1e-12)


class ToxGP:
    def __init__(self, Xs, n, k, ls0=None, fit=True, f0=None):
        self.Xs = np.asarray(Xs, float)
        self.n = np.asarray(n, float)
        self.k = np.asarray(k, float)
        ls0 = np.array([2 / 6, 2 / 6]) if ls0 is None else np.asarray(ls0, float)
        self.f = None if f0 is None else np.asarray(f0, float)
        if fit:
            res = minimize(lambda t: -self._logpost(np.exp(t)), np.log(ls0), method="L-BFGS-B",
                           bounds=[(-7, 7), (-7, 7)], options=dict(maxiter=100, ftol=1e-10))
            ls0 = np.exp(res.x)
        self.ls = ls0
        self._laplace(self.ls)
        self._predict()

    def _laplace(self, ls):
        K = matern(self.Xs, self.Xs, ls, S0 * S0) + 1e-10 * np.eye(len(self.Xs))
        f = np.full(len(self.Xs), M0) if (self.f is None or len(self.f) != len(self.Xs)) else self.f.copy()
        a = np.linalg.solve(K, f - M0)
        psi_old = -np.inf
        for _ in range(100):
            ll, grad, W = _site_derivs(f, self.n, self.k)
            sW = np.sqrt(W)
            B = np.eye(len(f)) + sW[:, None] * K * sW[None, :]
            L = np.linalg.cholesky(B)
            b = W * (f - M0) + grad
            a_new = b - sW * cho_solve((L, True), sW * (K @ b))
            step = 1.0
            while True:
                a_try = a + step * (a_new - a)
                f_try = M0 + K @ a_try
                ll_try, _, _ = _site_derivs(f_try, self.n, self.k)
                psi = -0.5 * a_try @ (f_try - M0) + ll_try
                if psi >= psi_old - 1e-12 or step < 1e-6:
                    break
                step *= 0.5
            a, f = a_try, f_try
            if abs(psi - psi_old) < 1e-11:
                psi_old = psi
                break
            psi_old = psi
        ll, grad, W = _site_derivs(f, self.n, self.k)
        sW = np.sqrt(W)
        L = np.linalg.cholesky(np.eye(len(f)) + sW[:, None] * K * sW[None, :])
        self.f, self.K, self.grad, self.sW, self.Lb = f, K, grad, sW, L
        self.logq = -0.5 * a @ (f - M0) + ll - np.sum(np.log(np.diag(L)))
        return self.logq

    def _logpost(self, ls):
        return self._laplace(ls) + float(np.sum(_lgamma_pdf(ls, *LS_PRIOR)))

    def _predict(self):
        Ks = matern(G, self.Xs, self.ls, S0 * S0)
        self.mu = M0 + Ks @ self.grad
        v = solve_triangular(self.Lb, (self.sW[:, None] * Ks.T), lower=True)
        self.sd = np.sqrt(np.maximum(S0 * S0 - np.sum(v * v, 0), 1e-18))
        self.z = (M0 - self.mu) / self.sd
        self.pf = ndtr(self.z)

    def updated(self, j, add_n, add_k):
        """Posterior after a hypothetical cohort at grid index j (lengthscales fixed), warm-started at the mode."""
        x = G[j]
        hit = np.flatnonzero(np.all(np.abs(self.Xs - x) < 1e-12, axis=1))
        if hit.size:
            n = self.n.copy(); k = self.k.copy(); n[hit[0]] += add_n; k[hit[0]] += add_k
            return ToxGP(self.Xs, n, k, ls0=self.ls, fit=False, f0=self.f)
        Xs = np.vstack([self.Xs, x])
        f0 = np.concatenate([self.f, [self.mu[j]]])
        return ToxGP(Xs, np.append(self.n, add_n), np.append(self.k, add_k), ls0=self.ls, fit=False, f0=f0)


def prob_k(mu, sd, r=R_K):
    """Pr(k DLTs among r at a combination) under the latent posterior N(mu, sd^2); 64-point Gauss-Hermite."""
    f = mu + math.sqrt(2.0) * sd * GH_T
    p = ndtr(f)
    out = np.array([math.comb(r, k) * np.sum(GH_W * p ** k * (1 - p) ** (r - k)) for k in range(r + 1)]) / math.sqrt(math.pi)
    return out / out.sum()


# ------------------------------------------------------------------ selection and acquisitions
def first_max(v, floor=0.0):
    """Index of the largest value; values equal up to rounding (relative 1e-6, or the absolute floor) are tied and the first in grid order is taken."""
    m = np.max(v)
    return int(np.flatnonzero(v >= m - max(1e-6 * abs(m), floor))[0])


def select(mu_e, z, pf, tau, exposed):
    """Shared final-selection rule. Returns (index, fallback flag)."""
    ok = (pf > tau) & exposed
    if ok.any():
        return int(np.argmax(np.where(ok, mu_e, -np.inf))), False
    if exposed.any():
        return first_max(np.where(exposed, z, -np.inf), 1e-6), True
    return int(np.argmax(z)), True


def kg_lines(a, b):
    """E[max_i (a_i + b_i Z)], Z ~ N(0,1), exactly over the upper envelope (same algorithm as the package's gp.kg_lines)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    order = np.lexsort((a, b)); a, b = a[order], b[order]
    ka, kb = [], []
    for ai, bi in zip(a, b):
        if kb and np.isclose(bi, kb[-1]):
            if ai <= ka[-1]:
                continue
            ka.pop(); kb.pop()
        ka.append(ai); kb.append(bi)
    a = np.array(ka); b = np.array(kb); n = len(a)
    if n == 1:
        return float(a[0])
    idx = [0]; c = [-np.inf]
    for i in range(1, n):
        while True:
            j = idx[-1]; cij = (a[j] - a[i]) / (b[i] - b[j])
            if cij <= c[-1]:
                idx.pop(); c.pop()
                if not idx:
                    break
            else:
                break
        idx.append(i); c.append(cij)
    c.append(np.inf); ae = a[idx]; be = b[idx]; c = np.array(c)
    lo, hi = c[:-1], c[1:]
    return float(np.sum(ae * (norm.cdf(hi) - norm.cdf(lo)) + be * (norm.pdf(lo) - norm.pdf(hi))))


def _h(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -p * np.log(p) - (1 - p) * np.log(1 - p)


def acquisition(rule, eff, tox, tau, exposed, open_):
    if rule == "tMSE":
        return tox.sd * np.exp(-0.5 * tox.z ** 2)
    if rule == "cEI":
        i, _ = select(eff.mu, tox.z, tox.pf, tau, exposed)
        V = eff.mu[i]
        u = (eff.mu - V) / eff.sd
        ei = (eff.mu - V) * ndtr(u) + eff.sd * np.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)
        return ei * tox.pf
    out = np.zeros(NG)
    if not ((tox.pf > tau) & open_).any():
        return out                                      # empty passing set: choose() assigns the largest z_g
    if rule == "cKG":
        i, _ = select(eff.mu, tox.z, tox.pf, tau, exposed)
        V = eff.mu[i]
    else:
        H0 = _h(tox.pf)
    admitted = (tox.pf > tau) & open_
    for j in range(NG):
        if admitted.any() and not admitted[j]:
            continue                                    # only ranked candidates need a score
        pk = prob_k(tox.mu[j], tox.sd[j])
        if rule == "cKG":
            ex = exposed.copy(); ex[j] = True
            b = eff.cov[:, j] / math.sqrt(eff.cov[j, j] + eff.noise_var / R_K)
            val = 0.0
            for k in range(R_K + 1):
                t = tox.updated(j, R_K, k)
                ok = (t.pf > tau) & ex
                if ok.any():
                    val += pk[k] * kg_lines(eff.mu[ok], b[ok])
                else:
                    f = first_max(np.where(ex, t.z, -np.inf), 1e-6)
                    val += pk[k] * eff.mu[f]
            out[j] = val - V
        else:  # entropy rule
            Hk = 0.0
            for k in range(R_K + 1):
                Hk = Hk + pk[k] * _h(tox.updated(j, R_K, k).pf)
            out[j] = float(np.sum(H0 - Hk))
    return out


def choose(vals, tox, tau, open_):
    admitted = (tox.pf > tau) & open_
    if admitted.any():
        return first_max(np.where(admitted, vals, -np.inf)), False
    return first_max(np.where(open_, tox.z, -np.inf), 1e-6), True


# ------------------------------------------------------------------ one trial
_PRIOR = {}


def prior_sd(phi):
    """Latent SD with a prior effective sample size of one participant (primary study, section 3.2; Morita, Thall and Mueller 2008)."""
    if phi not in _PRIOR:
        m = float(norm.ppf(phi))

        def ess(s):
            a_ = m / np.sqrt(1 + s * s); rho = s * s / (1 + s * s); mean = norm.cdf(a_)
            m2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([a_, a_])
            return mean * (1 - mean) / (m2 - mean * mean) - 1

        _PRIOR[phi] = float(brentq(lambda s: ess(s) - 1.0, 0.2, 20.0, xtol=1e-12))
    return _PRIOR[phi]


def configure(setting):
    global G, NG, M0, S0, PHI
    G = np.asarray(setting["grid"], float); NG = len(G); PHI = float(setting["phi"]); M0 = float(norm.ppf(PHI)); S0 = prior_sd(PHI)


def opened(levels, treated, start):
    """A combination is open when it is a starting combination or when a combination one level lower in one agent has been treated."""
    have = {levels[i] for i in np.flatnonzero(treated)}
    return np.array([i in start or (a - 1, b) in have or (a, b - 1) in have for i, (a, b) in enumerate(levels)])


def run_trial(setting, rule, tau, rep, budget=40, escalate=True):
    """setting: grid, levels, e (true mean efficacy), h (probit of the true DLT probability), above, phi, sf, start, target.
    escalate=False reproduces the primary study: four initialization participants at stratified continuous locations (setting["continuous"]
    returns e and h there) and every combination open."""
    configure(setting)
    e_grid, h_grid, sf = np.asarray(setting["e"], float), np.asarray(setting["h"], float), float(setting["sf"])
    above = np.asarray(setting["above"], bool); levels = [tuple(v) for v in setting["levels"]]; start = list(setting["start"])
    rng = np.random.default_rng(rep)
    X, Ye, D = [], [], []

    def admit(x, e, h):
        X.append([float(x[0]), float(x[1])])
        Ye.append(e + rng.normal(0, sf))
        D.append(int(rng.normal(0, 1) > -h))

    exposed = np.zeros(NG, bool); alloc, fb_seq, n_open = [], [], []; n = 0
    if escalate:
        for j in start:
            for _ in range(R_K):
                admit(G[j], e_grid[j], h_grid[j])
            exposed[j] = True; alloc.append(j); n += R_K
    else:
        cut = np.linspace(0, 1, 5)
        for i in range(4):
            x = (float(cut[i] + rng.uniform() * (cut[1] - cut[0])), float(rng.uniform()))
            admit(x, *setting["continuous"](x))
        n = 4
    eth = None; tls = None
    while n < budget:
        open_ = opened(levels, exposed, start) if escalate else np.ones(NG, bool)
        eff = EffGP(np.array(X), np.array(Ye), theta0=eth); eth = eff.theta
        Xs, cnt, kk = _aggregate(X, D)
        tox = ToxGP(Xs, cnt, kk, ls0=tls); tls = tox.ls
        vals = acquisition(rule, eff, tox, tau, exposed, open_)
        j, fb = choose(vals, tox, tau, open_)
        fb_seq.append(int(fb)); n_open.append(int(open_.sum()))
        exposed[j] = True; alloc.append(j)
        for _ in range(R_K):
            admit(G[j], e_grid[j], h_grid[j])
        n += R_K
    eff = EffGP(np.array(X), np.array(Ye), theta0=eth)
    Xs, cnt, kk = _aggregate(X, D)
    tox = ToxGP(Xs, cnt, kk, ls0=tls)
    s, fb = select(eff.mu, tox.z, tox.pf, tau, exposed)
    t = int(setting["target"])
    return dict(setting=setting["name"], rule=rule, cutoff=float(tau), replicate=int(rep), selected=int(s), correct=int(s == t),
                toxic_selection=int(above[s]), efficacy=float(e_grid[s]), toxic_assignments=int(sum(R_K for j in alloc if above[j])),
                fallback_final=int(fb), target_treated=int(exposed[t]), target_open=int(opened(levels, exposed, start)[t]) if escalate else 1,
                n_treated=int(exposed.sum()), dlts=int(sum(D)), noise_sd_hat=float(math.sqrt(eff.noise_var)),
                alloc=" ".join(map(str, alloc)), fallback_seq=" ".join(map(str, fb_seq)), open_seq=" ".join(map(str, n_open)))


def _aggregate(X, D):
    keys = {}
    for x, dlt in zip(X, D):
        t = (round(x[0], 12), round(x[1], 12))
        if t not in keys:
            keys[t] = [0, 0]
        keys[t][0] += 1; keys[t][1] += dlt
    Xs = np.array(list(keys.keys()), float)
    cnt = np.array([v[0] for v in keys.values()], float)
    kk = np.array([v[1] for v in keys.values()], float)
    return Xs, cnt, kk
