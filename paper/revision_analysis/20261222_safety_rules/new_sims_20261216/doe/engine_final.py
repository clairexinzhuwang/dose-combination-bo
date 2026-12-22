#!/usr/bin/env python3
"""The escalation design, one trial, everything recorded at every look. Efficacy model, Laplace lengthscale fit, priors and random numbers come from ../../escalation_real_20261214/engine_esc.py
(unchanged); this file holds the exact toxicity posterior, the scores, the trial loop and the record.
Design: (1) a level opens when a combination one level lower in one agent has been treated; (2) a combination passes when PF = P{DLT probability <= phi | data} reaches the cutoff tau;
(3) the next cohort goes to the open passing combination with the highest score; if none passes, to the treated combination with the largest PF; (4) coherence (Cheung 2005): right after a cohort
with an event (after the start: any starting cohort), no untreated combination at or above that cohort's combination is open for the next cohort; (5) selection at any look: among treated
combinations that pass, the largest posterior mean efficacy; if none passes, the treated combination with the largest PF. No step depends on the planned total, so every look is the end of a smaller trial.
Given the lengthscales, PF and every look-ahead PF are integrals over the exact posterior (importance sampling, 2.5 x 2^LOGF Sobol rows, four fifths from the Gaussian matched to the posterior by expectation propagation, one fifth from the prior,
with regression on the exact values under those two Gaussians). Scores within a relative 1e-3 of the largest, and PF within .002, are tied: grid order."""
import math, sys; from pathlib import Path; import numpy as np; from scipy.special import log_ndtr, ndtr, ndtri; from scipy.stats import norm, qmc
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; ESC = H.parents[1] / "escalation_real_20261214"; sys.path[:0] = [str(H), str(ESC)]; import engine_esc as E, fast   # noqa: E402
LOGF, SH, R_K, TIE, PFTIE = 12, -1, 2, 1e-3, 2e-3; _Z = {}; _GH = np.polynomial.hermite.hermgauss(48); _x, _w = np.polynomial.legendre.leggauss(40); _GL = ((_x + 1) / 2, _w / 2); _G = np.random.default_rng(20261216).standard_normal((8192, 2, 40))


def _root(K): v, Q = np.linalg.eigh(K); return (Q * np.sqrt(np.maximum(v, 0))) @ Q.T


def _pts(m):
    if (m, LOGF) not in _Z: z = ndtri(np.clip(qmc.Sobol(m + 1, scramble=True, seed=20261216).random_base2(LOGF), 1e-12, 1 - 1e-12)); _Z[m, LOGF] = np.vstack([z, np.c_[z[:, :m][:, ::-1], z[:, m]]])
    return _Z[m, LOGF]


def ep(K, n, k):                                                           # Gaussian matched to the posterior of f - M0 by expectation propagation (moments of each site by 48-point quadrature centered at the mode of its log-concave tilted density): the sampler's proposal
    m = len(n); t = np.zeros(m); u = np.zeros(m); I = np.eye(m); y = np.zeros(m); H_ = lambda z: np.exp(-.5 * z * z - log_ndtr(z)) / math.sqrt(2 * math.pi)
    for it in range(60):
        S = K - K @ np.linalg.solve(np.diag(1 / np.maximum(t, 1e-9)) + K, K); mu = S @ u; s = np.diag(S); c = 1 / (1 / s - t); mc = c * (mu / s - u)
        for _ in range(50):                                                # mode of each tilted density (Newton; the curvature is at least 1/c)
            a, b = H_(E.M0 + y), H_(-E.M0 - y); g = k * a - (n - k) * b - (y - mc) / c; h = k * a * (a + E.M0 + y) + (n - k) * b * (b - E.M0 - y) + 1 / c; st = np.clip(g / h, -1, 1); y = y + st
            if np.abs(st).max() < 1e-8: break
        q = np.sqrt(2 / h); x = y[:, None] + q[:, None] * _GH[0]; l = k[:, None] * log_ndtr(E.M0 + x) + (n - k)[:, None] * log_ndtr(-E.M0 - x) - .5 * (x - mc[:, None]) ** 2 / c[:, None] + _GH[0] ** 2; w = _GH[1] * np.exp(l - l.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); mh = (w * x).sum(1); vh = (w * (x - mh[:, None]) ** 2).sum(1)
        t2, u2 = np.maximum(1 / vh - 1 / c, 1e-9), mh / vh - mc / c; d = max(np.abs(t2 - t).max(), np.abs(u2 - u).max()); t, u = t + .8 * (t2 - t), u + .8 * (u2 - u)
        if d < 1e-6: break
    S = K - K @ np.linalg.solve(np.diag(1 / np.maximum(t, 1e-9)) + K, K); return S @ u, .5 * (S + S.T) + 1e-12 * I


class Eff(E.EffGP):                                                        # as the base class, with a second start when the optimizer reports a failure
    def _fit(self, th0):
        bd = [(-7, 7), (-7, 7), (-12, 12), (math.log(E.NZ_MIN), 12), (-50, 50)]; opt = dict(maxiter=200, ftol=1e-12, gtol=1e-8); lo, hi = np.array(bd).T
        r = E.minimize(self._negobj, np.clip(th0, lo, hi), jac=True, method="L-BFGS-B", bounds=bd, options=opt); self.refit = 0
        if not r.success: q = E.minimize(self._negobj, np.array([math.log(1 / 3), math.log(1 / 3), math.log(1 / .15), math.log(2.), 0.]), jac=True, method="L-BFGS-B", bounds=bd, options=opt); self.refit = 1; r = q if q.fun < r.fun else r
        return r.x


class Tox(E.ToxGP):                                                        # at: treated grid indices in grid order; n, k: participants and events there
    def __init__(self, at, n, k, ls0=None, fit=True): self.at = list(at); super().__init__(E.G[self.at], n, k, ls0=ls0, fit=fit)

    def _predict(self):
        at, m, S2 = self.at, len(self.at), E.S0 ** 2; Z = _pts(m); Kg = E.matern(E.G, E.G, self.ls, S2); Kt = Kg[np.ix_(at, at)] + 1e-10 * np.eye(m)
        Lk = np.linalg.cholesky(Kt)
        m1, S1 = ep(Kt, self.n, self.k); Lq = np.linalg.cholesky(S1); q, R = 2 ** (LOGF + SH), Z[:, :m]; U = np.vstack([m1 + R @ _root(S1), R[:q] @ _root(Kt)]); self.zj = np.r_[Z[:, m], Z[:q, m]]   # f - M0 at treated combinations
        qa = -.5 * np.sum((U @ np.linalg.inv(Lk).T) ** 2, 1) - np.sum(np.log(np.diag(Lk))); ql = -.5 * np.sum(((U - m1) @ np.linalg.inv(Lq).T) ** 2, 1) - np.sum(np.log(np.diag(Lq)))
        F = U + E.M0; lw = log_ndtr(F) @ self.k + log_ndtr(-F) @ (self.n - self.k) + qa - np.logaddexp(qa, ql + math.log(2 * len(R) / (2 * q))); w = np.exp(lw - lw.max()); self.w = w = w / w.sum(); self.ess = 1 / (w @ w) / len(w)
        A = np.linalg.solve(Kt, Kg[at]).T; self.C = Kg - A @ Kg[at]; M = np.asfortranarray(U @ A.T); M[:, at] = U; self.M = M; self.tr = np.zeros(E.NG, bool); self.tr[at] = True
        self.v = np.where(self.tr, 0, np.maximum(np.diag(self.C), 1e-12)); self.I = fast.ind(M, self.v); self.mean = w @ M; self.sd = np.sqrt(np.maximum(w @ (M - self.mean) ** 2 + self.v, 1e-18))
        self.part = ((slice(0, len(R)), A @ m1, A @ S1 @ A.T + self.C), (slice(len(R), len(w)), np.zeros(E.NG), Kg)); pf = w @ self.I; out = pf.copy()      # regression on the exact mean under each part's Gaussian
        for t, mu, V in self.part: I = self.I[t]; d = I - I.mean(0); b = (w[t] @ (I * d) - pf * (w[t] @ d)) / np.maximum((d * d).sum(0), 1e-12); out += b * len(I) * (ndtr(-mu / np.sqrt(np.diag(V))) - I.mean(0))
        self.pf = np.clip(out, 0, 1)

    def exact(self, j, cols):                                              # under each of the two Gaussians: E[binomial weight(f_j), and times 1{f_x <= 0}], one-dimensional quadrature split at zero
        g0, g = [], []
        for _, mu, V in self.part:
            mj, sj = mu[j], math.sqrt(V[j, j]); lo, hi = mj - 8 * sj, mj + 8 * sj; mid = min(max(0., lo), hi); f = np.concatenate([lo + (mid - lo) * _GL[0], mid + (hi - mid) * _GL[0]]); d = np.concatenate([(mid - lo) * _GL[1], (hi - mid) * _GL[1]]) * np.exp(-.5 * ((f - mj) / sj) ** 2) / (sj * math.sqrt(2 * math.pi))
            b = V[cols, j] / V[j, j]; s2 = np.diag(V)[cols] - b * V[cols, j]; own = np.asarray(cols) == j; G1 = ndtr(-(mu[cols] + (f[:, None] - mj) * b) / np.sqrt(np.where(own, 1, np.maximum(s2, 1e-12)))); G1[:, own] = (f <= 0)[:, None]
            p = ndtr(E.M0 + f); W = np.stack([d * math.comb(R_K, k) * p ** k * (1 - p) ** (R_K - k) for k in range(R_K + 1)]); g0.append(W.sum(1)); g.append(W @ G1)
        return g0, g

    def look(self, j, cols):                                               # probability of k events in a cohort at j, and the PF of the combinations cols after it
        if self.tr[j]: f, I = self.M[:, j], self.I[:, cols]
        else:
            s = math.sqrt(self.v[j]); f = self.M[:, j] + s * self.zj; new = [x for x in cols if not self.tr[x] and x != j]; I = np.empty((len(f), len(cols)), order="F"); pos = {x: i for i, x in enumerate(cols)}
            for x in cols:
                if self.tr[x]: I[:, pos[x]] = self.I[:, x]
            if j in pos: I[:, pos[j]] = f <= 0
            if new: b = self.C[new, j] / s; I[:, [pos[x] for x in new]] = fast.ind(np.asfortranarray(self.M[:, new] + self.zj[:, None] * b), np.maximum(self.v[new] - b * b, 1e-12))
        p = fast.cdf(E.M0 + f); B = np.stack([math.comb(R_K, k) * p ** k * (1 - p) ** (R_K - k) for k in range(R_K + 1)]); g0, g = self.exact(j, cols); pk = np.zeros(R_K + 1); u = np.empty_like(B); add = np.zeros((R_K + 1, len(cols)))
        for (t, _, _), h0, h in zip(self.part, g0, g):                     # one regression coefficient per event count, so that numerator and denominator move together
            b = B[:, t]; d = b - b.mean(1, keepdims=True); c = np.maximum((b * d) @ self.w[t] / np.maximum((d * d).sum(1), 1e-300), 0); u[:, t] = (self.w[t] - c[:, None]) * b; n = b.shape[1]; pk += c * n * h0; add += (c * n)[:, None] * h
        pk += u.sum(1); num = add + u @ I; bad = (pk <= 0) | (num < -.01 * np.abs(pk)[:, None]).any(1) | (num > 1.01 * np.abs(pk)[:, None]).any(1)
        if bad.any(): v = B[bad] * self.w; pk[bad] = v.sum(1); num[bad] = v @ I                                                        # plain importance weights where the regression estimate is not a probability
        return pk / pk.sum(), np.clip(num / np.maximum(pk, 1e-300)[:, None], 0, 1)


def kg_lines(a, b):                                                        # E max_i (a_i + b_i Z), exact over the upper envelope; only equal slopes are merged
    o = np.lexsort((a, b)); a, b = a[o], b[o]; keep = np.r_[b[1:] > b[:-1], True]; a, b = a[keep], b[keep]; idx, c = [0], [-np.inf]
    for i in range(1, len(a)):
        while idx:
            x = (a[idx[-1]] - a[i]) / (b[i] - b[idx[-1]])
            if x <= c[-1]: idx.pop(); c.pop()
            else: break
        if not idx: x = -np.inf
        idx.append(i); c.append(x)
    c = np.array(c + [np.inf]); a, b = a[idx], b[idx]; P, D = ndtr(c), np.exp(-.5 * c ** 2) / math.sqrt(2 * math.pi); return float(a @ np.diff(P) - b @ np.diff(D))


def top(v, ok, floor=0.):                                                  # first combination in grid order within the tie tolerance of the largest value (for PF: 0.002, twice its numerical error)
    m = v[ok].max(); return int(np.flatnonzero(ok & (v >= m - max(TIE * abs(m), floor)))[0])


def final(mu, pf, tau, ex): ok = ex & (pf >= tau); return (int(np.argmax(np.where(ok, mu, -np.inf))), 0) if ok.any() else (top(pf, ex, PFTIE), 1)


def scores(rule, eff, tox, tau, ex, adm):
    if rule == "greedy": return eff.mu
    if rule == "tMSE": return tox.sd * np.exp(-.5 * ndtri(np.clip(tox.pf, 1e-300, 1 - 1e-16)) ** 2)
    V = eff.mu[final(eff.mu, tox.pf, tau, ex)[0]]
    if rule == "cEI": u = (eff.mu - V) / eff.sd; return ((eff.mu - V) * ndtr(u) + eff.sd * np.exp(-.5 * u * u) / math.sqrt(2 * math.pi)) * tox.pf
    out = np.zeros(E.NG)
    for j in np.flatnonzero(adm):
        if rule == "entropy": pk, pf = tox.look(j, np.arange(E.NG)); out[j] = float(np.sum(E._h(pk @ pf) - pk @ E._h(pf))); continue
        e2 = ex.copy(); e2[j] = True; cols = np.flatnonzero(e2); pk, pf = tox.look(j, cols); b = eff.cov[cols, j] / math.sqrt(eff.cov[j, j] + eff.noise_var / R_K); mu = eff.mu[cols]
        for k in range(R_K + 1): ok = pf[k] >= tau; out[j] += pk[k] * (kg_lines(mu[ok], b[ok]) if ok.any() else mu[top(pf[k], np.ones(len(cols), bool), PFTIE)])
        out[j] -= V
    return out


def best_entropy(eff, tox):                                                # p(d is the most effective acceptable combination | data): its entropy given that one exists, and the probability that none is acceptable
    n = 2 ** LOGF; r = np.concatenate([np.arange(2048), np.arange(n, n + 2048), np.arange(2 * n, 2 * n + round(2048 * 2 ** SH))]); w = tox.w[r] / tox.w[r].sum(); N = E.NG
    T = tox.M[r] + _G[:len(r), 0, :N] @ _root(np.where(tox.tr[:, None] | tox.tr[None], 0, tox.C)); Y = eff.mu + _G[:len(r), 1, :N] @ _root(eff.cov); Y[T > 0] = -np.inf; none = np.isinf(Y).all(1); p0 = float(w[none].sum())
    if none.all(): return 99., 1.                                          # undefined: no sampled surface has an acceptable combination
    p = np.bincount(np.argmax(Y, 1)[~none], w[~none], N) / max(1 - p0, 1e-12); p = p[p > 0]; return float(-(p * np.log(p)).sum()), p0


def run_trial(s, rule, tau, rep, total=80, ent=False):
    E.configure(s); e, h, sf = np.asarray(s["e"], float), np.asarray(s["h"], float), float(s["sf"]); lev = np.array(s["levels"]); g = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2)
    n, k = np.zeros(E.NG), np.zeros(E.NG); X, Y, alloc, sel, fb, pas, ent_, p0_, hit = [], [], [], [], [], [], [], [], []; th = ls = None; refit = 0; step = np.abs(lev[:, None] - lev[None]).sum(2) == 1; up = (lev[:, None] <= lev[None]).all(2)

    def treat(j):
        i = len(Y); ev = int((g[i:i + R_K, 1] > -h[j]).sum()); X.extend([E.G[j]] * R_K); Y.extend(e[j] + sf * g[i:i + R_K, 0]); n[j] += R_K; k[j] += ev; alloc.append(int(j)); return ev
    last = [j for j in s["start"] if treat(j)]
    while True:
        ex = n > 0; at = np.flatnonzero(ex); eff = Eff(np.array(X), np.array(Y), theta0=th); th = eff.theta; refit += eff.refit; tox = Tox(at, n[at], k[at], ls0=ls); ls = tox.ls
        open_ = ex | ((step & up)[ex].any(0))
        for j in s["start"]: open_[j] = True
        a, f = final(eff.mu, tox.pf, tau, ex); sel.append(a); fb.append(f); pas.append(int((open_ & (tox.pf >= tau)).any()))
        if ent: q = best_entropy(eff, tox); ent_.append(round(q[0], 4)); p0_.append(round(q[1], 4))
        if len(Y) >= total: break
        for j in last: open_ &= ~(up[j] & ~ex)                              # coherence: for this cohort only
        adm = open_ & (tox.pf >= tau); hit.append(int(adm.any()))
        j = top(scores(rule, eff, tox, tau, ex, adm), adm, 1e-9 * math.sqrt(eff.noise_var) if rule != "greedy" else 0.) if adm.any() else top(tox.pf, ex, PFTIE); last = [j] if treat(j) else []
    js = lambda v: " ".join(map(str, v))
    return dict(setting=s["name"], rule=rule, cutoff=float(tau), replicate=int(rep), alloc=js(alloc), selected=js(sel), sel_fallback=js(fb), open_passes=js(pas), assigned_by_score=js(hit), events=int(k.sum()), refits=refit, entropy=js(ent_), p_none=js(p0_))
