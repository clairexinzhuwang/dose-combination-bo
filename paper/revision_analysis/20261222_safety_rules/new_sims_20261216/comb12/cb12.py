"""Comb-BOIN12 from its published rules. Pairs are cells (j, k) of an I x J grid; a hole is a cell that is not a candidate."""
import numpy as np, math; from numba import njit; from scipy.stats import beta as B, qmc, chi2; from scipy.special import ndtri
WT = .11; P00 = WT / (1 + WT); P11 = 1 / (1 + WT)
_s = np.clip(qmc.Sobol(6, scramble=True, seed=20261217).random_base2(12), 1e-9, 1 - 1e-9); DF = 4.; TP = ndtri(_s[:, :5]) / np.sqrt(chi2.ppf(_s[:, 5], DF) / DF)[:, None]      # multivariate t points for importance sampling
def tables(phi, phi_e=.2, wu=.6, nmax=60, ct=.95, ce=.90, b00=None):
    n = np.arange(nmax + 1); ulow = phi_e * (1 - phi) + P00 * (1 - phi) * (1 - phi_e) + P11 * phi * phi_e; ub = wu * ulow + 1 - wu
    N, X, Y = np.meshgrid(n, n, n, indexing="ij"); q = X + P00 * (N - Y - X); ok = (X <= N) & (Y <= N); D = np.full(N.shape, np.nan); D[ok] = B.sf(ub, 1 + q[ok], 1 + (N - q)[ok])
    N2, Y2 = np.meshgrid(n, n, indexing="ij"); o2 = Y2 <= N2; T = np.zeros(N2.shape, bool); T[o2] = B.sf(phi, 1 + Y2[o2], 1 + (N2 - Y2)[o2]) < ct; E = np.zeros(N2.shape, bool); E[o2] = B.cdf(phi_e, 1 + Y2[o2], 1 + (N2 - Y2)[o2]) < ce
    s, t = .6 * phi, 1.4 * phi; le = math.log((1 - s) / (1 - phi)) / math.log(phi * (1 - s) / (s * (1 - phi))); ld = math.log((1 - phi) / (1 - t)) / math.log(t * (1 - phi) / (phi * (1 - t))); T0 = T.copy()
    if b00: T0[o2] = B.sf(phi, 1 + Y2[o2], 1 + (N2 - Y2)[o2]) < b00
    return D, T, E, T0, le, ld, ub
@njit(cache=True)
def admissible(n, y, x, hole, T, E, T0):
    I, J = n.shape; A = ~hole
    for j in range(I):
        for k in range(J):
            if n[j, k] > 0:
                if not (T0 if j == 0 and k == 0 else T)[n[j, k], y[j, k]]: A[j:, k:] = False
                if not E[n[j, k], x[j, k]]: A[j, k] = False
    return A
@njit(cache=True)
def pick(C, n, y, x, D, u):                                               # most desirable of the cells in C; ties: highest total level, then at random
    I, J = C.shape; best = -1.; top = -1; m = 0; R = np.empty(I * J, np.int64)
    for j in range(I):
        for k in range(J):
            if C[j, k]:
                d = D[n[j, k], x[j, k], y[j, k]]
                if d > best or (d == best and j + k > top): best = d; top = j + k; m = 0
                if d == best and j + k == top: R[m] = j * J + k; m += 1
    return R[min(int(u * m), m - 1)] if m else -1
@njit(cache=True)
def step(j, k, n, y, x, hole, D, T, E, T0, le, ld, nstar, u):             # next cell, or -1 = stop
    I, J = n.shape; A = admissible(n, y, x, hole, T, E, T0)
    if not A.any(): return -1
    p = y[j, k] / n[j, k]; C = np.zeros((I, J), np.bool_)
    if p >= ld:
        s = -1
        for a in range(j + 1):
            for b in range(k + 1):
                if A[a, b] and (a != j or b != k): s = max(s, a + b)
        if s >= 0:
            for a in range(j + 1):
                for b in range(k + 1):
                    if A[a, b] and a + b == s and (a != j or b != k): C[a, b] = True
        else: C[j, k] = A[j, k]
    else:
        C[j, k] = A[j, k]
        if j > 0: C[j - 1, k] = A[j - 1, k]
        if k > 0: C[j, k - 1] = A[j, k - 1]
        if not (p > le and n[j, k] >= nstar):
            if j < I - 1: C[j + 1, k] = A[j + 1, k]
            if k < J - 1: C[j, k + 1] = A[j, k + 1]
    if not C.any():                                                       # nearest admissible cell, then the lowest total level
        d = 99; s = 99
        for a in range(I):
            for b in range(J):
                if A[a, b]: e = abs(a - j) + abs(b - k); d, s = (e, a + b) if e < d or (e == d and a + b < s) else (d, s)
        for a in range(I):
            for b in range(J): C[a, b] = A[a, b] and abs(a - j) + abs(b - k) == d and a + b == s
    return pick(C, n, y, x, D, u)
@njit(cache=True)
def pava(v, w):
    m = len(v); val = np.empty(m); wt = np.empty(m); L = np.empty(m, np.int64); c = 0
    for i in range(m):
        val[c] = v[i]; wt[c] = w[i]; L[c] = 1; c += 1
        while c > 1 and val[c - 2] > val[c - 1]: val[c - 2] = (val[c - 2] * wt[c - 2] + val[c - 1] * wt[c - 1]) / (wt[c - 2] + wt[c - 1]); wt[c - 2] += wt[c - 1]; L[c - 2] += L[c - 1]; c -= 1
    out = np.empty(m); p = 0
    for b in range(c):
        for _ in range(L[b]): out[p] = val[b]; p += 1
    return out
@njit(cache=True)
def biso(v, w, tol=1e-9, it=20000):                                       # weighted least squares, nondecreasing in both directions (Dykstra)
    I, J = v.shape; P = np.zeros((I, J)); Q = np.zeros((I, J)); z = v.copy()
    for _ in range(it):
        r = z + P; a = np.empty((I, J))
        for i in range(I): a[i] = pava(r[i], w[i])
        P = r - a; c = a + Q; b = np.empty((I, J))
        for j in range(J): b[:, j] = pava(c[:, j].copy(), w[:, j].copy())
        Q = c - b; d = np.abs(b - z).max(); z = b
        if d < tol and np.abs(a - b).max() < tol: break
    return z
@njit(cache=True)
def response(X, n, x, TP, DF):                                            # posterior mean of the response probability at the rows of X (treated cells)
    m, q = X.shape; g = np.zeros(q); S2 = 6.25; H = np.eye(q)
    for _ in range(100):
        e = X @ g; p = 1 / (1 + np.exp(-e)); pr = 2 / (S2 + g * g); H = (X.T * (n * p * (1 - p))) @ X + np.diag(pr); st = np.linalg.solve(H, X.T @ (x - n * p) - pr * g); s = np.abs(st).max()
        g = g + st * min(1., 2. / max(s, 1e-12))
        if s < 1e-8: break
    V = np.linalg.inv(H); K = len(TP); lw = np.empty(K); P = np.empty((K, m)); G = np.empty((K, q)); ess = 0.; w = np.empty(K)
    for stage in range(12):                                               # adaptive importance sampling: the proposal is refitted to the tempered sample until at least 1,000 effective points
        L = np.linalg.cholesky(V); ld = np.log(np.diag(L)).sum()
        for r in range(K):
            b = g + L @ TP[r]; e = X @ b; l = 0.; G[r] = b
            for i in range(m): P[r, i] = 1 / (1 + math.exp(-min(max(e[i], -700.), 700.))); l += x[i] * e[i] - n[i] * (math.log1p(math.exp(-abs(e[i]))) + max(e[i], 0.))
            for i in range(q): l -= math.log1p(b[i] ** 2 / S2)
            lw[r] = l + ld + (DF + q) / 2 * math.log1p((TP[r] ** 2).sum() / DF)
        lw -= lw.max(); w = np.exp(lw); w /= w.sum(); ess = 1 / (w ** 2).sum()
        if ess >= 1000 or stage == 11: break
        h = 1.; v = w
        while True:
            v = np.exp(h * lw); v /= v.sum()
            if 1 / (v ** 2).sum() >= 300: break
            h *= .8
        g = v @ G; Z = G - g; V = (Z.T * v) @ Z * 1.1 + 1e-8 * np.eye(q)
    return w @ P, ess
def std(v): v = np.asarray(v, float); return (v - v.mean()) / v.std(ddof=1) * .5
def select(n, y, x, hole, T, E, T0, phi, da, db):                         # (contour, rectangle) cells, -1 = none; and the effective number of importance points
    A = admissible(n, y, x, hole, T, E, T0); tr = n > 0
    if not (A & tr).any(): return -1, -1, np.nan
    I, J = n.shape; raw = (y + .05) / (n + .1); 
    if hole.any(): raw[hole] = raw[~hole].min()
    iso = biso(raw, n + .1); lev = np.add.outer(np.arange(1, I + 1), np.arange(1, J + 1)); d = np.where(tr, np.abs(iso + 1e-5 * lev - phi), np.inf); c = np.argwhere(tr); a, b = std(da)[c[:, 0]], std(db)[c[:, 1]]
    pe, ess = response(np.c_[np.ones(len(c)), a, b, a * a, b * b], n[tr].astype(float), x[tr].astype(float), TP, DF); pt = iso[tr]; u = pe * (1 - pt) + P00 * (1 - pt) * (1 - pe) + P11 * pt * pe
    f = d <= d.min() + 1e-8; mk = min((k, j) for j, k in np.argwhere(f)); rect = (c[:, 0] <= mk[1]) & (c[:, 1] <= mk[0]); top = np.array([min(j for j in range(I) if d[j, k] <= d[:, k].min() + 1e-8) if tr[:, k].any() else -1 for k in range(J)]); cont = c[:, 0] <= top[c[:, 1]]; out = []
    for R in (cont, rect):
        ok = R & A[tr]
        if not ok.any(): out.append(-1); continue
        t = ok & (u >= u[ok].max() - 1e-6); out.append(int(min((c[i].sum(), c[i, 1], c[i, 0], i) for i in np.flatnonzero(t))[3])); out[-1] = int(c[out[-1], 0] * J + c[out[-1], 1])
    return out[0], out[1], ess
