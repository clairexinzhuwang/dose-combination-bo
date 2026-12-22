#!/usr/bin/env python3
"""Comb-BOIN12 given the same continuous efficacy values as the other designs.
The published design (new_sims_20261216/comb12/cb12.py and run_cb12.py, imported unchanged) counts responders, 1{Y >= c}, at each pair.
Here, with mode="cont", each pair's responder count is replaced by its estimate from the continuous values: n x Phi((ybar - c) / s), ybar the pair's
mean efficacy, s the within-pair standard deviation pooled over all treated pairs (a normal model, no shrinkage across pairs, the pairs kept apart as
in the published design). Every rule of Comb-BOIN12 is kept: utility weights, BOIN boundaries, desirability Pr(utility > u_b), toxicity elimination
(0.85 at the lowest pair where its runners of record use it), futility elimination Pr(response < 0.2) > 0.9, the escalation steps, ties, the
final logistic response model and the contour selection. The quasi-binomial likelihood of the design already takes a fractional number of events.
mode="count" recomputes everything from counted responders with the same code (desirability and futility from the beta formulas, not the tables)
and must reproduce the stored Comb-BOIN12 trials exactly (test in run_cb12c.py)."""
import math, sys
from pathlib import Path
import numpy as np
from scipy.stats import beta as B, norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "new_sims_20261216" / "comb12")); sys.dont_write_bytecode = True
import cb12 as C, run_cb12 as K   # noqa: E402
LOOK = K.LOOK


def cells(n, y, x, hole, T, T0, ub, phi_e=.2, ce=.90):
    """Admissible cells and desirability, as cb12.admissible and the table D, from a possibly fractional responder count x."""
    I, J = n.shape; A = ~hole.copy(); Dc = np.full((I, J), np.nan)
    for j in range(I):
        for k in range(J):
            if n[j, k] > 0:
                if not (T0 if j == 0 and k == 0 else T)[n[j, k], y[j, k]]: A[j:, k:] = False
                if not (B.cdf(phi_e, 1 + x[j, k], 1 + n[j, k] - x[j, k]) < ce): A[j, k] = False
                q = x[j, k] + C.P00 * (n[j, k] - y[j, k] - x[j, k]); Dc[j, k] = B.sf(ub, 1 + q, 1 + n[j, k] - q)
            else: Dc[j, k] = B.sf(ub, 1., 1.)
    return A, Dc


def pick(Cm, Dc, u):
    I, J = Cm.shape; best = -1.; top = -1; R = []
    for j in range(I):
        for k in range(J):
            if Cm[j, k]:
                d = Dc[j, k]
                if d > best or (d == best and j + k > top): best = d; top = j + k; R = []
                if d == best and j + k == top: R.append(j * J + k)
    m = len(R); return R[min(int(u * m), m - 1)] if m else -1


def step(j, k, n, y, A, Dc, le, ld, nstar, u):                            # cb12.step line for line, with A and Dc given
    I, J = n.shape
    if not A.any(): return -1
    p = y[j, k] / n[j, k]; Cm = np.zeros((I, J), bool)
    if p >= ld:
        s = -1
        for a in range(j + 1):
            for b in range(k + 1):
                if A[a, b] and (a != j or b != k): s = max(s, a + b)
        if s >= 0:
            for a in range(j + 1):
                for b in range(k + 1):
                    if A[a, b] and a + b == s and (a != j or b != k): Cm[a, b] = True
        else: Cm[j, k] = A[j, k]
    else:
        Cm[j, k] = A[j, k]
        if j > 0: Cm[j - 1, k] = A[j - 1, k]
        if k > 0: Cm[j, k - 1] = A[j, k - 1]
        if not (p > le and n[j, k] >= nstar):
            if j < I - 1: Cm[j + 1, k] = A[j + 1, k]
            if k < J - 1: Cm[j, k + 1] = A[j, k + 1]
    if not Cm.any():
        d = 99; s = 99
        for a in range(I):
            for b in range(J):
                if A[a, b]: e = abs(a - j) + abs(b - k); d, s = (e, a + b) if e < d or (e == d and a + b < s) else (d, s)
        for a in range(I):
            for b in range(J): Cm[a, b] = A[a, b] and abs(a - j) + abs(b - k) == d and a + b == s
    return pick(Cm, Dc, u)


def select(n, y, x, A, hole, phi, da, db):                                # cb12.select with A given and x possibly fractional
    tr = n > 0
    if not (A & tr).any(): return -1, -1, np.nan
    I, J = n.shape; raw = (y + .05) / (n + .1)
    if hole.any(): raw[hole] = raw[~hole].min()
    iso = C.biso(raw, n + .1); lev = np.add.outer(np.arange(1, I + 1), np.arange(1, J + 1)); d = np.where(tr, np.abs(iso + 1e-5 * lev - phi), np.inf); c = np.argwhere(tr); a, b = C.std(da)[c[:, 0]], C.std(db)[c[:, 1]]
    pe, ess = C.response(np.c_[np.ones(len(c)), a, b, a * a, b * b], n[tr].astype(float), x[tr].astype(float), C.TP, C.DF); pt = iso[tr]; u = pe * (1 - pt) + C.P00 * (1 - pt) * (1 - pe) + C.P11 * pt * pe
    f = d <= d.min() + 1e-8; mk = min((k, j) for j, k in np.argwhere(f)); rect = (c[:, 0] <= mk[1]) & (c[:, 1] <= mk[0]); top = np.array([min(j for j in range(I) if d[j, k] <= d[:, k].min() + 1e-8) if tr[:, k].any() else -1 for k in range(J)]); cont = c[:, 0] <= top[c[:, 1]]; out = []
    for R in (cont, rect):
        ok = R & A[tr]
        if not ok.any(): out.append(-1); continue
        t = ok & (u >= u[ok].max() - 1e-6); out.append(int(min((c[i].sum(), c[i, 1], c[i, 0], i) for i in np.flatnonzero(t))[3])); out[-1] = int(c[out[-1], 0] * J + c[out[-1], 1])
    return out[0], out[1], ess


def trial(s, phi, c, rep, tab, mode="cont", total=60):
    lev = np.array(s["levels"]); I, J = lev.max(0) + 1; hole = np.ones((I, J), bool); idx = np.full((I, J), -1); hole[lev[:, 0], lev[:, 1]] = False; idx[lev[:, 0], lev[:, 1]] = np.arange(len(lev)); e, h, sf = np.array(s["e"]), np.array(s["h"]), s["sf"]
    z = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2); u = np.random.default_rng([20261217, rep]).random(total); D, T, E, T0, le, ld, ub = tab
    n, y, xc = (np.zeros((I, J), np.int64) for _ in range(3)); S1, S2 = np.zeros((I, J)), np.zeros((I, J)); al, sel, ess, k = [], [], [], 0
    def give(d):
        nonlocal k; j, b = lev[d]; v = e[d] + sf * z[k:k + 2, 0]; n[j, b] += 2; y[j, b] += (z[k:k + 2, 1] > -h[d]).sum(); xc[j, b] += (v >= c).sum(); S1[j, b] += v.sum(); S2[j, b] += (v * v).sum(); k += 2; al.append(int(d))
    def xnow():
        if mode == "count": return xc.astype(float)
        tr = n > 0; df = n[tr].sum() - tr.sum(); ss = (S2[tr] - S1[tr] ** 2 / n[tr]).sum(); sd = math.sqrt(max(ss, 0.) / df) if df > 0 else float(sf)
        x = np.zeros((I, J)); x[tr] = n[tr] * norm.cdf((S1[tr] / n[tr] - c) / max(sd, 1e-12)); return x
    for d in s["start"]: give(d)
    while True:
        x = xnow(); A, Dc = cells(n, y, x, hole, T, T0, ub)
        if k in LOOK: a, b, q = select(n, y, x, A, hole, phi, range(I), range(J)); sel.append((idx.flat[a] if a >= 0 else -1, idx.flat[b] if b >= 0 else -1)); ess.append(q)
        if k >= total: break
        q = step(*map(int, lev[al[-1]]), n, y, A, Dc, le, ld, 6, u[k // 2])
        if q < 0: sel += [(-1, -1)] * (5 - len(sel)); break
        give(int(idx.flat[q]))
    js = lambda v: " ".join(map(str, map(int, v)))
    return dict(setting=s["name"], target=phi, c=c, replicate=rep, n=k, events=int(y.sum()), responses=int(xc.sum()), alloc=js(al), contour=js(v[0] for v in sel), rectangle=js(v[1] for v in sel), min_ess=round(float(np.nanmin(ess)), 1) if np.isfinite(ess).any() else "", mode=mode)
