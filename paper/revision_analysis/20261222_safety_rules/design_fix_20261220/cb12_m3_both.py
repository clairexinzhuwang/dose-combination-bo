"""trial_m of run_cb12_m3.py, unchanged except that it can also return the recommendation under the stated rule."""
import numpy as np, cb12c as CC


def trial_m(s, phi, c, rep, tab, m, mode="count", total=60, look=(60,), both=False):
    lev = np.array(s["levels"]); I, J = lev.max(0) + 1; hole = np.ones((I, J), bool); idx = np.full((I, J), -1); hole[lev[:, 0], lev[:, 1]] = False; idx[lev[:, 0], lev[:, 1]] = np.arange(len(lev)); e, h, sf = np.array(s["e"]), np.array(s["h"]), s["sf"]
    z = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2); u = np.random.default_rng([20261217, rep]).random(total); D, T, E, T0, le, ld, ub = tab
    n, y, xc = (np.zeros((I, J), np.int64) for _ in range(3)); S1, S2 = np.zeros((I, J)), np.zeros((I, J)); al, sel, k = [], [], 0
    def give(d):
        nonlocal k; j, b = lev[d]; v = e[d] + sf * z[k:k + m, 0]; n[j, b] += m; y[j, b] += (z[k:k + m, 1] > -h[d]).sum(); xc[j, b] += (v >= c).sum(); S1[j, b] += v.sum(); S2[j, b] += (v * v).sum(); k += m; al.append(int(d))
    for d in s["start"]: give(d)
    while True:
        x = xc.astype(float); A, Dc = CC.cells(n, y, x, hole, T, T0, ub)
        if k in look: a, b, q = CC.select(n, y, x, A, hole, phi, range(I), range(J)); sel.append((idx.flat[a] if a >= 0 else -1, idx.flat[b] if b >= 0 else -1))
        if k >= total: break
        q = CC.step(*map(int, lev[al[-1]]), n, y, A, Dc, le, ld, 6, u[k // m])
        if q < 0: sel += [(-1, -1)] * (len(look) - len(sel)); break
        give(int(idx.flat[q]))
    js = lambda v: " ".join(map(str, map(int, v)))
    return dict(setting=s["name"], target=phi, c=c, m=m, replicate=rep, n=k, events=int(y.sum()), alloc=js(al), contour=js(v[0] for v in sel), **({'rectangle': js(v[1] for v in sel)} if both else {}))
