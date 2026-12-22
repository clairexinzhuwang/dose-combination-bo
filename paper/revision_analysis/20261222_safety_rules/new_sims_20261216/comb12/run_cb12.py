"""All Comb-BOIN12 runs of this folder. One row per trial: pairs assigned, the two selections at 20, 30, 40, 50 and 60 participants. usage: run_cb12.py WORKERS"""
import os, sys; [os.environ.setdefault(k, "1") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")]
import json, time, numpy as np, pandas as pd, cb12 as C; from pathlib import Path; from multiprocessing import Pool
H = Path(__file__).resolve().parent; S = {s["name"]: s for s in json.loads((H.parent / "osa/SETTINGS_OSA.json").read_text())}; LOOK = (20, 30, 40, 50, 60)
JOBS = [(n, .30, c) for n in ("OSA-mild", "OSA-severe", "OSA-mild-3") for c in (2.5, 5., 7.5, 10., 12.5, 15.)] + [(n, t, 10.) for n in ("OSA-mild", "OSA-severe", "OSA-mild-3") for t in (.25, .20, .15, .10, .05)]
def trial(s, phi, c, rep, tab, total=60):
    lev = np.array(s["levels"]); I, J = lev.max(0) + 1; hole = np.ones((I, J), bool); idx = np.full((I, J), -1); hole[lev[:, 0], lev[:, 1]] = False; idx[lev[:, 0], lev[:, 1]] = np.arange(len(lev)); e, h, sf = np.array(s["e"]), np.array(s["h"]), s["sf"]
    z = np.random.default_rng(rep).standard_normal(2 * total).reshape(-1, 2); u = np.random.default_rng([20261217, rep]).random(total); D, T, E, T0, le, ld, ub = tab; n, y, x = (np.zeros((I, J), np.int64) for _ in range(3)); al, sel, ess, k = [], [], [], 0
    def give(d): nonlocal k; j, b = lev[d]; n[j, b] += 2; y[j, b] += (z[k:k + 2, 1] > -h[d]).sum(); x[j, b] += (e[d] + sf * z[k:k + 2, 0] >= c).sum(); k += 2; al.append(int(d))
    for d in s["start"]: give(d)
    while True:
        if k in LOOK: a, b, q = C.select(n, y, x, hole, T, E, T0, phi, range(I), range(J)); sel.append((idx.flat[a] if a >= 0 else -1, idx.flat[b] if b >= 0 else -1)); ess.append(q)
        if k >= total: break
        q = C.step(*map(int, lev[al[-1]]), n, y, x, hole, D, T, E, T0, le, ld, 6, u[k // 2])
        if q < 0: sel += [(-1, -1)] * (5 - len(sel)); break
        give(int(idx.flat[q]))
    js = lambda v: " ".join(map(str, map(int, v))); return dict(setting=s["name"], target=phi, c=c, replicate=rep, n=k, events=int(y.sum()), responses=int(x.sum()), alloc=js(al), contour=js(v[0] for v in sel), rectangle=js(v[1] for v in sel), min_ess=round(float(np.nanmin(ess)), 1) if np.isfinite(ess).any() else "")
def work(a): (n, phi, c), lo = a; tab = C.tables(phi); return [trial(S[n], phi, c, r, tab) for r in range(lo, lo + 100)]
if __name__ == "__main__":
    t = time.time(); (H / "out").mkdir(exist_ok=True); W = [(j, lo) for j in JOBS for lo in range(0, 1000, 100)]
    with Pool(int(sys.argv[1])) as P: R = pd.DataFrame([r for b in P.imap(work, W) for r in b])
    assert len(R) == 33000 and not R.duplicated(["setting", "target", "c", "replicate"]).any(); R.to_csv(H / "out/cb12.csv", index=False); print("done", len(R), "trials", round(time.time() - t), "s; stopped early", (R.n < 60).mean(), "fewest effective points", R.min_ess.replace("", np.nan).astype(float).quantile([0, .001, .01, .1]).tolist())
