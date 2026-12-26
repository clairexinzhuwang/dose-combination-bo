#!/usr/bin/env python3
"""Comb-BOIN12 with the toxicity prior of cKG in its elimination rule. usage: same_prior.py NPROC REPS OUT.csv SCENARIO..."""
import csv, os, sys, time
from pathlib import Path
SP = Path(__import__("tempfile").gettempdir()); os.environ["NUMBA_CACHE_DIR"] = str(SP / "numba_cache")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.dont_write_bytecode = True; D = Path(__file__).resolve().parents[2] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np                                                              # noqa: E402
from scipy.optimize import brentq                                               # noqa: E402
from scipy.stats import beta as B                                               # noqa: E402
import run_cb12c as RC, run_fix as RF                                           # noqa: E402
CC = RC.CC
def prior(phi): a = brentq(lambda a: B.cdf(phi, a, 1 - a) - .5, 1e-3, .999); return a, 1 - a
def tab(n, same):
    s, phi, c, b00, _ = RC.F[n]; t = list(RC.tab(n))
    if same:
        a, b = prior(phi); m = np.arange(61); N, Y = np.meshgrid(m, m, indexing="ij"); ok = Y <= N; p = np.zeros(N.shape); p[ok] = B.sf(phi, a + Y[ok], b + (N - Y)[ok]); T = np.zeros(N.shape, bool); T[ok] = p[ok] < .95; T0 = T.copy(); 
        if b00: T0[ok] = p[ok] < b00
        t[1], t[3] = T, T0
    return tuple(t)
def one(a):
    n, mode, same, rep = a; s, phi, c, _, _ = RC.F[n]; r = CC.trial(s, phi, c, rep, one.t.setdefault((n, same), tab(n, same)), mode); return n, mode, same, rep, int(r["contour"].split()[-1]), r["alloc"]
one.t = {}
if __name__ == "__main__":
    from multiprocessing import get_context
    k, reps, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; J = [(n, m, q, r) for n in sys.argv[4:] for m in ("cont", "count") for q in (False, True) for r in range(reps)]; t0 = time.time()
    with get_context("spawn").Pool(k) as P: O = P.map(one, J, chunksize=20)
    with open(out, "w", newline="") as fh: w = csv.writer(fh, lineterminator="\n"); w.writerow("setting mode same_prior replicate pick alloc".split()); w.writerows(O)
    from scipy.special import ndtr
    print("scenario outcome | correct: own prior -> prior of cKG (change, paired SE) | toxic | participants above the limit | at the target | trials with another recommendation")
    for n in sys.argv[4:]:
        s = RF.SET[n][0]; T = [t for t in (s.get("targets") or [s["target"]]) if t is not None and t >= 0]; U = np.flatnonzero(ndtr(np.array(s["h"], float)) > s["phi"] + 1e-9)
        for m in ("cont", "count"):
            A = {q: [o for o in O if o[0] == n and o[1] == m and o[2] == q] for q in (False, True)}; f = {q: np.array([[100. * (o[4] in T), 100. * (o[4] in U), 2. * sum(int(v) in U for v in o[5].split()), 2. * sum(int(v) in T for v in o[5].split())] for o in A[q]]) for q in A}; d = f[True] - f[False]; se = d.std(0, ddof=1) / len(d) ** .5; g = lambda i: f"{f[False][:, i].mean():5.1f} -> {f[True][:, i].mean():5.1f} ({d[:, i].mean():+5.2f}, {se[i]:.2f})"
            print(f"{n:11s} {'continuous' if m == 'cont' else 'binary':10s} | " + " | ".join(g(i) for i in range(4)) + f" | {100 * np.mean([x[4] != y[4] for x, y in zip(A[False], A[True])]):.1f}%")
    print(f"{time.time() - t0:.0f}s")
