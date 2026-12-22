#!/usr/bin/env python3
"""Comb-BOIN12 in cohorts of three (the published cohort size) on the five main scenarios.
trial_m is cb12c.trial with the cohort size m as a parameter (cb12c fixes m = 2): m participants per cohort, the tie-break uniform of cohort
k // m, selection only at the end of the trial (60 participants = 20 cohorts of 3), and every rule, table and the elimination count of six
(n* = 6) unchanged. mode "count" = the design
as published (responders counted, 1{Y >= c}); the response cutoff c and the tables are those of the main comparison (run_cb12c.F).
usage: run_cb12_m3.py test | run_cb12_m3.py NPROC. Output out_cb12_m3/{scenario}__{block}.csv, then FORMAL_CB12_M3.csv."""
import csv, math, os, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import cb12c as CC, run_cb12c as RC   # noqa: E402
OUT = H / "out_cb12_m3"; REPS, BLK = 1000, 100


def trial_m(s, phi, c, rep, tab, m, mode="count", total=60, look=(60,)):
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
    return dict(setting=s["name"], target=phi, c=c, m=m, replicate=rep, n=k, events=int(y.sum()), alloc=js(al), contour=js(v[0] for v in sel))


def block(a):
    nm, lo = a; p = OUT / f"{nm}__{lo:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); s, phi, c, b00, _ = RC.F[nm]; tb = RC.tab(nm); R = [trial_m(s, phi, c, r, tb, 3) for r in range(lo, lo + BLK)]
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(R[0]), lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp, p); return p.name, time.time() - t0


if __name__ == "__main__":
    import run_fix as RF
    if sys.argv[1] == "test":                     # m = 2 must reproduce the stored published-design trials (allocation and selection at 60)
        for nm in RF.FIVE:
            s, phi, c, b00, (f, q) = RC.F[nm]; held = {int(r["replicate"]): r for r in csv.DictReader(open(f)) if r["setting"] == nm and q(r)}; tb = RC.tab(nm); same = 0; t0 = time.time()
            for r in range(8):
                row = trial_m(s, phi, c, r, tb, 2, look=CC.LOOK); same += row["alloc"] == held[r]["alloc"] and row["contour"] == held[r]["contour"]
            t1 = time.time(); r3 = trial_m(s, phi, c, 0, tb, 3)
            print(f"{nm:11s} m=2 identical to stored {same}/8 ({(t1 - t0) / 8:.2f}s/trial) | m=3 rep 0: n {r3['n']} alloc {r3['alloc'][:60]} sel {r3['contour']}", flush=True)
        sys.exit()
    OUT.mkdir(exist_ok=True); from multiprocessing import get_context
    jobs = [(nm, lo) for nm in RF.FIVE for lo in range(0, REPS, BLK)]
    with get_context("fork").Pool(int(sys.argv[1])) as P:
        for i, (nm, dt) in enumerate(P.imap_unordered(block, jobs), 1): print(time.strftime("%H:%M:%S"), i, "of", len(jobs), nm, f"{dt:.0f}s", flush=True)
