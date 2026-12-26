#!/usr/bin/env python3
"""Numerical error of the response model behind the final rule of Comb-BOIN12. The model is integrated with 4,096 fixed Sobol points (cb12.TP); here the final choices of the stored trials
(contour, stated rule, contour with a minimum of three, contour with the drugs swapped; both outcomes; main scenarios, 5,000 trials) are made again with 65,536 points from another scrambling. No trial is simulated.
usage: integration_check.py run NPROC | integration_check.py sum. Per-trial choices: ../../runs_20261224/fairness/out_integ/; summary: INTEGRATION.csv."""
import csv, os, sys, time
import fair_rules as FR   # sets the numba cache and the thread limits before anything else is imported
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2, qmc
CC, RC, RF = FR.CC, FR.RC, FR.RF; O = FR.H.parents[1] / "runs_20261224" / "fairness" / "out_integ"; BLK = 500
def points(m, seed): u = np.clip(qmc.Sobol(6, scramble=True, seed=seed).random_base2(m), 1e-10, 1 - 1e-10); return ndtri(u[:, :5]) / np.sqrt(chi2.ppf(u[:, 5], CC.C.DF) / CC.C.DF)[:, None]
def held(n, mode, lo): return [r for r in csv.DictReader(open(FR.O / f"{n}__{mode}__{lo:04d}.csv"))]
def block(a):
    n, mode, lo = a; p = O / f"{n}__{mode}__{lo:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); CC.C.TP = points(16, 20261224); assert CC.C.TP.shape == (65536, 5); tb = list(RC.tab(n)); T, T0 = tb[1].copy(), tb[3].copy(); T[2, 2] = T0[2, 2] = True; t3 = [tb[0], T, tb[2], T0] + tb[4:]; W = []
    for r in held(n, mode, lo):
        if r["minimum"] == "3" and r["rerun"] == "0": continue   # the same trial and the same choice as without the minimum
        _, a1, r1, x1 = FR.final(n, mode, int(r["replicate"]), [int(x) for x in r["alloc"].split()], tb if r["minimum"] == "0" else t3); W.append(dict(setting=n, outcome=mode, minimum=r["minimum"], replicate=r["replicate"], contour=a1, rectangle=r1, exchanged=x1))
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(W[0]), lineterminator="\n"); w.writeheader(); w.writerows(W)
    os.replace(tmp, p); return p.name, time.time() - t0
def summary():
    out = []
    for n in FR.F5:
        s = RF.SET[n][0]; ab = ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; sel = lambda v, k: 100. * (v == s["target"]) if k == "correct" else 100. * np.where(v >= 0, ab[v], False)
        for mode in FR.MODE:
            old = {(r["minimum"], int(r["replicate"])): r for lo in range(0, 5000, BLK) for r in held(n, mode, lo)}; new = {(r["minimum"], int(r["replicate"])): r for lo in range(0, 5000, BLK) for r in csv.DictReader(open(O / f"{n}__{mode}__{lo:04d}.csv"))}; assert len(old) == 10000
            for col, m, k in (("contour", "0", "contour"), ("stated", "0", "rectangle"), ("three", "3", "contour"), ("swapped", "0", "exchanged")):
                a = np.array([int(old[m, i][k]) for i in range(5000)]); b = np.array([int(new.get((m, i), new["0", i])[k]) for i in range(5000)]); row = dict(setting=n, outcome=FR.MODE[mode], column=col, trials=5000, changed=int((a != b).sum()))
                for q in ("correct", "toxic"): x, y = sel(a, q), sel(b, q); row |= {f"{q}_4096": round(x.mean(), 4), f"{q}_65536": round(y.mean(), 4), f"d_{q}": round((y - x).mean(), 4), f"se_{q}": round((y - x).std(ddof=1) / 5000 ** .5, 4)}
                out.append(row)
    with open(FR.H / "INTEGRATION.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
    for r in out: print(*r.values())
if __name__ == "__main__":
    if sys.argv[1] == "sum": summary()
    else:
        import multiprocessing as mp
        O.mkdir(parents=True, exist_ok=True); J = [(n, m, lo) for n in ("CANCER", "CB12-S12", "OSA-severe", "OSA-mild", "CB12-S4") for m in FR.MODE for lo in range(0, 5000, BLK)]
        with mp.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=10) as P:
            for q in P.imap_unordered(block, J): print(*q, flush=True)
