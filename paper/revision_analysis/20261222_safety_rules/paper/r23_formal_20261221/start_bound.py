#!/usr/bin/env python3
"""Sleep apnea: in how many stored Comb-BOIN12 trials would an elimination bound of 0.85 rather than 0.95 at the two starting pairs have acted? A trial counts if, after some cohort, the posterior probability (uniform prior) that a starting pair
exceeds the limit was above 0.85 and not above 0.95; only such a trial could have changed. DLTs are rebuilt from the seed of the trial and checked against the stored totals. No simulation. Writes START_BOUND.csv. usage: python3 -B start_bound.py"""
import csv, glob, os, sys
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF
from scipy.stats import beta
O = []
for n in ("OSA-severe", "OSA-mild"):
    s, tau = RF.SET[n][0], RF.SET[n][1]; h = np.asarray(s["h"], float); phi = float(s["phi"]); L = [tuple(l) for l in s["levels"]]; st = {L.index((0, 1)), L.index((1, 0))}
    flag = {(k, y): .85 < beta.sf(phi, 1 + y, 1 + k - y) <= .95 for k in range(2, 61, 2) for y in range(k + 1)}
    src = {"continuous": [f"out_cb12c/{n}__*.csv", f"out_rep5k/{n}__CB12-cont__{tau:.4f}__fix85__*.csv"], "binary": [f"out_rep5k/{n}__CB12-count__{tau:.4f}__fix85__*.csv"]}
    for v, pats in src.items():
        T = {int(r["replicate"]): r for p in pats for f in glob.glob(str(D / p)) for r in csv.DictReader(open(f))}
        if v == "binary":
            for r in csv.DictReader(open(H.parents[1] / "new_sims_20261216/comb12/out/cb12.csv")):
                if r["setting"] == n and float(r["c"]) == 10 and int(r["replicate"]) < 1000: T.setdefault(int(r["replicate"]), r)
        if not T: print(n, v, "no records found under these names"); continue
        c = 0
        for rep, r in T.items():
            al = [int(x) for x in r["alloc"].split() if int(x) >= 0]; z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2)[:, 1]; ev = [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(al)]
            assert sum(int(float(x)) for x in r["events"].split()) == sum(ev), (n, v, rep); k = dict.fromkeys(st, 0); y = dict.fromkeys(st, 0); hit = False
            for j, e in zip(al, ev):
                if j in st: k[j] += 2; y[j] += e; hit |= flag[k[j], y[j]]
            c += hit
        O.append(dict(setting=n, outcome=v, trials=len(T), acted=c, pct=round(100 * c / len(T), 3))); print(O[-1])
with open(H / "START_BOUND.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
