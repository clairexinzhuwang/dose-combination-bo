#!/usr/bin/env python3
"""Correct selection by the number of DLTs in the first cohort of two treated at the target, from the stored trials of Table 2 (5,000 per design; no new simulation). The DLTs of a cohort are rebuilt from the seed of the trial (the latent
toxicity variables that every design shares) and checked against the stored DLT counts. Writes FIRST_COHORT.csv. usage: python3 -B first_cohort.py"""
import csv, glob, os, sys
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF
from scipy.special import ndtr
F5 = ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"); O = []
for n in F5:
    s, tau = RF.SET[n][0], RF.SET[n][1]; h = np.asarray(s["h"], float); t0 = int(s["target"])
    for lab, pats, col in (("cKG", (f"out_formal/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv", f"out_rep5k/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv"), "selected"),
                           ("CB12-cont", (f"out_cb12c/{n}__*.csv", f"out_rep5k/{n}__CB12-cont__{tau:.4f}__fix85__*.csv"), "contour")):
        T = {int(r["replicate"]): r for p in pats for f in glob.glob(str(D / p)) for r in csv.DictReader(open(f))}; assert sorted(T) == list(range(5000)), (n, lab, len(T))
        k = np.full(5000, -1); ok = np.zeros(5000, bool); back = np.zeros(5000, bool)
        for rep, r in T.items():
            z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2)[:, 1]; al = [int(v) for v in r["alloc"].split() if int(v) >= 0]
            ev = [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(al)]
            y = np.zeros(len(h), int)
            for j, e in zip(al, ev): y[j] += e
            got = [int(float(v)) for v in r["events"].split()]   # stored DLT counts: by pair, by cohort or in total
            assert got == list(y) if len(got) == len(h) else got == ev if len(got) == len(ev) else got == [sum(ev)], (n, lab, rep, got, ev)
            w = [i for i, j in enumerate(al) if j == t0]; ok[rep] = int(r[col].split()[-1]) == t0
            if w: k[rep] = ev[w[0]]; back[rep] = len(w) > 1
        for g in (-1, 0, 1, 2):
            m = k == g; c = int(m.sum()); p = ok[m].mean() if c else float("nan")
            O.append(dict(setting=n, design=lab, dlts_first_cohort={-1: "target not treated"}.get(g, g), trials=c, share=100 * m.mean(), correct=100 * p, correct_se=100 * (p * (1 - p) / c) ** .5, returned=100 * back[m].mean()))
with open(H / "FIRST_COHORT.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows({a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()} for r in O)
for r in O: print(r["setting"], r["design"], r["dlts_first_cohort"], r["trials"], *(f"{r[q]:.1f}" for q in ("share", "correct", "correct_se", "returned")))
