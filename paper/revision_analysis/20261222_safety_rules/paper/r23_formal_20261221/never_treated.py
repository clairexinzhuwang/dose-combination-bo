#!/usr/bin/env python3
"""Trials that never treated the target: how many had a DLT at a pair below it (both levels at most those of the target)? Stored trials of Table 2 (5,000 per design; no new simulation); the DLTs of a cohort are rebuilt from the seed
of the trial and checked against the stored counts. Writes NEVER_TREATED.csv. usage: python3 -B never_treated.py"""
import csv, glob, os, sys
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF
O = []
for n in ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"):
    s, tau = RF.SET[n][0], RF.SET[n][1]; h = np.asarray(s["h"], float); t0 = int(s["target"]); L = np.array(s["levels"]); low = {j for j in range(len(h)) if j != t0 and (L[j] <= L[t0]).all()}
    for lab, pats in (("cKG", (f"out_formal/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv", f"out_rep5k/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")), ("CB12-cont", (f"out_cb12c/{n}__*.csv", f"out_rep5k/{n}__CB12-cont__{tau:.4f}__fix85__*.csv"))):
        T = {int(r["replicate"]): r for p in pats for f in glob.glob(str(D / p)) for r in csv.DictReader(open(f))}; assert sorted(T) == list(range(5000)), (n, lab, len(T)); c = np.zeros((2, 2), int)
        for rep, r in T.items():
            z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2)[:, 1]; al = [int(v) for v in r["alloc"].split() if int(v) >= 0]; ev = [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(al)]
            got = [int(float(v)) for v in r["events"].split()]; assert sum(got) == sum(ev), (n, lab, rep)
            k = al.index(t0) if t0 in al else len(al); c[int(t0 in al), int(any(e for j, e in zip(al[:k], ev[:k]) if j in low))] += 1
        O.append(dict(setting=n, design=lab, never_treated=int(c[0].sum()), never_treated_with_dlt_below=int(c[0, 1]), pct=round(100 * c[0, 1] / max(c[0].sum(), 1), 2), treated=int(c[1].sum()), treated_with_dlt_below_before=int(c[1, 1]), pct_treated=round(100 * c[1, 1] / c[1].sum(), 2)))
with open(H / "NEVER_TREATED.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
for r in O: print(*r.values())
