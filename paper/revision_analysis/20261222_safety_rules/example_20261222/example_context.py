#!/usr/bin/env python3
"""How the trial of Appendix F (severe sleep apnea, replicate 7) sits among the 5,000 stored trials of the same design and surface (stored trials only).
DLTs per cohort are recomputed from the seed and the allocation and must add up to the stored count.
Writes EXAMPLE_CONTEXT.csv (key, value)."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; DF = H.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
n, CK, REP = "OSA-severe", "cKG-onlineNB-H100", 7
s, tau, td = RF.SET[n]; h = np.asarray(s["h"], float); tg = int(s["target"]); R = {}
for d in ("out_formal", "out_rep5k"):
    for p in sorted(glob.glob(str(DF / d / f"{n}__{CK}__{tau:.4f}__fix85__*.csv"))):
        for r in csv.DictReader(open(p)): R[int(r["replicate"])] = r
assert sorted(R) == list(range(5000)), len(R)
N = 5000; nt, ev, rec, reach, fdl, again = np.zeros(N), np.zeros(N), np.full(N, -1), np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, bool)
for i in range(N):
    al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; g = np.random.default_rng(i).standard_normal(120).reshape(-1, 2)
    dl = [int((g[2 * c:2 * c + 2, 1] > -h[j]).sum()) for c, j in enumerate(al)]; assert sum(dl) == int(R[i]["events"]), i
    at = [c for c, j in enumerate(al) if j == tg]; nt[i] = 2 * len(at); ev[i] = sum(dl); sel = R[i]["selected"].split(); rec[i] = int(sel[-1]) if sel else -1
    if at: reach[i] = True; fdl[i] = dl[at[0]] > 0; again[i] = len(at) > 1
ok = rec == tg; below = tg - 1                                                    # the pair one atomoxetine level below the target (5 mg and 50 mg)
assert ok[REP] and not ok[:REP].any() and fdl[REP] and again[REP] and nt[REP] == 26 and ev[REP] == 11
d = ok.astype(float) - (rec == below).astype(float)
out = [("trials", N), ("target_pair", tg), ("pair_below", below),
       ("recommended_target_pct", round(100 * ok.mean(), 6)), ("recommended_below_pct", round(100 * (rec == below).mean(), 6)),
       ("target_minus_below_pct", round(100 * d.mean(), 6)), ("target_minus_below_se", round(100 * d.std(ddof=1) / math.sqrt(N), 6)),
       ("at_target_mean", round(nt.mean(), 6)), ("at_target_median", float(np.median(nt))), ("at_target_26_or_more_pct", round(100 * (nt >= 26).mean(), 6)),
       ("first_cohort_dlt_trials", int((reach & fdl).sum())), ("again_after_dlt_pct", round(100 * again[reach & fdl].mean(), 6)),
       ("recommended_after_dlt_pct", round(100 * ok[reach & fdl].mean(), 6)), ("again_after_none_pct", round(100 * again[reach & ~fdl].mean(), 6)),
       ("among_recommended_at_target_mean", round(nt[ok].mean(), 6)), ("among_recommended_dlts_mean", round(ev[ok].mean(), 6)),
       ("among_recommended_first_cohort_dlt_pct", round(100 * fdl[ok].mean(), 6)), ("dlts_mean", round(ev.mean(), 6))]
with open(H / "EXAMPLE_CONTEXT.csv", "w", newline="") as fh: w = csv.writer(fh, lineterminator="\n"); w.writerow(["key", "value"]); w.writerows(out)
for k, v in out: print(f"{k:42s} {v}")
