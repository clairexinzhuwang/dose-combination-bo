#!/usr/bin/env python3
"""How the five main dose surfaces differ. Truth only, from run_fix.SET; no trial is read or run.
Per surface: number of pairs, limit, DLT probability of the target, pairs above the limit, how many of those have a larger mean efficacy than the target and their
largest advantage in outcome SDs. Writes FORMAL_SURFACES.csv."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
rows = []
for n in RF.FIVE:
    s = RF.SET[n][0]; e = np.array(s["e"], float); ab = np.array(s["above"], bool); pi = norm.cdf(np.array(s["h"], float)); t = s["target"]
    assert not ab[t] and e[t] == e[~ab].max() and np.array_equal(ab, pi > s["phi"] + 1e-12), n          # target = most effective acceptable pair; above = DLT probability over the limit
    more = ab & (e > e[t]); adv = (e[more] - e[t]) / s["sf"]
    rows.append(dict(setting=n, pairs=len(e), limit=s["phi"], target_dlt=f"{pi[t]:.6f}", above=int(ab.sum()), above_more_effective=int(more.sum()),
                     max_advantage_sd=f"{(adv.max() if more.any() else 0.):.6f}", outcome_sd=f"{s['sf']:.6f}"))
    print(rows[-1])
with open(H / "FORMAL_SURFACES.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("wrote FORMAL_SURFACES.csv")
# The 12 scenarios with a combination above the limit and an acceptable one: how many pairs above the limit are at least as effective as the most effective
# acceptable pair (the target; ties count). Writes FORMAL_SURFACES_ALL.csv.
allrows = []
for n in RF.SET:
    s = RF.SET[n][0]; e = np.array(s["e"], float); ab = np.array(s["above"], bool)
    if not ab.any() or ab.all(): continue
    et = e[~ab].max()
    allrows.append(dict(setting=n, pairs=len(e), above=int(ab.sum()), above_as_effective=int((ab & (e >= et - 1e-12)).sum()), above_more_effective=int((ab & (e > et + 1e-12)).sum())))
    print(allrows[-1])
with open(H / "FORMAL_SURFACES_ALL.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(allrows[0]), lineterminator="\n"); w.writeheader(); w.writerows(allrows)
print("wrote FORMAL_SURFACES_ALL.csv")
