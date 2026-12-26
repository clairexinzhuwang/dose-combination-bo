#!/usr/bin/env python3
"""Two counts from stored trials (no new simulation). (1) Unimodal grid, 5,000 trials per design: how often the target was never treated, by whether the first cohort at the pair one step below it (the only one of its lower neighbors on this grid) had a DLT.
(2) Greedy allocation, 1,000 trials per main scenario: share of participants at a starting pair and share of trials with a later cohort at another pair. DLTs of a cohort are rebuilt from the seed of the trial and checked against the stored counts.
Writes EARLY_DLT.csv and GREEDY_STAY.csv. usage: python3 -B early_dlt.py"""
import csv, glob, os, sys
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF
def load(pats): return {int(r["replicate"]): r for p in pats for f in glob.glob(str(D / p)) for r in csv.DictReader(open(f))}
def path(r): return [int(v) for v in r["alloc"].split() if int(v) >= 0]
def dlts(h, rep, al): z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2)[:, 1]; return [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(al)]
O = []; n = "CB12-S12"; s, tau = RF.SET[n][0], RF.SET[n][1]; h = np.asarray(s["h"], float); t0 = int(s["target"]); L = [tuple(l) for l in s["levels"]]
low = [j for j, l in enumerate(L) if sum(abs(np.subtract(l, L[t0]))) == 1 and all(np.array(l) <= np.array(L[t0]))]; assert len(low) == 1, low
for lab, pats in (("cKG", (f"out_formal/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv", f"out_rep5k/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")), ("CB12-cont", (f"out_cb12c/{n}__*.csv", f"out_rep5k/{n}__CB12-cont__{tau:.4f}__fix85__*.csv"))):
    T = load(pats); assert sorted(T) == list(range(5000)); c = {k: [0, 0] for k in ("dlt", "none", "not treated")}
    for rep, r in T.items():
        al = path(r); ev = dlts(h, rep, al); assert sum(int(float(v)) for v in r["events"].split()) == sum(ev), rep
        k = "not treated" if low[0] not in al else "dlt" if ev[al.index(low[0])] else "none"; c[k][0] += 1; c[k][1] += t0 not in al
    for k, (a, b) in c.items(): p = b / a if a else float("nan"); O.append(dict(setting=n, design=lab, first_cohort_below=k, trials=a, never_treated=b, pct=round(100 * p, 4) if a else "", se=round(100 * (p * (1 - p) / a) ** .5, 4) if a else ""))
with open(H / "EARLY_DLT.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
G = []
for n in ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"):
    s = RF.SET[n][0]; T = {}
    for p in sorted(glob.glob(str(D / "out_*" / f"{n}__*reedy*.csv"))): T.update({int(r["replicate"]): r for r in csv.DictReader(open(p))})
    assert sorted(T) == list(range(1000)), (n, len(T)); k = 2 if n.startswith("OSA") else 1; a = [path(r) for r in T.values()]; st = set(a[0][:k]); assert all(set(x[:k]) == st for x in a)
    G.append(dict(setting=n, trials=1000, pct_participants_at_start=round(100 * np.mean([sum(j in st for j in x) / len(x) for x in a]), 4), pct_participants_at_start_pooled=round(100 * sum(sum(j in st for j in x) for x in a) / sum(map(len, a)), 4), pct_trials_left=round(100 * np.mean([any(j not in st for j in x) for x in a]), 4)))
with open(H / "GREEDY_STAY.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(G[0]), lineterminator="\n"); w.writeheader(); w.writerows(G)
for r in O + G: print(*r.values())
