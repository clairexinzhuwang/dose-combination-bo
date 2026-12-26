#!/usr/bin/env python3
"""Comb-BOIN12 with the toxicity prior of cKG in its elimination rule against its own prior: paired differences. Source: ../../runs_20261224/fairness/same_prior.csv (same_prior.py; 2,000 trials per scenario, outcome and prior; same
seeds as the trials of Table 2). Writes SAME_PRIOR.csv. usage: python3 -I -B same_prior_summary.py"""
import csv, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R2 = H.parents[1]; N16 = R2 / "new_sims_20261216"; ab = {}
for p in (N16 / "osa/SETTINGS_OSA.json", N16 / "cancer_20261217/SETTINGS_CANCER.json", N16 / "review_runs_20261217/SETTINGS_REV.json"):
    for s in json.loads(p.read_text()): ab.setdefault(s["name"], s)
X = {}
for r in csv.DictReader(open(R2 / "runs_20261224/fairness/same_prior.csv")): X.setdefault((r["setting"], r["mode"], r["same_prior"]), {})[int(r["replicate"])] = r
O = []
for n in ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"):
    s = ab[n]; U = set(np.flatnonzero(np.array(s["above"], bool)))
    for m in ("cont", "count"):
        A, B = X[n, m, "False"], X[n, m, "True"]; assert sorted(A) == sorted(B) == list(range(2000)); row = dict(setting=n, outcome={"cont": "continuous", "count": "binary"}[m], trials=2000)
        for k, f in (("correct", lambda r: 100. * (int(r["pick"]) == s["target"])), ("toxic", lambda r: 100. * (int(r["pick"]) in U)), ("above", lambda r: 2. * sum(int(v) in U for v in r["alloc"].split()))):
            a, b = np.array([f(A[i]) for i in range(2000)]), np.array([f(B[i]) for i in range(2000)]); d = b - a; row |= {f"{k}_own": a.mean(), f"{k}_ours": b.mean(), f"d_{k}": d.mean(), f"se_{k}": d.std(ddof=1) / 2000 ** .5}
        O.append(row)
with open(H / "SAME_PRIOR.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in O)
print("largest change: correct", max(abs(r["d_correct"]) for r in O), "toxic", max(abs(r["d_toxic"]) for r in O), "above", max(abs(r["d_above"]) for r in O), "| largest SE", max(r["se_correct"] for r in O), max(r["se_toxic"] for r in O))
