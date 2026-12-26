#!/usr/bin/env python3
"""Decisions with no admissible pair, from the stored trial records (first 1,000 trials per scenario; no new simulation): column assigned_by_score is 0 where the score had no admissible pair and rule 2 sent the cohort to the treated pair of largest P(d).
Per scenario and score: decisions, decisions with no admissible pair, trials with one, those at a starting pair, and cohorts sent to a pair at which both participants so far had had a DLT. Writes NO_ADMISSIBLE.csv.
usage: python3 -B no_admissible.py."""
import csv, glob, os, re, sys
from collections import defaultdict
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF   # noqa: E402
SC = {"cKG-onlineNB-H100": "cKG", "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy", "thompson": "Thompson", "greedyM": "greedy"}
files = defaultdict(list)
for sub in ("out_formal", "out_more", "out_more_held"):
    for f in sorted(glob.glob(str(D / sub / "*__fix85__*.csv"))):
        n, sc, *_ = Path(f).name.split("__")
        if sc in SC: files[n, SC[sc]].append(f)
out = []
for (n, sc), fs in sorted(files.items()):
    start = {1, 5, 6} if n.startswith("OSA") else {0}; T = {}
    for f in fs:
        for r in csv.DictReader(open(f)):
            if r.get("error"): continue
            k = int(r["replicate"])
            if k >= 1000: continue
            assert k not in T, (f, k); T[k] = r
    dec = none = at_start = two = 0; tr = tr2 = 0; first2 = 0
    h = np.asarray(RF.SET[n][0]["h"], float)
    for k, r in T.items():
        a = [int(x) for x in r["alloc"].split()]; z = np.random.default_rng(k).standard_normal(120).reshape(-1, 2)[:, 1]; y = [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(a) if j >= 0]; g = [int(x) for x in r["assigned_by_score"].split()]; a = [x for x in a if x >= 0]; e_ = [int(float(v)) for v in r["events"].split()]; assert sum(e_) == sum(y), (n, sc, k); c = defaultdict(lambda: [0, 0]); hit = hit2 = 0; off = len(r["alloc"].split()) - len(g); assert off == (2 if n.startswith("OSA") else 1); S = set(a[:off])
        for i, d in enumerate(a):
            if i >= off:
                dec += 1
                if g[i - off] == 0:
                    none += 1; hit = 1; at_start += d in S
                    if c[d] == [2, 2]: two += 1; hit2 = 1
            c[d][0] += 2; c[d][1] += y[i]
        tr += hit; tr2 += hit2; first2 += off == 1 and y[0] == 2
    out.append(dict(setting=n, score=sc, trials=len(T), decisions=dec, none_admissible=none, trials_with=tr, at_start=at_start, after_two_of_two=two, trials_two=tr2, first_cohort_two=first2))
with open(H / "NO_ADMISSIBLE.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
S = lambda k, q: sum(r[k] for r in out if q(r)); F4 = ("cKG", "cEI", "tMSE", "entropy")
print(len(out), "cells;", {t: sum(r["trials"] == t for r in out) for t in {r["trials"] for r in out}})
for lab, q in (("four scores, all", lambda r: r["score"] in F4), ("four scores, without S9", lambda r: r["score"] in F4 and r["setting"] != "CB12-S9"), ("cKG, without S9", lambda r: r["score"] == "cKG" and r["setting"] != "CB12-S9"), ("cKG, S9", lambda r: r["score"] == "cKG" and r["setting"] == "CB12-S9"), ("greedy+Thompson, all", lambda r: r["score"] in ("Thompson", "greedy"))):
    print(lab, {k: S(k, q) for k in ("trials", "decisions", "none_admissible", "trials_with", "at_start", "after_two_of_two", "trials_two", "first_cohort_two")}, f"{100 * S('none_admissible', q) / S('decisions', q):.3f}%")
for r in out:
    if r["score"] == "cKG": print(r)
