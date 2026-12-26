#!/usr/bin/env python3
"""Exact split of the main comparisons into replicates 0-999 (outcomes shared with the preliminary simulations) and 1000-4999 (new outcomes).
Reads the stored trial records of design_fix_20261220 exactly as ana_rep5k_coh3.py (part A) does; writes nothing there.
 Output: SPLIT4K.csv beside this script."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
S = Path(__file__).resolve().parents[2] / "design_fix_20261220"; sys.path.insert(0, str(S))
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H100"
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key, m):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return [100. * (sel in T), m * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), m * sum(bool(ab[j]) for j in al)]
def recs(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if q(r) and lo <= int(r["replicate"]) < hi:
                assert not r.get("error"), (p, r.get("error")); k = int(r["replicate"]); assert k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R), hi - lo); return R
def g(*pat): return sorted(glob.glob(str(S.joinpath(*pat))))
def diff(A, B): D = A - B; return D.mean(0), D.std(0, ddof=1) / math.sqrt(len(D))
def v(d, se): return "+" if d > 2 * se else ("-" if d < -2 * se else "0")
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"; _, phi, c, b00, (f, q) = RC.F[n]
    src = {"cKG": (g("out_formal", f"{n}__{CK}__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__{CK}__{t}__fix85__*.csv"), "selected", lambda r: True)}
    for r in ("cEI", "tMSE", "entropy"): src[r] = (g("out_formal", f"{n}__{r}__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__{r}__{t}__fix85__*.csv"), "selected", lambda r: True)
    src["thompson"] = (g("out_more", f"{n}__thompson__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__thompson__{t}__fix85__*.csv"), "selected", lambda r: True)
    src["Comb-BOIN12"] = ([f], g("out_rep5k", f"{n}__CB12-count__{t}__fix85__*.csv"), "contour", lambda r, n=n, q=q: r.get("setting", n) == n and q(r))
    src["CB12-c"] = (g("out_cb12c", f"{n}__*.csv"), g("out_rep5k", f"{n}__CB12-cont__{t}__fix85__*.csv"), "contour", lambda r: True)
    M = {}
    for d, (old, new, key, qq) in src.items():
        R = recs(old, 0, 1000, qq); R.update(recs(new, 1000, 5000)); M[d] = np.array([meas(s, R[i], key, 2.) for i in range(5000)])
    for d in M:
        row = dict(setting=n, design=d)
        for lab, sl in (("first1k", slice(0, 1000)), ("new4k", slice(1000, 5000)), ("all5k", slice(0, 5000))):
            X = M[d][sl]
            for j, k in enumerate(K):
                row[f"{k}_{lab}"] = round(X[:, j].mean(), 4); row[f"{k}_se_{lab}"] = round(X[:, j].std(ddof=1) / math.sqrt(len(X)), 4)
            if d != "cKG":
                m, se = diff(M["cKG"][sl], X)
                for j, k in enumerate(K):
                    row[f"d_{k}_{lab}"] = round(m[j], 4); row[f"dse_{k}_{lab}"] = round(se[j], 4); row[f"verdict_{k}_{lab}"] = v(m[j], se[j])
        # first 1,000 against the new 4,000 (independent blocks)
        for j, k in enumerate(K):
            a = M[d][:1000, j]; b = M[d][1000:, j]; se = math.sqrt(a.var(ddof=1) / 1000 + b.var(ddof=1) / 4000)
            row[f"{k}_first_minus_new"] = round(a.mean() - b.mean(), 4); row[f"{k}_first_minus_new_se"] = round(se, 4)
        rows.append(row)
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
out = Path(__file__).resolve().parent / "SPLIT4K.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("wrote", out, len(rows), "rows")
