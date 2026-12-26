#!/usr/bin/env python3
"""Trials of 20 to 50 participants: cKG against the four published scores and Comb-BOIN12 (contour; continuous or binary efficacy), with all 5,000 trials of the main scenarios behind the comparison (same estimator as h_adj.py; no new simulation).
A = cKG planned for N participants (replicates 0-999 only, out_size), B = cKG planned for 60 read after N, C = the other design read after N (its decisions do not depend on the planned total; B and C on replicates 0-4999, paired).
Estimate: mean over 0-999 of (A - B) + mean over 0-4999 of (B - C); variance Var(A-B)/1000 + Var(B-C)/5000 + 2 Cov(A-B, B-C)/5000. raw = A - C on 0-999 (the values behind Table S10).
Reads the stored trial records of design_fix_20261220; writes SIZE_ADJ.csv. usage: python3 -B size_adj.py."""
import os
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); os.environ["NUMBA_DISABLE_JIT"] = "1"
import csv, glob, math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; S = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(S))
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H100"
def meas(s, r, N, sel):
    T = set(s.get("targets") or [s["target"]]); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split()[:N // 2] if int(j) >= 0]
    return [100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al)]
def look(r, N):          # recommendation after N participants; the first entry of the record follows the starting cohorts, which are two in sleep apnea
    v = r["selected"].split(); o = len(r["alloc"].split()) - len(v); assert o in (0, 1); return int(v[N // 2 - 1 - o])
cblook = lambda r, N: int(r["contour"].split()[N // 10 - 2])
def load(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if q(r) and lo <= int(r["replicate"]) < hi: k = int(r["replicate"]); assert k not in R and not r.get("error"), (p, k); R[k] = r
    assert sorted(R) == list(range(lo, hi)), (paths[:1], len(R), lo, hi); return R
g = lambda n, rule, t, folder: sorted(glob.glob(str(S / folder / f"{n}__{rule}__{t}__fix85__*.csv")))
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"
    def full(rule):
        for d in ("out_formal", "out_more"):
            f0 = g(n, rule, t, d)
            if f0: return {**load(f0, 0, 1000), **load(g(n, rule, t, "out_rep5k"), 1000, 5000)}
        raise SystemExit((n, rule))
    B = full(CK); C = {r: (full(r), look) for r in ("cEI", "thompson", "tMSE", "entropy")}; f, q = RC.F[n][4]
    C["Comb-BOIN12 continuous"] = ({**load(sorted(glob.glob(str(S / "out_cb12c" / f"{n}__*.csv"))), 0, 1000), **load(g(n, "CB12-cont", t, "out_rep5k"), 1000, 5000)}, cblook)
    C["Comb-BOIN12 binary"] = ({**load([f], 0, 1000, lambda r, n=n, q=q: r.get("setting", n) == n and q(r)), **load(g(n, "CB12-count", t, "out_rep5k"), 1000, 5000)}, cblook)
    for N in (20, 30, 40, 50, 60):
        if N < 60: A_ = load(sorted(glob.glob(str(S / "out_size" / f"{n}__{CK}__N{N}__*.csv"))), 0, 1000); A = np.array([meas(s, A_[i], N, int(A_[i]["selected"].split()[-1])) for i in range(1000)])
        else: A = np.array([meas(s, B[i], N, look(B[i], N)) for i in range(1000)])
        Bm = np.array([meas(s, B[i], N, look(B[i], N)) for i in range(5000)])
        for rule, (R_, lk) in C.items():
            c = np.array([meas(s, R_[i], N, lk(R_[i], N)) for i in range(5000)]); row = {"setting": n, "N": N, "versus": rule}
            for j, k in enumerate(K):
                x = A[:, j] - Bm[:1000, j]; y = Bm[:, j] - c[:, j]; th = x.mean() + y.mean(); se = math.sqrt(x.var(ddof=1) / 1000 + y.var(ddof=1) / 5000 + 2 * np.cov(x, y[:1000], ddof=1)[0, 1] / 5000); raw = A[:, j] - c[:1000, j]
                row.update({f"adj_{k}": round(float(th), 4), f"adj_se_{k}": round(float(se), 4), f"raw_{k}": round(float(raw.mean()), 4), f"raw_se_{k}": round(float(raw.std(ddof=1) / math.sqrt(1000)), 4)})
            rows.append(row)
with open(H / "SIZE_ADJ.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
# checks: raw = the stored first-1,000 tables; N = 60 = FORMAL_REP5K.csv
X = {(r["setting"], str(r["N"]), r["versus"]): r for r in rows}
for r in csv.DictReader(open(H / "SIZE_CB12C.csv")):
    if r["rule"] == "contour" and r["N"] != "60": v = X[r["setting"], r["N"], "Comb-BOIN12 " + r["version"]]; assert all(abs(v["raw_" + k] - float(r["d_" + k])) < 1e-3 for k in K), r
for f in ("FORMAL_SIZE_DIFF.csv", "FORMAL_MORE_DIFF.csv"):
    for r in csv.DictReader(open(S / f)):
        o = r.get("other") or r.get("versus")
        if (r["setting"], r["N"], o) in X and r["N"] != "60": v = X[r["setting"], r["N"], o]; assert all(abs(v["raw_" + k] - float(r["d_" + k])) < 2e-3 for k in K), (f, r, v)
sg = lambda d, e: 0 if abs(d) <= 2 * e else (1 if d > 0 else -1); ch = [(k, m, r["raw_" + m], r["raw_se_" + m], r["adj_" + m], r["adj_se_" + m]) for k, r in X.items() if k[1] != "60" for m in K if sg(r["raw_" + m], r["raw_se_" + m]) != sg(r["adj_" + m], r["adj_se_" + m])]
print(len(rows), "rows; verdicts at two SEs that change from the first 1,000 to the adjusted estimate:", len(ch))
for c in ch: print(*c)
