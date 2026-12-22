#!/usr/bin/env python3
"""Sensitivity of the total gain to the value of a pair above the limit. Stored trials only.
Harsher valuation: a pair above the limit (and no recommendation / not enrolled stays at M) is worth the lowest gain on the grid when that is below M, instead of M.
Only cancer and the grid with a 30% limit have a gain below M. Writes FORMAL_VALUE_SENS.csv."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
CK = "cKG-onlineNB-H100"
def g(d, n, r, t): return sorted(glob.glob(str(H / d / f"{n}__{r}__{t}__fix85__*.csv")))
def recs(paths, lo, hi):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if lo <= k < hi: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R)); return R
def recsq(paths, q):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if q(r) and 0 <= k < 1000: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == 1000, (paths[:1], len(R)); return R
def tot(R, N, w, top, key="selected"):
    T = np.zeros(N)
    for i in range(N):
        al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; sel = int(R[i][key].split()[-1])
        T[i] = 100 * (2. * w[al].sum() + 100 * (w[sel] if sel >= 0 else 0.)) / (160 * top)
    return T
rows = []
for n in RF.FIVE:
    s = RF.SET[n][0]; M = norm.ppf(.2) * s["sf"] if n.startswith("CB12") else 0.; e = np.array(s["e"], float); bad = np.array(s["above"], bool); t = f"{RF.SET[n][1]:.4f}"
    low = min(0., float((e - M).min())); top = float((e - M)[~bad].max())
    if low == 0.: print(f"{n}: no gain below M, the valuation is unchanged"); continue
    W = {"M": np.where(bad, 0., e - M), "lowest": np.where(bad, low, e - M)}
    c = recs(g("out_formal", n, CK, t), 0, 1000); c.update(recs(g("out_rep5k", n, CK, t), 1000, 5000))
    print(f"\n{n}: lowest gain on the grid {100 * low / top:.0f} percent of the target's")
    f, q = RC.F[n][4]
    for d in ("cEI", "thompson", "tMSE", "entropy", "CB12-c", "CB12", "greedyM", "cKG-H0", "cKG-Hinf"):
        N, key = (5000, "selected") if d in ("cEI", "thompson", "tMSE", "entropy") else (5000, "contour") if d.startswith("CB12") else (1000, "selected")
        if d == "CB12-c": R = recsq(sorted(glob.glob(str(H / "out_cb12c" / f"{n}__*.csv"))), lambda r: True); R.update(recs(g("out_rep5k", n, "CB12-cont", t), 1000, 5000))
        elif d == "CB12": R = recsq([f], lambda r, n=n, q=q: r.get("setting", n) == n and q(r)); R.update(recs(g("out_rep5k", n, "CB12-count", t), 1000, 5000))
        elif d.startswith("cKG-"): R = recs(g("out_formal", n, "cKG-onlineNB-" + d[4:], t), 0, 1000)
        else:
            R = recs(g("out_more" if d in ("thompson", "greedyM") else "out_formal", n, d, t), 0, 1000)
            if N == 5000: R.update(recs(g("out_rep5k", n, d, t), 1000, 5000))
        o = []
        for lab, w in W.items():
            D = tot(c, N, w, top) - tot(R, N, w, top, key); m, se = D.mean(), D.std(ddof=1) / math.sqrt(N); o.append(f"above the limit = {lab:6s}: {m:+6.2f} ({se:.2f}){'*' if abs(m) > 2 * se else ' '}")
            rows.append(dict(setting=n, versus=d, above_valued_at=lab, d_total=f"{m:.6f}", dse_total=f"{se:.6f}", flag=int(abs(m) > 2 * se)))
        print(f"   cKG minus {d:9s} total | " + " | ".join(o), flush=True)
with open(H / "FORMAL_VALUE_SENS.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("\nwrote FORMAL_VALUE_SENS.csv,", len(rows), "rows")
