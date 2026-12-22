#!/usr/bin/env python3
"""Total gain in the 16 other published scenarios with an acceptable pair, 1,000 stored trials each. Same definition as
ana_value_paper.py: per person, above M, as a percentage of the gain above M at the target; 100 later patients. cKG minus each design, paired by trial,
for the participants, the later patients and the total. Designs: the four published scores, greedy allocation, and Comb-BOIN12 given the same outcome
(CB12-c) or its binary response (CB12), recommendation by the contour. Writes FORMAL_VALUE_HELD.csv and checks the score rows against VALUE_REALIZED_HELD.csv."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
CK = "cKG-onlineNB-H100"
def recs(paths, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if q(r) and 0 <= k < 1000: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == 1000, (paths[:1], len(R)); return R
def shares(R, w, top, key):
    A = np.zeros(1000); B = np.zeros(1000)
    for i in range(1000):
        al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; sel = int(R[i][key].split()[-1])
        A[i] = 100 * 2. * w[al].sum() / (60 * top); B[i] = 100 * w[sel] / top if sel >= 0 else 0.
    return A, B
OLD = {r: {(x["setting"], x["versus"], x["part"]): x for x in csv.DictReader(open(H / "VALUE_REALIZED_HELD.csv"))} for r in (0,)}[0]
rows = []; worst = 0.
for n in [x for x in RF.SET if x not in RF.FIVE]:
    s, tau, _ = RF.SET[n]; t = f"{tau:.4f}"; M = norm.ppf(.2) * s["sf"]; e = np.array(s["e"], float); bad = np.array(s["above"], bool)
    if bad.all(): print(n, "no acceptable pair"); continue
    w = np.where(bad, 0., e - M); top = w.max(); assert top > 0
    gl = lambda d, r: sorted(glob.glob(str(H / d / f"{n}__{r}__{t}__fix85__*.csv")))
    A, B = shares(recs(gl("out_formal", CK)), w, top, "selected"); T = (60 * A + 100 * B) / 160; o = []
    f, q = RC.F[n][4]
    for d in ("cEI", "thompson", "tMSE", "entropy", "greedyM", "CB12-c", "CB12"):
        if d == "CB12-c": R, key = recs(sorted(glob.glob(str(H / "out_cb12c" / f"{n}__*.csv")))), "contour"
        elif d == "CB12": R, key = recs([f], lambda r, n=n, q=q: r.get("setting", n) == n and q(r)), "contour"
        else: R, key = recs(gl("out_more_held" if d in ("thompson", "greedyM") else "out_formal", d)), "selected"
        a, b = shares(R, w, top, key); r = dict(setting=n, any_above=int(bad.any()), versus=d)
        for k, x in (("part", A - a), ("later", B - b), ("total", T - (60 * a + 100 * b) / 160)):
            m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(1000)); r["d_" + k] = f"{m:.6f}"; r["dse_" + k] = f"{se:.6f}"; r["flag_" + k] = int(abs(m) > 2 * se)
        rows.append(r); o.append(f"{d} " + "/".join(f"{float(r['d_' + k]):+.1f}{'*' if r['flag_' + k] else ''}" for k in ("part", "later", "total")))
        if d in ("cEI", "thompson", "tMSE", "entropy", "greedyM"):
            for k, kk in (("part", "in"), ("later", "rec"), ("total", "V100")):
                worst = max(worst, abs(float(r["d_" + k]) - float(OLD[(n, d, kk)]["d_pct_of_max"])), abs(float(r["dse_" + k]) - float(OLD[(n, d, kk)]["se"])))
    print(f"{n:9s} {'above ' if bad.any() else 'ALL OK'} | " + " | ".join(o), flush=True)
with open(H / "FORMAL_VALUE_HELD.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); wr.writeheader(); wr.writerows(rows)
print("score rows against VALUE_REALIZED_HELD.csv (4 decimals there): largest absolute difference", worst); assert worst < 1e-4
print("wrote FORMAL_VALUE_HELD.csv,", len(rows), "rows")
