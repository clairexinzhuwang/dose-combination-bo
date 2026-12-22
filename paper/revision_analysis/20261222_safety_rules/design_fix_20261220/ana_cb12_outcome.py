#!/usr/bin/env python3
"""Comb-BOIN12 given the efficacy outcome itself against Comb-BOIN12 with its binary response, same rules, contour, cohorts of two, five main surfaces, 5,000 stored
trials each, paired by replicate. Stored trials only; reading as ana_cb12_rule.py.
-> FORMAL_CB12OUTCOME.csv (one row per surface and final rule): levels of both versions and continuous minus binary with paired SEs for correct, best (participants at the target), toxic, above."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above", "none")
def g(d, p): return sorted(glob.glob(str(H / d / p)))
def recs(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if q(r) and lo <= k < hi: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R), hi - lo); return R
def meas(s, r, key, m):
    T = set(s.get("targets") or ([s["target"]] if s["target"] is not None and s["target"] >= 0 else [])); ab = np.array(s["above"], bool)
    al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; k = int(r[key].split()[-1])
    return [100. * (k in T), m * sum(j in T for j in al), 100. * (k >= 0 and bool(ab[k])), m * sum(bool(ab[j]) for j in al), 100. * (k < 0)]
rows = []; N = 5000
for n in RF.FIVE:
    s, tau, _ = RF.SET[n]; t = f"{tau:.4f}"; f, q = RC.F[n][4]; V = {}
    for ver, old, new, qq in (("binary", [f], "CB12-count", lambda r: r.get("setting", n) == n and q(r)), ("continuous", g("out_cb12c", f"{n}__*.csv"), "CB12-cont", lambda r: True)):
        b = recs(old, 0, 1000, qq); b.update(recs(g("out_rep5k", f"{n}__{new}__{t}__fix85__*.csv"), 1000, 5000)); V[ver] = b
    for rule in ("contour", "rectangle"):                                                                                         # contour: the paper's version; rectangle: the rule stated in the article
        W = {ver: np.array([meas(s, V[ver][i], rule, 2.) for i in range(N)]) for ver in V}
        D = W["continuous"] - W["binary"]; row = dict(setting=n, rule=rule, trials=N)
        for j, k in enumerate(K):
            row["cont_" + k] = round(W["continuous"][:, j].mean(), 6); row["bin_" + k] = round(W["binary"][:, j].mean(), 6)
            row["d_" + k] = round(D[:, j].mean(), 6); row["dse_" + k] = round(D[:, j].std(ddof=1) / math.sqrt(N), 6)
        rows.append(row)
        print(f"{n:11s} {rule:9s} " + "  ".join(f"{k} {row['cont_' + k]:5.1f} v {row['bin_' + k]:5.1f} d {row['d_' + k]:+5.2f} ({row['dse_' + k]:.2f}){'*' if abs(row['d_' + k]) > 2 * row['dse_' + k] else ' '}" for k in K))
with open(H / "FORMAL_CB12OUTCOME.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("wrote FORMAL_CB12OUTCOME.csv")
