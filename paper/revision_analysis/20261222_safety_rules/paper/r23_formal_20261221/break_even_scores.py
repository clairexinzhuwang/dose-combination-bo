#!/usr/bin/env python3
"""Which design has the smallest mean loss as the weight w of a recommended pair above the limit varies, main scenarios, 5,000 stored trials each, paired by replicate (no new simulation). Loss of a trial as in break_even.py: 0 if the target is
recommended, 1 if another acceptable pair or none is, w if a pair above the limit is. Mean loss = 1 - correct + (w - 1) toxic, so cKG has a smaller loss than a design with lower toxic selection only below w = 1 + d_correct / d_toxic (cKG minus that
design), and a smaller loss than a design with higher toxic selection only above it. (1) the bound for every score against cKG with its 95% interval (10,000 bootstrap resamples of the replicates); (2) the ranges of w >= 1 in which each of the five
scores and Comb-BOIN12 (continuous efficacy, contour) has the smallest loss. Writes BREAK_EVEN_SCORES.csv and LEAST_LOSS.csv. usage: python3 -B break_even_scores.py."""
import csv, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import toxic_picks as TP   # noqa: E402  (its table is rebuilt on import; the functions are reused)
rng = np.random.default_rng(20261224); out, best = [], []; DS = ("cKG", "cEI", "Thompson", "tMSE", "entropy", "CB12 continuous")
for n in TP.F5:
    s = TP.RF.SET[n][0]; ab = TP.ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; T = int(s["target"]); V = {}
    for d in DS: P = TP.picks(n, d); v = np.array([P[k][0] for k in range(5000)]); V[d] = ((v == T).astype(float), ((v >= 0) & ab[np.maximum(v, 0)]).astype(float))
    B = rng.multinomial(5000, np.ones(5000) / 5000, size=10000)
    for d in DS[1:]:
        dc = V["cKG"][0] - V[d][0]; dt = V["cKG"][1] - V[d][1]; bc, bt = B @ dc / 5000, B @ dt / 5000; se = lambda x: x.std(ddof=1) / np.sqrt(5000)
        side = "cKG better below" if dt.mean() > 0 else "cKG better above"; sg = np.sign(dt.mean()); q = np.where(sg * bt > 0, 1 + bc / np.where(bt != 0, bt, 1), np.inf); lo, hi = np.quantile(q, [.025, .975], method="lower")
        out.append(dict(setting=n, other=d, d_correct=round(100 * dc.mean(), 3), se_correct=round(100 * se(dc), 3), d_toxic=round(100 * dt.mean(), 3), se_toxic=round(100 * se(dt), 3), side=side, bound=round(1 + dc.mean() / dt.mean(), 3) if dt.mean() else "none", lo=round(float(lo), 3) if np.isfinite(lo) else "inf", hi=round(float(hi), 3) if np.isfinite(hi) else "inf"))
    m = {d: (V[d][0].mean(), V[d][1].mean()) for d in DS}; loss = lambda d, w: 1 - m[d][0] + (w - 1) * m[d][1]; W = np.concatenate([np.arange(1, 20, .001), np.arange(20, 2000, .1)]); L = np.array([[loss(d, w) for w in W] for d in DS]); a = L.argmin(0); i = 0
    while i < len(W):
        j = i
        while j + 1 < len(W) and a[j + 1] == a[i]: j += 1
        best.append(dict(setting=n, design=DS[a[i]], w_from=round(float(W[i]), 3), w_to="up" if j == len(W) - 1 else round(float(W[j + 1]), 3))); i = j + 1
for f, r in (("BREAK_EVEN_SCORES.csv", out), ("LEAST_LOSS.csv", best)):
    with open(H / f, "w", newline="") as fh: w_ = csv.DictWriter(fh, list(r[0]), lineterminator="\n"); w_.writeheader(); w_.writerows(r)
print("== bounds"); [print(r) for r in out]; print("== smallest loss"); [print(r) for r in best]
