#!/usr/bin/env python3
"""Break-even weight between cKG and Comb-BOIN12 with continuous efficacy, main scenarios, 5,000 stored trials each, paired by replicate (no new simulation). Loss of a trial: 0 if the target is recommended, 1 if an acceptable
pair other than the target or no pair is recommended, w if a pair above the limit is recommended. Expected losses are equal at w = 1 + (difference in correct selection) / (difference in toxic selection); above it cKG has the lower
loss. 95% interval: 10,000 bootstrap resamples of the replicates. Also with the final rule of cKG for both designs, and, as point values on the screen, for the other versions of Comb-BOIN12 (FAIR_RULES.csv). Writes BREAK_EVEN.csv. usage: python3 -B break_even.py."""
import csv, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import toxic_picks as TP   # noqa: E402  (its table is rebuilt on import; the functions are reused)
rng = np.random.default_rng(20261224); out = []
for n in TP.F5:
    s = TP.RF.SET[n][0]; ab = TP.ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; T = int(s["target"]); V = {}
    for d in ("cKG", "CB12 continuous", "CB12 binary"): P = TP.picks(n, d); v = np.array([P[k][0] for k in range(5000)]); V[d] = (v == T, (v >= 0) & ab[np.maximum(v, 0)])
    for d in ("CB12 continuous", "CB12 binary"):
        dc = V[d][0].astype(float) - V["cKG"][0]; dt = V[d][1].astype(float) - V["cKG"][1]; w = 1 + dc.mean() / dt.mean(); B = rng.multinomial(5000, np.ones(5000) / 5000, size=10000); bc, bt = B @ dc, B @ dt
        q = np.where(bt > 0, 1 + bc / np.where(bt > 0, bt, 1), np.inf); lo, hi = np.quantile(q, [.025, .975])
        out.append(dict(setting=n, other=d, d_correct=round(100 * dc.mean(), 3), d_toxic=round(100 * dt.mean(), 3), break_even=round(w, 3), lo=round(float(lo), 3), hi=round(float(hi), 3) if np.isfinite(hi) else "inf"))
# the same with the final rule of cKG for both designs: picks of cross_rules.py (runs_20261224/final_rule), columns tau_mu (cKG) and tau_u (Comb-BOIN12, continuous efficacy)
Q = H.parents[1] / "runs_20261224" / "final_rule"; SPL = {}
for f_ in ("split_S12.csv", "split_main4.csv"):
    for r in csv.DictReader(open(Q / f_)):
        if r["setting"] in TP.F5: SPL.setdefault((r["setting"], r["design"]), {})[int(r["replicate"])] = int(r["tau_mu" if r["design"] == "cKG" else "tau_u"])
for n in TP.F5:
    s = TP.RF.SET[n][0]; ab = TP.ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; T = int(s["target"]); a_, b_ = (np.array([SPL[n, d][k] for k in range(5000)]) for d in ("cKG", "CB12c"))
    dc = (b_ == T).astype(float) - (a_ == T); dt = ((b_ >= 0) & ab[np.maximum(b_, 0)]).astype(float) - ((a_ >= 0) & ab[np.maximum(a_, 0)]); B = rng.multinomial(5000, np.ones(5000) / 5000, size=10000); bc, bt = B @ dc, B @ dt
    q = np.where(bt > 0, 1 + bc / np.where(bt > 0, bt, 1), np.inf); lo, hi = np.quantile(q, [.025, .975], method="lower")
    out.append(dict(setting=n, other="CB12 continuous, final rule of cKG", d_correct=round(100 * dc.mean(), 3), d_toxic=round(100 * dt.mean(), 3), break_even=round(1 + dc.mean() / dt.mean(), 3), lo=round(float(lo), 3), hi=round(float(hi), 3) if np.isfinite(hi) else "inf"))
with open(H / "BREAK_EVEN.csv", "w", newline="") as f: w_ = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w_.writeheader(); w_.writerows(out)
print("\n== break-even weights"); [print(r) for r in out]
FA = {(r["setting"], r["outcome"], r["minimum"], r["rule"]): r for r in csv.DictReader(open(H / "FAIR_RULES.csv"))}
for n in TP.F5:
    f = lambda o, m, u: (float(FA[n, o, m, u]["d_correct"]), float(FA[n, o, m, u]["d_toxic"])); L = {f"{o[:4]} min{m} {u}": f(o, m, u) for o in ("continuous", "binary") for m in ("0", "3") for u in ("contour", "exchanged", "rectangle")}
    print(n, {k: (round(1 + a / b, 1) if b > 0 else None, round(a, 1), round(b, 1)) for k, (a, b) in L.items()})
