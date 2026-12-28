#!/usr/bin/env python3
"""Threshold w* = 1 + (difference in correct selection) / (difference in toxic selection) of cKG against each of the other designs in the main scenarios, with
95% intervals from 200,000 paired bootstrap resamples of the 5,000 stored trials (Appendix D; no new simulation). Loss of a trial: 0 if the target is
recommended, w if a combination above the limit is, 1 otherwise. Writes THRESHOLD.csv. usage: python threshold.py"""
import csv, glob, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.dont_write_bytecode = True; sys.path.insert(0, str(D))
import run_fix as RF   # noqa: E402
CK = "cKG-onlineNB-H100"; rng = np.random.default_rng(20261228); out = []
files = lambda folder, n, rule, tau: sorted(glob.glob(f"{D}/{folder}/{n}__{rule}__{tau}__fix85__*.csv"))


def picks(n, sources, column):
    """Correct and toxic selection of replicates 0 to 4,999."""
    s = RF.SET[n][0]; above = np.array(s["above"], bool); R = {}
    for fs, lo, hi in sources:
        for f in fs:
            for r in csv.DictReader(open(f)):
                if lo <= int(r["replicate"]) < hi: R[int(r["replicate"])] = int(r[column].split()[-1])
    assert len(R) == 5000, (n, len(R)); x = np.array([R[i] for i in range(5000)])
    return np.isin(x, list(s.get("targets") or [s["target"]])).astype(float), np.array([v >= 0 and above[v] for v in x], float)


for n in RF.FIVE:
    t = f"{RF.SET[n][1]:.4f}"; c0, t0 = picks(n, [(files("out_formal", n, CK, t), 0, 1000), (files("out_rep5k", n, CK, t), 1000, 5000)], "selected")
    for name, rule, folder in (("cEI", "cEI", "out_formal"), ("Thompson", "thompson", "out_more"), ("tMSE", "tMSE", "out_formal"), ("entropy", "entropy", "out_formal"), ("CB12 continuous", None, None)):
        if rule: c1, t1 = picks(n, [(files(folder, n, rule, t), 0, 1000), (files("out_rep5k", n, rule, t), 1000, 5000)], "selected")
        else: c1, t1 = picks(n, [(sorted(glob.glob(f"{D}/out_cb12c/{n}__*.csv")), 0, 1000), (files("out_rep5k", n, "CB12-cont", t), 1000, 5000)], "contour")
        dc, dt = c1 - c0, t1 - t0; U, k = np.unique(np.c_[dc, dt], axis=0, return_counts=True); W = rng.multinomial(5000, k / 5000, size=200000) / 5000
        with np.errstate(divide="ignore", invalid="ignore"): q = 1 + (W @ U[:, 0]) / (W @ U[:, 1])
        r = dict(setting=n, other=name, d_correct=round(100 * dc.mean(), 2), d_toxic=round(100 * dt.mean(), 2), w_star="", lo="", hi="")
        if abs((W @ U[:, 1] > 0).mean() - .5) > .475: r.update(w_star=round(1 + dc.mean() / dt.mean(), 2), lo=round(np.percentile(q[np.isfinite(q)], 2.5), 2), hi=round(np.percentile(q[np.isfinite(q)], 97.5), 2))
        out.append(r); print(r)
with open(H / "THRESHOLD.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
