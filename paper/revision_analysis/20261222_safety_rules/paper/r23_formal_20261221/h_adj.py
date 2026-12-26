#!/usr/bin/env python3
"""cKG at another horizon H (H_ADJ.csv) or another utility M (M_ADJ.csv) against the four published scores and, for H, Comb-BOIN12 (continuous or binary efficacy; contour or stated final rule), with all 5,000 trials behind the comparison at H = 100 (same estimator as mmatch_adj.py).
A = cKG at another H or M (replicates 0-999 only), B = cKG at H = 100 and the default M, C = the score (B and C on replicates 0-4999, paired). Estimate: mean over 0-999 of (A - B) + mean over 0-4999 of (B - C);
variance Var(A-B)/1000 + Var(B-C)/5000 + 2 Cov(A-B, B-C)/5000. Also the direct comparison A - C on 0-999. Reads the stored trial records of design_fix_20261220; writes H_ADJ.csv and M_ADJ.csv."""
import os
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); os.environ["NUMBA_DISABLE_JIT"] = "1"
import csv, glob, math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; S = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(S))
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H"
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key="selected"):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return [100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al)]
def load(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if q(r) and lo <= int(r["replicate"]) < hi: k = int(r["replicate"]); assert k not in R and not r.get("error"), (p, k); R[k] = r
    assert sorted(R) == list(range(lo, hi)), (paths[:1], len(R), lo, hi); return R
def g(n, rule, t, folder, v="fix85"): return sorted(glob.glob(str(S / folder / f"{n}__{rule}__{t}__{v}__*.csv")))
MV = ((-2., "fix85-Mk-2sd"), (-1., "fix85-Mdown1sd"), (-.5, "fix85-Mk-0.5sd"), (.5, "fix85-Mk+0.5sd"), (1., "fix85-Mup1sd"), (2., "fix85-Mk+2sd")); rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"
    def full(rule):
        f0 = g(n, rule, t, "out_formal"); r0 = load(f0, 0, 1000) if f0 else None
        if r0 is None:   # Thompson sampling: its first 1,000 replicates are held in another folder
            for d in ("out_fix", "out_more", "out_review2", "out_nb", "out_size"):
                f0 = g(n, rule, t, d)
                if f0:
                    try: r0 = load(f0, 0, 1000); break
                    except AssertionError: r0 = None
        assert r0 is not None, (n, rule); return {**r0, **load(g(n, rule, t, "out_rep5k"), 1000, 5000)}
    B = full(CK + "100"); Bm = np.array([meas(s, B[i]) for i in range(5000)]); C = {}
    for rule in ("cEI", "thompson", "tMSE", "entropy"): R_ = full(rule); C[rule] = np.array([meas(s, R_[i]) for i in range(5000)])
    f, q = RC.F[n][4]; cc = {**load(sorted(glob.glob(str(S / "out_cb12c" / f"{n}__*.csv"))), 0, 1000), **load(g(n, "CB12-cont", t, "out_rep5k"), 1000, 5000)}
    cb = {**load([f], 0, 1000, lambda r, n=n, q=q: r.get("setting", n) == n and q(r)), **load(g(n, "CB12-count", t, "out_rep5k"), 1000, 5000)}
    CB = {f"Comb-BOIN12 {o} {u}": np.array([meas(s, R_[i], u) for i in range(5000)]) for o, R_ in (("continuous", cc), ("binary", cb)) for u in ("contour", "rectangle")}
    for kind, h, fl in [("H", h, g(n, CK + h, t, "out_formal")) for h in ("0", "30", "300", "1000", "inf")] + [("M", str(k), g(n, CK + "100", t, "out_formal", v)) for k, v in MV]:
        R_ = load(fl, 0, 1000); A = np.array([meas(s, R_[i]) for i in range(1000)])
        for rule, c in (C | CB if kind == "H" else C).items():
            row = {"setting": n, kind: h, "versus": rule}
            for j, k in enumerate(K):
                x = A[:, j] - Bm[:1000, j]; y = Bm[:, j] - c[:, j]; th = x.mean() + y.mean(); se = math.sqrt(x.var(ddof=1) / 1000 + y.var(ddof=1) / 5000 + 2 * np.cov(x, y[:1000], ddof=1)[0, 1] / 5000); raw = A[:, j] - c[:1000, j]
                row.update({f"adj_{k}": round(float(th), 4), f"adj_se_{k}": round(float(se), 4), f"raw_{k}": round(float(raw.mean()), 4), f"raw_se_{k}": round(float(raw.std(ddof=1) / math.sqrt(1000)), 4)})
            rows.append(row)
for kind in ("H", "M"):
    W = [r for r in rows if kind in r]; print(kind, len(W))
    with open(H / f"{kind}_ADJ.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(W[0]), lineterminator="\n"); w.writeheader(); w.writerows(W)
