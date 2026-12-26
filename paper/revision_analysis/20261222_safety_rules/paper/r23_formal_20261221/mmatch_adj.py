#!/usr/bin/env python3
"""cKG at another utility M against Comb-BOIN12, with the first block of trials not driving the comparison.
A = cKG at another M (run on replicates 0-999 only), B = cKG at the default M, C = Comb-BOIN12 (continuous or binary efficacy; contour or stated final rule),
B and C on all 5,000 paired replicates. Estimate: mean over 0-999 of (A - B) + mean over 0-4999 of (B - C); variance
Var(A-B)/1000 + Var(B-C)/5000 + 2 Cov(A-B, B-C)/5000, the 1,000 trials being part of the 5,000. Also written: the same with the 4,000 new replicates as the
base (independent terms) and the direct comparison A - C on replicates 0-999. Reads the stored trial records of design_fix_20261220; writes MMATCH_ADJ.csv beside
this script and nothing else."""
import os
os.environ["NUMBA_DISABLE_JIT"] = "1"   # no compiled-code cache is touched in the folders of the stored runs
import csv, glob, math, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
S = Path(__file__).resolve().parents[2] / "design_fix_20261220"; sys.path.insert(0, str(S))
import run_fix as RF, run_cb12c as RC   # noqa: E402
CK = "cKG-onlineNB-H100"; K = ("correct", "best", "toxic", "above")
KV = [(-2., "fix85-Mk-2sd"), (-1., "fix85-Mdown1sd"), (-.5, "fix85-Mk-0.5sd"), (.5, "fix85-Mk+0.5sd"), (1., "fix85-Mup1sd"), (2., "fix85-Mk+2sd")]
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return [100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al)]
def load(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if q(r) and lo <= int(r["replicate"]) < hi:
                assert not r.get("error"), (p, r.get("error")); k = int(r["replicate"]); assert k not in R, (p, k); R[k] = r
    assert sorted(R) == list(range(lo, hi)), (paths[:1], len(R), lo, hi); return R
g = lambda *pat: sorted(glob.glob(str(S.joinpath(*pat))))
v3 = lambda d, se: "+" if d > 2 * se else ("-" if d < -2 * se else "0")
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"; f, q = RC.F[n][4]
    B = {**load(g("out_formal", f"{n}__{CK}__{t}__fix85__*.csv"), 0, 1000), **load(g("out_rep5k", f"{n}__{CK}__{t}__fix85__*.csv"), 1000, 5000)}
    Bm = np.array([meas(s, B[i], "selected") for i in range(5000)])
    cc = {**load(g("out_cb12c", f"{n}__*.csv"), 0, 1000), **load(g("out_rep5k", f"{n}__CB12-cont__{t}__fix85__*.csv"), 1000, 5000)}
    cb = {**load([f], 0, 1000, lambda r, n=n, q=q: r.get("setting", n) == n and q(r)), **load(g("out_rep5k", f"{n}__CB12-count__{t}__fix85__*.csv"), 1000, 5000)}
    comp = {(d, u): np.array([meas(s, R_[i], u) for i in range(5000)]) for d, R_ in (("CB12-c", cc), ("Comb-BOIN12", cb)) for u in ("contour", "rectangle")}
    for k, v in KV:
        A = np.array([meas(s, r, "selected") for i, r in sorted(load(g("out_formal", f"{n}__{CK}__{t}__{v}__*.csv"), 0, 1000).items())])
        for (d, u), C in comp.items():
            row = dict(setting=n, k=k, versus=d, rule=u)
            for j, kk in enumerate(K):
                x = A[:, j] - Bm[:1000, j]; y = Bm[:, j] - C[:, j]; b = Bm[:, j]                       # change with M (paired, 0-999); default cKG minus the comparator (paired, 0-4999)
                th = x.mean() + y.mean(); se = math.sqrt(x.var(ddof=1) / 1000 + y.var(ddof=1) / 5000 + 2 * np.cov(x, y[:1000], ddof=1)[0, 1] / 5000)
                t4 = x.mean() + y[1000:].mean(); s4 = math.sqrt(x.var(ddof=1) / 1000 + y[1000:].var(ddof=1) / 4000)   # base = the 4,000 new replicates: independent terms
                raw = A[:, j] - C[:1000, j]; rs = raw.std(ddof=1) / math.sqrt(1000)
                ca = b.mean() + x.mean(); cs = math.sqrt(x.var(ddof=1) / 1000 + b.var(ddof=1) / 5000 + 2 * np.cov(x, b[:1000], ddof=1)[0, 1] / 5000)   # level of cKG at this M, on the 5,000-trial scale
                row.update({f"m_effect_{kk}": round(x.mean(), 6), f"m_effect_se_{kk}": round(x.std(ddof=1) / math.sqrt(1000), 6),
                            f"base5k_{kk}": round(y.mean(), 6), f"base5k_se_{kk}": round(y.std(ddof=1) / math.sqrt(5000), 6), f"vbase_{kk}": v3(y.mean(), y.std(ddof=1) / math.sqrt(5000)),
                            f"adj_{kk}": round(th, 6), f"adj_se_{kk}": round(se, 6), f"v_{kk}": v3(th, se),
                            f"adj4k_{kk}": round(t4, 6), f"adj4k_se_{kk}": round(s4, 6), f"v4k_{kk}": v3(t4, s4),
                            f"raw1k_{kk}": round(raw.mean(), 6), f"raw1k_se_{kk}": round(rs, 6), f"vraw_{kk}": v3(raw.mean(), rs),
                            f"ckg_adj_{kk}": round(ca, 6), f"ckg_adj_se_{kk}": round(cs, 6), f"ckg5k_{kk}": round(b.mean(), 6),
                            f"other5k_{kk}": round(C[:, j].mean(), 6), f"other5k_se_{kk}": round(C[:, j].std(ddof=1) / math.sqrt(5000), 6)})
            rows.append(row)
out = Path(__file__).resolve().parent / "MMATCH_ADJ.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out, len(rows), "rows")
