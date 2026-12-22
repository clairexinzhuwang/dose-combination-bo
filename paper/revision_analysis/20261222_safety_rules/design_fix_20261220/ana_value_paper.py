#!/usr/bin/env python3
"""Total gain for the paper's supplementary table. Stored trials only, no new simulation.
Definition: a person who receives pair d gains e(d) if d is acceptable and M otherwise; a participant not enrolled after an early stop
and the later patients of a trial without a recommendation count as M. Per person, above M, as a percentage of the gain at the target (e* - M):
  participants  a = 100 * sum_i w(d_i) / (60 (e* - M)),   later patients  b = 100 * w(rec) / (e* - M),   total (h later patients)  (60 a + h b) / (60 + h),
with w(d) = e(d) - M if d is acceptable and 0 otherwise. Writes FORMAL_VALUE.csv: levels and SEs per design, and cKG minus design paired by trial."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
CK = "cKG-onlineNB-H100"; NPART = 60; HL = 100
def g(d, n, r, t): return sorted(glob.glob(str(H / d / f"{n}__{r}__{t}__fix85__*.csv")))
def g2(d, p): return sorted(glob.glob(str(H / d / p)))
def recs(paths, lo, hi):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if lo <= k < hi: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R)); return R
def worth(n):
    s = RF.SET[n][0]; M = norm.ppf(.2) * s["sf"] if n.startswith("CB12") else 0.
    e = np.array(s["e"], float); bad = np.array(s["above"], bool); w = np.where(bad, 0., e - M)
    ok = np.where(~bad)[0]; tgt = ok[np.argmax(e[ok])]; assert abs(w.max() - (e[tgt] - M)) < 1e-12 and w.max() > 0, n     # the largest gain is at the target
    return w, w.max(), 100 * min(0., float((e - M).min())) / w.max()             # third: lowest gain above M of any pair, percent of the target's (0 if none below M)
def recsq(paths, lo, hi, q):                                                  # Comb-BOIN12 files of the first 1,000 trials hold several scenarios or thresholds
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if q(r) and lo <= k < hi: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R)); return R
def shares(n, R, N, w, top, key="selected"):
    A = np.zeros(N); B = np.zeros(N); short = none = 0
    for i in range(N):
        al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; sel = int(R[i][key].split()[-1])
        assert len(al) * 2 <= NPART; short += len(al) * 2 < NPART; none += sel < 0
        A[i] = 100 * 2. * w[al].sum() / (NPART * top); B[i] = 100 * w[sel] / top if sel >= 0 else 0.
    return A, B, short, none
def ms(x): return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))
rows = []
def add(n, design, N, X, C=None, short=0, none=0):
    A, B = X; T = (NPART * A + HL * B) / (NPART + HL); r = dict(setting=n, design=design, trials=N, stopped_early=short, no_recommendation=none)
    for k, x in (("part", A), ("later", B), ("total", T)): r[k], r[k + "_se"] = ms(x)
    if C is not None:
        CT = (NPART * C[0][:N] + HL * C[1][:N]) / (NPART + HL)
        for k, x in (("part", C[0][:N] - A), ("later", C[1][:N] - B), ("total", CT - T)):
            r["d_" + k], r["dse_" + k] = ms(x); r["flag_" + k] = int(abs(r["d_" + k]) > 2 * r["dse_" + k])
    rows.append(r); return r
for n in RF.FIVE:
    t = f"{RF.SET[n][1]:.4f}"; w, top, low = worth(n)
    c = recs(g("out_formal", n, CK, t), 0, 1000); c.update(recs(g("out_rep5k", n, CK, t), 1000, 5000)); A, B, sh, no = shares(n, c, 5000, w, top); C = (A, B)
    r = add(n, "cKG", 5000, C, None, sh, no); r["lowest_gain_pct"] = low; print(f"   lowest gain of any pair {low:.0f} percent of the target's"); print(f"\n{n}: gain at the target {top:.3f}; cKG participants {r['part']:.1f}, later {r['later']:.1f}, total {r['total']:.1f} (stopped early {sh}, no recommendation {no})")
    for d in ("cEI", "thompson", "tMSE", "entropy", "greedyM"):
        N = 1000 if d == "greedyM" else 5000; R = recs(g("out_more" if d in ("thompson", "greedyM") else "out_formal", n, d, t), 0, 1000)
        if N == 5000: R.update(recs(g("out_rep5k", n, d, t), 1000, 5000))
        a, b, sh, no = shares(n, R, N, w, top); r = add(n, d, N, (a, b), C, sh, no)
        print(f"   {d:9s} participants {r['part']:6.1f} | later {r['later']:6.1f} | total {r['total']:6.1f} | cKG minus: " + " | ".join(f"{k} {r['d_' + k]:+6.2f} ({r['dse_' + k]:.2f}){'*' if r['flag_' + k] else ' '}" for k in ("part", "later", "total")) + f" | early {sh} none {no}", flush=True)
    r = add(n, "cKG-1k", 1000, (A[:1000], B[:1000])); print(f"   cKG, first 1,000 trials: total {r['total']:.1f}")
    f, q = RC.F[n][4]                                                         # Comb-BOIN12, whole design with its own rules; recommendation by the contour (the paper's default)
    for d, old, new, qq in (("CB12-c", g2("out_cb12c", f"{n}__*.csv"), "CB12-cont", lambda r: True), ("CB12", [f], "CB12-count", lambda r, n=n, q=q: r.get("setting", n) == n and q(r))):
        R = recsq(old, 0, 1000, qq); R.update(recs(g("out_rep5k", n, new, t), 1000, 5000)); a, b, sh, no = shares(n, R, 5000, w, top, "contour"); r = add(n, d, 5000, (a, b), C, sh, no)
        print(f"   {d:9s} participants {r['part']:6.1f} | later {r['later']:6.1f} | total {r['total']:6.1f} | cKG minus: " + " | ".join(f"{k} {r['d_' + k]:+6.2f} ({r['dse_' + k]:.2f}){'*' if r['flag_' + k] else ' '}" for k in ("part", "later", "total")) + f" | early {sh} none {no}", flush=True)
    for h in ("H0", "Hinf"):                                                   # cKG run with another H, scored with 100 later patients; first 1,000 trials, paired
        a, b, sh, no = shares(n, recs(g("out_formal", n, "cKG-onlineNB-" + h, t), 0, 1000), 1000, w, top); r = add(n, "cKG-" + h, 1000, (a, b), C, sh, no)
        print(f"   cKG-{h:5s} total {r['total']:6.1f} | cKG (H=100) minus: total {r['d_total']:+6.2f} ({r['dse_total']:.2f}){'*' if r['flag_total'] else ' '}")
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
with open(H / "FORMAL_VALUE.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, keys, lineterminator="\n", restval=""); wr.writeheader()
    for r in rows: wr.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
print("\nwrote FORMAL_VALUE.csv,", len(rows), "rows")
