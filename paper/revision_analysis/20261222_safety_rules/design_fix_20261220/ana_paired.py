#!/usr/bin/env python3
"""cKG (out_formal, H = 100, seeds 0-999) against Comb-BOIN12 paired by trial.
Both designs draw participant k's efficacy noise and DLT latent from the same numbers, np.random.default_rng(rep).standard_normal(2 * 60)
(engine_split_v3.py line 20 and 25; cb12c.py line 92), so trial rep of one design and trial rep of the other share their random outcomes.
Comb-BOIN12 binary (records of run_cb12c.F), continuous (out_cb12c) and in cohorts of three (out_cb12_m3). Mozgunov and Jaki run their own
simulator with their own seeds and stay unpaired. Writes FORMAL_PAIRED.csv."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above")
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    m = float(r.get("m") or 2)   # participants per cohort: 2, or the record's own cohort size (Comb-BOIN12 in cohorts of three)
    return [100. * (sel in T), m * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), m * sum(bool(ab[j]) for j in al)]
def recs(paths, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if not r.get("error") and q(r) and int(r["replicate"]) < 1000: k = int(r["replicate"]); assert k not in R; R[k] = r
    return R
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; _, phi, c, b00, (f, q) = RC.F[n]
    ck = recs(glob.glob(str(H / "out_formal" / f"{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")))
    other = {"Comb-BOIN12": recs([f], lambda r: r["setting"] == n and q(r)), "CB12-c": recs(glob.glob(str(H / "out_cb12c" / f"{n}__*.csv"))),
             "CB12-3": recs(glob.glob(str(H / "out_cb12_m3" / f"{n}__*.csv")))}
    A = np.array([meas(s, ck[i], "selected") for i in range(1000)])
    for d, R in other.items():
        assert len(R) == 1000 and len(ck) == 1000, (n, d, len(R), len(ck))
        B = np.array([meas(s, R[i], "contour") for i in range(1000)]); D = A - B
        se_p = D.std(0, ddof=1) / math.sqrt(1000); se_u = np.sqrt(A.var(0, ddof=1) / 1000 + B.var(0, ddof=1) / 1000)
        row = dict(setting=n, versus=d, trials=1000)
        for t, k in enumerate(K): row.update({k + "_ckg": round(A[:, t].mean(), 3), k + "_other": round(B[:, t].mean(), 3), "d_" + k: round(D[:, t].mean(), 3), "se_" + k: round(se_p[t], 3), "se_unpaired_" + k: round(se_u[t], 3)})
        rows.append(row)
        print(f"{n:11s} cKG - {d:11s} " + " | ".join(f"{k} {D[:, t].mean():+6.2f} (paired {se_p[t]:.2f}, unpaired {se_u[t]:.2f}){'*' if abs(D[:, t].mean()) > 2 * se_p[t] else ''}" for t, k in enumerate(K)), flush=True)
with open(H / "FORMAL_PAIRED.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
