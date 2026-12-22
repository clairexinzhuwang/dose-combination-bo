#!/usr/bin/env python3
"""The two further comparators against cKG at 60 participants: the published design of Mozgunov and Jaki
(FORMAL_MJ.csv, run_mj.py) and Comb-BOIN12 in cohorts of three (out_cb12_m3, run_cb12_m3.py). cKG and Comb-BOIN12 in cohorts of two from
FORMAL_SIZE.csv (N = 60 rows, equal to Table 1). Differences are unpaired (different random outcomes), SE = sqrt(SE1^2 + SE2^2).
Writes FORMAL_OTHER.csv: per scenario and measure, the value of each design with its SE, and each difference from cKG with its SE."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
K = ["correct", "toxic", "none", "best", "above"]; SC = np.array([100, 100, 100, 1, 1.])
SZ = {(r["setting"], r["design"]): r for r in csv.DictReader(open(H / "FORMAL_SIZE.csv")) if r["N"] == "60"}
MJ = {r["setting"]: r for r in csv.DictReader(open(H / "FORMAL_MJ.csv"))}
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; T = set(s["targets"]) if s.get("targets") else {s["target"]}; ab = np.array(s["above"], bool)
    R = [r for f in sorted(glob.glob(str(H / "out_cb12_m3" / f"{n}__*.csv"))) for r in csv.DictReader(open(f))]
    assert len(R) == 1000 and len({r["replicate"] for r in R}) == 1000, (n, len(R))
    P = []
    for r in R:
        al = [int(x) for x in r["alloc"].split()]; sel = int(r["contour"].split()[-1]); m = int(r["m"])
        P.append([sel in T, sel >= 0 and bool(ab[sel]), sel < 0, m * sum(j in T for j in al), m * sum(bool(ab[j]) for j in al)])
    P = np.array(P, float); cm = dict(zip(K, P.mean(0) * SC)); cs = dict(zip(K, P.std(0, ddof=1) / math.sqrt(len(P)) * SC))
    D = {"cKG": ({k: float(SZ[(n, "cKG")][k]) for k in K}, {k: float(SZ[(n, "cKG")][k + "_se"]) for k in K}),
         "CB12": ({k: float(SZ[(n, "Comb-BOIN12")][k]) for k in K}, {k: float(SZ[(n, "Comb-BOIN12")][k + "_se"]) for k in K}),
         "CB12m3": (cm, cs),
         "MJ": ({k: float(MJ[n][k]) for k in K}, {k: float(MJ[n][k + "_se"]) for k in K})}
    for k in K:
        row = dict(setting=n, measure=k)
        for d, (m, q) in D.items(): row[d] = m[k]; row[d + "_se"] = q[k]
        for d in ("CB12", "CB12m3", "MJ"):
            row["ckg_minus_" + d] = D["cKG"][0][k] - D[d][0][k]; row["se_ckg_minus_" + d] = math.hypot(D["cKG"][1][k], D[d][1][k])
        row["m3_minus_m2"] = cm[k] - D["CB12"][0][k]; row["se_m3_minus_m2"] = math.hypot(cs[k], D["CB12"][1][k]); rows.append(row)
with open(H / "FORMAL_OTHER.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()} for r in rows)
for r in rows:
    lv = lambda d, e: "level" if abs(d) <= 2 * e else ("cKG higher" if d > 0 else "cKG lower")
    print(f"{r['setting']:11s} {r['measure']:8s} cKG {r['cKG']:5.1f} | MJ {r['MJ']:5.1f} ({lv(r['ckg_minus_MJ'], r['se_ckg_minus_MJ'])}, d {r['ckg_minus_MJ']:+.1f} se {r['se_ckg_minus_MJ']:.1f})"
          f" | CB12-2 {r['CB12']:5.1f} CB12-3 {r['CB12m3']:5.1f} (3-2 {r['m3_minus_m2']:+.1f} se {r['se_m3_minus_m2']:.1f}; cKG vs 3: {lv(r['ckg_minus_CB12m3'], r['se_ckg_minus_CB12m3'])} d {r['ckg_minus_CB12m3']:+.1f})")
