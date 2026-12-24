#!/usr/bin/env python3
"""cKG at other values of H and M against the other scores, from the stored trials (1,000 per cell, paired by trial). FORMAL_H_VS: cKG at each H minus each
score. FORMAL_H_CEI: participants at the target, cKG at H = 300 or 1,000 minus cEI, combining the 5,000 trials with H = 100 and the paired change in the first
1,000. FORMAL_MCURVE_TS: cKG at each M minus Thompson sampling (the other scores: FORMAL_MCURVE_VS, ana_mcurve.py)."""
import csv, glob, math, os, sys
from pathlib import Path
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import run_fix as RF, numpy as np   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H"; vs, cei, ts = [], [], []; NM = {"Thompson": "thompson"}
KV = [(-2., "fix85-Mk-2sd"), (-1., "fix85-Mdown1sd"), (-.5, "fix85-Mk-0.5sd"), (0., "fix85"), (.5, "fix85-Mk+0.5sd"), (1., "fix85-Mup1sd"), (2., "fix85-Mk+2sd")]
ref = {(r["setting"], r["H"]): r for r in csv.DictReader(open("FORMAL_H.csv"))}
for n in RF.FIVE:
    s, tau, _ = RF.SET[n]; T = set(s.get("targets", [s["target"]])); ab = np.array(s["above"], bool)
    def meas(d, version="fix85", N=1000):
        R = {int(r["replicate"]): r for q in ("out_formal", "out_more", "out_rep5k") for f in glob.glob(f"{q}/{n}__{d}__{tau:.4f}__{version}__*.csv") for r in csv.DictReader(open(f)) if not r.get("error")}
        out = []
        for i in range(N):
            al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; x = int(R[i]["selected"].split()[-1])
            out.append([100. * (x in T), 2. * sum(j in T for j in al), 100. * (x >= 0 and bool(ab[x])), 2. * sum(bool(ab[j]) for j in al)])
        return np.array(out)
    O = {d: meas(NM.get(d, d)) for d in ("cEI", "Thompson", "tMSE", "entropy")}; A5, B5 = meas(CK + "100", N=5000)[:, 1], meas("cEI", N=5000)[:, 1]; D5 = A5 - B5
    for h in ("0", "30", "100", "300", "1000", "inf"):
        A = meas(CK + h); assert all(abs(A[:, t].mean() - float(ref[n, h][k])) < 1e-3 for t, k in enumerate(K)), (n, h)
        for d, Q in O.items():
            D = A - Q; m = D.mean(0); se = D.std(0, ddof=1) / math.sqrt(1000)
            vs.append(dict(setting=n, H=h, versus=d, above_share=round(A[:, 3].mean() / .6, 2), **{f"d_{k}": round(m[t], 3) for t, k in enumerate(K)}, **{f"se_{k}": round(se[t], 3) for t, k in enumerate(K)}))
        if h in ("300", "1000"):
            Z = A[:, 1] - A5[:1000]; se = math.sqrt(D5.var(ddof=1) / 5000 + Z.var(ddof=1) / 1000 + 2 * np.cov(D5[:1000], Z)[0, 1] / 5000)
            cei.append(dict(setting=n, H=h, d_best=round(D5.mean() + Z.mean(), 3), se_best=round(se, 3)))
    for k, v in KV:
        d = meas(CK + "100", v)[:, 0] - O["Thompson"][:, 0]; ts.append(dict(setting=n, comparator="thompson", k=k, d_correct=round(d.mean(), 4), se_correct=round(d.std(ddof=1) / math.sqrt(1000), 4)))
for nm, o in (("H_VS", vs), ("H_CEI", cei), ("MCURVE_TS", ts)):
    with open(f"FORMAL_{nm}.csv", "w", newline="") as f: w = csv.DictWriter(f, list(o[0]), lineterminator="\n"); w.writeheader(); w.writerows(o)
    print("wrote", nm, len(o))
