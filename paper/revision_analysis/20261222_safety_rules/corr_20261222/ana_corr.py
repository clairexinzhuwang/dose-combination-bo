#!/usr/bin/env python3
"""Analysis of run_corr.py. Measures as ana_rep5k_coh3.meas: correct and toxic selection (% of
trials), participants at the target and above the limit. cKG at latent correlation rho against the stored trials at rho = 0 of the same replicate
(same efficacy deviations; latent DLT variable shared through the transformation), so differences are paired by trial. The rho = 0 means must equal
the values of FORMAL_REP5K.csv (first 1,000 trials) or the script stops. Writes FORMAL_CORR.csv.
usage: ana_corr.py RHO[,RHO...]   (e.g. -0.8,0.8)"""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; DF = H.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H100"; N = 1000; RHOS = [float(x) for x in sys.argv[1].split(",")]


def meas(s, r):
    T = s.get("targets"); T = set(T if T is not None else [s["target"]]); ab = np.array(s["above"], bool)
    al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r["selected"].split()[-1])
    return [100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al)]


def recs(pat):
    R = {}
    for p in sorted(glob.glob(str(pat))):
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if k < N: assert not r.get("error"), (p, r.get("error")); assert k not in R, (p, k); R[k] = r
    assert sorted(R) == list(range(N)), (str(pat), len(R)); return R


ref = {r["setting"]: r for r in csv.DictReader(open(DF / "FORMAL_REP5K.csv")) if r["versus"] == "cEI"}
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"
    Z = recs(DF / "out_formal" / f"{n}__{CK}__{t}__fix85__*.csv"); M0 = np.array([meas(s, Z[i]) for i in range(N)])
    for j, k in enumerate(K): assert abs(M0[:, j].mean() - float(ref[n][f"ckg_{k}_1k"])) < 1e-6, (n, k, M0[:, j].mean(), ref[n][f"ckg_{k}_1k"])
    M = {}
    for rho in RHOS:
        R = recs(H / "out_corr" / f"{n}__{CK}__{t}__fix85-rho{rho:+.1f}__*.csv"); M[rho] = np.array([meas(s, R[i]) for i in range(N)])
        ev0 = np.mean([int(Z[i]["events"]) for i in range(N)]); ev = np.mean([int(R[i]["events"]) for i in range(N)])
        same = np.mean([R[i]["alloc"] == Z[i]["alloc"] for i in range(N)])
        for j, k in enumerate(K):
            D = M[rho][:, j] - M0[:, j]
            rows.append(dict(setting=n, measure=k, rho=rho, at_rho0=round(M0[:, j].mean(), 4), se_rho0=round(M0[:, j].std(ddof=1) / math.sqrt(N), 4), at_rho=round(M[rho][:, j].mean(), 4),
                             se_rho=round(M[rho][:, j].std(ddof=1) / math.sqrt(N), 4), diff=round(D.mean(), 4), se_diff=round(D.std(ddof=1) / math.sqrt(N), 4),
                             beyond_2se=int(abs(D.mean()) > 2 * D.std(ddof=1) / math.sqrt(N)), dlts_rho0=round(ev0, 3), dlts_rho=round(ev, 3), same_path_pct=round(100 * same, 1), trials=N))
    if len(RHOS) >= 2:
        lo, hi = min(RHOS), max(RHOS)
        for j, k in enumerate(K):
            D = M[hi][:, j] - M[lo][:, j]
            rows.append(dict(setting=n, measure=k, rho=f"{hi:+.1f} minus {lo:+.1f}", at_rho0="", se_rho0="", at_rho="", se_rho="", diff=round(D.mean(), 4), se_diff=round(D.std(ddof=1) / math.sqrt(N), 4),
                             beyond_2se=int(abs(D.mean()) > 2 * D.std(ddof=1) / math.sqrt(N)), dlts_rho0="", dlts_rho="", same_path_pct="", trials=N))
with open(H / "FORMAL_CORR.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("rho = 0 means equal FORMAL_REP5K.csv (first 1,000 trials) on all five surfaces and four measures")
for n in RF.FIVE:
    print(n)
    for k in K:
        a = [r for r in rows if r["setting"] == n and r["measure"] == k]
        print(f"  {k:8s} rho0 {a[0]['at_rho0']:7.2f} | " + " | ".join(f"rho {r['rho']}: {'' if r['at_rho'] == '' else format(r['at_rho'], '6.2f')} d {r['diff']:+6.2f} (se {r['se_diff']:.2f}){'*' if r['beyond_2se'] else ' '}" for r in a))
    print("  DLTs per trial:", {r["rho"]: r["dlts_rho"] for r in rows if r["setting"] == n and r["measure"] == "correct" and r["dlts_rho"] != ""}, "rho0", [r["dlts_rho0"] for r in rows if r["setting"] == n and r["measure"] == "correct"][0],
          "| identical allocation path (%):", {r["rho"]: r["same_path_pct"] for r in rows if r["setting"] == n and r["measure"] == "correct" and r["same_path_pct"] != ""})
