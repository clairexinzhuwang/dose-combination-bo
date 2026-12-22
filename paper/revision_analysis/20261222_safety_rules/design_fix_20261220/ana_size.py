#!/usr/bin/env python3
"""Trial size 20 to 60 for the five main scenarios and five designs (run_size.py explains the sources).
cKG: out_size (N < 60) and out_formal fix85 (N = 60). cEI, tMSE, entropy reduction: the stored fix85 trials, recommendation after the first
N participants (run_size.py test: identical to a trial of N). Comb-BOIN12: its stored binary-response records, selection at the look at N.
Per design, scenario and N: correct and toxic selection (%), participants at the target and above the limit, no recommendation (%), and the
loss of Willard et al. (computed as (e* - e(S)) / max over acceptable d of (e* - e(d)) for an acceptable S, exp(psi x(S)) for S above the
limit, x = probit distance above the limit in toxicity-outcome SDs, psi = log 2; 1 without a recommendation), each with its Monte Carlo SE.
Writes FORMAL_SIZE.csv. A row at N = 60 must reproduce FORMAL_TABLE1.csv (checked below)."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
OUT, OS = H / "out_formal", H / "out_size"; FIVE = list(RF.FIVE); SIZES = (20, 30, 40, 50, 60); LOOK = (20, 30, 40, 50, 60); PSI = math.log(2)
DES = {"cKG": "cKG-onlineNB-H100", "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy"}


def load(pat):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < 1000: R[int(r["replicate"])] = r
    return R


def per(s, al, sel):
    e = np.asarray(s["e"], float); h = np.asarray(s["h"], float); ab = np.array(s["above"], bool); T = set(s["targets"]) if s.get("targets") else {s["target"]}
    et = max(e[list(T)]); acc = np.flatnonzero(~ab); rngx = max(et - e[acc]); al = [j for j in al if j >= 0]
    if sel < 0: loss = 1.0
    elif ab[sel]: loss = math.exp(PSI * (h[sel] - norm.ppf(float(s["phi"]))))
    else: loss = (et - e[sel]) / rngx if rngx > 0 else 0.0
    return [sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al), loss]


K = ["correct", "toxic", "none", "best", "above", "loss"]; SC = np.array([100, 100, 100, 1, 1, 1], float)
rows = []; KEEP = {}
for n in FIVE:
    s, tau, td = RF.SET[n]; k0 = len(s["start"])
    for d, rule in DES.items():
        full = load(OUT / f"{n}__{rule}__{tau:.4f}__fix85__*.csv")
        for N in SIZES:
            if d == "cKG" and N < 60:
                R = load(OS / f"{n}__{rule}__N{N}__*.csv")
                P = [per(s, [int(x) for x in r["alloc"].split()], int(r["selected"].split()[-1])) for r in (R[q] for q in sorted(R))]
            else:
                R = full; i = (N - 2 * k0) // 2
                P = [per(s, [int(x) for x in r["alloc"].split()][:N // 2], int(r["selected"].split()[i])) for r in (R[q] for q in sorted(R))]
            if len(P) < 1000: print(f"{n} {d} N {N}: {len(P)} trials, skipped"); continue
            P = np.array(P, float); KEEP[(n, d, N)] = (sorted(R), P); m = P.mean(0) * SC; se = P.std(0, ddof=1) / math.sqrt(len(P)) * SC
            rows.append(dict(setting=n, design=d, N=N, trials=len(P), **dict(zip(K, m)), **{k + "_se": v for k, v in zip(K, se)}))
    p, q = RC.F[n][4]; R = {int(r["replicate"]): r for r in csv.DictReader(open(p)) if r["setting"] == n and q(r) and int(r["replicate"]) < 1000}
    for N in SIZES:
        P = np.array([per(s, [int(x) for x in r["alloc"].split()][:N // 2], int(r["contour"].split()[LOOK.index(N)])) for r in R.values()], float)
        KEEP[(n, "Comb-BOIN12", N)] = (list(R), P); m = P.mean(0) * SC; se = P.std(0, ddof=1) / math.sqrt(len(P)) * SC
        rows.append(dict(setting=n, design="Comb-BOIN12", N=N, trials=len(P), **dict(zip(K, m)), **{k + "_se": v for k, v in zip(K, se)}))
T1 = {(r["setting"], r["design"]): r for r in csv.DictReader(open(H / "FORMAL_TABLE1.csv"))}; bad = 0
for r in rows:
    if r["N"] == 60:
        t = T1[(r["setting"], r["design"])]
        for k in ("correct", "toxic", "best", "above"):
            if abs(r[k] - float(t[k])) > 0.051: bad += 1; print("DIFF from Table 1:", r["setting"], r["design"], k, r[k], t[k])
print("N = 60 rows against Table 1:", "all equal" if not bad else f"{bad} differences")
with open(H / "FORMAL_SIZE.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows)
for n in FIVE:
    print(n)
    for d in list(DES) + ["Comb-BOIN12"]:
        V = [r for r in rows if r["setting"] == n and r["design"] == d]
        print(f"  {d:11s} " + " | ".join(f"N{r['N']}: c {r['correct']:4.1f} b {r['best']:4.1f} t {r['toxic']:4.1f} a {r['above']:4.1f} L {r['loss']:.2f}" for r in V))

# cKG minus each design at each N: paired by replicate for the scores (same outcomes for the first N participants), unpaired for Comb-BOIN12.
D2 = []
for n in FIVE:
    for N in SIZES:
        if (n, "cKG", N) not in KEEP: continue
        ic, Pc = KEEP[(n, "cKG", N)]
        for d in ("cEI", "tMSE", "entropy", "Comb-BOIN12"):
            io, Po = KEEP[(n, d, N)]
            if d != "Comb-BOIN12":
                assert ic == io
                Df = (Pc - Po) * SC; dm = Df.mean(0); ds = Df.std(0, ddof=1) / math.sqrt(len(Df))
            else:
                dm = (Pc.mean(0) - Po.mean(0)) * SC; ds = np.sqrt(Pc.var(0, ddof=1) / len(Pc) + Po.var(0, ddof=1) / len(Po)) * SC
            D2.append(dict(setting=n, N=N, other=d, **{"d_" + k: round(float(v), 4) for k, v in zip(K, dm)}, **{"se_" + k: round(float(v), 4) for k, v in zip(K, ds)}))
if D2:
    with open(H / "FORMAL_SIZE_DIFF.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(D2[0]), lineterminator="\n"); w.writeheader(); w.writerows(D2)
    print("wrote FORMAL_SIZE_DIFF.csv,", len(D2), "rows")
