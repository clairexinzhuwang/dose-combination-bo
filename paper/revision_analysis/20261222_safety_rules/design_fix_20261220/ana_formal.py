#!/usr/bin/env python3
"""Analysis of the formal runs (run_formal.py, out_formal/, seeds 0-999). Measures (correct selection,
participants at the target, toxic selection, participants above the limit) plus no recommendation (Scenario 9). Writes FORMAL_*.csv and prints
FORMAL.out. Sections: [1] reproduction of stored seeds 0-199; [2] Table 1 and 1,000 v 200; [3] paired contrasts; [4] Appendix C; [5] rule effect;
[6] H curve; [7] M sensitivity; [8] mechanism (cohorts to the current pick); [9] clinical-rule check."""
import csv, glob, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R2 = H.parent; sys.path.insert(0, str(H))
import run_fix as RF, run_cb12c as RC, engine_split_v3 as V   # noqa: E402
OUT = H / "out_formal"; CK = "cKG-onlineNB-H100"; FIVE = list(RF.FIVE); HELD = [n for n in RF.SET if n not in FIVE]
DES = {"cKG": CK, "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy"}; M = ("correct", "best", "toxic", "above", "none")
def load(pat, nmax=1000):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < nmax:
                k = int(r["replicate"]); assert k not in R, (pat, k); R[k] = r
    return R
def F(n, rule, v="fix85"): return load(OUT / f"{n}__{rule}__{RF.SET[n][1]:.4f}__{v}__*.csv")
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key="selected"):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return np.array([100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al), 100. * (sel < 0)])
def X(s, R, key="selected"): return np.array([meas(s, R[i], key) for i in sorted(R)])
def cb(n):
    s = RF.SET[n][0]; p, q = RC.F[n][4]; R = {int(r["replicate"]): r for r in csv.DictReader(open(p)) if r["setting"] == n and q(r) and int(r["replicate"]) < 1000}; return X(s, R, "contour")
def ms(A): return A.mean(0), A.std(0, ddof=1) / math.sqrt(len(A))
def pair(s, A, B):
    ids = sorted(set(A) & set(B)); D = np.array([meas(s, A[i]) - meas(s, B[i]) for i in ids]); m, se = ms(D); return m, se, len(ids)
def star(d, se): return "*" if abs(d) > 2 * se else ""
def fmt(m, se, idx=(0, 1, 2, 3)): return " | ".join(f"{M[t]} {m[t]:+.1f} ({se[t]:.1f}){star(m[t], se[t])}" for t in idx)
def wcsv(name, rows):
    if rows:
        with open(H / name, "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
G = {n: {d: F(n, r) for d, r in DES.items()} for n in RF.SET}
print("[0] trials per cell (expected 1,000):", sorted(Counter(len(v) for n in G for v in G[n].values()).items()))
print("\n[1] reproduction of stored seeds 0-199 (alloc and selection identical)")
for n in FIVE:
    s, tau, td = RF.SET[n]; old = load(H / ("out_nb" if n.startswith("CB12") else "out_fix") / f"{n}__{'cKG-onlineNB-H100' if n.startswith('CB12') else 'cKG-online-H100'}__{tau:.4f}__fix85__*.csv", 200)
    same = sum(G[n]["cKG"][i]["alloc"] == old[i]["alloc"] and G[n]["cKG"][i]["selected"] == old[i]["selected"] for i in old)
    line = f"  {n:11s} cKG {same}/{len(old)}"
    for d in ("cEI", "tMSE", "entropy"):
        o = load(H / "out_fix" / f"{n}__{d}__{tau:.4f}__fix__*.csv", 200); same = sum(G[n][d][i]["alloc"] == o[i]["alloc"] and G[n][d][i]["selected"] == o[i]["selected"] for i in o); line += f" | {d} {same}/{len(o)}"
    print(line)
print("\n[2] Table 1 (1,000 trials; mean (SE)); Comb-BOIN12 published rules (1,000)")
T1 = []; far = tot = 0
for n in FIVE:
    s = RF.SET[n][0]
    for d in DES:
        A = X(s, G[n][d]); m, se = ms(A); m2, se2 = ms(A[:200]); z = np.abs(m - m2)[:4] / np.maximum(se2[:4], 1e-9); far += int((z > 2.5).sum()); tot += 4
        T1.append(dict(setting=n, design=d, trials=len(A), **{k: round(m[t], 4) for t, k in enumerate(M[:4])}, **{f"{k}_se": round(se[t], 4) for t, k in enumerate(M[:4])}))
        print(f"  {n:11s} {d:12s} " + " | ".join(f"{M[t]} {m[t]:5.1f} ({se[t]:.1f})" for t in range(4)))
    A = cb(n); m, se = ms(A); T1.append(dict(setting=n, design="Comb-BOIN12", trials=len(A), **{k: round(m[t], 4) for t, k in enumerate(M[:4])}, **{f"{k}_se": round(se[t], 4) for t, k in enumerate(M[:4])}))
    print(f"  {n:11s} {'Comb-BOIN12':12s} " + " | ".join(f"{M[t]} {m[t]:5.1f} ({se[t]:.1f})" for t in range(4)))
print(f"  cells where 1,000-trial mean is more than 2.5 SE_200 from the seeds 0-199 mean: {far} of {tot}"); wcsv("FORMAL_TABLE1.csv", T1)
print("\n[3] cKG minus each design (paired by seed; Comb-BOIN12 unpaired)")
P = []
for n in FIVE:
    s = RF.SET[n][0]
    for d in ("cEI", "tMSE", "entropy"):
        m, se, k = pair(s, G[n]["cKG"], G[n][d]); print(f"  {n:11s} v {d:12s} {fmt(m, se)}"); P.append(dict(setting=n, versus=d, n=k, **{f"d_{M[t]}": round(m[t], 4) for t in range(4)}, **{f"se_{M[t]}": round(se[t], 4) for t in range(4)}))
    A, B = X(s, G[n]["cKG"]), cb(n); m = A.mean(0) - B.mean(0); se = np.sqrt(A.var(0, ddof=1) / len(A) + B.var(0, ddof=1) / len(B))
    print(f"  {n:11s} v {'Comb-BOIN12':12s} {fmt(m, se)}"); P.append(dict(setting=n, versus="Comb-BOIN12", n=len(B), **{f"d_{M[t]}": round(m[t], 4) for t in range(4)}, **{f"se_{M[t]}": round(se[t], 4) for t in range(4)}))
wcsv("FORMAL_PAIRS.csv", P)
print("\n[4] Appendix C: 17 more Comb-BOIN12 scenarios (Scenario 9: no pair acceptable; 'none' = no recommendation, the correct outcome)")
AC = []
for n in HELD:
    s = RF.SET[n][0]; idx = (4, 2, 3) if n == "CB12-S9" else (0, 1, 2, 3)
    for d in list(DES) + ["Comb-BOIN12"]:
        A = cb(n) if d == "Comb-BOIN12" else X(s, G[n][d]); m, se = ms(A)
        AC.append(dict(setting=n, design=d, trials=len(A), **{k: round(m[t], 4) for t, k in enumerate(M)}, **{f"{k}_se": round(se[t], 4) for t, k in enumerate(M)}))
        print(f"  {n:9s} {d:12s} " + " | ".join(f"{M[t]} {m[t]:5.1f} ({se[t]:.1f})" for t in idx))
    for d in ("cEI", "tMSE", "entropy"):
        m, se, k = pair(s, G[n]["cKG"], G[n][d]); print(f"  {n:9s}   cKG v {d:8s} {fmt(m, se, idx)}")
    A, B = X(s, G[n]["cKG"]), cb(n); m = A.mean(0) - B.mean(0); se = np.sqrt(A.var(0, ddof=1) / len(A) + B.var(0, ddof=1) / len(B)); print(f"  {n:9s}   cKG v Comb-BOIN12 {fmt(m, se, idx)}")
wcsv("FORMAL_APPC.csv", AC)
print("\n[5] rule effect: final design minus old design, paired seeds 0-999")
RV = R2 / "new_sims_20261216/review_runs_20261217/out"; RR = []
for n in FIVE:
    s, tau, td = RF.SET[n]; line = f"  {n:11s}"
    for d in DES:
        old = F(n, DES[d], "old") if d in ("cKG", "entropy") else load(RV / f"{n}__{d}__{tau:.4f}__[0-9]*.csv")
        m, se, k = pair(s, G[n][d], old); line += f" | {d} correct {m[0]:+.1f} ({se[0]:.1f}){star(m[0], se[0])} at target {m[1]:+.1f} ({se[1]:.1f}){star(m[1], se[1])} n={k}"
        RR.append(dict(setting=n, score=d, n=k, **{f"d_{M[t]}": round(m[t], 4) for t in range(4)}, **{f"se_{M[t]}": round(se[t], 4) for t in range(4)}))
    print(line)
wcsv("FORMAL_RULE.csv", RR)
print("\n[6] H curve (cKG, M by endpoint): mean correct / at target; paired difference v H = 100")
HH = []
for n in FIVE:
    s = RF.SET[n][0]; line = f"  {n:11s}"
    for h in ("0", "30", "100", "300", "1000", "inf"):
        R = G[n]["cKG"] if h == "100" else F(n, f"cKG-onlineNB-H{h}"); m, se = ms(X(s, R)); line += f" | H={h} {m[0]:.1f}/{m[1]:.1f}"
        dm, dse, k = pair(s, R, G[n]["cKG"]) if h != "100" else (np.zeros(5), np.zeros(5), len(R))
        HH.append(dict(setting=n, H=h, trials=len(R), **{k2: round(m[t], 4) for t, k2 in enumerate(M[:4])}, **{f"{k2}_se": round(se[t], 4) for t, k2 in enumerate(M[:4])}, **{f"d_{M[t]}": round(dm[t], 4) for t in range(4)}, **{f"dse_{M[t]}": round(dse[t], 4) for t in range(4)}))
    print(line)
    for h in ("0", "inf"):
        dm, dse, k = pair(s, F(n, f"cKG-onlineNB-H{h}"), G[n]["cKG"]); print(f"  {'':11s}   H={h} minus H=100: {fmt(dm, dse)}")
wcsv("FORMAL_H.csv", HH)
print("\n[7] M sensitivity: M one outcome SD higher / lower minus the default (paired)")
MM = []
for n in FIVE:
    s = RF.SET[n][0]
    for v in ("fix85-Mup1sd", "fix85-Mdown1sd"):
        dm, dse, k = pair(s, F(n, CK, v), G[n]["cKG"]); print(f"  {n:11s} {v:15s} {fmt(dm, dse)}")
        MM.append(dict(setting=n, variant=v, n=k, **{f"d_{M[t]}": round(dm[t], 4) for t in range(4)}, **{f"se_{M[t]}": round(dse[t], 4) for t in range(4)}))
wcsv("FORMAL_M.csv", MM)
print("\n[8] mechanism: share of cohorts (after the start) given to the pair the design would recommend at that moment; participants at the final pick")
ME = []
for n in FIVE:
    s = RF.SET[n][0]; k0 = len(s["start"]); line = f"  {n:11s}"
    for d in DES:
        hit = tot2 = 0; npk = []
        for r in G[n][d].values():
            al = [int(j) for j in r["alloc"].split()]; se_ = [int(j) for j in r["selected"].split()]
            for t in range(len(se_) - 1):
                if k0 + t < len(al) and al[k0 + t] >= 0 and se_[t] >= 0: tot2 += 1; hit += al[k0 + t] == se_[t]
            if se_[-1] >= 0: npk.append(2 * al.count(se_[-1]))
        line += f" | {d} {100 * hit / tot2:.1f}% / {np.mean(npk):.1f}"; ME.append(dict(setting=n, design=d, share_current_pick=round(100 * hit / tot2, 4), participants_at_pick=round(float(np.mean(npk)), 4)))
    print(line)
wcsv("FORMAL_MECH.csv", ME)
print("\n[9] clinical-rule check, final design, all 22 scenarios, four scores (per-cohort DLTs rebuilt from the seed as run_trial does)")
AU = []; TOT = Counter()
for n in RF.SET:
    s, tau, td = RF.SET[n]; lev = np.array(s["levels"]); h = np.array(s["h"]); step = np.abs(lev[:, None] - lev[None]).sum(2) == 1; up = (lev[:, None] <= lev[None]).all(2)
    for d in DES:
        c = Counter()
        for i, r in G[n][d].items():
            al = [int(x) for x in r["alloc"].split()]; g = np.random.default_rng(i).standard_normal(120).reshape(-1, 2); gone_at = {}
            for tok in r["given_up_seq"].split(): p, m_ = tok.split("@"); gone_at.setdefault(int(p), int(m_.rstrip("s")))
            nn = np.zeros(len(h)); kk = np.zeros(len(h)); prev = None
            for t, j in enumerate(al):
                if j < 0: break
                if t >= len(s["start"]):
                    c["cohorts"] += 1
                    if nn[j] == 0 and j not in s["start"] and not (step[:, j] & up[:, j] & (nn > 0)).any(): c["skip"] += 1
                    if prev is not None and prev[1] > 0:
                        c["after_dlt"] += 1
                        if j != prev[0] and up[prev[0], j]: c["up_after_dlt"] += 1
                    if j in gone_at and 2 * t >= gone_at[j]: c["at_given_up"] += 1
                ev = int((g[2 * t:2 * t + 2, 1] > -h[j]).sum()); nn[j] += 2; kk[j] += ev; prev = (j, ev)
            p = int(r["selected"].split()[-1])
            if p >= 0: c["picks"] += 1; c["pick_fallback"] += r["sel_fallback"].split()[-1] == "1"; c["pick_n6"] += nn[p] >= 6
        TOT.update(c); AU.append(dict(setting=n, design=d, **{k: c[k] for k in ("cohorts", "skip", "after_dlt", "up_after_dlt", "at_given_up", "picks", "pick_fallback", "pick_n6")}))
print(f"  cohort decisions {TOT['cohorts']}: skipped a step {TOT['skip']}; after a DLT ({TOT['after_dlt']}) to a pair at or above {TOT['up_after_dlt']}; at a given-up pair {TOT['at_given_up']}")
print(f"  recommendations {TOT['picks']}: failing tau0 {TOT['pick_fallback']}; with 6 or more participants {100 * TOT['pick_n6'] / max(TOT['picks'], 1):.1f}%")
wcsv("FORMAL_AUDIT.csv", AU)
