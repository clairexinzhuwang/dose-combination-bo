#!/usr/bin/env python3
"""Greedy and Thompson sampling on the 17 other Comb-BOIN12 scenarios (out_more_held): the measures of ana_formal.py [4]
(functions copied verbatim), paired differences cKG minus each (cKG, cEI, tMSE, entropy from out_formal; Comb-BOIN12 from FORMAL_APPC.csv,
unpaired), the no-dominance rule and the share treated above the limit against 25% (EWOC feasibility bound). Writes FORMAL_APPC_MORE.csv and
FORMAL_APPC_MORE_DIFF.csv."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
M = ("correct", "best", "toxic", "above", "none"); HELD = [n for n in RF.SET if n not in RF.FIVE]
def load(pat, nmax=1000):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < nmax:
                k = int(r["replicate"]); assert k not in R, (pat, k); R[k] = r
    return R
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key="selected"):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return np.array([100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al), 100. * (sel < 0)])
def X(s, R, key="selected"): return np.array([meas(s, R[i], key) for i in sorted(R)])
def ms(A): return A.mean(0), A.std(0, ddof=1) / math.sqrt(len(A))
def pair(s, A, B):
    ids = sorted(set(A) & set(B)); D = np.array([meas(s, A[i]) - meas(s, B[i]) for i in ids]); m, se = ms(D); return m, se, len(ids)
SRC = {"cKG": ("out_formal", "cKG-onlineNB-H100"), "cEI": ("out_formal", "cEI"), "tMSE": ("out_formal", "tMSE"), "entropy": ("out_formal", "entropy"),
       "greedyM": ("out_more_held", "greedyM"), "thompson": ("out_more_held", "thompson")}
CB = {(r["setting"], r["design"]): r for r in csv.DictReader(open(H / "FORMAL_APPC.csv"))}
AC, DF, viol = [], [], []
for n in HELD:
    s, tau, td = RF.SET[n]; G = {d: load(H / o / f"{n}__{rule}__{tau:.4f}__fix85__*.csv") for d, (o, rule) in SRC.items()}
    assert all(len(v) == 1000 for v in G.values()), (n, {d: len(v) for d, v in G.items()})
    for d in ("greedyM", "thompson"):
        m, se = ms(X(s, G[d])); AC.append(dict(setting=n, design=d, trials=1000, **{k: round(m[t], 4) for t, k in enumerate(M)}, **{f"{k}_se": round(se[t], 4) for t, k in enumerate(M)}))
    line = f"{n:9s}"
    for d in ("greedyM", "thompson", "cEI", "tMSE", "entropy", "Comb-BOIN12"):
        if d == "Comb-BOIN12":
            a, b = CB[(n, "cKG")], CB[(n, d)]; m = np.array([float(a[k]) - float(b[k]) for k in M]); se = np.array([math.hypot(float(a[k + "_se"]), float(b[k + "_se"])) for k in M])
        else:
            m, se, k_ = pair(s, G["cKG"], G[d])
        DF.append(dict(setting=n, versus=d, **{f"d_{k}": round(m[t], 4) for t, k in enumerate(M)}, **{f"se_{k}": round(se[t], 4) for t, k in enumerate(M)}))
        hi = lambda t: m[t] > 2 * se[t]; lo = lambda t: m[t] < -2 * se[t]
        c = 4 if n == "CB12-S9" else 0   # Scenario 9: no acceptable pair; the correct outcome is no recommendation
        a_ok = (not lo(c)) or lo(2) or lo(3)   # other design better on the correct outcome => it selects or exposes more above the limit
        b_ok = (not hi(2)) or hi(c)            # other design selects a pair above the limit less often => it is worse on the correct outcome
        if not (a_ok and b_ok): viol.append((n, d, round(m[c], 1), round(se[c], 1), round(m[2], 1), round(m[3], 1)))
        if d in ("greedyM", "thompson"): line += f" | {d[:6]} corr {m[c]:+5.1f}({se[c]:.1f}) best {m[1]:+5.1f} tox {m[2]:+5.1f}({se[2]:.1f}) above {m[3]:+5.1f}"
    print(line)
for f, rows in (("FORMAL_APPC_MORE.csv", AC), ("FORMAL_APPC_MORE_DIFF.csv", DF)):
    with open(H / f, "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("\nno-dominance violations (setting, design, d_correct, se, d_toxic, d_above):"); [print(" ", v) for v in viol]
print("\nshare above the limit (% of 60) >= 25%:")
for r in AC + [r for r in CB.values()]:
    if float(r["above"]) / 60 * 100 >= 25: print(" ", r["setting"], r["design"], round(float(r["above"]) / 60 * 100, 1))
print("max share above, by design:", {d: max(round(float(r["above"]) / 0.6, 1) for r in AC + list(CB.values()) if r["design"] == d and r["setting"] != "CB12-S9") for d in ("cKG", "greedyM", "cEI", "thompson", "tMSE", "entropy", "Comb-BOIN12")})
print("greedy / thompson by scenario: correct | best | toxic | above")
for r in AC: print(f"  {r['setting']:9s} {r['design']:9s} {r['correct']:6.1f} {r['best']:6.2f} {r['toxic']:6.1f} {r['above']:6.2f} none {r['none']:5.1f}")
