#!/usr/bin/env python3
"""Reads the runs of run_review2.py.
A taudoff : final design with tau_d switched off, against the final design (fix85) and against one cutoff, paired by seed.
B min6    : final recommendation among pairs given to >= 6 participants, against fix85, paired by seed.
C cb12c   : Comb-BOIN12 in sleep apnea at response thresholds 2.5-15 events per hour, binary count and continuous versions.
Per trial: correct (selects the target), toxic (selects a pair above the limit), none, participants at the target and above the limit,
cohorts at above-limit pairs split into first and return visits. Writes REVIEW2_A.csv, REVIEW2_B.csv, REVIEW2_C.csv and prints them."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R2 = H.parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
OUT, NEWO = H / "out_formal", H / "out_review2"; RV = R2 / "new_sims_20261216/review_runs_20261217/out"; FIVE = list(RF.FIVE)
DES = {"cKG": "cKG-onlineNB-H100", "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy"}


def load(pat):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < 1000: R[int(r["replicate"])] = r
    return R


def per(s, r, key="selected"):
    ab = np.array(s["above"], bool); T = set(s["targets"]) if s.get("targets") else {s["target"]}
    al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    seen = set(); first = ret = 0
    for j in al:
        if ab[j]: first += j not in seen; ret += j in seen
        seen.add(j)
    return np.array([sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al), 2 * first, 2 * ret], float)


K = ["correct", "toxic", "none", "best", "above", "first", "ret"]
SC = np.array([100, 100, 100, 1, 1, 1, 1], float)


def summ(P): return P.mean(0) * SC, P.std(0, ddof=1) / math.sqrt(len(P)) * SC


def pair(P1, P0): D = (P1 - P0); return D.mean(0) * SC, D.std(0, ddof=1) / math.sqrt(len(D)) * SC


def fmt(m, s): return " ".join(f"{k} {a:6.2f} ({b:.2f})" for k, a, b in zip(K, m, s))


def write(name, rows):
    with open(H / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows)


A, B = [], []
for n in FIVE:
    s, tau, td = RF.SET[n]
    for d, rule in DES.items():
        fix = load(OUT / f"{n}__{rule}__{tau:.4f}__fix85__*.csv")
        one = load(OUT / f"{n}__{rule}__{tau:.4f}__old__*.csv") if d in ("cKG", "entropy") else load(RV / f"{n}__{d}__{tau:.4f}__[0-9]*.csv")
        for v, rows in (("taudoff", A), ("min6", B)):
            new = load(NEWO / f"{n}__{rule}__{v}__*.csv")
            if len(new) < 1000: print(f"{n} {d} {v}: only {len(new)} trials"); continue
            ids = sorted(set(new) & set(fix)); P1 = np.array([per(s, new[i]) for i in ids]); PF = np.array([per(s, fix[i]) for i in ids])
            m1, s1 = summ(P1); mf, _ = summ(PF); dm, ds = pair(P1, PF)
            row = dict(setting=n, score=d, variant=v, trials=len(ids), **{k: a for k, a in zip(K, m1)}, **{k + "_se": a for k, a in zip(K, s1)},
                       **{"fix_" + k: a for k, a in zip(K, mf)}, **{"d_" + k: a for k, a in zip(K, dm)}, **{"dse_" + k: a for k, a in zip(K, ds)})
            if v == "taudoff":
                ids0 = sorted(set(new) & set(one)); P0 = np.array([per(s, one[i]) for i in ids0]); Q1 = np.array([per(s, new[i]) for i in ids0]); Q0, _ = summ(P0)
                d0, s0 = pair(Q1, P0); row.update({"one_" + k: a for k, a in zip(K, Q0)}); row.update({"d1_" + k: a for k, a in zip(K, d0)}); row.update({"d1se_" + k: a for k, a in zip(K, s0)})
            rows.append(row)
print("A: tau_d off.  value | fix85 | one cutoff  (paired differences taudoff - fix85, SE)")
for r in A:
    print(f"{r['setting']:10s} {r['score']:8s} correct {r['correct']:5.1f} | {r['fix_correct']:5.1f} | {r['one_correct']:5.1f} (d {r['d_correct']:+.1f}, {r['dse_correct']:.1f}) "
          f"toxic {r['toxic']:5.1f} | {r['fix_toxic']:5.1f} | {r['one_toxic']:5.1f} (d {r['d_toxic']:+.1f}, {r['dse_toxic']:.1f}) "
          f"best {r['best']:5.2f} | {r['fix_best']:5.2f} | {r['one_best']:5.2f} above {r['above']:5.2f} | {r['fix_above']:5.2f} | {r['one_above']:5.2f} "
          f"return {r['ret']:5.2f} | {r['fix_ret']:5.2f} | {r['one_ret']:5.2f}")
print("\nB: at least six at the recommended pair.  value | fix85 (paired difference, SE)")
for r in B:
    print(f"{r['setting']:10s} {r['score']:8s} correct {r['correct']:5.1f} | {r['fix_correct']:5.1f} ({r['d_correct']:+.1f}, {r['dse_correct']:.1f}) "
          f"toxic {r['toxic']:5.1f} | {r['fix_toxic']:5.1f} ({r['d_toxic']:+.1f}, {r['dse_toxic']:.1f}) none {r['none']:5.1f} | {r['fix_none']:5.1f} ({r['d_none']:+.1f}, {r['dse_none']:.1f})")
if A: write("REVIEW2_A.csv", A)
if B: write("REVIEW2_B.csv", B)
C = []
for n in ("OSA-mild", "OSA-severe"):
    s = RF.SET[n][0]
    for m in ("count", "cont"):
        for c in (2.5, 5., 7.5, 10., 12.5, 15.):
            R = load(NEWO / f"{n}__CB12-{m}-c{c}__cb12c__*.csv")
            if len(R) < 1000: print(f"{n} {m} c={c}: only {len(R)}"); continue
            P = np.array([per(s, R[i], "contour") for i in sorted(R)]); mm, ss = summ(P)
            C.append(dict(setting=n, version=m, c=c, trials=len(P), **{k: a for k, a in zip(K, mm)}, **{k + "_se": a for k, a in zip(K, ss)}))
print("\nC: Comb-BOIN12 in sleep apnea by response threshold c (events per hour)")
for r in C:
    print(f"{r['setting']:10s} {r['version']:5s} c {r['c']:4.1f} correct {r['correct']:5.1f} ({r['correct_se']:.1f}) toxic {r['toxic']:5.1f} ({r['toxic_se']:.1f}) "
          f"best {r['best']:5.2f} above {r['above']:5.2f} none {r['none']:4.1f}")
if C: write("REVIEW2_C.csv", C)
