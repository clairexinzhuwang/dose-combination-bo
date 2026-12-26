#!/usr/bin/env python3
"""cKG against Comb-BOIN12 by planned trial size, main scenarios, stored trials only (no new simulation).
cKG: trials planned for N (design_fix_20261220/out_size, N < 60; out_formal, N = 60), 1,000 per scenario. Comb-BOIN12, continuous and binary: the stored 60-participant trials
read at the look at N; none of its rules uses the planned total, so the first N participants are a trial of N. Same replicate = same random outcomes, differences paired.
Question: does the order of the two designs in correct selection hold at every trial size? Writes SIZE_CB12C.csv."""
import csv, glob, math, os, sys
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_fix as RF, run_cb12c as RC   # noqa: E402
F5 = ["CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"]; LOOK = (20, 30, 40, 50, 60); K = ("correct", "toxic", "none", "best", "above"); SC = np.array([100, 100, 100, 1, 1.])


def load(pats, keep=lambda r: True):
    out = {}
    for p in pats:
        for f in sorted(glob.glob(str(p))):
            for r in csv.DictReader(open(f)):
                if not r.get("error") and int(r["replicate"]) < 1000 and keep(r): assert int(r["replicate"]) not in out, f; out[int(r["replicate"])] = r
    return out


def per(s, al, sel):
    ab = np.array(s["above"], bool); T = set(s["targets"]) if s.get("targets") else {s["target"]}; al = [j for j in al if j >= 0]
    return [sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al)]


rows = []
for n in F5:
    s, tau, td = RF.SET[n]; ck = {}
    for N in LOOK:
        R = load([D / "out_size" / f"{n}__cKG-onlineNB-H100__N{N}__*.csv"]) if N < 60 else load([D / "out_formal" / f"{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv"])
        assert len(R) == 1000, (n, N, len(R)); ck[N] = {q: per(s, [int(x) for x in r["alloc"].split()], int(r["selected"].split()[-1])) for q, r in R.items()}
    p, q = RC.F[n][4]; bi = load([p], lambda r: r["setting"] == n and q(r)); co = load([D / "out_cb12c" / f"{n}__*.csv"]); assert len(bi) == len(co) == 1000, (n, len(bi), len(co))
    for lab, R in (("continuous", co), ("binary", bi)):
        for rule in ("contour", "rectangle"):
            if rule not in next(iter(R.values())): print("no column", rule, "for", n, lab); continue
            for i, N in enumerate(LOOK):
                a = np.array([ck[N][r] for r in range(1000)], float); b = np.array([per(s, [int(x) for x in R[r]["alloc"].split()][:N // 2], int(R[r][rule].split()[i])) for r in range(1000)], float); d = (a - b) * SC
                rows.append(dict(setting=n, version=lab, rule=rule, N=N, trials=1000, **{"ckg_" + k: round(float(x), 4) for k, x in zip(K, a.mean(0) * SC)}, **{"cb_" + k: round(float(x), 4) for k, x in zip(K, b.mean(0) * SC)},
                                 **{"d_" + k: round(float(x), 4) for k, x in zip(K, d.mean(0))}, **{"se_" + k: round(float(x), 4) for k, x in zip(K, d.std(0, ddof=1) / math.sqrt(1000))}))
with open(H / "SIZE_CB12C.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
old = {(r["setting"], r["N"]): r for r in csv.DictReader(open(D / "FORMAL_SIZE_DIFF.csv")) if r["other"] == "Comb-BOIN12"}   # the binary contour rows against the stored analysis
for r in rows:
    if r["version"] == "binary" and r["rule"] == "contour": o = old[r["setting"], str(r["N"])]; assert all(abs(r["d_" + k] - float(o["d_" + k])) < 1e-3 for k in ("correct", "toxic", "best", "above")), (r, o)
print("binary, contour: differences equal to FORMAL_SIZE_DIFF.csv, whose SEs for Comb-BOIN12 are unpaired (ana_size.py); here they are paired by replicate")
f1 = lambda x, e: f"{x:+6.1f}({e:.1f}){'*' if abs(x) > 2 * e else ' '}"
for lab in ("continuous", "binary"):
    for rule in ("contour", "rectangle"):
        print("==", lab, rule, ": cKG minus Comb-BOIN12; correct | toxic | at target | above")
        for n in F5:
            for r in rows:
                if (r["setting"], r["version"], r["rule"]) == (n, lab, rule): print(f"  {n:11s} N={r['N']}  {r['ckg_correct']:5.1f} v {r['cb_correct']:5.1f} {f1(r['d_correct'], r['se_correct'])} | {r['ckg_toxic']:5.1f} v {r['cb_toxic']:5.1f} {f1(r['d_toxic'], r['se_toxic'])} | {r['ckg_best']:5.1f} v {r['cb_best']:5.1f} {f1(r['d_best'], r['se_best'])} | {r['ckg_above']:5.1f} v {r['cb_above']:5.1f} {f1(r['d_above'], r['se_above'])}")
