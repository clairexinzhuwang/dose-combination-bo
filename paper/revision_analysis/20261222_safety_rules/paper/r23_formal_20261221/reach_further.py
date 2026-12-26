#!/usr/bin/env python3
"""Two counts from stored trials (no new simulation; 1 process).
REACH_FURTHER.csv  every scenario with an acceptable pair, trials 0-999: levels between the nearest starting pair and the target, share of trials that treated the target, the same against cKG paired by trial, share recommended among those.
NOADM_ENDS.csv     decisions with no admissible pair (cKG, cEI, tMSE, entropy; scenarios with an acceptable pair): how each run of such decisions ended.
usage: python3 -B reach_further.py."""
import csv, glob, math, os, sys
from collections import Counter
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; B = H.parents[1]; D = B / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF, run_cb12c as RC   # noqa: E402
from scipy.special import ndtr
CK = "cKG-onlineNB-H100"
def rows(*pats):
    T = {}
    for p in pats:
        for f in glob.glob(str(p)):
            for r in csv.DictReader(open(f)):
                k = int(r["replicate"]); assert k not in T, (f, k); assert not r.get("error"), (f, k); T[k] = r
    return T
def rec(n, d):
    tau = f"{RF.SET[n][1]:.4f}"; F = lambda sub, x: D / sub / f"{n}__{x}__{tau}__fix85__*.csv"
    if d == "CB12c": return rows(D / "out_cb12c" / f"{n}__[0-9]*.csv", F("out_rep5k", "CB12-cont"))
    T = rows(F("out_formal", d), F("out_rep5k", d)); 
    return T or None
def rec_any(n, d):   # trials 0-999 wherever they are stored
    tau = f"{RF.SET[n][1]:.4f}"
    if d == "CB12c": return rows(D / "out_cb12c" / f"{n}__[0-9]*.csv")
    for sub in ("out_formal", "out_more", "out_more_held"):
        T = rows(D / sub / f"{n}__{d}__{tau}__fix85__*.csv")
        if T: return T
    raise SystemExit((n, d))
def truth(n):
    s = RF.SET[n][0]; e = np.asarray(s["e"], float); p = ndtr(np.asarray(s["h"], float)); ab = p > float(s["phi"]) + 1e-9
    return e, p, ab, np.flatnonzero(~ab & (e >= e[~ab].max() - 1e-9)) if not ab.all() else None, [tuple(map(float, l)) for l in s["levels"]]
al = lambda r: [int(v) for v in r["alloc"].split() if int(v) >= 0]
se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x)))
def out(name, O):
    with open(H / name, "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
# --- reach
BIN = {}
for n in RC.F:
    f_, q_ = RC.F[n][4]; BIN[n] = {int(r["replicate"]): r for r in csv.DictReader(open(f_)) if r["setting"] == n and q_(r) and int(r["replicate"]) < 1000}
O = []
for n in RF.SET:
    e, p, ab, T, L = truth(n)
    if T is None: continue
    order = sorted({v[0] for v in L}), sorted({v[1] for v in L}); ix = [(order[0].index(a), order[1].index(b)) for a, b in L]
    st = [i for i, v in enumerate(ix) if v == (0, 0)] or [i for i, v in enumerate(ix) if v in ((0, 1), (1, 0))]
    steps = min(sum(abs(np.subtract(ix[t], ix[s_]))) for t in T for s_ in st)
    base = None
    for d in (CK, "cEI", "thompson", "tMSE", "entropy", "CB12c", "CB12b"):
        R = BIN.get(n) if d == "CB12b" else rec_any(n, d)
        if not R: O.append(dict(setting=n, design=d, trials=0, steps=int(steps), dlt_target=round(100 * float(p[T].min()), 2), treated="", se="", d_treated="", se_d="", chosen_if_treated="")); continue
        R = {k: v for k, v in R.items() if k < 1000}; assert len(R) == 1000, (n, d, len(R))
        t_ = np.array([any(j in T for j in al(r)) for r in R.values()], float); c_ = np.array([int((r["contour"] if "contour" in r else r["selected"]).split()[-1]) in T for r in R.values()], float)
        if d == CK: base = {k: t_[i] for i, k in enumerate(R)}
        dif = np.array([t_[i] - base[k] for i, k in enumerate(R)]); assert not (c_ > t_).any(); O.append(dict(setting=n, design=d, trials=1000, steps=int(steps), dlt_target=round(100 * float(p[T].min()), 2), treated=round(100 * t_.mean(), 2), se=round(100 * se(t_), 2), d_treated=round(100 * dif.mean(), 2), se_d=round(100 * se(dif), 3), chosen_if_treated=round(100 * c_.sum() / t_.sum(), 2) if t_.sum() else ""))
out("REACH_FURTHER.csv", O)
# --- decisions with no admissible pair: how a run of them ended
O = []
for n in RF.SET:
    if n == "CB12-S9": continue
    for d in (CK, "cEI", "tMSE", "entropy"):
        c = Counter()
        for r in rec_any(n, d).values():
            if int(r["replicate"]) >= 1000: continue
            a = al(r); g = [int(x) for x in r["assigned_by_score"].split()]; off = len(r["alloc"].split()) - len(g); run = 0
            for i in range(off, len(a)):
                if g[i - off] == 0: run += 1; c["decisions"] += 1
                elif run: c["admissible again"] += 1; run = 0
            if run: c["stopped" if len(a) < 30 else "end of the trial"] += 1
        O.append(dict(setting=n, score=d, decisions=c["decisions"], runs=c["admissible again"] + c["stopped"] + c["end of the trial"], admissible_again=c["admissible again"], stopped=c["stopped"], end_of_trial=c["end of the trial"]))
out("NOADM_ENDS.csv", O)
S = {k: sum(r[k] for r in O) for k in ("decisions", "runs", "admissible_again", "stopped", "end_of_trial")}; print(S, f"{100 * S['admissible_again'] / S['runs']:.1f}% admissible again")
