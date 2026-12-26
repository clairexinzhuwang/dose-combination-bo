#!/usr/bin/env python3
"""cKG with the two drugs swapped, read after 20 to 50 participants on the grid with a 30% limit: the running recommendation of the 2,000 stored swapped trials (drug_order.py keeps only the final one), recomputed by refitting the
models after each cohort to the stored allocation; no new trial. Checks: the same code on the trials as listed gives the stored running recommendation at every look (replicates 0-199), and on the swapped trials the stored
final recommendation (replicates 0-99). Compared with Comb-BOIN12 with continuous efficacy (contour), whose decisions do not depend on the order of the drugs in its article's program. Writes SIZE_SWAPPED.csv.
usage: python3 -B size_swapped.py [processes]."""
import csv, glob, math, os, sys, time
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
from scipy.special import ndtr
H = Path(__file__).resolve().parent; B = H.parents[1]; D = B / "design_fix_20261220"; sys.path.insert(0, str(D)); sys.path.insert(0, str(H))
import run_fix as RF, engine_split_v3 as V   # noqa: E402
from drug_order import exchanged   # noqa: E402
C, E = V.C, V.E; n = "CB12-S12"; s, tau, td = RF.SET[n]; q, P = exchanged(s); INV = {p: i for i, p in enumerate(P)}; T = {int(s["target"])}; AB = ndtr(np.asarray(s["h"], float)) > float(s["phi"]) + 1e-9
def looks(z, al, rep, upto):   # running recommendation of scenario z after each cohort of the stored allocation (one starting pair)
    E.configure(z); e, h, sf = np.asarray(z["e"], float), np.asarray(z["h"], float), float(z["sf"]); lev = np.array(z["levels"]); g = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2); up = (lev[:, None] <= lev[None]).all(2)
    m, k = np.zeros(E.NG), np.zeros(E.NG); X, Y, out = [], [], []; th = ls = None; gone = np.zeros(E.NG, bool)
    for j in al[:upto]:
        if j < 0: out.append(-1); continue
        i = len(Y); X.extend([E.G[j]] * 2); Y.extend(e[j] + sf * g[i:i + 2, 0]); m[j] += 2; k[j] += int((g[i:i + 2, 1] > -h[j]).sum()); ex = m > 0; at = np.flatnonzero(ex)
        eff = C.Eff(np.array(X), np.array(Y), theta0=th); th = eff.theta; tox = C.Tox(at, m[at], k[at], ls0=ls); ls = tox.ls; bad = 1 - tox.pf
        for d in np.flatnonzero(ex & (m >= 3) & (bad >= .95)): gone |= up[d]
        for d in z["start"]:
            if ex[d] and m[d] >= 3 and bad[d] >= .85 and not gone[d]: gone |= up[d]
        live = ex & ~gone; a, f = C.final(eff.mu, tox.pf, tau, live) if live.any() else (-1, 1); out.append(-1 if f == 1 else int(a))
    return out
def job(a):
    kind, lo, hi = a; O = []
    for r in range(lo, hi):
        if kind == "listed": O.append((r, looks(s, L[r][0], r, 30) == L[r][1]))
        elif kind == "final": w = looks(q, [INV[j] if j >= 0 else -1 for j in S[r][0]], r, 30); O.append((r, (P[w[-1]] if w[-1] >= 0 else -1) == S[r][1]))
        else: w = looks(q, [INV[j] if j >= 0 else -1 for j in S[r][0]], r, 25); O.append((r, [P[w[N // 2 - 1]] if w[N // 2 - 1] >= 0 else -1 for N in (20, 30, 40, 50)]))
    return kind, O
S = {int(r["replicate"]): ([int(v) for v in r["alloc"].split()], int(r["selected"])) for f in glob.glob(str(B / "runs_20261224/fairness/out_order" / f"{n}__*.csv")) for r in csv.DictReader(open(f))}
L = {int(r["replicate"]): ([int(v) for v in r["alloc"].split()], [int(v) for v in r["selected"].split()]) for d in ("out_formal", "out_rep5k") for f in glob.glob(str(D / d / f"{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")) for r in csv.DictReader(open(f))}
if __name__ == "__main__":
    from multiprocessing import get_context
    os.nice(10); t0 = time.time(); assert sorted(S) == list(range(2000)); G = [("listed", i, i + 50) for i in range(0, 200, 50)] + [("final", i, i + 50) for i in (0, 50)] + [("swap", i, i + 50) for i in range(0, 2000, 50)]; R = {"listed": {}, "final": {}, "swap": {}}
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for kind, O in pool.imap_unordered(job, G): R[kind].update(dict(O))
    print("listed trials whose looks all agree:", sum(R["listed"].values()), "of", len(R["listed"]), "| swapped trials whose final recommendation agrees:", sum(R["final"].values()), "of", len(R["final"]), f"| {time.time() - t0:.0f}s"); assert all(R["listed"].values()) and all(R["final"].values())
    CB = {int(r["replicate"]): [int(v) for v in r["contour"].split()] for f in glob.glob(str(D / "out_cb12c" / f"{n}__*.csv")) + glob.glob(str(D / "out_rep5k" / f"{n}__CB12-cont__{tau:.4f}__fix85__*.csv")) for r in csv.DictReader(open(f))}; W = []
    for i, N in enumerate((20, 30, 40, 50, 60)):
        for k, Z in (("correct", T), ("toxic", set(np.flatnonzero(AB).tolist()))):
            sw = np.array([100. * ((R["swap"][r][i] if N < 60 else S[r][1]) in Z) for r in range(2000)]); li = np.array([100. * (L[r][1][N // 2 - 1] in Z) for r in range(2000)]); cb = np.array([100. * (CB[r][i] in Z) for r in range(2000)]); e_ = lambda x: x.std(ddof=1) / math.sqrt(2000)
            W.append(dict(setting=n, N=N, measure=k, trials=2000, swapped=round(sw.mean(), 4), listed=round(li.mean(), 4), cb12c=round(cb.mean(), 4), swapped_minus_cb12c=round((sw - cb).mean(), 4), se_swapped=round(e_(sw - cb), 4), listed_minus_cb12c=round((li - cb).mean(), 4), se_listed=round(e_(li - cb), 4)))
    with open(H / "SIZE_SWAPPED.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(W[0]), lineterminator="\n"); w.writeheader(); w.writerows(W)
    for r in W: print(*r.values())
