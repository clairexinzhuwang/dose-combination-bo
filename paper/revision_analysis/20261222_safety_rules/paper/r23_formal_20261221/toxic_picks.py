#!/usr/bin/env python3
"""What the recommendations of Table 2 are worth, main scenarios, stored trials only (no new simulation). For every design: toxic selection, the mean true DLT probability of the recommended pairs above the limit, and
the efficacy lost at the recommended acceptable pairs and at all recommended pairs (target minus pair; response-rate points on the grids, units of the outcome elsewhere; ana_more.py's definition), and DLTs per trial;
on all stored trials (5,000; greedy allocation 1,000) and on the first 1,000. Writes TOXIC_PICKS.csv.
usage: python3 -B toxic_picks.py."""
import csv, glob, math, os, sys
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
from scipy.special import ndtr
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_fix as RF, run_cb12c as RC   # noqa: E402
F5 = ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"); CK = "cKG-onlineNB-H100"
SCORES = {"cKG": CK, "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy", "Thompson": "thompson", "greedy": "greedyM"}


def rows(pats, keep=lambda r: True):
    R = {}
    for p in pats:
        for f in sorted(glob.glob(str(D / p))):
            for r in csv.DictReader(open(f)):
                if not r.get("error") and keep(r): assert int(r["replicate"]) not in R, f; R[int(r["replicate"])] = r
    return R


def picks(n, d):
    tau = RF.SET[n][1]; last = lambda R, c: {k: (int(r[c].split()[-1]), sum(int(float(x)) for x in r["events"].split())) for k, r in R.items()}
    if d in SCORES: return last(rows([f"out_formal/{n}__{SCORES[d]}__{tau:.4f}__fix85__*.csv", f"out_rep5k/{n}__{SCORES[d]}__{tau:.4f}__fix85__*.csv", f"out_more/{n}__{SCORES[d]}__{tau:.4f}__fix85__*.csv"]), "selected")
    if d == "CB12 continuous": return last(rows([f"out_cb12c/{n}__[0-9]*.csv", f"out_rep5k/{n}__CB12-cont__*__fix85__*.csv"]), "contour")
    p, q = RC.F[n][4]; a = rows([p], lambda r: r["setting"] == n and q(r)); b = rows([f"out_rep5k/{n}__CB12-count__*__fix85__*.csv"]); assert not set(a) & set(b); a.update(b); return last(a, "contour")


out = []
for n in F5:
    s = RF.SET[n][0]; e, h, phi = np.array(s["e"], float), np.array(s["h"], float), float(s["phi"]); pi = ndtr(h); T = int(s["target"]); ab = pi > phi + 1e-9; e = 100 * ndtr(e) if n.startswith("CB12-") else e
    for d in list(SCORES) + ["CB12 continuous", "CB12 binary"]:
        P = picks(n, d); N0 = len(P); assert sorted(P) == list(range(N0)) and N0 in (1000, 5000), (n, d, N0)
        for N in sorted({1000, N0}):
            v = np.array([P[k][0] for k in range(N)]); y = np.array([P[k][1] for k in range(N)], float); r = v[v >= 0]; t = r[ab[r]]; a = r[~ab[r]]; se = lambda x: x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
            out.append(dict(setting=n, design=d, trials=N, correct=100 * (v == T).mean(), toxic=100 * len(t) / N, none=100 * (v < 0).mean(), n_toxic=len(t), dlt_toxic=100 * pi[t].mean() if len(t) else float("nan"), dlt_toxic_se=100 * se(pi[t]), dlt_toxic_max=100 * pi[t].max() if len(t) else float("nan"),
                            gain_toxic=(e[t] - e[T]).mean() if len(t) else float("nan"), loss_acc=(e[T] - e[a]).mean(), loss_acc_se=se(e[T] - e[a]), loss_all=(e[T] - e[r]).mean(), dlt_all=100 * pi[r].mean(), dlts=y.mean(), dlts_se=se(y), dlt_target=100 * pi[T], e_target=e[T]))
with open(H / "TOXIC_PICKS.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in out)
for r in out: print(f"{r['setting']:11s}{r['design']:16s}N {r['trials']:5d} | correct {r['correct']:5.1f} toxic {r['toxic']:5.1f} | mean DLT prob of toxic picks {r['dlt_toxic']:5.1f} ({r['dlt_toxic_se']:.1f}) max {r['dlt_toxic_max']:5.1f} n {r['n_toxic']:4d} | shortfall acceptable {r['loss_acc']:6.2f} ({r['loss_acc_se']:.2f}) all {r['loss_all']:6.2f} | DLTs {r['dlts']:5.2f} ({r['dlts_se']:.2f})")
