"""FIRST_COHORT_BELOW.csv: how often cKG never treated the target, by whether the first cohort at a pair one level below the target in one drug had a DLT; first 1,000 stored trials of the Comb-BOIN12 scenarios without a pair above the limit and with a target DLT probability of 18% to 25%.
Definition as in early_dlt.py; DLTs of a cohort are rebuilt from the seed of the trial and checked against the stored count. No new simulation. usage: python3 -B first_cohort_below.py"""
import csv, glob, os, sys
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np, run_fix as RF
O = []
for n in ("CB12-S1", "CB12-S2", "CB12-S6", "CB12-S10", "CB12-S11", "CB12-S14", "CB12-S18"):
    s, tau = RF.SET[n][0], RF.SET[n][1]; h = np.asarray(s["h"], float); t0 = int(s["target"]); L = np.array([tuple(l) for l in s["levels"]])
    low = {j for j in range(len(L)) if (L[j] <= L[t0]).all() and (L[t0] - L[j]).sum() == 1}; assert len(low) in (1, 2), low
    T = {int(r["replicate"]): r for f in glob.glob(str(D / f"out_formal/{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")) for r in csv.DictReader(open(f)) if int(r["replicate"]) < 1000}; assert sorted(T) == list(range(1000)); c = {}
    for rep, r in T.items():
        al = [int(v) for v in r["alloc"].split() if int(v) >= 0]; z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2)[:, 1]; ev = [int((z[2 * t:2 * t + 2] > -h[j]).sum()) for t, j in enumerate(al)]; assert sum(int(float(v)) for v in r["events"].split()) == sum(ev), rep
        m = next((t for t, j in enumerate(al) if j in low), None); k = "not treated" if m is None else "dlt" if ev[m] else "none"; a = c.setdefault(k, [0, 0]); a[0] += 1; a[1] += t0 not in al
    for k in ("dlt", "none", "not treated"): a, b = c.get(k, (0, 0)); p = b / a if a else 0.; O.append(dict(setting=n, design="cKG", first_cohort_below=k, trials=a, never_treated=b, pct=f"{100 * p:.4f}", se=f"{100 * (p * (1 - p) / max(a, 1)) ** .5:.4f}"))
with open(H / "FIRST_COHORT_BELOW.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
for r in O: print(*r.values())
