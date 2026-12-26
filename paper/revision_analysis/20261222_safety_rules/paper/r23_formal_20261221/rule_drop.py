#!/usr/bin/env python3
"""The toxicity rule of the final recommendation, with and without, on the same final data of the trials of Table 2 (5,000 per design and scenario). Source: ../../runs_20261224/final_rule/split_S12.csv and
split_main4.csv (split.py: outcomes rebuilt from the seeds, final posterior refitted, stored recommendations reproduced). With the rule: the stored recommendation. Without it: cKG, the treated pair of largest
posterior mean efficacy; Comb-BOIN12 with continuous efficacy, the treated pair of highest estimated utility. Writes RULE_DROP.csv and RULE_DROP_ALL.csv. usage: python3 -B rule_drop.py"""
import csv, json, os, sys
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R2 = H.parents[1]; Q = R2 / "runs_20261224" / "final_rule"; N16 = R2 / "new_sims_20261216"
ab = {}
for p in (N16 / "osa/SETTINGS_OSA.json", N16 / "cancer_20261217/SETTINGS_CANCER.json", N16 / "review_runs_20261217/SETTINGS_REV.json"):
    for s in json.loads(p.read_text()): ab.setdefault(s["name"], s)
R = [r for f in ("split_S12.csv", "split_main4.csv") for r in csv.DictReader(open(Q / f))]; O = []
for n in ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"):
    s = ab[n]; T = [int(s["target"])]; U = np.flatnonzero(np.array(s["above"], bool)) if isinstance(s["above"][0], (bool, int)) and len(s["above"]) == len(s["h"]) else np.array(s["above"])
    for d, q in (("cKG", "none_mu"), ("CB12-cont", "none_u")):
        x = [r for r in R if r["setting"] == n and r["design"] == ("cKG" if d == "cKG" else "CB12c")]; assert len(x) == 5000 and len({r["replicate"] for r in x}) == 5000
        w, o = np.array([int(r["stored"]) for r in x]), np.array([int(r[q]) for r in x]); row = dict(setting=n, design=d, trials=len(x))
        for k, Z in (("correct", T), ("toxic", U)): a, b = 100. * np.isin(w, Z), 100. * np.isin(o, Z); row |= {f"{k}_with": a.mean(), f"{k}_without": b.mean(), f"{k}_with_minus_without": (a - b).mean(), f"{k}_se": (a - b).std(ddof=1) / len(a) ** .5}
        O.append(row)
with open(H / "RULE_DROP.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in O)
sys.path.insert(0, str(R2 / "design_fix_20261220")); import run_fix as RF; from scipy.special import ndtr
# every published scenario with an acceptable pair, cKG only: the effect of the rule on correct and toxic selection, by what lies above the limit and by the DLT probability of the target(s) (Appendix E)
RA = [r for f in ("split_S12.csv", "split_main4.csv", "split_rest.csv") for r in csv.DictReader(open(Q / f)) if r["design"] == "cKG"]; A = []
for n in sorted({r["setting"] for r in RA}):
    s = RF.SET[n][0]; e, ab_ = np.array(s["e"], float), ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; x = [r for r in RA if r["setting"] == n]
    if ab_.all(): continue
    d = 100. * (np.isin([int(r["none_mu"]) for r in x], np.flatnonzero(ab_)) * 1. - np.isin([int(r["stored"]) for r in x], np.flatnonzero(ab_)))
    p_ = ndtr(np.array(s["h"], float)); T_ = np.flatnonzero(~ab_ & (e >= e[~ab_].max() - 1e-9)); c = 100. * (np.isin([int(r["none_mu"]) for r in x], T_) * 1. - np.isin([int(r["stored"]) for r in x], T_))
    A.append(dict(setting=n, trials=len(x), target_dlt_min=round(100 * float(p_[T_].min()), 1), target_dlt_max=round(100 * float(p_[T_].max()), 1), correct_without_minus_with=round(c.mean(), 4), correct_se=round(c.std(ddof=1) / len(x) ** .5, 4), case="A" if not ab_.any() else "C" if e[ab_].max() >= e[~ab_].max() - 1e-9 else "B", toxic_without_minus_with=round(d.mean(), 4), se=round(d.std(ddof=1) / len(x) ** .5, 4)))
with open(H / "RULE_DROP_ALL.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(A[0]), lineterminator="\n"); w.writeheader(); w.writerows(A)
print(*A, sep="\n")
for r in O: print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else str(v) for k, v in r.items()))
