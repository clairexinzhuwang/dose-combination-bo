#!/usr/bin/env python3
"""Same final rule for both designs, on stored trials (split_S12.csv, split_main4.csv, split_rest.csv; no new trial): correct and toxic selection of each design's own final data under
(a) its own rule, (b) the other design's toxicity rule with its own ranking, (c) no toxicity rule."""
import csv, json, os, sys
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.special import ndtr
Q = Path(__file__).resolve().parent; sys.path.insert(0, str(Q.parents[1] / "design_fix_20261220")); import run_fix as RF   # noqa: E402
R = [r for f in ("split_S12.csv", "split_main4.csv", "split_rest.csv") for r in csv.DictReader(open(Q / f))]
main = ["CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"]; rest = sorted({r["setting"] for r in R} - set(main), key=lambda s: int(s.split("S")[1])); O = []
cols = {"cKG": dict(own="stored", tau="tau_mu", cont="cont_mu", rect="rect_mu", none="none_mu"), "CB12c": dict(own="stored", tau="tau_u", cont="cont_u", rect="rect_u", none="none_u")}
for n in main + rest:
    s = RF.SET[n][0]; e = np.array(s["e"], float); p = ndtr(np.array(s["h"], float)); ab = p > float(s["phi"]) + 1e-9
    if ab.all(): continue
    T = np.flatnonzero(~ab & (e >= e[~ab].max() - 1e-9)); U = np.flatnonzero(ab); D = {}
    for d in cols:
        x = sorted((r for r in R if r["setting"] == n and r["design"] == d), key=lambda r: int(r["replicate"])); D[d] = {k: np.array([int(r[c]) for r in x]) for k, c in cols[d].items()}; D[d]["rep"] = np.array([int(r["replicate"]) for r in x])
        for k in cols[d]:
            w = D[d][k]; O.append(dict(setting=n, design=d, rule=k, trials=len(w), correct=100 * np.isin(w, T).mean(), toxic=100 * np.isin(w, U).mean(), none=100 * (w < 0).mean()))
    assert (D["cKG"]["rep"] == D["CB12c"]["rep"]).all()
    for k in ("own", "tau", "cont", "rect", "none"):
        a, b = D["cKG"][k], D["CB12c"][k]
        for lab, Z in (("correct", T), ("toxic", U)): v = 100. * (np.isin(a, Z) * 1. - np.isin(b, Z)); O[-1 - ["none", "rect", "cont", "tau", "own"].index(k)][f"d_{lab}"] = v.mean(); O[-1 - ["none", "rect", "cont", "tau", "own"].index(k)][f"se_{lab}"] = v.std(ddof=1) / len(v) ** .5
F = ["setting", "design", "rule", "trials", "correct", "toxic", "none", "d_correct", "se_correct", "d_toxic", "se_toxic"]
with open(Q / "cross_rules.csv", "w", newline="") as fh: w = csv.DictWriter(fh, F, lineterminator="\n"); w.writeheader(); w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in O)
print("cKG minus Comb-BOIN12 (continuous) under the same final toxicity rule, each with its own ranking: correct (se) | toxic (se)")
for n in main + rest:
    r = {x["rule"]: x for x in O if x["setting"] == n and x["design"] == "CB12c"}; c = {x["rule"]: x for x in O if x["setting"] == n and x["design"] == "cKG"}
    if not r: continue
    print(f"{n:11s}", *(f"{k}: {c[k]['correct']:.1f} v {r[k]['correct']:.1f} ({r[k]['d_correct']:+.1f}, {r[k]['se_correct']:.1f}); tox {c[k]['toxic']:.1f} v {r[k]['toxic']:.1f} |" for k in ("own", "tau", "cont", "rect", "none")))
