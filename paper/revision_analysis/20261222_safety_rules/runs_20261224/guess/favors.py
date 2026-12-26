#!/usr/bin/env python3
"""Which pair each guess favors among the acceptable pairs, and how the guess correlates with the true efficacy surface. Reads the scenario
definitions only (no trial). Writes GUESS_FAVORS.csv."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import guess_runs as GR, guess_runs2 as G2
RF = G2.RF; rows = []
for n in GR.MAIN + GR.REST:
    s = RF.SET[n][0]; e = np.asarray(s["e"], float); T = set(s.get("targets") or [s["target"]]); ok = norm.cdf(np.asarray(s["h"], float)) <= s["phi"] + 1e-9
    lev = [tuple(int(v) for v in x) for x in s["levels"]]
    arms = [("GP", e), ("U1", G2.moved(n, 1)), ("D1", G2.moved(n, -1)), ("GM", -e)] + ([("GX", GR.guess(n, "GX"))] if n in GR.OTHER else [])
    for a, g in arms:
        g = np.asarray(g, float); j = int(np.argmax(np.where(ok, g, -np.inf))); jj = int(np.argmax(g))
        rows.append(dict(setting=n, arm=a, favored=j, favored_levels=f"{lev[j][0]+1},{lev[j][1]+1}", is_target=int(j in T), targets=" ".join(str(x) for x in sorted(T)),
                         overall_max=jj, overall_max_above=int(not ok[jj]), corr_truth=round(float(np.corrcoef(g, e)[0, 1]), 2),
                         steps_from_target=min(abs(lev[j][0]-lev[t][0]) + abs(lev[j][1]-lev[t][1]) for t in T)))
with open(HERE / "GUESS_FAVORS.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r["setting"] in GR.MAIN: print(r)
