#!/usr/bin/env python3
"""Table S8, last three blocks, at full precision (FORMAL_REACH.csv keeps two decimals, and rounding those again can move the printed digit). Stored trials only, no new run. Writes REACH_RAW.csv."""
import csv, glob, os, sys
from pathlib import Path
os.environ.setdefault("NUMBA_DISABLE_JIT", "1"); sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; E = H.parents[1] / "design_fix_20261220"; os.chdir(E); sys.path.insert(0, str(E))
import run_fix as RF, numpy as np   # noqa: E402
OLD = {(r["setting"], r["score"]): r for r in csv.DictReader(open(H.parents[1] / "design_fix_20261220" / "FORMAL_REACH.csv"))}; out = []
for n in RF.FIVE:
    s, tau, _ = RF.SET[n]; T = set(s.get("targets", [s["target"]]))
    for rule in ("cKG-onlineNB-H100", "cEI", "thompson", "tMSE", "entropy", "greedyM"):
        R = {int(r["replicate"]): r for d in ("out_formal", "out_more", "out_rep5k") for f in glob.glob(f"{d}/{n}__{rule}__{tau:.4f}__fix85__*.csv") for r in csv.DictReader(open(f)) if not r.get("error")}
        assert len(R) == (1000 if rule == "greedyM" else 5000); n_tr = n_ok = pt = 0
        for r in R.values():
            a = [int(j) for j in r["alloc"].split() if int(j) >= 0]; k = sum(j in T for j in a)
            if k: n_tr += 1; pt += 2 * k; n_ok += int(r["selected"].split()[-1]) in T
        o = dict(setting=n, score=rule, trials=len(R), treated=n_tr, reach=round(100 * n_tr / len(R), 6), choose_if_reached=round(100 * n_ok / n_tr, 6) if n_tr else "nan", at_target_if_reached=round(pt / n_tr, 6) if n_tr else "nan")
        for k in ("reach", "choose_if_reached", "at_target_if_reached"): assert (o[k] == "nan" and OLD[n, rule][k] == "nan") or abs(float(o[k]) - float(OLD[n, rule][k])) <= .0051, (n, rule, k, o[k], OLD[n, rule][k])
        out.append(o)
with open(H / "REACH_RAW.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
D = [(o["setting"], o["score"], k, OLD[o["setting"], o["score"]][k], o[k]) for o in out for k, p in (("reach", 0), ("choose_if_reached", 0), ("at_target_if_reached", 1)) if o[k] != "nan" and f"{float(o[k]):.{p}f}" != f"{float(OLD[o['setting'], o['score']][k]):.{p}f}"]
print("cells whose printed digit changes:", D)
