#!/usr/bin/env python3
"""Cohorts-of-two version of run_mj.py (same inputs, seeds and settings; cohort size passed to mj_driver_c.R).
Runs the published design of Mozgunov and Jaki (2019) on the five main scenarios through mj_driver_c.R; the published code is expected at
../mj2019_code_20261221/main-code.R. Writes out_mj2/{scenario}.csv (one row per trial) and FORMAL_MJ2.csv (measures with SEs)."""
import csv, math, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
from run_size import Mdef   # noqa: E402
CODE = H.parent / "mj2019_code_20261221" / "main-code.R"; OUT = H / "out_mj2"; OUT.mkdir(exist_ok=True); INP = H / "out_mj"; NT = 1000
SEED = {"CB12-S12": 911, "CANCER": 912, "CB12-S4": 913, "OSA-severe": 914, "OSA-mild": 915}
rows = []
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; e = np.asarray(s["e"], float); h = np.asarray(s["h"], float); lev = np.array(s["levels"]); sf = float(s["sf"])
    psi = Mdef(s); k = lev.sum(1) - lev.sum(1).min(); fin = INP / f"{n}__input.csv"
    with open(OUT / f"{n}__input_check.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(["a", "b", "tox", "x", "prior_tox", "prior_x"])
        for j in range(len(e)): w.writerow([lev[j, 0], lev[j, 1], repr(float(norm.cdf(h[j]))), repr(float(-(e[j] - psi) / sf)), repr(0.10 + 0.04 * k[j]), repr(-1.0 - 0.025 * k[j])])
    fo = OUT / f"{n}.csv"
    subprocess.run(["Rscript", "--vanilla", str(H / "mj_driver_c.R"), str(CODE), "run", str(fin), str(fo), str(s["phi"]), str(NT), str(SEED[n]), "2"], check=True, stdin=subprocess.DEVNULL)
    T = set(s["targets"]) if s.get("targets") else {s["target"]}; ab = np.array(s["above"], bool)
    P = []
    for r in csv.DictReader(open(fo)):
        sel = int(r["selected"]); cnt = np.array([int(x) for x in r["n"].split()])
        P.append([sel in T, sel >= 0 and bool(ab[sel]), sel < 0, cnt[list(T)].sum(), cnt[ab].sum(), float(r["dlt"]), cnt.sum()])
    P = np.array(P, float); m = P.mean(0); se = P.std(0, ddof=1) / math.sqrt(len(P)); K = ["correct", "toxic", "none", "best", "above", "dlt", "patients"]
    sc = np.array([100, 100, 100, 1, 1, 1, 1.])
    rows.append(dict(setting=n, design="MJ2019-c2", trials=len(P), **dict(zip(K, m * sc)), **{x + "_se": v for x, v in zip(K, se * sc)}))
    print(n, " ".join(f"{x} {v:.1f} ({q:.1f})" for x, v, q in zip(K, m * sc, se * sc)), flush=True)
with open(H / "FORMAL_MJ2.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows({a: (round(float(b), 4) if isinstance(b, (float, np.floating)) else b) for a, b in r.items()} for r in rows)
