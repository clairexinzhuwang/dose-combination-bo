#!/usr/bin/env python3
"""Trial size 20-50 for the trial-size figure, on the final design.
Only cKG needs new trials: its score counts the cohorts left (engine_online.TOTAL), so its path depends on the planned size. cEI, tMSE and
entropy reduction use no trial size, and the random outcomes are drawn as a prefix (rng(rep).standard_normal(2 * total)), so a trial of N
participants is the first N participants of the stored 60-participant trial and its recommendation is the stored interim one ('test'
checks this on real runs). Comb-BOIN12 stores its selections at 20, 30, 40, 50 and 60 participants.
Final design fix85, M default, H = 100, seeds 0-999. Output out_size/. usage: run_size.py test | run_size.py NPROC"""
import csv, glob, os, sys, time
from pathlib import Path
from scipy.special import ndtri
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF; import engine_online_nb as NB; import engine_split_v3 as V   # noqa: E402
OUT = H / "out_size"; BLK, REPS = 50, 1000; Q = float(ndtri(.2)); CK = "cKG-onlineNB-H100"; FIVE = list(RF.FIVE); SIZES = (20, 30, 40, 50)
JOBS = [(n, N) for N in SIZES for n in FIVE]


def Mdef(s): return Q * float(s["sf"]) if s["name"].startswith("CB12-") else 0.0


def trial(n, rule, N, rep):
    s, tau, td = RF.SET[n]; NB.NB_M[0] = Mdef(s); NB.O.TOTAL = N
    try: return V.run_trial(s, rule, tau, rep, total=N, taud=td, elim=.95, **RF.VAR["fix85"])
    finally: NB.O.TOTAL = 60


def block(a):
    (n, N), b = a; p = OUT / f"{n}__{CK}__N{N}__{b:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        try: row = trial(n, CK, N, rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=CK, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["N"] = N; rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r)); tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, keys, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0


def stored(n, rule, rep):
    tau = RF.SET[n][1]
    for f in glob.glob(str(H / "out_formal" / f"{n}__{rule}__{tau:.4f}__fix85__*.csv")):
        for r in csv.DictReader(open(f)):
            if int(r["replicate"]) == rep: return r


if __name__ == "__main__":
    if sys.argv[1] == "test":
        ok = bad = 0
        for n in FIVE:
            s = RF.SET[n][0]; k0 = len(s["start"])
            for rule in ("cEI", "tMSE", "entropy", CK):
                for rep in (1, 7):
                    b = stored(n, rule, rep)
                    for N in (20, 40):
                        a = trial(n, rule, N, rep); i = (N - 2 * k0) // 2
                        same = a["selected"].split()[-1] == b["selected"].split()[i] and a["alloc"].split()[:N // 2] == b["alloc"].split()[:N // 2]
                        if rule == CK: print(f"cKG {n} rep {rep} N {N}: same as stored interim? {same} (expected to differ sometimes)")
                        else: ok += same; bad += not same; print(f"{rule} {n} rep {rep} N {N}: {'SAME' if same else 'DIFF'}") if not same else None
        print("cEI/tMSE/entropy prefix checks:", ok, "same,", bad, "different"); print("jobs", len(JOBS), "blocks", len(JOBS) * REPS // BLK); sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]; tot = 0.; done = 0
    print(time.strftime("%F %T"), "trial-size runs", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec in pool.imap_unordered(block, jobs):
            tot += sec; done += 1
            if done % 20 == 0 or done == len(jobs): print(time.strftime("%F %T"), done, "of", len(jobs), f"core-hours {tot / 3600:.2f}", flush=True)
    print(time.strftime("%F %T"), "done; core-hours", round(tot / 3600, 2), flush=True)
