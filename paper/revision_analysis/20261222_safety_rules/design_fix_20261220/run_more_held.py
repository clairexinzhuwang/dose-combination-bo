#!/usr/bin/env python3
"""Greedy and Thompson sampling on the 17 other Comb-BOIN12 scenarios, same code as run_more.py: the block layout, rules of record and output fields of
run_formal.py; output out_more_held/. usage: run_more_held.py test | NPROC."""
import csv, os, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, engine_more as EM, engine_split_v3 as V, run_split as RS   # noqa: E402
from run_formal import Mdef   # noqa: E402
OUT = H / "out_more_held"; BLK, REPS = 50, 1000; FIVE = [n for n in RF.SET if n not in RF.FIVE]; JOBS = [(n, r) for n in FIVE for r in ("greedyM", "thompson")]
def trial(n, rule, rep):
    s, tau, td = RF.SET[n]; EM.NB.NB_M[0] = Mdef(s); EM.TS_RNG[0] = np.random.default_rng([20261221, rep])
    return V.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
def block(a):
    (n, rule), b = a; tau = RF.SET[n][1]; p = OUT / f"{n}__{rule}__{tau:.4f}__fix85__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = trial(n, rule, rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = "fix85"; row["M"] = round(EM.NB.NB_M[0], 6); row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant", "M"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    if sys.argv[1] == "test":
        for n in FIVE:
            for rule in ("greedyM", "thompson"):
                for rep in range(3):
                    t = time.time(); r = trial(n, rule, rep); print(f"{n:10s} {rule:9s} rep {rep}: alloc {r['alloc'][:60]} | sel {r['selected'].split()[-1]} ({time.time() - t:.1f}s)", flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "runs", len(JOBS), "blocks", len(jobs), flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap(block, jobs):
            tot += sec; print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot / 3600:.3f}", flush=True)
    print(time.strftime("%F %T"), "complete", flush=True)
