#!/usr/bin/env python3
"""M curve for Figure 2. cKG-onlineNB-H100, fix85, five main scenarios, seeds 0-999, with
M = default + k x sf for k in -2, -0.5, +0.5, +2 (k = -1, 0, +1 are in out_formal from run_formal.py). Same trial code path as run_formal.py; output
out_formal/ with variants fix85-Mk<k>sd. usage: run_mcurve.py test | NPROC."""
import csv, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import run_formal as RFm   # noqa: E402  (module code only; its main is guarded)
RF, NB, V, RS = RFm.RF, RFm.NB, RFm.V, RFm.RS; OUT = RFm.OUT; BLK, REPS, CEIL = 50, 1000, 8.; CK = RFm.CK
K = {"fix85-Mk-2sd": -2., "fix85-Mk-0.5sd": -.5, "fix85-Mk+0.5sd": .5, "fix85-Mk+2sd": 2., "fix85-Mk+1sd": 1., "fix85-Mk-1sd": -1., "fix85-Mk0sd": 0.}
JOBS = [(n, CK, v) for n in RFm.FIVE for v in ("fix85-Mk-2sd", "fix85-Mk-0.5sd", "fix85-Mk+0.5sd", "fix85-Mk+2sd")]
def trial(n, rule, v, rep):
    s, tau, td = RF.SET[n]; NB.NB_M[0] = RFm.Mdef(s) + K[v] * float(s["sf"])
    return V.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
def block(a):
    (n, rule, v), b = a; tau = RF.SET[n][1]; p = OUT / f"{n}__{rule}__{tau:.4f}__{v}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = trial(n, rule, v, rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = v; row["M"] = round(NB.NB_M[0], 6); row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant", "M"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    if sys.argv[1] == "test":
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        for n, v_old, v_new, rep in (("CANCER", "fix85-Mup1sd", "fix85-Mk+1sd", 3), ("CB12-S4", "fix85-Mdown1sd", "fix85-Mk-1sd", 8), ("OSA-mild", "fix85", "fix85-Mk0sd", 2)):
            tau = RF.SET[n][1]; old = RF.stored(str(OUT / f"{n}__{CK}__{tau:.4f}__{v_old}__*.csv"), rep); a = trial(n, CK, v_new, rep)
            print(n, v_new, rep, "M", round(NB.NB_M[0], 4), "SAME" if old and all(str(a[f]) == str(old[f]) for f in F) else "DIFF/MISSING", flush=True)
        for n in RFm.FIVE:
            s = RF.SET[n][0]; print(n, "M by k:", {k: round(RFm.Mdef(s) + K[k] * float(s["sf"]), 4) for k in ("fix85-Mk-2sd", "fix85-Mk-0.5sd", "fix85-Mk+0.5sd", "fix85-Mk+2sd")})
        print("jobs", len(JOBS), "trials", len(JOBS) * REPS); sys.exit()
    from multiprocessing import get_context
    os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "M curve", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
