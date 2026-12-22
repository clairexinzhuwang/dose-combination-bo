#!/usr/bin/env python3
"""Zero sensitivity of online cKG. The final design (engine_split_v3, variant fix85,
cKG-online-H100) on the five surfaces, seeds 0-199, with every true mean efficacy shifted by m = +sf or -sf (one outcome SD). The efficacy GP
estimates its own mean level, so this equals moving the zero by -m; only the cKG score can change. Output out_origin/. Ceiling 1.0 core-hour.
usage: run_origin.py test | run_origin.py NPROC"""
import csv, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import run_fix as RF; import engine_split_v3 as V; import run_split as RS   # noqa: E402  (run_fix imports engine_online_h, which sets the online score)
OUT = H / "out_origin"; BLK, REPS, CEIL = 25, 200, 1.0; SHIFTS = {"up1sd": 1.0, "down1sd": -1.0}
def shifted(s, k): t = dict(s); t["e"] = [float(x) + k * float(s["sf"]) for x in s["e"]]; return t
JOBS = [(n, v) for v in SHIFTS for n in RF.FIVE]
def block(a):
    (n, v), b = a; s, tau, td = RF.SET[n]; p = OUT / f"{n}__cKG-online-H100__{tau:.4f}__fix85-{v}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []; ss = shifted(s, SHIFTS[v])
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = V.run_trial(ss, "cKG-online-H100", tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"]); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule="cKG-online-H100", cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = "fix85-" + v; row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    if sys.argv[1] == "test":
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        for n, rep in (("CB12-S12", 3), ("OSA-severe", 5), ("CANCER", 0)):
            s, tau, td = RF.SET[n]; a = V.run_trial(shifted(s, 0.), "cKG-online-H100", tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
            b = RF.stored(H / "out_fix" / f"{n}__cKG-online-H100__{tau:.4f}__fix85__*.csv", rep); dd = [k for k in F if str(a[k]) != str(b[k])]
            print("shift 0, cKG", n, rep, "SAME as out_fix" if not dd else f"DIFF {dd}", flush=True)
        for n, rep in (("CB12-S12", 3), ("OSA-mild", 1)):
            s, tau, td = RF.SET[n]; b = RF.stored(H / "out_fix" / f"{n}__cEI__{tau:.4f}__fix__*.csv", rep)
            for k in (1., -1.):
                a = V.run_trial(shifted(s, k), "cEI", tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix"]); dd = [f for f in F if str(a[f]) != str(b[f])]
                print(f"shift {k:+.0f} SD, cEI (shift-invariant score)", n, rep, "SAME as out_fix" if not dd else f"DIFF {dd}", flush=True)
        for n, rep in (("CB12-S12", 3), ("OSA-severe", 5)):
            s, tau, td = RF.SET[n]
            for k in (1., -1.):
                t = time.time(); a = V.run_trial(shifted(s, k), "cKG-online-H100", tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
                print(f"shift {k:+.0f} SD, cKG {n} rep {rep} {time.time() - t:.1f}s | alloc {a['alloc'][:60]} | pick {a['selected'].split()[-1]}", flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "origin runs", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
