#!/usr/bin/env python3
"""Product-form online cKG H100 with M = probit(0.2) x sf on CB12-S4 and CB12-S12, final design (fix85), seeds 0-199. Output out_nb/.
Ceiling 0.2 core-hours. usage: run_nb.py test | run_nb.py NPROC"""
import csv, os, sys, time
from pathlib import Path
from scipy.special import ndtri
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import run_fix as RF; import engine_online_nb as NB; import engine_split_v3 as V; import run_split as RS; import run_origin as RO   # noqa: E402
OUT = H / "out_nb"; BLK, REPS, CEIL = 25, 200, 0.2; RULE = "cKG-onlineNB-H100"; SC = ("CB12-S4", "CB12-S12"); Q = float(ndtri(.2))
def Mof(s): return Q * float(s["sf"])
def block(a):
    n, b = a; s, tau, td = RF.SET[n]; NB.NB_M[0] = Mof(s); p = OUT / f"{n}__{RULE}__{tau:.4f}__fix85__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = V.run_trial(s, RULE, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"]); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=RULE, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = "fix85"; row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    if sys.argv[1] == "test":
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        for n, rep in (("CB12-S4", 7), ("CB12-S4", 11), ("CB12-S12", 3), ("CB12-S12", 8)):
            s, tau, td = RF.SET[n]
            NB.NB_M[0] = 0.0; a0 = V.run_trial(s, RULE, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
            old = RF.stored(H / "out_fix" / f"{n}__cKG-online-H100__{tau:.4f}__fix85__*.csv", rep)
            NB.NB_M[0] = Mof(s); a = V.run_trial(s, RULE, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
            b = V.run_trial(RO.shifted(s, -Q), "cKG-online-H100", tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
            print(f"{n} rep {rep}: M=0 v stored old {'SAME' if all(str(a0[f]) == str(old[f]) for f in F) else 'DIFF'} | M={Mof(s):.4f} v M=0 on outcomes shifted up {-Q:.4f} SD {'SAME' if all(str(a[f]) == str(b[f]) for f in F) else 'DIFF'} | new alloc {a['alloc'][:40]} pick {a['selected'].split()[-1]}", flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(n, b) for n in SC for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "nb runs", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
