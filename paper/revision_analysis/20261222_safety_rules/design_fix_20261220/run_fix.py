#!/usr/bin/env python3
"""Runs of the final safety rules (engine_split_v3): variant 'fix' = coherence for every pair above a DLT (fallback included) + recommendation only past tau0;
variant 'fix85' = 'fix' + start pair given up at 0.85 (Comb-BOIN12's start cutoff). Online cKG H=100 on the 22 scenarios with Comb-BOIN12 records (five
surfaces + 17 held-out), both variants; cEI, tMSE, entropy on the five surfaces, variant 'fix'. Seeds 0-199, 60 participants, cutoffs and tau_d of
record. Output out_fix/. Ceiling 2.5 core-hours; guards of record.
usage: run_fix.py test | run_fix.py NPROC"""
import csv, glob, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import engine_online_h as OH; import engine_split_v3 as V; import run_split as RS; import run_heldout as RH   # noqa: E402  (OH sets the online score)
OUT = H / "out_fix"; BLK, REPS, CEIL = 25, 200, 2.5; FIVE = ["CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"]
SET = {n: (RS.S[n], RS.cut(n), RS.TD[n]) for n in FIVE}; SET.update({n: (RH.S[n], RH.S[n]["cutoff"], RH.TD[n]) for n in RH.SURF})
VAR = {"fix": dict(coh_all=True, rec_tau0=True), "fix85": dict(coh_all=True, rec_tau0=True, elim_start=.85)}
JOBS = [(n, "cKG-online-H100", v) for v in ("fix", "fix85") for n in SET] + [(n, r, "fix") for r in ("cEI", "tMSE", "entropy") for n in FIVE]
def block(a):
    (n, rule, v), b = a; s, tau, td = SET[n]; p = OUT / f"{n}__{rule}__{tau:.4f}__{v}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = V.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95, **VAR[v]); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = v; row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
def stored(pat, rep):
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if int(r["replicate"]) == rep: return r
if __name__ == "__main__":
    if sys.argv[1] == "test":
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        for n, rep, rule, pat in (("CB12-S12", 3, "cKG-online-H100", H / "out_online_h" / "CB12-S12__cKG-online-H100__*__split__*.csv"),
                                  ("OSA-severe", 5, "cKG-online-H100", H / "out_online_h" / "OSA-severe__cKG-online-H100__*__split__*.csv"),
                                  ("CB12-S9", 1, "cKG-online-H100", H / "out_heldout" / "CB12-S9__cKG-online-H100__*__split__*.csv"),
                                  ("CB12-S7", 2, "cKG-online-H100", H / "out_heldout" / "CB12-S7__cKG-online-H100__*__split__*.csv"),
                                  ("CANCER", 4, "entropy", H / "out_scores_split" / "CANCER__entropy__*__split__*.csv")):
            s, tau, td = SET[n]; a = V.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95); b = stored(pat, rep)
            dd = [k for k in F if str(a[k]) != str(b[k])]; print("switches off", n, rule, rep, "SAME as stored" if not dd else f"DIFF {dd}", flush=True)
        for n, rep in (("CB12-S9", 1), ("CB12-S9", 7), ("CB12-S4", 0), ("CB12-S3", 11)):
            s, tau, td = SET[n]
            for v in VAR:
                t = time.time(); a = V.run_trial(s, "cKG-online-H100", tau, rep, total=60, taud=td, elim=.95, **VAR[v])
                print(f"{v:5s} {n} rep {rep} {time.time() - t:.1f}s | last pick {a['selected'].split()[-1]} fallback {a['sel_fallback'].split()[-1]} | stopped {a['stopped']} | given up {a['given_up_seq'][:40]}", flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "fix runs", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
