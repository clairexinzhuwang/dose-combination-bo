#!/usr/bin/env python3
"""Formal runs for the paper. Seeds 0-999, 60
participants, cutoffs and tau_d of record, final design fix85 for every score; cKG = product-form online cKG with M by endpoint (engine_online_nb):
M = 0 on OSA-mild, OSA-severe, CANCER; M = probit(0.2) x sf on the Comb-BOIN12 scenarios. Blocks: A5/A17 four scores; B H curve; C M +- 1 SD;
D old design (engine of record, all switches off) for entropy and cKG. Output out_formal/. Ceiling 35 core-hours. usage: run_formal.py test | NPROC"""
import csv, os, sys, time
from pathlib import Path
from scipy.special import ndtri
H = Path(__file__).resolve().parent; R2 = H.parent; sys.path.insert(0, str(H))
import run_fix as RF; import engine_online_nb as NB; import engine_split_v3 as V; import run_split as RS   # noqa: E402
OUT = H / "out_formal"; BLK, REPS, CEIL = 50, 1000, 35.; Q = float(ndtri(.2)); CK = "cKG-onlineNB-H100"
FIVE = list(RF.FIVE); HELD = [n for n in RF.SET if n not in FIVE]
def Mdef(s): return Q * float(s["sf"]) if s["name"].startswith("CB12-") else 0.0
JOBS = ([(n, r, "fix85") for n in FIVE for r in (CK, "cEI", "tMSE", "entropy")] + [(n, r, "old") for n in FIVE for r in (CK, "entropy")]
        + [(n, f"cKG-onlineNB-H{h}", "fix85") for n in FIVE for h in ("0", "30", "300", "1000", "inf")]
        + [(n, CK, v) for n in FIVE for v in ("fix85-Mup1sd", "fix85-Mdown1sd")] + [(n, r, "fix85") for n in HELD for r in (CK, "cEI", "tMSE", "entropy")])
def trial(n, rule, v, rep):
    s, tau, td = RF.SET[n]; NB.NB_M[0] = Mdef(s) + {"fix85-Mup1sd": 1., "fix85-Mdown1sd": -1.}.get(v, 0.) * float(s["sf"])
    if v == "old": return V.run_trial(s, rule, tau, rep, total=60)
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
        def cmp(a, b):
            if b is None: return "MISSING"
            G = [f for f in F if f in b]; d = [f for f in G if str(a[f]) != str(b[f])]; return ("SAME" if not d else "DIFF " + str(d)) + f" on {G}"
        RV = R2 / "new_sims_20261216/review_runs_20261217/out"
        checks = [("CANCER", CK, "fix85", 0, H / "out_fix" / "CANCER__cKG-online-H100__{t}__fix85__*.csv"),
                  ("OSA-mild", CK, "fix85", 5, H / "out_fix" / "OSA-mild__cKG-online-H100__{t}__fix85__*.csv"),
                  ("CB12-S4", CK, "fix85", 7, H / "out_nb" / "CB12-S4__cKG-onlineNB-H100__{t}__fix85__*.csv"),
                  ("CB12-S12", "cEI", "fix85", 3, H / "out_fix" / "CB12-S12__cEI__{t}__fix__*.csv"),
                  ("OSA-severe", "entropy", "fix85", 4, H / "out_fix" / "OSA-severe__entropy__{t}__fix__*.csv"),
                  ("CANCER", CK, "fix85-Mdown1sd", 0, H / "out_origin" / "CANCER__cKG-online-H100__{t}__fix85-up1sd__*.csv"),
                  ("CB12-S12", "cEI", "old", 3, RV / "CB12-S12__cEI__{t}__[0-9]*.csv"),
                  ("CANCER", "tMSE", "old", 4, RV / "CANCER__tMSE__{t}__[0-9]*.csv"),
                  ("OSA-severe", "cEI", "old", 8, RV / "OSA-severe__cEI__{t}__[0-9]*.csv")]
        for n, rule, v, rep, pat in checks:
            tau = RF.SET[n][1]; t = time.time(); a = trial(n, rule, v, rep); sec = time.time() - t
            print(f"{n:10s} {rule:18s} {v:15s} rep {rep}: {cmp(a, RF.stored(str(pat).replace('{t}', f'{tau:.4f}'), rep))} ({sec:.1f}s)", flush=True)
        for n, rep in (("CB12-S12", 3), ("OSA-severe", 5)):
            a = trial(n, "cKG-onlineNB-Hinf", "fix85", rep); b = trial(n, "cKG-onlineNB-H1e12", "fix85", rep)
            print(f"{n:10s} H=inf v H=1e12 rep {rep}: {cmp(a, b)} | M = {NB.NB_M[0]:.4f}", flush=True)
        print("jobs", len(JOBS), "trials", len(JOBS) * REPS, "| held-out", len(HELD), HELD); sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "formal runs", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
