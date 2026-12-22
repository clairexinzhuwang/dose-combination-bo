#!/usr/bin/env python3
"""Held-out check of the online cKG score (engine_online_h.py) on the 17 published Comb-BOIN12 scenarios not used to build or judge it (all but
Scenarios 4 and 12): settings and cutoffs of record from ../mainline_20261219/near_limit_20261219/SETTINGS_NEAR.json (14) and
../runs_r23_20261220/SETTINGS_R23.json (Scenarios 9, 14, 15); H = 100 and 1000; replicates 0-199 (seed = replicate); 60 participants; tau_d of the
three-decision rule from each scenario's limit. Output out_heldout/. Ceiling 2 core-hours; guards of record.
usage: run_heldout.py test | run_heldout.py NPROC"""
import csv, glob, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import engine_online_h as OH; import engine_split as X   # noqa: E402
NEAR = H.parent / "mainline_20261219" / "near_limit_20261219"; R23 = H.parent / "runs_r23_20261220"
S = {s["name"]: s for f in (NEAR / "SETTINGS_NEAR.json", R23 / "SETTINGS_R23.json") for s in json.loads(f.read_text())}
SURF = [n for n in S if n not in ("CB12-S4", "CB12-S12")]; HS = [100, 1000]; OUT = H / "out_heldout"; BLK, REPS, CEIL = 25, 200, 2.
TD = {n: X.tau_d(S[n]) for n in SURF}
F = ["setting", "rule", "cutoff", "replicate", "alloc", "selected", "sel_fallback", "open_passes", "assigned_by_score", "events", "refits", "tau_d", "given_up", "given_up_seq", "stopped", "error", "seconds"]
def stored_old(n):                                                            # stored old-rule cKG records of record for scenario n
    pats = [NEAR / "out" / f"{n}__cKG-product__{S[n]['cutoff']:.4f}__[0-9]*.csv", R23 / "out" / f"{n}__cKG-product__{S[n]['cutoff']:.4f}__ess1__*.csv"]
    R = {}
    for p in pats:
        for f in glob.glob(str(p)):
            for r in csv.DictReader(open(f)): R[int(r["replicate"])] = r
    return R
def block(a):
    n, hh, b = a; rule = f"cKG-online-H{hh}"; tau = S[n]["cutoff"]; p = OUT / f"{n}__{rule}__{tau:.4f}__split__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = OH.run_trial(S[n], rule, tau, rep, total=60, taud=TD[n], elim=.95); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, F, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    if sys.argv[1] == "test":                                                 # settings plumbing: old rule through this file's settings reproduces stored trials
        print("scenarios", len(SURF), SURF, "| tau_d", sorted(set(TD.values())), flush=True)
        for n, rep in (("CB12-S1", 0), ("CB12-S9", 1), ("CB12-S14", 2), ("CB12-S17", 3), ("CB12-S5", 4)):
            a = OH.run_trial(S[n], "cKG-product", S[n]["cutoff"], rep, total=60); b = stored_old(n)[rep]
            print("old rule", n, rep, "SAME" if a["alloc"] == b["alloc"] and a["selected"] == b["selected"] else "DIFF", "| stored trials", len(stored_old(n)), flush=True)
        for n in ("CB12-S9", "CB12-S18"):
            t = time.time(); a = OH.run_trial(S[n], "cKG-online-H100", S[n]["cutoff"], 0, total=60, taud=TD[n], elim=.95)
            print("online H100", n, f"{time.time() - t:.1f}s alloc", a["alloc"], "| last pick", a["selected"].split()[-1], "| stopped", a["stopped"], flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(n, hh, b) for hh in HS for n in SURF for b in range(0, REPS, BLK)]
    print(time.strftime("%F %T"), "held-out check", len(SURF), "scenarios", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = X.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
