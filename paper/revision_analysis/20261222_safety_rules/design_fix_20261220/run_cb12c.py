#!/usr/bin/env python3
"""Comb-BOIN12 given the continuous efficacy values (cb12c.py, mode "cont") on the 22 scenarios where it is compared, each with the settings of its
runner of record (response cut-off, target, elimination at the lowest pair, settings file); 1,000 trials each, seeds 0-999 as stored. Writes
out_cb12c/<scenario>.csv. usage: run_cb12c.py test | run_cb12c.py NPROC."""
import csv, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; R2 = H.parent; N16 = R2 / "new_sims_20261216"; sys.path.insert(0, str(H)); sys.path.insert(0, str(R2 / "runs_r23_20261220")); sys.dont_write_bytecode = True
import cb12c as CC   # noqa: E402
OUT = H / "out_cb12c"; REPS, BLK, CEIL = 1000, 100, 2.
def J(p): return {s["name"]: s for s in json.loads(p.read_text())}
def fam():
    import run_r23 as RR
    F = {}; osa = J(N16 / "osa/SETTINGS_OSA.json"); can = J(N16 / "cancer_20261217/SETTINGS_CANCER.json"); rev = J(N16 / "review_runs_20261217/SETTINGS_REV.json"); near = J(R2 / "mainline_20261219/near_limit_20261219/SETTINGS_NEAR.json")
    for n in ("OSA-mild", "OSA-severe"): F[n] = (osa[n], .3, 10., None, (N16 / "comb12/out/cb12.csv", lambda r: float(r["target"]) == .3 and float(r["c"]) == 10.))
    F["CANCER"] = (can["CANCER"], .3, 30., None, (N16 / "cancer_20261217/cb12_cancer.csv", lambda r: True))
    for n in ("CB12-S4", "CB12-S12"): F[n] = (rev[n], rev[n]["phi"], 0., .85, (N16 / "review_runs_20261217/cb12_rev.csv", lambda r: True))
    for n, s in near.items():
        if n not in F: F[n] = (s, s["phi"], 0., .85, (R2 / "mainline_20261219/near_limit_20261219/cb12_near.csv", lambda r: True))
    for n, s in RR.NEW.items(): F[n] = (s, s["phi"], 0., .85, (R2 / "runs_r23_20261220/cb12_r23.csv", lambda r: True))
    return F
F = fam()
def tab(n): s, phi, c, b00, _ = F[n]; return CC.C.tables(phi, b00=b00) if b00 else CC.C.tables(phi)
def block(a):
    n, lo = a; p = OUT / f"{n}__{lo:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); s, phi, c, b00, _ = F[n]; tb = tab(n); R = [CC.trial(s, phi, c, r, tb, "cont") for r in range(lo, lo + BLK)]
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(R[0]), lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp, p); return p.name, time.time() - t0
if __name__ == "__main__":
    import run_fix as RF
    names = [n for n in RF.SET if n in F]; miss = [n for n in RF.SET if n not in F]; print("scenarios", len(names), "missing", miss, flush=True)
    if sys.argv[1] == "test":
        for n in names:
            s, phi, c, b00, (f, q) = F[n]; held = {int(r["replicate"]): r for r in csv.DictReader(open(f)) if r["setting"] == n and q(r)}; tb = tab(n); same = 0; t0 = time.time(); R = list(range(3)) if n not in ("CB12-S9", "OSA-severe", "CB12-S4") else list(range(12))
            for r in R:
                row = CC.trial(s, phi, c, r, tb, "count"); same += all(str(row[k]) == held[r][k] for k in ("alloc", "contour", "rectangle"))
            t1 = time.time(); rc = CC.trial(s, phi, c, 0, tb, "cont"); t2 = time.time()
            print(f"{n:12s} count mode identical to stored {same}/{len(R)} ({(t1 - t0) / len(R):.2f}s/trial) | cont rep 0: alloc {rc['alloc'][:50]} contour {rc['contour']} ({t2 - t1:.2f}s)", flush=True)
        sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); jobs = [(n, lo) for n in names for lo in range(0, REPS, BLK)]; tot = 0.
    print(time.strftime("%F %T"), "cb12 continuous", len(names), "scenarios", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = RF.RS.R.guard(); print(time.strftime("%F %T"), name, f"{sec:.0f}s core-hours {tot:.3f}", g, flush=True)
            if tot > CEIL or g: print("STOP", "ceiling" if tot > CEIL else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
