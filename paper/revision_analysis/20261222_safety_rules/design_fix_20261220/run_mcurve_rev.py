#!/usr/bin/env python3
"""Speed-up helper for run_mcurve.py: the same blocks, same trial code (run_mcurve.trial), taken in REVERSE order on
extra cores while run_mcurve.py works forward. A block whose file exists is skipped; the helper stops after it meets the forward run (three held blocks in a row).
Temporary files use the suffix .rpart so the two runs never write the same temporary file; seeds are fixed, so a block done by both is identical.
usage: run_mcurve_rev.py NPROC"""
import csv, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import run_mcurve as MCv   # noqa: E402  (main is guarded)
def block(a):
    (n, rule, v), b = a; tau = MCv.RF.SET[n][1]; p = MCv.OUT / f"{n}__{rule}__{tau:.4f}__{v}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + MCv.BLK):
        t = time.time()
        try: row = MCv.trial(n, rule, v, rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = v; row["M"] = round(MCv.NB.NB_M[0], 6); row["seconds"] = round(time.time() - t, 3); rows.append(row)
    if p.exists(): return p.name, time.time() - t0, "done by forward run"
    tmp = p.with_suffix(".rpart")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, MCv.RS.F + ["variant", "M"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"
if __name__ == "__main__":
    from multiprocessing import get_context
    os.nice(8); jobs = [(j, b) for j in MCv.JOBS for b in range(0, MCv.REPS, MCv.BLK)][::-1]; held = 0; tot = 0.
    print(time.strftime("%F %T"), "reverse helper", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec, st in pool.imap(block, jobs):
            tot += sec / 3600; held = held + 1 if st == "held" else 0
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", flush=True)
            if held >= 3: print("met the forward run", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "helper complete", flush=True)
