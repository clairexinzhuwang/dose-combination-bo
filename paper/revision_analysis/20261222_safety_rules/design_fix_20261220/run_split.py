#!/usr/bin/env python3
"""Runs of the design with its three decisions separated (engine_split.py). Same settings, seeds (replicate = seed), sizes (60 participants, read at
20 to 60), cutoffs of record and record format as the runs of record; written to this folder's own out/ (never copied into the folder of record,
whose reader would mix them) and read with the scoring functions of record.
Stage 1 = cKG on the 15 surfaces of the main tables. 'test' only checks the code (identity with
held trials, a few new-rule trials with timing). Guards: ceiling in core-hours, free disk >= 8 GiB, swap <= 3,072 MB.
usage: run_split.py test | run_split.py list STAGE | run_split.py work STAGE NPROC"""
import csv, hashlib, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import engine_split as X   # noqa: E402
R = X.R; S = R.S; OUT = H / "out"; BLK, REPS, TOTAL = 50, 1000, 60
B1 = {"5x5": .5975, "3x3": .5327, "4x4-0.35": .5859, "4x4-0.3": .5676}


def cut(n):                                                                  # cutoff rule of record, unchanged
    s = S[n]; K = int(round(len(s["levels"]) ** .5)); key = f"{K}x{K}" if K != 4 else f"4x4-{s['phi']:g}"; return min(B1[key], s["tau0"])


TD = {n: X.tau_d(S[n]) for n in S}
STAGES = {"1": [(n, "cKG-product") for n in R.BASE + R.CB]}
CEIL = {"1": 8.}
F = ["setting", "rule", "cutoff", "replicate", "alloc", "selected", "sel_fallback", "open_passes", "assigned_by_score", "events", "refits", "entropy", "p_none", "tau_d", "given_up", "given_up_seq", "stopped", "error", "seconds"]


def block(a):
    n, r, b = a; tau = cut(n); p = OUT / f"{n}__{r}__{tau:.4f}__split__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = X.run_trial(S[n], r, tau, rep, total=TOTAL, taud=TD[n], elim=.95); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=r, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, F, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"


if __name__ == "__main__":
    if sys.argv[1] == "test":
        print("tau_d by setting:", sorted(set(TD.values())), {n: TD[n] for n in list(S)[:3]})
        # (a) identity: new bars off -> the engine of record, trial for trial, against the stored B1 records
        import glob
        bad = 0; m = 0
        for n, r, reps in (("J9-esame_tlarge-g1", "cKG-product", (0, 1, 2)), ("CANCER", "cKG-product", (3, 4)), ("CB12-S4", "cEI", (5, 6)), ("OSA-severe", "tMSE", (7,)), ("J9-elarge_tlarge-g0-A", "cKG-product", (8,))):
            rec = {}
            for f in glob.glob(str(R.OUT / f"{n}__{r}__{cut(n):.4f}__0000.csv")):
                for row in csv.DictReader(open(f)): rec[int(row["replicate"])] = row
            for rep in reps:
                t = time.time(); new = X.run_trial(S[n], r, cut(n), rep, total=TOTAL); m += 1
                same = all(new[c] == rec[rep][c] for c in ("alloc", "selected", "sel_fallback", "open_passes", "assigned_by_score")) and str(new["events"]) == rec[rep]["events"]
                bad += not same; print("identity", n, r, rep, "SAME" if same else "DIFFERENT", "%.1fs" % (time.time() - t), flush=True)
        print("identity:", m - bad, "of", m, "trials equal to the stored records", flush=True)
        # (b) the new rule on a few trials: allocation, pairs given up, stop, time
        for n, r, rep in (("CANCER", "cKG-product", 0), ("CB12-S4", "cKG-product", 1), ("J9-elarge_tlarge-g1", "cKG-product", 2), ("OSA-severe", "cEI", 3), ("CB12-S12", "tMSE", 4)):
            t = time.time(); new = X.run_trial(S[n], r, cut(n), rep, total=TOTAL, taud=TD[n], elim=.95); old = X.run_trial(S[n], r, cut(n), rep, total=TOTAL)
            print(f"{n} {r} rep {rep} {time.time() - t:.1f}s (both) | new alloc {new['alloc']} | old alloc {old['alloc']} | new sel {new['selected'].split()[-1]} old sel {old['selected'].split()[-1]} | given up {new['given_up']} stopped {new['stopped']}", flush=True)
    elif sys.argv[1] == "list":
        J = STAGES[sys.argv[2]]; print(*J, sep="\n"); print(len(J), "cells,", len(J) * REPS, "trials, ceiling", CEIL[sys.argv[2]], "core-hours")
    elif sys.argv[1] == "work":
        from multiprocessing import get_context; OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; st = sys.argv[2]
        print(time.strftime("%F %T"), "stage", st, "code", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "engine_split", hashlib.sha256(Path(X.__file__).read_bytes()).hexdigest()[:12],
              "engine_final", hashlib.sha256((R.DOE / "engine_final.py").read_bytes()).hexdigest()[:12], "run_rev", hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest()[:12], flush=True)
        jobs = [(n, r, b) for n, r in STAGES[st] for b in range(0, REPS, BLK)]
        with get_context("spawn").Pool(int(sys.argv[3])) as P:
            for i, (nm, s, w) in enumerate(P.imap(block, jobs)):
                tot += s; print(time.strftime("%F %T"), nm, "%.0fs" % s, w, "core-hours %.3f" % (tot / 3600), flush=True)
                g = R.guard() if i % 10 == 0 else ""
                if tot > CEIL[st] * 3600 or g: P.terminate(); sys.exit(f"stopped: {g or 'ceiling reached'}")
        print(time.strftime("%F %T"), "complete", flush=True)
