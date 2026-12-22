#!/usr/bin/env python3
"""Additional runs A, B and C. Engines imported unchanged.
  A 'taudoff' : the final design (fix85) with taud=None, so a treated pair needs P >= tau0 like an untried one; four scores x five scenarios.
  B 'min6'    : the final design, final recommendation only among pairs given to >= 6 participants (engine_split_v3 run_trial with one line
                changed at import, the final look only; MIN_N = 0 reproduces fix85 exactly, checked in 'test'); four scores x five scenarios.
  C 'cb12c'   : Comb-BOIN12 (cb12c.trial, binary 'count' and continuous 'cont') in OSA-mild and OSA-severe at response thresholds
                c = 2.5, 5, 7.5, 10, 12.5, 15 events per hour.
Seeds 0-999. Output out_review2/. usage: run_review2.py test | run_review2.py NPROC"""
import csv, os, sys, time, types
from pathlib import Path
from scipy.special import ndtri
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF; import engine_online_nb as NB; import engine_split_v3 as V; import run_split as RS   # noqa: E402
OUT = H / "out_review2"; BLK, REPS = 50, 1000; Q = float(ndtri(.2)); CK = "cKG-onlineNB-H100"; FIVE = list(RF.FIVE)
SRC = (H / "engine_split_v3.py").read_text()
A_ = "        a, f = C.final(eff.mu, tox.pf, tau, live) if live.any() else (-1, 1)\n"
B_ = "        fl = live & (n >= MIN_N[0]) if len(Y) >= total else live\n        a, f = C.final(eff.mu, tox.pf, tau, fl) if fl.any() else (-1, 1)\n"
assert SRC.count(A_) == 1
M6 = types.ModuleType("engine_min6"); M6.__file__ = str(H / "engine_split_v3.py"); M6.__dict__["MIN_N"] = [6]
exec(compile(SRC.replace(A_, B_), "engine_min6", "exec"), M6.__dict__)
CS = (2.5, 5., 7.5, 10., 12.5, 15.)
JOBS = [(n, r, v) for v in ("taudoff", "min6") for n in FIVE for r in (CK, "cEI", "tMSE", "entropy")] + \
       [(n, f"CB12-{m}-c{c}", "cb12c") for n in ("OSA-mild", "OSA-severe") for m in ("count", "cont") for c in CS]


def Mdef(s): return Q * float(s["sf"]) if s["name"].startswith("CB12-") else 0.0


def trial(n, rule, v, rep):
    s, tau, td = RF.SET[n]
    if v == "cb12c":
        import run_cb12c as RC
        _, m, c = rule.split("-"); return RC.CC.trial(RC.F[n][0], .3, float(c[1:]), rep, RC.tab(n), m)
    NB.NB_M[0] = Mdef(s)
    if v == "taudoff": return V.run_trial(s, rule, tau, rep, total=60, taud=None, elim=.95, **RF.VAR["fix85"])
    if v == "min6": return M6.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
    raise ValueError(v)


def block(a):
    (n, rule, v), b = a; p = OUT / f"{n}__{rule}__{v}__{b:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        try: row = trial(n, rule, v, rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=rule, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = v; row["rule"] = rule; rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r)); tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, keys, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0


if __name__ == "__main__":
    if sys.argv[1] == "test":
        import glob
        def stored(n, rule, rep):
            tau = RF.SET[n][1]
            for f in glob.glob(str(H / "out_formal" / f"{n}__{rule}__{tau:.4f}__fix85__*.csv")):
                for r in csv.DictReader(open(f)):
                    if int(r["replicate"]) == rep: return r
        F = ["alloc", "selected", "events", "given_up"]
        for n, rule, rep in (("CANCER", CK, 3), ("OSA-mild", "tMSE", 5), ("CB12-S4", "entropy", 7), ("CB12-S12", "cEI", 2)):
            s, tau, td = RF.SET[n]; NB.NB_M[0] = Mdef(s); M6.MIN_N[0] = 0; t = time.time()
            a = M6.run_trial(s, rule, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"]); b = stored(n, rule, rep); M6.MIN_N[0] = 6
            print(f"MIN_N=0 v stored fix85 {n} {rule} rep {rep}: {'SAME' if all(str(a[k]) == str(b[k]) for k in F) else 'DIFF ' + str([k for k in F if str(a[k]) != str(b[k])])} ({time.time() - t:.1f}s)", flush=True)
            c = trial(n, rule, "min6", rep); d = trial(n, rule, "taudoff", rep)
            print(f"   min6 alloc same as fix85: {c['alloc'] == b['alloc']}; final pick fix85 {b['selected'].split()[-1]} min6 {c['selected'].split()[-1]} | taudoff final {d['selected'].split()[-1]}", flush=True)
        import run_cb12c as RC
        for n in ("OSA-mild", "OSA-severe"):
            p, q = RC.F[n][4]; held = {int(r["replicate"]): r for r in csv.DictReader(open(p)) if r["setting"] == n and q(r)}
            t = time.time(); r0 = trial(n, "CB12-count-c10.0", "cb12c", 0); print(f"CB12 {n} count c=10 rep 0 v stored: {all(str(r0[k]) == held[0][k] for k in ('alloc', 'contour'))} ({time.time() - t:.2f}s)", flush=True)
        print("jobs", len(JOBS), "blocks", len(JOBS) * REPS // BLK); sys.exit()
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]; tot = 0.; done = 0
    print(time.strftime("%F %T"), "additional runs", len(JOBS), "cells", len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for name, sec in pool.imap_unordered(block, jobs):
            tot += sec; done += 1
            if done % 20 == 0 or done == len(jobs): print(time.strftime("%F %T"), done, "of", len(jobs), f"core-hours {tot / 3600:.2f}", flush=True)
    print(time.strftime("%F %T"), "done; core-hours", round(tot / 3600, 2), flush=True)
