#!/usr/bin/env python3
"""Runs RA to RD. Everything is ../doe/engine_final.py, unchanged and imported, with the published cKG score (product) defined in this file.
1,000 trials a cell, up to 60 participants, cohorts of 2, selection recorded at every look. Jobs in this order: RA tMSE at tau0 (15 settings) and RB cKG, cEI at tau0
(CB12-S4, CB12-S12); RC cKG, cEI at tau0 on the nine trials with the target moved onto the limit; RD cKG at cutoffs 0.5, 0.6, 0.8, 0.9 (15 settings).
Stops at 45 core-hours, free disk below 8 GiB or swap above 3,072 MB. usage: run_rev.py work NPROC | run_rev.py test"""
import csv, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[_v] = "1"
import numpy as np
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; DOE = H.parent / "doe"; sys.path.insert(0, str(DOE)); import engine_final as C; E = C.E
S = {s["name"]: s for s in json.loads((H / "SETTINGS_REV.json").read_text())}; OUT = H / "out"; BLK, REPS, TOTAL = 50, 1000, 60; CEIL = 45.; _scores = C.scores
BASE = [n for n in S if S[n]["part"] != "CB" and not n.endswith("-A")]; CB = [n for n in S if S[n]["part"] == "CB"]; ALPHA = [n for n in S if n.endswith("-A")]


def product(eff, tox, ex, adm):                                              # E max_x {mu+(x) PF+(x)} - max_x {mu(x) PF(x)}; x over the treated pairs and the cohort's pair
    V = float((eff.mu * tox.pf)[ex].max()); out = np.zeros(E.NG)
    for j in np.flatnonzero(adm):
        e2 = ex.copy(); e2[j] = True; cols = np.flatnonzero(e2); pk, pf = tox.look(j, cols); b = eff.cov[cols, j] / math.sqrt(eff.cov[j, j] + eff.noise_var / C.R_K); mu = eff.mu[cols]
        out[j] = sum(pk[k] * C.kg_lines(mu * pf[k], b * pf[k]) for k in range(C.R_K + 1)) - V
    return out


def scores(rule, eff, tox, tau, ex, adm): return product(eff, tox, ex, adm) if rule == "cKG-product" else _scores(rule, eff, tox, tau, ex, adm)
C.scores = scores
JOBS = ([(n, "tMSE", S[n]["tau0"]) for n in BASE + CB] + [(n, r, S[n]["tau0"]) for n in CB for r in ("cKG-product", "cEI")] +
        [(n, r, S[n]["tau0"]) for n in ALPHA for r in ("cKG-product", "cEI")] + [(n, "cKG-product", t) for t in (.5, .6, .8, .9) for n in BASE + CB])


def block(a):
    n, r, tau, b = a; p = OUT / f"{n}__{r}__{tau:.4f}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); R = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = C.run_trial(S[n], r, tau, rep, total=TOTAL); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=r, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["seconds"] = round(time.time() - t, 3); R.append(row)
    F = ["setting", "rule", "cutoff", "replicate", "alloc", "selected", "sel_fallback", "open_passes", "assigned_by_score", "events", "refits", "entropy", "p_none", "error", "seconds"]
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, F, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(R)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"


def guard():
    st = os.statvfs(H); free = st.f_bavail * st.f_frsize / 2 ** 30
    m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout); sw = float(m.group(1)) if m else 0.
    return (f"free disk {free:.1f} GiB" if free < 8 else "") + (f" swap {sw:.0f} MB" if sw > 3072 else "")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        for n, r in (("J9-esame_tlarge-g1", "tMSE"), ("CB12-S4", "cKG-product"), ("CB12-S12", "cEI"), ("OSA-mild-A", "cKG-product"), ("CANCER", "tMSE")):
            t = time.time(); row = C.run_trial(S[n], r, S[n]["tau0"], 0, total=TOTAL); print(n, r, "%.1fs" % (time.time() - t), "alloc", row["alloc"][:70], "| last selection", row["selected"].split()[-1], "events", row["events"], flush=True)
    elif sys.argv[1] == "work":
        from multiprocessing import get_context; OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.
        print(time.strftime("%F %T"), "code", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "settings", hashlib.sha256((H / "SETTINGS_REV.json").read_bytes()).hexdigest()[:12],
              "engine", hashlib.sha256((DOE / "engine_final.py").read_bytes()).hexdigest()[:12], len(JOBS), "cells", flush=True)
        jobs = [(n, r, t, b) for n, r, t in JOBS for b in range(0, REPS, BLK)]
        with get_context("spawn").Pool(int(sys.argv[2])) as P:
            for i, (nm, s, w) in enumerate(P.imap(block, jobs)):
                tot += s; print(time.strftime("%F %T"), nm, "%.0fs" % s, w, "core-hours %.3f" % (tot / 3600), flush=True)
                g = guard() if i % 10 == 0 else ""
                if tot > CEIL * 3600 or g: P.terminate(); sys.exit(f"stopped: {g or f'ceiling of {CEIL} core-hours reached'}")
        print(time.strftime("%F %T"), "complete", len(list(OUT.glob("*.csv"))), "of", len(jobs), flush=True)
