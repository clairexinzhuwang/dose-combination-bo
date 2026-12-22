#!/usr/bin/env python3
"""Runs R2, R1 and R4. cKG with the frozen engine and the published score, through
../new_sims_20261216/review_runs_20261217/run_rev.py (unchanged); 1,000 trials a cell, replicate = seed, up to 60 participants, cohorts of two.
  R2: Comb-BOIN12 Scenarios 9, 14 and 15 at the cutoff of record (0.5859 at 35%, 0.5676 at 30%), settings by the recipe of the near-limit scenarios; a response
      probability printed 0.00 is set to 0.005, the upper end of its rounding interval (14, 15). The stopping rule is applied afterwards by replay.
  R1: Scenarios 4 and 12, cancer, severe sleep apnea (SETTINGS_REV.json) at cutoffs 0.25 and 0.05.
  R4: the same four plus mild sleep apnea at the cutoff of record, with the toxicity prior's effective sample size 1/2 and 2 instead of 1 (engine_esc.prior_sd solved for that ESS).
Stops at 12 core-hours, free disk below 8 GiB or swap above 3,072 MB (run_rev.guard). usage: run_r23.py settings | check | work NPROC"""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
from statistics import NormalDist
H = Path(__file__).resolve().parent; R2D = H.parent; RV = R2D / "new_sims_20261216" / "review_runs_20261217"; NL = R2D / "mainline_20261219" / "near_limit_20261219"
sys.path.insert(0, str(RV)); sys.dont_write_bytecode = True
import run_rev as R
OUT = H / "out"; BLK, REPS, CEIL = 50, 1000, 12.; Q = NormalDist()
F = ["setting", "rule", "cutoff", "ess", "replicate", "alloc", "selected", "sel_fallback", "open_passes", "assigned_by_score", "events", "refits", "error", "seconds"]
REV = {s["name"]: s for s in json.loads((RV / "SETTINGS_REV.json").read_text())}
REC = {"CB12-S4": .5859, "CB12-S12": .5676, "CANCER": .5327, "OSA-severe": .5975, "OSA-mild": .5975}


def settings_new():                                                          # recipe of the near-limit scenarios, for Scenarios 9, 14, 15
    SC = json.loads((NL / "SCEN19.json").read_text())["scenarios"]; out = {}
    for k in (9, 14, 15):
        X = SC[str(k)]; PT, PE = np.array(X["tox"]), np.clip(np.array(X["eff"]), .005, None); I, J = PT.shape; phi = .35 if k <= 9 else .30
        lv = [[a, b] for a in range(I) for b in range(J)]; pt, pe = PT.ravel(), PE.ravel(); h = [Q.inv_cdf(x) for x in pt]; e = [Q.inv_cdf(x) for x in pe]
        ab = pt > phi + 1e-9; ok = np.flatnonzero(~ab); tg = [int(i) for i in ok if e[i] >= max(e[j] for j in ok) - 1e-12] if len(ok) else []
        out[f"CB12-S{k}"] = dict(part="CB", name=f"CB12-S{k}", phi=phi, grid=[[a / (I - 1), b / (J - 1)] for a, b in lv], levels=lv, e=e, h=h, above=ab.tolist(), sf=1., start=[0],
                                 target=tg[0] if tg else -1, targets=tg, PT=PT.tolist(), PE=PE.tolist(), printed_zero=int((np.array(X["eff"]) == 0).sum()), cutoff=.5859 if phi == .35 else .5676)
    return out


NEW = settings_new(); S = {**REV, **NEW}
JOBS = ([(n, NEW[n]["cutoff"], 1.) for n in NEW] + [(n, t, 1.) for n in ("CB12-S4", "CB12-S12", "CANCER", "OSA-severe") for t in (.25, .05)]
        + [(n, REC[n], q) for q in (.5, 2.) for n in ("CB12-S4", "CB12-S12", "CANCER", "OSA-severe", "OSA-mild")])


def prior_for(ess):                                                          # engine_esc.prior_sd with the target ESS in place of 1 (same formula)
    from scipy.optimize import brentq
    from scipy.stats import multivariate_normal, norm
    def sd(phi):
        m = float(norm.ppf(phi))
        def f(s):
            a_ = m / np.sqrt(1 + s * s); rho = s * s / (1 + s * s); mean = norm.cdf(a_)
            m2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([a_, a_]); return mean * (1 - mean) / (m2 - mean * mean) - 1
        return float(brentq(lambda s: f(s) - ess, 0.05, 50.0, xtol=1e-12))
    return sd


def block(a):
    (n, tau, ess), b = a; p = OUT / f"{n}__cKG-product__{tau:.4f}__ess{ess:g}__{b:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    E = R.C.E
    if ess != 1.: E._PRIOR.clear(); E._PRIOR[float(S[n]["phi"])] = prior_for(ess)(float(S[n]["phi"]))
    t0 = time.time(); rows = []
    for rep in range(b, b + BLK):
        t = time.time()
        try: row = R.C.run_trial(S[n], "cKG-product", tau, rep, total=60); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule="cKG-product", cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["ess"] = ess; row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, F, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"


if __name__ == "__main__":
    if sys.argv[1] == "settings":
        for n, s in NEW.items(): print(n, "limit", s["phi"], "acceptable", sum(not x for x in s["above"]), "targets", s["targets"], "printed 0.00 set to 0.005:", s["printed_zero"])
        E = R.C.E; base = E.prior_sd(.30); print("prior SD at 30%: ESS 1", round(base, 4), "| recomputed", round(prior_for(1.)(.30), 4), "| ESS 1/2", round(prior_for(.5)(.30), 4), "| ESS 2", round(prior_for(2.)(.30), 4))
        print(len(JOBS), "cells", len(JOBS) * REPS // BLK, "blocks")
    elif sys.argv[1] == "check":                                             # five stored trials of Scenario 4 at the cutoff of record must come back identical
        held = list(csv.DictReader(open(RV / "out" / "CB12-S4__cKG-product__0.5859__0000.csv")))[:5]; same = 0
        for h in held:
            row = R.C.run_trial(S["CB12-S4"], "cKG-product", .5859, int(h["replicate"]), total=60); same += str(row["alloc"]) == h["alloc"] and str(row["selected"]) == h["selected"]
        print("identical to the stored trials:", same, "of", len(held), flush=True); assert same == len(held)
    elif sys.argv[1] == "work":
        from multiprocessing import get_context; OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(j, b) for j in JOBS for b in range(0, REPS, BLK)]
        print(time.strftime("%F %T"), len(JOBS), "cells", len(jobs), "blocks", flush=True)
        with get_context("spawn").Pool(int(sys.argv[2])) as P:
            for i, (nm, s, w) in enumerate(P.imap(block, jobs)):
                tot += s
                if i % 20 == 19 or w != "done": print(time.strftime("%F %T"), i + 1, nm, "%.0fs" % s, w, "core-hours %.3f" % (tot / 3600), flush=True)
                g = R.guard() if i % 10 == 0 else ""
                if tot > CEIL * 3600 or g: P.terminate(); sys.exit(f"stopped: {g or f'ceiling of {CEIL} core-hours reached'}")
        print(time.strftime("%F %T"), "complete", len(list(OUT.glob("*.csv"))), "of", len(jobs), "core-hours %.3f" % (tot / 3600), flush=True)
