#!/usr/bin/env python3
"""More replicates (A) and cKG in cohorts of three (B). Code of record only; nothing in an engine is edited.
  A: replicates 1000-4999, 60 participants, five main surfaces: cKG (cKG-onlineNB-H100), cEI, tMSE, entropy (run_formal.trial), Thompson
     sampling (run_more_held.trial, own stream [20261221, rep]), Comb-BOIN12 binary ("count") and continuous ("cont") (cb12c.trial,
     settings of run_cb12c.fam). Output out_rep5k/.
  B: cKG in cohorts of three (env COH=3 sets C.R_K = 3 in every spawned worker), replicates 0-999. tau0 of record (the 3+3 value equals the
     2+4 value: the 1-in-6 term binds); tau1 = own-data probability after 1 DLT among 3, minus 0.001 (as tau_d); score weight L + H/3.
     Output out_coh3/.
usage: run_rep5k_coh3.py test | A NPROC | B NPROC"""
import csv, os, sys, time, types
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_split as RS, engine_split_v3 as V   # noqa: E402
import run_formal as FM   # noqa: E402  (imports engine_online_nb, sets the online cKG)
import engine_more as EM   # noqa: E402  (adds thompson / greedyM on top)
import run_more_held as MH   # noqa: E402
COH = int(os.environ.get("COH", "2")); C = V.C; NB = FM.NB
if COH == 3:
    C.R_K = 3
    _p = C.scores
    def _s3(rule, eff, tox, tau, ex, adm):
        if rule == "cKG3-H100":
            e2 = types.SimpleNamespace(mu=eff.mu - NB.NB_M[0], cov=eff.cov, noise_var=eff.noise_var)
            return e2.mu * tox.pf + (NB.O.left(tox) + 100. / C.R_K) * NB.R.product(e2, tox, ex, adm)
        return _p(rule, eff, tox, tau, ex, adm)
    C.scores = _s3
FIVE = list(RF.FIVE); CK = FM.CK


def td3(s):                                                                     # tau_d of record with 1 DLT among 3
    V.E.configure(s); st = s["start"][0]
    T = C.Tox([st], np.array([3.]), np.array([1.]), ls0=np.array([1 / 3, 1 / 3]), fit=False); return round(float(T.pf[st]) - .001, 4)


def one(n, rule, rep):
    if rule in (CK, "cEI", "tMSE", "entropy"): return FM.trial(n, rule, "fix85", rep)
    if rule == "thompson": return MH.trial(n, rule, rep)
    if rule == "cKG3-H100":
        s, tau, td = RF.SET[n]; NB.NB_M[0] = FM.Mdef(s)
        return V.run_trial(s, rule, tau, rep, total=60, taud=td3(s), elim=.95, **RF.VAR["fix85"])
    raise ValueError(rule)


def block(a):
    (n, rule), lo, hi, out = a; out = Path(out); tau = RF.SET[n][1]; p = out / f"{n}__{rule}__{tau:.4f}__fix85__{lo:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    if rule in ("CB12-count", "CB12-cont"):
        import run_cb12c as CB
        s, phi, c, b00, _ = CB.F[n]; tb = CB.tab(n)
        for rep in range(lo, hi):
            t = time.time(); row = CB.CC.trial(s, phi, c, rep, tb, rule.split("-")[1]); row["seconds"] = round(time.time() - t, 3); rows.append(row)
        fields = list(rows[0])
    else:
        for rep in range(lo, hi):
            t = time.time()
            try: row = one(n, rule, rep); row["error"] = ""
            except Exception as ex: row = dict(setting=n, rule=rule, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
            row["variant"] = f"fix85-coh{COH}"; row["M"] = round(NB.NB_M[0], 6); row["seconds"] = round(time.time() - t, 3); rows.append(row)
        fields = RS.F + ["variant", "M"]
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, fields, lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"


def jobs(stage):
    if stage == "A":
        J = [((n, r), b, b + 50, str(H / "out_rep5k")) for r in (CK, "entropy", "thompson", "tMSE", "cEI") for n in FIVE for b in range(1000, 5000, 50)]
        return J + [((n, r), b, b + 100, str(H / "out_rep5k")) for r in ("CB12-count", "CB12-cont") for n in FIVE for b in range(1000, 5000, 100)]
    return [((n, "cKG3-H100"), b, b + 50, str(H / "out_coh3")) for n in FIVE for b in range(0, 1000, 50)]


if __name__ == "__main__":
    if sys.argv[1] == "test":
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        pats = {CK: "out_formal/{n}__{r}__{t}__fix85__0000.csv", "cEI": "out_formal/{n}__{r}__{t}__fix85__0000.csv",
                "tMSE": "out_formal/{n}__{r}__{t}__fix85__0000.csv", "entropy": "out_formal/{n}__{r}__{t}__fix85__0000.csv",
                "thompson": "out_more/{n}__{r}__{t}__fix85__0000.csv"}
        for n in ("CB12-S12", "OSA-severe"):
            tau = RF.SET[n][1]
            for r, pat in pats.items():
                f = H / pat.format(n=n, r=r, t=f"{tau:.4f}")
                held = {int(x["replicate"]): x for x in csv.DictReader(open(f))} if f.exists() else {}
                for rep in (0, 1):
                    t = time.time(); a = one(n, r, rep); b = held.get(rep)
                    d = "MISSING" if b is None else ("SAME" if all(str(a[k]) == str(b[k]) for k in F if k in b) else "DIFF " + str([k for k in F if k in b and str(a[k]) != str(b[k])]))
                    print(f"{n:10s} {r:18s} rep {rep}: {d} ({time.time() - t:.1f}s)", flush=True)
        print("A blocks", len(jobs("A")), "trials", sum(j[2] - j[1] for j in jobs("A")), "| B blocks", len(jobs("B")), flush=True); sys.exit()
    stage, nproc = sys.argv[1], int(sys.argv[2]); ceil = {"A": 18., "B": 2.}[stage]
    assert (stage == "B") == (COH == 3), "stage B needs COH=3, stage A needs COH unset"
    from multiprocessing import get_context
    J = jobs(stage); Path(J[0][3]).mkdir(exist_ok=True); os.nice(8); tot = 0.
    print(time.strftime("%F %T"), "stage", stage, "blocks", len(J), "COH", COH, "ceiling", ceil, flush=True)
    with get_context("spawn").Pool(nproc) as pool:
        for name, sec, st in pool.imap_unordered(block, J):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > ceil or g: print("STOP", "ceiling" if tot > ceil else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
