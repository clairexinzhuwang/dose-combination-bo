#!/usr/bin/env python3
"""Correlated efficacy and toxicity within a participant. Code of record only; no
engine file is edited. engine_split_v3.run_trial draws, for participant i, a standard normal pair (z_e, z_t): efficacy = e(d) + sf z_e, and a DLT
occurs when z_t > -h(d), h = probit of the DLT probability. Here z_t is replaced by rho z_e + sqrt(1 - rho^2) z_t (Tate 1955, as in Mozgunov and Jaki
2019, Biom J, Section 5.1): both marginal laws are unchanged and the latent correlation is rho. With rho = 0 the draws are untouched, so the stored
trials come back bit for bit (test below). The replacement is made by handing the engine module a numpy stand-in whose
default_rng(rep).standard_normal(m) returns the transformed draws; every other numpy attribute passes through.
usage: run_corr.py test | run_corr.py NPROC RHO[,RHO...] CEILING_CORE_HOURS"""
import csv, math, os, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; DF = H.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); sys.dont_write_bytecode = True
import run_fix as RF, run_split as RS, engine_split_v3 as V   # noqa: E402
import run_formal as FM   # noqa: E402  (imports engine_online_nb, which sets the online cKG)
RHO = [0.0]; CK = FM.CK; FIVE = list(RF.FIVE); OUT = H / "out_corr"; BLK, LO, HI = 50, 0, 1000


class _G:
    def __init__(self, seed): self.g = np.random.default_rng(seed)

    def standard_normal(self, m):
        a = self.g.standard_normal(m); r = RHO[0]
        if r == 0.0: return a
        a = a.reshape(-1, 2); a[:, 1] = r * a[:, 0] + math.sqrt(1. - r * r) * a[:, 1]; return a.reshape(-1)


class _R:
    @staticmethod
    def default_rng(seed): return _G(seed)


class _NP:
    random = _R()

    def __getattr__(self, k): return getattr(np, k)


V.np = _NP()


def tag(rho): return f"fix85-rho{rho:+.1f}"


def block(a):
    n, rho, lo, hi = a; RHO[0] = float(rho); tau = RF.SET[n][1]; p = OUT / f"{n}__{CK}__{tau:.4f}__{tag(rho)}__{lo:04d}.csv"
    if p.exists(): return p.name, 0., "held"
    t0 = time.time(); rows = []
    for rep in range(lo, hi):
        t = time.time()
        try: row = FM.trial(n, CK, "fix85", rep); row["error"] = ""
        except Exception as ex: row = dict(setting=n, rule=CK, cutoff=tau, replicate=rep, error=f"{type(ex).__name__}: {ex}"[:200].replace(",", ";"))
        row["variant"] = tag(rho); row["M"] = round(FM.NB.NB_M[0], 6); row["seconds"] = round(time.time() - t, 3); rows.append(row)
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, RS.F + ["variant", "M"], lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, p); return p.name, time.time() - t0, "done"


if __name__ == "__main__":
    if sys.argv[1] == "test":
        from scipy.special import ndtr, ndtri
        F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "stopped"]
        for n in FIVE:                                                              # 1. rho = 0 through the wrapper = stored trials
            tau = RF.SET[n][1]; pat = DF / "out_formal" / f"{n}__{CK}__{tau:.4f}__fix85__*.csv"
            for rep in (0, 1, 57):
                RHO[0] = 0.0; t = time.time(); a = FM.trial(n, CK, "fix85", rep); b = RF.stored(pat, rep)
                d = [k for k in F if str(a[k]) != str(b[k])]; print(f"rho 0   {n:10s} rep {rep:3d}: {'SAME' if not d else 'DIFF ' + str(d)} ({time.time() - t:.1f}s)", flush=True)
        for rho in (-.8, .8):                                                       # 2. the transformed draws: marginals kept, correlation rho
            RHO[0] = rho; a = np.concatenate([_G(s).standard_normal(120).reshape(-1, 2) for s in range(4000)]); RHO[0] = 0.0
            b = np.concatenate([_G(s).standard_normal(120).reshape(-1, 2) for s in range(4000)])
            print(f"rho {rho:+.1f} draws {len(a)}: z_e identical to rho 0: {bool((a[:, 0] == b[:, 0]).all())} | z_t mean {a[:, 1].mean():+.4f} sd {a[:, 1].std():.4f} | "
                  f"corr {np.corrcoef(a.T)[0, 1]:+.4f} | DLT rate at pi 0.30: {(a[:, 1] > -ndtri(.3)).mean():.4f} (rho 0: {(b[:, 1] > -ndtri(.3)).mean():.4f}) | "
                  f"mean z_e given DLT {a[a[:, 1] > -ndtri(.3), 0].mean():+.3f} (theory {rho * math.exp(-ndtri(.3) ** 2 / 2) / math.sqrt(2 * math.pi) / .3:+.3f})", flush=True)
        for n in ("OSA-severe", "CB12-S12"):                                        # 3. one correlated trial each way, for time and sanity
            for rho in (-.8, .8):
                RHO[0] = rho; t = time.time(); a = FM.trial(n, CK, "fix85", 0)
                print(f"rho {rho:+.1f} {n:10s} rep 0: events {a['events']} last pick {a['selected'].split()[-1]} stopped {a['stopped']} ({time.time() - t:.1f}s)", flush=True)
        sys.exit()
    nproc, rhos, ceil = int(sys.argv[1]), [float(x) for x in sys.argv[2].split(",")], float(sys.argv[3])
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(8); tot = 0.; jobs = [(n, r, b, b + BLK) for r in rhos for n in FIVE for b in range(LO, HI, BLK)]
    print(time.strftime("%F %T"), "correlated outcomes", rhos, "blocks", len(jobs), "ceiling", ceil, flush=True)
    with get_context("spawn").Pool(nproc) as pool:
        for name, sec, st in pool.imap_unordered(block, jobs):
            tot += sec / 3600; g = RS.R.guard()
            print(time.strftime("%F %T"), name, f"{sec:.0f}s", st, f"core-hours {tot:.3f}", g, flush=True)
            if tot > ceil or g: print("STOP", "ceiling" if tot > ceil else g, flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
