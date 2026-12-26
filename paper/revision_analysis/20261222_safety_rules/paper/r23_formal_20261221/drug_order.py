#!/usr/bin/env python3
"""cKG with the two drugs exchanged. Tied scores go to the first pair in grid order (Appendix A), so at the first escalation, where the two neighbors of the starting pair tie, the second drug is raised; on both published
grids the target lies on that side. Here the same participants are run with the pairs listed in the other order; truth, starting pair, cutoffs and random outcomes are unchanged. Scenarios with one starting pair, 2,000 trials each,
paired with the stored trials of the same replicates (out_formal, out_rep5k). usage: drug_order.py run NPROC | drug_order.py sum. Rows: ../../runs_20261224/fairness/out_order/; summary: DRUG_ORDER.csv."""
import csv, glob, math, os, sys, time
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
from scipy.special import ndtr
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; O = H.parents[1] / "runs_20261224" / "fairness" / "out_order"; sys.path.insert(0, str(D))
import run_fix as RF, run_formal as FM   # noqa: E402
SC3 = ("CB12-S12", "CANCER", "CB12-S4"); NREP, BLK = 2000, 50


def exchanged(s):   # the scenario with drug 1 and drug 2 exchanged; P[new index] = old index
    L = [tuple(int(x) for x in v) for v in s["levels"]]; new = sorted((b, a) for a, b in L); P = [L.index((b, a)) for a, b in new]; q = dict(s)
    q["levels"] = [list(v) for v in new]; q["grid"] = [[s["grid"][p][1], s["grid"][p][0]] for p in P]; q["e"] = [s["e"][p] for p in P]; q["h"] = [s["h"][p] for p in P]; q["start"] = [P.index(j) for j in s["start"]]
    for k in ("target", "targets", "above", "e_star", "m", "beyond"): q.pop(k, None)
    return q, P


def block(a):
    n, lo = a; p = O / f"{n}__{lo:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); s, tau, td = RF.SET[n]; q, P = exchanged(s); FM.NB.NB_M[0] = FM.Mdef(s); W = []; f = lambda x: P[int(x)] if int(x) >= 0 else -1
    for rep in range(lo, lo + BLK): r = FM.V.run_trial(q, FM.CK, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"]); W.append(dict(setting=n, replicate=rep, alloc=" ".join(str(f(x)) for x in r["alloc"].split()), selected=f(r["selected"].split()[-1])))
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(W[0]), lineterminator="\n"); w.writeheader(); w.writerows(W)
    os.replace(tmp, p); return p.name, time.time() - t0


def summary():
    K = ("correct", "toxic", "none", "best", "above", "drug2_first"); SCL = np.array([100, 100, 100, 1, 1., 100]); out = []
    for n in SC3:
        s, tau, td = RF.SET[n]; T = {s["target"]}; ab = ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; lev = s["levels"]; st = s["start"][0]
        def per(al, sel):
            al = [int(x) for x in al.split() if x != "-1"]; f = next((j for j in al if j != st), None); return [sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al), f is not None and lev[f][1] > lev[f][0]]
        B = {int(r["replicate"]): per(r["alloc"], int(r["selected"])) for f in glob.glob(str(O / f"{n}__*.csv")) for r in csv.DictReader(open(f))}; A = {}
        for f in glob.glob(str(D / "out_formal" / f"{n}__{FM.CK}__{tau:.4f}__fix85__*.csv")) + glob.glob(str(D / "out_rep5k" / f"{n}__{FM.CK}__{tau:.4f}__fix85__*.csv")):
            for r in csv.DictReader(open(f)): A[int(r["replicate"])] = per(r["alloc"], int(r["selected"].split()[-1]))
        N = sorted(B); assert N == list(range(NREP)) and set(N) <= set(A), (n, len(N)); a, b = np.array([A[i] for i in N], float) * SCL, np.array([B[i] for i in N], float) * SCL; d = b - a
        out.append(dict(setting=n, target_levels=" ".join(map(str, lev[s["target"]])), trials=len(N), **{"as_listed_" + k: round(float(x), 4) for k, x in zip(K, a.mean(0))}, **{"exchanged_" + k: round(float(x), 4) for k, x in zip(K, b.mean(0))}, **{"d_" + k: round(float(x), 4) for k, x in zip(K, d.mean(0))}, **{"se_" + k: round(float(x), 4) for k, x in zip(K, d.std(0, ddof=1) / math.sqrt(len(N)))}))
    with open(H / "DRUG_ORDER.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
    for r in out: print(r["setting"], "target at levels", r["target_levels"], "|", " | ".join(f"{k} {r['as_listed_' + k]:.1f} -> {r['exchanged_' + k]:.1f} ({r['d_' + k]:+.1f}, {r['se_' + k]:.1f})" for k in K))


if __name__ == "__main__":
    if sys.argv[1] == "sum": summary(); sys.exit()
    from multiprocessing import get_context
    os.nice(10); jobs = [(n, lo) for lo in range(0, NREP, BLK) for n in SC3]; print(time.strftime("%F %T"), len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for name, sec in pool.imap_unordered(block, jobs):
            used = float(os.popen("sysctl -n vm.swapusage").read().split("used = ")[1].split("M")[0]); print(time.strftime("%T"), name, f"{sec:.0f}s swap {used:.0f}M", flush=True)
            if used > 3072: print("STOP swap", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
