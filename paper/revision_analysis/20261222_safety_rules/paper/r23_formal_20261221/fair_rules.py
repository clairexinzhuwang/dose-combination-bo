#!/usr/bin/env python3
"""Comb-BOIN12 in cohorts of two under two changes of its rules that matter for the comparison; main scenarios, both outcomes, the stored 5,000 replicates.
  minimum of three: a pair is judged for elimination only after at least three participants, as in cKG (the published rule has no minimum; in its cohorts of three it never judges a pair on two).
                    Only trials whose first cohort at some pair had two DLTs can change; they are run again on the same random outcomes with the trial code of this study (cb12c.trial).
  drugs exchanged:  the final rule (contour) caps drug 1 at each dose of drug 2; here the same final data are read with the two drugs exchanged in that rule.
usage: fair_rules.py run NPROC | fair_rules.py sum. Per-trial rows: ../../runs_20261224/fairness/out_rules/; summary: FAIR_RULES.csv."""
import csv, glob, math, os, sys, time
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; O = H.parents[1] / "runs_20261224" / "fairness" / "out_rules"; sys.path.insert(0, str(D))
import run_fix as RF, run_cb12c as RC   # noqa: E402
CC = RC.CC; F5 = ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"); MODE = {"cont": "continuous", "count": "binary"}; NREP, BLK = 5000, 500


def stored(n, mode):   # the 5,000 stored trials: the first 1,000 and the 4,000 of out_rep5k
    R = {}
    if mode == "cont": rows = [r for f in glob.glob(str(D / "out_cb12c" / f"{n}__[0-9]*.csv")) for r in csv.DictReader(open(f))]
    else: p, q = RC.F[n][4]; rows = [r for r in csv.DictReader(open(p)) if r["setting"] == n and q(r)]
    rows += [r for f in glob.glob(str(D / "out_rep5k" / f"{n}__CB12-{mode}__*__fix85__*.csv")) for r in csv.DictReader(open(f))]
    for r in rows: assert int(r["replicate"]) not in R; R[int(r["replicate"])] = r
    assert sorted(R) == list(range(NREP)), (n, mode, len(R)); return R


def final(n, mode, rep, al, tb):   # final data from the seeds and the allocation; final choices with the drugs as listed and exchanged
    s, phi, c, b00, _ = RC.F[n]; lev = np.array(s["levels"]); I, J = lev.max(0) + 1; hole = np.ones((I, J), bool); idx = np.full((I, J), -1); hole[lev[:, 0], lev[:, 1]] = False; idx[lev[:, 0], lev[:, 1]] = np.arange(len(lev))
    e, h, sf = np.array(s["e"], float), np.array(s["h"], float), s["sf"]; z = np.random.default_rng(rep).standard_normal(120).reshape(-1, 2); N, Y, X = (np.zeros((I, J), np.int64) for _ in range(3)); S1, S2 = np.zeros((I, J)), np.zeros((I, J)); two = False
    for i, d in enumerate(al):
        j, b = lev[d]; v = e[d] + sf * z[2 * i:2 * i + 2, 0]; t = int((z[2 * i:2 * i + 2, 1] > -h[d]).sum()); two |= bool(N[j, b] == 0 and t == 2); N[j, b] += 2; Y[j, b] += t; X[j, b] += int((v >= c).sum()); S1[j, b] += v.sum(); S2[j, b] += (v * v).sum()
    if len(al) < 30: return two, -1, -1, -1
    x = X.astype(float)
    if mode == "cont": tr = N > 0; sd = math.sqrt(max((S2[tr] - S1[tr] ** 2 / N[tr]).sum(), 0.) / (N[tr].sum() - tr.sum())); x = np.zeros((I, J)); x[tr] = N[tr] * norm.cdf((S1[tr] / N[tr] - c) / max(sd, 1e-12))
    A, _ = CC.cells(N, Y, x, hole, tb[1], tb[3], tb[6]); a, r, _ = CC.select(N, Y, x, A, hole, phi, range(I), range(J)); q, _, _ = CC.select(N.T.copy(), Y.T.copy(), x.T.copy(), A.T.copy(), hole.T.copy(), phi, range(J), range(I))
    return two, int(idx.flat[a]) if a >= 0 else -1, int(idx.flat[r]) if r >= 0 else -1, int(idx[q % I, q // I]) if q >= 0 else -1


def block(a):
    n, mode, lo = a; p = O / f"{n}__{mode}__{lo:04d}.csv"
    if p.exists(): return p.name, 0.
    t0 = time.time(); s, phi, c, b00, _ = RC.F[n]; tb = list(RC.tab(n)); T, T0 = tb[1].copy(), tb[3].copy(); assert not T[2, 2] and not T0[2, 2] and T[2, 1] and T[1, 1]; T[2, 2] = T0[2, 2] = True; t3 = [tb[0], T, tb[2], T0] + tb[4:]
    R = stored(n, mode); W = []; ints = lambda v: [int(x) for x in v.split() if x != "-1"]
    for rep in range(lo, lo + BLK):
        r = R[rep]; al = ints(r["alloc"]); two, a1, r1, x1 = final(n, mode, rep, al, tb); assert a1 == int(r["contour"].split()[-1]) and r1 == int(r["rectangle"].split()[-1]), (n, mode, rep)   # the rebuilt choices are the stored ones
        W.append(dict(setting=n, outcome=mode, minimum=0, replicate=rep, rerun=0, alloc=" ".join(map(str, al)), contour=a1, rectangle=r1, exchanged=x1))
        if two:
            q = CC.trial(s, phi, c, rep, tuple(t3), mode); al = ints(q["alloc"]); _, a2, r2, x2 = final(n, mode, rep, al, t3); assert a2 == int(q["contour"].split()[-1]) and r2 == int(q["rectangle"].split()[-1]); a1, r1, x1 = a2, r2, x2
        W.append(dict(setting=n, outcome=mode, minimum=3, replicate=rep, rerun=int(two), alloc=" ".join(map(str, al)), contour=a1, rectangle=r1, exchanged=x1))
    tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(W[0]), lineterminator="\n"); w.writeheader(); w.writerows(W)
    os.replace(tmp, p); return p.name, time.time() - t0


def summary():
    K = ("correct", "toxic", "none", "best", "above"); SC = np.array([100, 100, 100, 1, 1.]); out = []
    for n in F5:
        s, tau, td = RF.SET[n]; T = {s["target"]}; ab = ndtr(np.array(s["h"], float)) > float(s["phi"]) + 1e-9; per = lambda al, sel: [sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al)]; ints = lambda v: [int(x) for x in v.split() if x != "-1"]
        ck = {}
        for d in ("out_formal", "out_rep5k"):
            for f in glob.glob(str(D / d / f"{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__*.csv")):
                for r in csv.DictReader(open(f)): assert int(r["replicate"]) not in ck; ck[int(r["replicate"])] = per(ints(r["alloc"]), int(r["selected"].split()[-1]))
        assert sorted(ck) == list(range(NREP)); A = np.array([ck[i] for i in range(NREP)], float)
        for mode in MODE:
            R = [r for f in sorted(glob.glob(str(O / f"{n}__{mode}__*.csv"))) for r in csv.DictReader(open(f))]; V = {}
            for m in ("0", "3"):
                q = {int(r["replicate"]): r for r in R if r["minimum"] == m}; assert sorted(q) == list(range(NREP)), (n, mode, m, len(q))
                for u in ("contour", "exchanged", "rectangle"): V[m, u] = np.array([per(ints(q[i]["alloc"]), int(q[i][u])) for i in range(NREP)], float)
            rr = sum(r["rerun"] == "1" for r in R)
            for (m, u), B in V.items():
                g = (B - V["0", "contour"]) * SC; d = (B - A) * SC; se = lambda v: v.std(0, ddof=1) / math.sqrt(NREP)
                out.append(dict(setting=n, outcome=MODE[mode], minimum=m, rule=u, trials=NREP, rerun=rr if m == "3" else 0, **{k: round(float(x), 4) for k, x in zip(K, B.mean(0) * SC)}, **{"chg_" + k: round(float(x), 4) for k, x in zip(K, g.mean(0))}, **{"chgse_" + k: round(float(x), 4) for k, x in zip(K, se(g))},
                                **{"ckg_" + k: round(float(x), 4) for k, x in zip(K, A.mean(0) * SC)}, **{"d_" + k: round(float(x), 4) for k, x in zip(K, d.mean(0))}, **{"se_" + k: round(float(x), 4) for k, x in zip(K, se(d))}))   # d_: Comb-BOIN12 minus cKG
    with open(H / "FAIR_RULES.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
    st = lambda x, e: f"{x:+.1f}({e:.1f}){'*' if abs(x) > 2 * e else ' '}"
    print("scenario, outcome, minimum, final rule | correct (change against as run) | toxic (change) | above (change) || Comb-BOIN12 minus cKG: correct | toxic | above")
    for r in out: print(f"{r['setting']:11s}{r['outcome']:11s}{r['minimum']} {r['rule']:10s}| {r['correct']:5.1f} {st(r['chg_correct'], r['chgse_correct'])} | {r['toxic']:5.1f} {st(r['chg_toxic'], r['chgse_toxic'])} | {r['above']:5.2f} {st(r['chg_above'], r['chgse_above'])} || {st(r['d_correct'], r['se_correct'])} | {st(r['d_toxic'], r['se_toxic'])} | {st(r['d_above'], r['se_above'])}")


if __name__ == "__main__":
    if sys.argv[1] == "sum": summary(); sys.exit()
    from multiprocessing import get_context
    os.nice(10); jobs = [(n, m, lo) for lo in range(0, NREP, BLK) for n in F5 for m in MODE]; print(time.strftime("%F %T"), len(jobs), "blocks", flush=True)
    with get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for name, sec in pool.imap_unordered(block, jobs):
            sw = os.popen("sysctl -n vm.swapusage").read(); used = float(sw.split("used = ")[1].split("M")[0]); print(time.strftime("%T"), name, f"{sec:.0f}s swap {used:.0f}M", flush=True)
            if used > 3072: print("STOP swap", flush=True); pool.terminate(); break
    print(time.strftime("%F %T"), "complete", flush=True)
