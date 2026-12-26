#!/usr/bin/env python3
"""Where the effect of the correlation sits (stored trials only). Per surface and rho (1,000 trials each):
reach = % of trials with a cohort at the target; first_dlt = % of reaching trials whose first cohort at the target had a DLT; back = % of those
in which the target received another cohort; back0 = the same % after a first cohort without a DLT; n_once, n_after_dlt = participants at the
target in reaching trials, and later ones after a first cohort with a DLT; correct_reached = correct selection among reaching trials.
Split (exact, since a recommended pair has been treated): correct selection = c_dlt + c_none, the % of all trials that recommended the target and
whose first cohort at the target had a DLT / had none. FORMAL_CORR_SPLIT.csv gives the contrast rho = 0.8 minus -0.8 of correct, c_dlt, c_none and
reach (paired by replicate: the trials share the standard normal draws) and of back and back0 (unpaired: different sets of trials).
The DLTs of each cohort are recomputed from the seed and the allocation, as the engine draws them, and must add up to the stored count.
Writes FORMAL_CORR_MECH.csv and FORMAL_CORR_SPLIT.csv.
usage: ana_corr_mech.py [RHO,RHO,...] (default -0.8,-0.2,0,0.2,0.8)"""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; DF = H.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
CK = "cKG-onlineNB-H100"; N = 1000; RHOS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [-.8, -.2, 0., .2, .8]


def recs(pat):
    R = {}
    for p in sorted(glob.glob(str(pat))):
        for r in csv.DictReader(open(p)):
            if int(r["replicate"]) < N: R[int(r["replicate"])] = r
    assert sorted(R) == list(range(N)), (str(pat), len(R)); return R


def pct(x): x = np.asarray(x, float); return (round(100 * x.mean(), 2), round(100 * x.std(ddof=1) / math.sqrt(len(x)), 2)) if len(x) > 1 else ("", "")
def mean(x): x = np.asarray(x, float); return (round(x.mean(), 3), round(x.std(ddof=1) / math.sqrt(len(x)), 3)) if len(x) > 1 else ("", "")


rows, A = [], {}
REC = {(r["setting"], r["rho"]): r for r in csv.DictReader(open(H / "FORMAL_CORR.csv")) if r["measure"] == "correct"}   # the measure of record (ana_corr.py)
for n in RF.FIVE:
    s, tau, td = RF.SET[n]; t = f"{tau:.4f}"; h = np.asarray(s["h"], float); T = s.get("targets"); T = set(T if T is not None else [s["target"]])
    for rho in RHOS:
        R = recs(DF / "out_formal" / f"{n}__{CK}__{t}__fix85__*.csv") if rho == 0 else recs(H / "out_corr" / f"{n}__{CK}__{t}__fix85-rho{rho:+.1f}__*.csv")
        reach, fdl, again, corr = (np.zeros(N, bool) for _ in range(4)); nonce, nafter, ev_chk = [], [], 0
        for i in range(N):
            al = [int(j) for j in R[i]["alloc"].split() if int(j) >= 0]; g = np.random.default_rng(i).standard_normal(120).reshape(-1, 2)
            if rho != 0: g[:, 1] = rho * g[:, 0] + math.sqrt(1 - rho * rho) * g[:, 1]
            dl = [int((g[2 * c:2 * c + 2, 1] > -h[j]).sum()) for c, j in enumerate(al)]; ev_chk += int(sum(dl) != int(R[i]["events"]))
            at = [c for c, j in enumerate(al) if j in T]; sel = R[i]["selected"].split(); corr[i] = bool(sel) and int(sel[-1]) in T
            if at:
                reach[i] = True; fdl[i] = dl[at[0]] > 0; again[i] = len(at) > 1; nonce.append(2 * len(at))
                if fdl[i]: nafter.append(2 * (len(at) - 1))
        assert ev_chk == 0, (n, rho, ev_chk)                                # the recomputed DLTs add up to the stored count in every trial
        assert not (corr & ~reach).any(), (n, rho)                          # a recommended pair has been treated
        A[(n, rho)] = dict(reach=reach, c_dlt=corr & fdl, c_none=corr & reach & ~fdl, correct=corr)
        r = dict(setting=n, rho=rho, trials=N)
        for k, v in (("reach", pct(reach)), ("first_dlt", pct(fdl[reach])), ("back", pct(again[reach & fdl])), ("back0", pct(again[reach & ~fdl])), ("correct_reached", pct(corr[reach])),
                     ("correct", pct(corr)), ("c_dlt", pct(corr & fdl)), ("c_none", pct(corr & reach & ~fdl))): r[k], r[k + "_se"] = v
        for k, v in (("n_once", mean(nonce)), ("n_after_dlt", mean(nafter))): r[k], r[k + "_se"] = v
        r["n_first_dlt"] = int((reach & fdl).sum()); r["n_first_none"] = int((reach & ~fdl).sum()); rows.append(r)
        assert abs(r["c_dlt"] + r["c_none"] - r["correct"]) < 1e-9                                                           # the split is exact
        key = (n, "0" if rho == 0 else f"{rho:g}"); ref = float(REC[(n, "0.8")]["at_rho0"]) if rho == 0 else float(REC[(n, f"{rho:g}")]["at_rho"])
        assert abs(r["correct"] - ref) < 5e-3, (key, r["correct"], ref)                                                      # equals the measure of record
        print(f"{n:10s} rho {rho:+.1f}: reach {r['reach']:5.1f} | first cohort with DLT n {r['n_first_dlt']:3d}, treated again {r['back']:5.1f} ({r['back_se']}) | without n {r['n_first_none']:3d}, "
              f"treated again {r['back0']:5.1f} ({r['back0_se']}) | correct {r['correct']:5.1f} = with DLT {r['c_dlt']:5.1f} + without {r['c_none']:5.1f}", flush=True)
with open(H / "FORMAL_CORR_MECH.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
if -.8 in RHOS and .8 in RHOS:
    M = {(r["setting"], r["rho"]): r for r in rows}; out = []
    for n in RF.FIVE:
        for k in ("correct", "c_dlt", "c_none", "reach"):
            d = 100. * (A[(n, .8)][k].astype(float) - A[(n, -.8)][k].astype(float)); m, se = d.mean(), d.std(ddof=1) / math.sqrt(N)
            out.append(dict(setting=n, quantity=k, at_m08=M[(n, -.8)][k], at_p08=M[(n, .8)][k], diff=round(m, 3), se_diff=round(se, 3), paired=1, beyond_2se=int(abs(m) > 2 * se)))
        for k in ("back", "back0"):
            a, b = M[(n, -.8)], M[(n, .8)]; m = b[k] - a[k]; se = math.hypot(a[k + "_se"], b[k + "_se"])
            out.append(dict(setting=n, quantity=k, at_m08=a[k], at_p08=b[k], diff=round(m, 3), se_diff=round(se, 3), paired=0, beyond_2se=int(abs(m) > 2 * se)))
        q = {o["quantity"]: o for o in out if o["setting"] == n}; assert abs(q["c_dlt"]["diff"] + q["c_none"]["diff"] - q["correct"]["diff"]) < 2e-3
        print(f"{n:10s} 0.8 minus -0.8: correct {q['correct']['diff']:+6.2f} ({q['correct']['se_diff']}) = with DLT {q['c_dlt']['diff']:+6.2f} ({q['c_dlt']['se_diff']}) + without {q['c_none']['diff']:+6.2f} "
              f"({q['c_none']['se_diff']}) | reach {q['reach']['diff']:+6.2f} ({q['reach']['se_diff']}) | again after DLT {q['back']['diff']:+6.2f} ({q['back']['se_diff']}) | after none {q['back0']['diff']:+6.2f} ({q['back0']['se_diff']})")
    with open(H / "FORMAL_CORR_SPLIT.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
