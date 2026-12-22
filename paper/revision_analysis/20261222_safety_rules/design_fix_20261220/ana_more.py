#!/usr/bin/env python3
"""Greedy and Thompson sampling (out_more/, run_more.py) at 20 to 60 participants, with the conventions of ana_size.py
(per-trial measures, selection at the look after the first N participants: neither score depends on the planned total), and cKG minus each
at every N, paired by replicate (cKG: out_size for N < 60, out_formal for N = 60; same per-participant random numbers). Writes
FORMAL_MORE.csv and FORMAL_MORE_DIFF.csv."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF   # noqa: E402
FIVE = list(RF.FIVE); SIZES = (20, 30, 40, 50, 60); PSI = math.log(2); CK = "cKG-onlineNB-H100"
K = ["correct", "toxic", "none", "best", "above", "loss"]; SC = np.array([100, 100, 100, 1, 1, 1], float)
def load(pat):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < 1000: k = int(r["replicate"]); assert k not in R; R[k] = r
    return R
def per(s, al, sel):
    e = np.asarray(s["e"], float); h = np.asarray(s["h"], float); ab = np.array(s["above"], bool); T = set(s["targets"]) if s.get("targets") else {s["target"]}
    et = max(e[list(T)]); acc = np.flatnonzero(~ab); rngx = max(et - e[acc]); al = [j for j in al if j >= 0]
    if sel < 0: loss = 1.0
    elif ab[sel]: loss = math.exp(PSI * (h[sel] - norm.ppf(float(s["phi"]))))
    else: loss = (et - e[sel]) / rngx if rngx > 0 else 0.0
    return [sel in T, sel >= 0 and bool(ab[sel]), sel < 0, 2 * sum(j in T for j in al), 2 * sum(bool(ab[j]) for j in al), loss]
def cut(s, R, N, k0):
    i = (N - 2 * k0) // 2; return np.array([per(s, [int(x) for x in R[q]["alloc"].split()][:N // 2], int(R[q]["selected"].split()[i])) for q in range(1000)], float)
rows, diffs, errs = [], [], 0
for n in FIVE:
    s, tau, td = RF.SET[n]; k0 = len(s["start"])
    ck60 = load(H / "out_formal" / f"{n}__{CK}__{tau:.4f}__fix85__*.csv")
    for d in ("greedyM", "thompson"):
        R = load(H / "out_more" / f"{n}__{d}__{tau:.4f}__fix85__*.csv"); assert len(R) == 1000, (n, d, len(R))
        for N in SIZES:
            P = cut(s, R, N, k0); m = P.mean(0) * SC; se = P.std(0, ddof=1) / math.sqrt(1000) * SC
            rows.append(dict(setting=n, design=d, N=N, trials=1000, **dict(zip(K, m)), **{k + "_se": v for k, v in zip(K, se)}))
            if N == 60: Q = np.array([per(s, [int(x) for x in ck60[q]["alloc"].split()], int(ck60[q]["selected"].split()[-1])) for q in range(1000)], float)
            else:
                C = load(H / "out_size" / f"{n}__{CK}__N{N}__*.csv"); assert len(C) == 1000, (n, N, len(C))
                Q = np.array([per(s, [int(x) for x in C[q]["alloc"].split()], int(C[q]["selected"].split()[-1])) for q in range(1000)], float)
            D = (Q - P) * SC; dm = D.mean(0); ds = D.std(0, ddof=1) / math.sqrt(1000)
            diffs.append(dict(setting=n, versus=d, N=N, **{"d_" + k: v for k, v in zip(K, dm)}, **{"se_" + k: v for k, v in zip(K, ds)}))
def w(name, rr):
    with open(H / name, "w", newline="") as fh:
        x = csv.DictWriter(fh, list(rr[0]), lineterminator="\n"); x.writeheader(); x.writerows({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rr)
w("FORMAL_MORE.csv", rows); w("FORMAL_MORE_DIFF.csv", diffs)
star = lambda d, s: "*" if abs(d) > 2 * s else " "
for r in diffs:
    if r["N"] == 60:
        print(f"{r['setting']:11s} cKG - {r['versus']:9s} " + " | ".join(f"{k} {r['d_' + k]:+6.1f} ({r['se_' + k]:.1f}){star(r['d_' + k], r['se_' + k])}" for k in ("correct", "best", "toxic", "above", "none")))
for r in rows:
    if r["N"] == 60: print(f"{r['setting']:11s} {r['design']:9s} correct {r['correct']:5.1f} best {r['best']:5.1f} toxic {r['toxic']:5.1f} above {r['above']:5.1f} none {r['none']:4.1f}")
# Mechanism, as ana_formal.py [8] and ana_extra.py: share of cohorts after the start given to the pair the design would recommend at that
# moment; participants at the final pick (trials with a recommendation); mean DLTs per trial.
ME = []
for n in FIVE:
    s, tau, td = RF.SET[n]; k0 = len(s["start"])
    for d in ("greedyM", "thompson"):
        R = load(H / "out_more" / f"{n}__{d}__{tau:.4f}__fix85__*.csv"); hit = tot2 = 0; npk = []; dl = []
        for r in R.values():
            al = [int(j) for j in r["alloc"].split()]; se_ = [int(j) for j in r["selected"].split()]; dl.append(float(r["events"]))
            for t in range(len(se_) - 1):
                if k0 + t < len(al) and al[k0 + t] >= 0 and se_[t] >= 0: tot2 += 1; hit += al[k0 + t] == se_[t]
            if se_[-1] >= 0: npk.append(2 * al.count(se_[-1]))
        ME.append(dict(setting=n, design=d, share_current_pick=100 * hit / tot2, participants_at_pick=float(np.mean(npk)), dlt=float(np.mean(dl)), dlt_se=float(np.std(dl, ddof=1) / math.sqrt(len(dl)))))
        print(f"{n:11s} {d:9s} share to current pick {100 * hit / tot2:5.1f}% | participants at pick {np.mean(npk):5.1f} | DLTs {np.mean(dl):5.2f}")
w("FORMAL_MORE_MECH.csv", ME)
# Efficacy shortfall and DLTs per trial, ana_extra.py's definitions copied verbatim (eff, per_trial, summarise); writes FORMAL_MORE_EXTRA.csv.
def eff(s):
    e = np.asarray(s["e"], float)
    return 100 * norm.cdf(e) if s["name"].startswith("CB12-") else e
def per_trial(s, r, key):
    e = eff(s); T = list(s["targets"] if s.get("targets") is not None else [s["target"]]); et = e[T].max() if len(T) else np.nan; ab = np.array(s["above"], bool)
    al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    if sel < 0: return dict(rec=0, loss=np.nan, acc=0, n=np.nan, dlt=float(r["events"]))
    return dict(rec=1, loss=et - e[sel], acc=int(not ab[sel]), n=2.0 * sum(j == sel for j in al), dlt=float(r["events"]))
def summarise(s, R, key):
    P = {i: per_trial(s, R[i], key) for i in sorted(R)}
    rec = [p for p in P.values() if p["rec"]]; acc = [p for p in rec if p["acc"]]; se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
    la = [p["loss"] for p in rec]; lc = [p["loss"] for p in acc]; nn = [p["n"] for p in rec]; dl = [p["dlt"] for p in P.values()]
    return P, dict(trials=len(P), loss_all=np.mean(la), loss_all_se=se(la), loss_acc=np.mean(lc) if lc else np.nan, loss_acc_se=se(lc),
                   n_rec=np.mean(nn), ge6=100 * np.mean([x >= 6 for x in nn]), none=100 * (1 - len(rec) / len(P)), dlt=np.mean(dl), dlt_se=se(dl))
EX = []
for n in FIVE:
    s, tau, td = RF.SET[n]; Pc, mc = summarise(s, load(H / "out_formal" / f"{n}__{CK}__{tau:.4f}__fix85__*.csv"), "selected")
    for d in ("greedyM", "thompson"):
        Pd, m = summarise(s, load(H / "out_more" / f"{n}__{d}__{tau:.4f}__fix85__*.csv"), "selected"); EX.append(dict(setting=n, design=d, **m))
        dd = np.array([Pc[i]["dlt"] - Pd[i]["dlt"] for i in Pc]); EX.append(dict(setting=n, design=f"cKG-{d}", trials=len(dd), dlt=dd.mean(), dlt_se=dd.std(ddof=1) / math.sqrt(len(dd))))
        print(f"{n:11s} {d:9s} shortfall {m['loss_acc']:6.2f} DLTs {m['dlt']:5.2f} | cKG minus: DLTs {dd.mean():+5.2f} ({dd.std(ddof=1) / math.sqrt(len(dd)):.2f}) | cKG DLTs {mc['dlt']:5.2f}")
keys = ["setting", "design", "trials", "loss_all", "loss_all_se", "loss_acc", "loss_acc_se", "n_rec", "ge6", "none", "dlt", "dlt_se"]
with open(H / "FORMAL_MORE_EXTRA.csv", "w", newline="") as fh:
    x = csv.DictWriter(fh, keys, lineterminator="\n", extrasaction="ignore"); x.writeheader(); x.writerows({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in EX)
