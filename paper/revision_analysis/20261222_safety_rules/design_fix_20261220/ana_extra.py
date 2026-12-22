#!/usr/bin/env python3
"""Extra measures from the stored formal-run records, no new trials.
Per design and scenario, 1,000 trials each (seeds 0-999; Comb-BOIN12 its stored 1,000):
  loss_all : true efficacy of the target minus that of the recommended pair, mean over trials with a recommendation (natural units:
             events per hour in sleep apnea, percentage points of tumor change in cancer, response-rate percentage points on the grids,
             where the response rate of a pair is Phi(e));
  loss_acc : the same over trials that recommend an acceptable pair;
  n_rec    : participants given the recommended pair (mean over trials with a recommendation); ge6 : % of those trials with >= 6;
  none     : % of trials without a recommendation;  dlt : mean number of DLTs in the trial.
Writes FORMAL_EXTRA.csv and prints a table. Paired cKG-minus-design SEs for loss_all over trials where both recommend."""
import csv, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
import glob
OUT = H / "out_formal"; FIVE = list(RF.FIVE); ALL = list(RF.SET)
DES = {"cKG": "cKG-onlineNB-H100", "cEI": "cEI", "tMSE": "tMSE", "entropy": "entropy"}


def load(pat):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < 1000: R[int(r["replicate"])] = r
    return R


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


rows = []
for n in ALL:
    s, tau, td = RF.SET[n]; PP = {}
    for d, rule in DES.items():
        R = load(OUT / f"{n}__{rule}__{tau:.4f}__fix85__*.csv"); PP[d], m = summarise(s, R, "selected"); rows.append(dict(setting=n, design=d, **m))
    p, q = RC.F[n][4]; R = {int(r["replicate"]): r for r in csv.DictReader(open(p)) if r["setting"] == n and q(r) and int(r["replicate"]) < 1000}
    _, m = summarise(s, R, "contour"); rows.append(dict(setting=n, design="Comb-BOIN12", **m))
    for d in ("cEI", "tMSE", "entropy"):
        ids = [i for i in PP["cKG"] if i in PP[d] and PP["cKG"][i]["rec"] and PP[d][i]["rec"]]
        D = np.array([PP["cKG"][i]["loss"] - PP[d][i]["loss"] for i in ids]); dd = np.array([PP["cKG"][i]["dlt"] - PP[d][i]["dlt"] for i in PP["cKG"] if i in PP[d]])
        rows.append(dict(setting=n, design=f"cKG-{d}", trials=len(ids), loss_all=D.mean(), loss_all_se=D.std(ddof=1) / math.sqrt(len(D)), dlt=dd.mean(), dlt_se=dd.std(ddof=1) / math.sqrt(len(dd))))
keys = ["setting", "design", "trials", "loss_all", "loss_all_se", "loss_acc", "loss_acc_se", "n_rec", "ge6", "none", "dlt", "dlt_se"]
with open(H / "FORMAL_EXTRA.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys, extrasaction="ignore", lineterminator="\n"); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k in keys})
f = lambda v: "   -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:6.2f}"
print(f"{'setting':10s} {'design':12s} {'loss_all':>8s} {'(se)':>6s} {'loss_acc':>8s} {'n_rec':>6s} {'ge6%':>6s} {'none%':>6s} {'DLTs':>6s} {'(se)':>6s}")
for r in rows:
    print(f"{r['setting']:10s} {r['design']:12s} {f(r.get('loss_all'))}  {f(r.get('loss_all_se'))} {f(r.get('loss_acc'))} {f(r.get('n_rec'))} {f(r.get('ge6'))} {f(r.get('none'))} {f(r.get('dlt'))} {f(r.get('dlt_se'))}")
