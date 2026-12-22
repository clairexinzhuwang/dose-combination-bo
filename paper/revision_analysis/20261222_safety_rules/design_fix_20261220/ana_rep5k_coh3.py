#!/usr/bin/env python3
"""Analysis of run_rep5k_coh3.py. Measures as ana_paired.py: correct and toxic selection
(% of trials), participants at the target and above the limit (cohort size x cohorts). Every design shares participant k's random numbers with
cKG in trial rep, so differences are paired by trial.
  A -> FORMAL_REP5K.csv: cKG minus each comparator over replicates 0-4999 (and 0-999 for comparison), five main surfaces, 60 participants.
  B -> FORMAL_COH3.csv: cKG in cohorts of three against cKG in cohorts of two (paired), Comb-BOIN12 in cohorts of three (paired) and
       Mozgunov-Jaki in cohorts of three (FORMAL_MJ.csv, own simulator, unpaired).
usage: ana_rep5k_coh3.py A | B"""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC   # noqa: E402
K = ("correct", "best", "toxic", "above"); CK = "cKG-onlineNB-H100"


def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])


def meas(s, r, key, m):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return [100. * (sel in T), m * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), m * sum(bool(ab[j]) for j in al)]


def recs(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if q(r) and lo <= int(r["replicate"]) < hi:
                assert not r.get("error"), (p, r.get("error")); k = int(r["replicate"]); assert k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R), hi - lo); return R


def g(*pat): return sorted(glob.glob(str(H.joinpath(*pat))))


def diff(A, B):
    D = A - B; return D.mean(0), D.std(0, ddof=1) / math.sqrt(len(D))


if sys.argv[1] == "A":
    rows = []; REC = {}
    for n in RF.FIVE:
        s, tau, td = RF.SET[n]; t = f"{tau:.4f}"; _, phi, c, b00, (f, q) = RC.F[n]
        src = {"cKG": (g("out_formal", f"{n}__{CK}__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__{CK}__{t}__fix85__*.csv"), "selected", lambda r: True)}
        for r in ("cEI", "tMSE", "entropy"): src[r] = (g("out_formal", f"{n}__{r}__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__{r}__{t}__fix85__*.csv"), "selected", lambda r: True)
        src["thompson"] = (g("out_more", f"{n}__thompson__{t}__fix85__*.csv"), g("out_rep5k", f"{n}__thompson__{t}__fix85__*.csv"), "selected", lambda r: True)
        src["Comb-BOIN12"] = ([f], g("out_rep5k", f"{n}__CB12-count__{t}__fix85__*.csv"), "contour", lambda r, n=n, q=q: r.get("setting", n) == n and q(r))
        src["CB12-c"] = (g("out_cb12c", f"{n}__*.csv"), g("out_rep5k", f"{n}__CB12-cont__{t}__fix85__*.csv"), "contour", lambda r: True)
        M = {}
        for d, (old, new, key, qq) in src.items():
            R = recs(old, 0, 1000, qq); R.update(recs(new, 1000, 5000)); M[d] = np.array([meas(s, R[i], key, 2.) for i in range(5000)])
        if n == "OSA-severe":
            REC[n] = {d: (old, new, key, qq) for d, (old, new, key, qq) in src.items() if d in ("cKG", "tMSE")}
        for d in [x for x in M if x != "cKG"]:
            row = dict(setting=n, versus=d)
            for lab, N in (("1k", 1000), ("5k", 5000)):
                m, se = diff(M["cKG"][:N], M[d][:N])
                for j, k in enumerate(K):
                    row[f"ckg_{k}_{lab}"] = round(M["cKG"][:N, j].mean(), 6); row[f"other_{k}_{lab}"] = round(M[d][:N, j].mean(), 6)
                    row[f"d_{k}_{lab}"] = round(m[j], 6); row[f"se_{k}_{lab}"] = round(se[j], 6)
                    row[f"ckg_{k}_se_{lab}"] = round(M["cKG"][:N, j].std(ddof=1) / math.sqrt(N), 6); row[f"other_{k}_se_{lab}"] = round(M[d][:N, j].std(ddof=1) / math.sqrt(N), 6)
            rows.append(row)
            print(f"{n:10s} cKG - {d:11s} " + " | ".join(
                f"{k} {row[f'd_{k}_5k']:+6.2f} ({row[f'se_{k}_5k']:.2f}){'*' if abs(row[f'd_{k}_5k']) > 2 * row[f'se_{k}_5k'] else ' '} [1k {row[f'd_{k}_1k']:+.2f}{'*' if abs(row[f'd_{k}_1k']) > 2 * row[f'se_{k}_1k'] else ' '}]"
                for k in K), flush=True)
    out = H / "FORMAL_REP5K.csv"
    s, tau, td = RF.SET["OSA-severe"]; tgt = s["target"]; print("OSA-severe target index", tgt, "targets", s.get("targets"))
    SEL = {}
    for d, (old, new, key, qq) in REC["OSA-severe"].items():
        R = recs(old, 0, 1000, qq); R.update(recs(new, 1000, 5000)); SEL[d] = np.array([int(R[i][key].split()[-1]) for i in range(5000)])
    np.save(H / "REP5K_OSA_SEVERE_SEL.npy", np.vstack([SEL["cKG"], SEL["tMSE"]]))
    print("saved REP5K_OSA_SEVERE_SEL.npy (rows cKG, tMSE; recommended pair index per replicate 0-4999)")
else:
    MJ = {r["setting"]: r for r in csv.DictReader(open(H / "FORMAL_MJ.csv"))}
    rows = []
    for n in RF.FIVE:
        s, tau, td = RF.SET[n]; t = f"{tau:.4f}"
        c3 = recs(g("out_coh3", f"{n}__cKG3-H100__{t}__fix85__*.csv"), 0, 1000); c2 = recs(g("out_formal", f"{n}__{CK}__{t}__fix85__*.csv"), 0, 1000)
        b3 = recs(g("out_cb12_m3", f"{n}__*.csv"), 0, 1000)
        A = np.array([meas(s, c3[i], "selected", 3.) for i in range(1000)]); A2 = np.array([meas(s, c2[i], "selected", 2.) for i in range(1000)])
        B3 = np.array([meas(s, b3[i], "contour", float(b3[i]["m"])) for i in range(1000)])
        row = dict(setting=n)
        for j, k in enumerate(K): row[f"ckg3_{k}"] = round(A[:, j].mean(), 6); row[f"ckg3_{k}_se"] = round(A[:, j].std(ddof=1) / math.sqrt(1000), 6)
        for lab, B in (("ckg2", A2), ("cb12m3", B3)):
            m, se = diff(A, B)
            for j, k in enumerate(K): row[f"{lab}_{k}"] = round(B[:, j].mean(), 6); row[f"d_{lab}_{k}"] = round(m[j], 6); row[f"se_{lab}_{k}"] = round(se[j], 6)
        sc = {"correct": 1, "toxic": 1, "best": 1, "above": 1}
        for k in K:
            mk, sk = float(MJ[n][k]), float(MJ[n][k + "_se"]); row[f"mj3_{k}"] = mk
            row[f"d_mj3_{k}"] = round(row[f"ckg3_{k}"] - mk, 6); row[f"se_mj3_{k}"] = round(math.hypot(row[f"ckg3_{k}_se"], sk), 6)
        rows.append(row)
        for lab in ("ckg2", "cb12m3", "mj3"):
            print(f"{n:10s} cKG-3 - {lab:7s} " + " | ".join(f"{k} {row[f'd_{lab}_{k}']:+6.2f} ({row[f'se_{lab}_{k}']:.2f}){'*' if abs(row[f'd_{lab}_{k}']) > 2 * row[f'se_{lab}_{k}'] else ' '}" for k in K), flush=True)
    out = H / "FORMAL_COH3.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("wrote", out.name)
