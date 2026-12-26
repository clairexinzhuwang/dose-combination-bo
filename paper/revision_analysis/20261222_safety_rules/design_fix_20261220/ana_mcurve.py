#!/usr/bin/env python3
"""M curve: cKG-onlineNB-H100, fix85, five main scenarios, M = default + k sf for k in -2, -1, -0.5, 0, +0.5, +1, +2; and
Appendix D: cKG (formal, 1,000 trials) against Comb-BOIN12 given the continuous efficacy values (out_cb12c, our version), all 22 scenarios.
Measures as in ana_formal.py. Writes FORMAL_MCURVE.csv, FORMAL_MCURVE_VS.csv, FORMAL_APPD.csv; prints MCURVE.out.
usage: ana_mcurve.py [appd]; with appd, only FORMAL_APPD.csv is written."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import run_fix as RF   # noqa: E402
OUT = H / "out_formal"; CK = "cKG-onlineNB-H100"; FIVE = list(RF.FIVE); M_ = ("correct", "best", "toxic", "above", "none")
KV = [(-2., "fix85-Mk-2sd"), (-1., "fix85-Mdown1sd"), (-.5, "fix85-Mk-0.5sd"), (0., "fix85"), (.5, "fix85-Mk+0.5sd"), (1., "fix85-Mup1sd"), (2., "fix85-Mk+2sd")]
def load(pat, nmax=1000):
    R = {}
    for f in glob.glob(str(pat)):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < nmax: k = int(r["replicate"]); assert k not in R, (pat, k); R[k] = r
    return R
def tg(s): T = s.get("targets"); return set(T if T is not None else [s["target"]])
def meas(s, r, key="selected"):
    T = tg(s); ab = np.array(s["above"], bool); al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; sel = int(r[key].split()[-1])
    return np.array([100. * (sel in T), 2. * sum(j in T for j in al), 100. * (sel >= 0 and bool(ab[sel])), 2. * sum(bool(ab[j]) for j in al), 100. * (sel < 0)])
def X(s, R, key="selected"): return np.array([meas(s, R[i], key) for i in sorted(R)])
def ms(A): return A.mean(0), A.std(0, ddof=1) / math.sqrt(len(A))
def wcsv(name, rows):
    with open(H / name, "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
T1 = {(r["setting"], r["design"]): r for r in csv.DictReader(open(H / "FORMAL_TABLE1.csv"))}
if sys.argv[1:] != ["appd"]:
    print("[M curve] cKG, M = default + k outcome SDs: correct / at target / toxic / above (SE of correct, toxic); paired difference from k = 0")
    rows, vs, ends, steps = [], [], [], []
    for n in FIVE:
        s, tau, td = RF.SET[n]; base = load(OUT / f"{n}__{CK}__{tau:.4f}__fix85__*.csv"); pts = []
        for k, v in KV:
            R = load(OUT / f"{n}__{CK}__{tau:.4f}__{v}__*.csv")
            if len(R) < 1000: print(f"  {n:11s} k={k:+.1f} incomplete ({len(R)} trials), skipped"); continue
            A = X(s, R); m, se = ms(A)
            ids = sorted(set(R) & set(base)); D = np.array([meas(s, R[i]) - meas(s, base[i]) for i in ids]); dm, dse = ms(D)
            rows.append(dict(setting=n, k=k, variant=v, M=round(float(R[ids[0]]["M"]) if "M" in R[ids[0]] else float("nan"), 4), trials=len(A),
                             **{M_[t]: round(m[t], 4) for t in range(4)}, **{f"{M_[t]}_se": round(se[t], 4) for t in range(4)},
                             **{f"d_{M_[t]}": round(dm[t], 4) for t in range(4)}, **{f"dse_{M_[t]}": round(dse[t], 4) for t in range(4)}))
            pts.append((k, m[2], m[0], se[2], se[0])); print(f"  {n:11s} k={k:+.1f} n={len(A)} {m[0]:5.1f} ({se[0]:.1f}) / {m[1]:5.1f} / {m[2]:5.1f} ({se[2]:.1f}) / {m[3]:5.1f} | vs k=0: correct {dm[0]:+.1f} ({dse[0]:.1f}) toxic {dm[2]:+.1f} ({dse[2]:.1f})")
        Rk = {k: load(OUT / f"{n}__{CK}__{tau:.4f}__{v}__*.csv") for k, v in KV}
        full = [k for k, v in KV if len(Rk[k]) >= 1000]                     # paired lowest-v-highest M and adjacent steps
        def pdiff(ka, kb):
            ids = sorted(set(Rk[ka]) & set(Rk[kb])); D = np.array([meas(s, Rk[kb][i]) - meas(s, Rk[ka][i]) for i in ids]); dm, dse = ms(D)
            return dict(setting=n, k_from=ka, k_to=kb, trials=len(ids), **{f"d_{M_[t]}": round(dm[t], 4) for t in range(4)}, **{f"dse_{M_[t]}": round(dse[t], 4) for t in range(4)})
        if len(full) >= 2:
            ends.append(pdiff(full[0], full[-1])); steps += [pdiff(a, b) for a, b in zip(full, full[1:])]
        for d in ("cEI", "tMSE", "entropy", "Comb-BOIN12"):
            if d == "Comb-BOIN12":
                import run_cb12c as RC
                p_, q_ = RC.F[n][4]; Bc = [r for r in csv.DictReader(open(p_)) if r["setting"] == n and q_(r) and int(r["replicate"]) < 1000]
                Cm = np.array([meas(s, r, "contour") for r in Bc]); cm, cse = ms(Cm); paired = False
            else:
                Rd = load(OUT / f"{n}__{d}__{tau:.4f}__fix85__*.csv"); cm, cse = ms(X(s, Rd)); paired = True
            out = []
            for k, v in KV:
                R = Rk[k]
                if len(R) < 1000: continue
                if paired:
                    D = np.array([meas(s, R[i]) - meas(s, Rd[i]) for i in sorted(set(R) & set(Rd))]); dm, dse = ms(D)
                else:
                    m, se = ms(X(s, R)); dm, dse = m - cm, np.sqrt(se ** 2 + cse ** 2)
                nw = dm[0] >= -2 * dse[0] and dm[2] <= 2 * dse[2]; bt = dm[0] > 2 * dse[0] or dm[2] < -2 * dse[2]
                out.append((k, dm[0], dse[0], dm[2], dse[2], nw, nw and bt))
                vs.append(dict(setting=n, comparator=d, k=k, comp_correct=round(cm[0], 4), comp_toxic=round(cm[2], 4), d_correct=round(dm[0], 4), se_correct=round(dse[0], 4),
                               d_toxic=round(dm[2], 4), se_toxic=round(dse[2], 4), paired=paired, no_worse_both=nw, better_on_one=bool(nw and bt)))
            print(f"    {d:12s} ({cm[0]:.1f} correct, {cm[2]:.1f} toxic): k no worse on both = {[f'{o[0]:+.1f}' for o in out if o[5]]}; of these better on one = {[f'{o[0]:+.1f}' for o in out if o[6]]}")
    wcsv("FORMAL_MCURVE.csv", rows); wcsv("FORMAL_MCURVE_VS.csv", vs)
    if ends: wcsv("FORMAL_MCURVE_ENDS.csv", ends); wcsv("FORMAL_MCURVE_STEPS.csv", steps)
print("\n[Appendix D] cKG (formal) v Comb-BOIN12 given the continuous efficacy (out_cb12c), paired by trial; Comb-BOIN12 published (binary) beside")
AD = []
for n in RF.SET:
    s, tau, td = RF.SET[n]; ck = load(OUT / f"{n}__{CK}__{tau:.4f}__fix85__*.csv")
    cc = {}
    for f in glob.glob(str(H / "out_cb12c" / f"{n}__*.csv")):
        for r in csv.DictReader(open(f)):
            if int(r["replicate"]) < 1000: cc[int(r["replicate"])] = r
    if len(ck) < 1000 or len(cc) < 1000: print(f"  {n}: incomplete (cKG {len(ck)}, continuous {len(cc)})"); continue
    A, B = X(s, ck), X(s, cc, "contour"); ma, sa = ms(A); mb, sb = ms(B); d = ma - mb; assert set(ck) == set(cc); se = ms(A - B)[1]   # paired by trial
    pub = T1.get((n, "Comb-BOIN12"))
    AD.append(dict(setting=n, **{f"ckg_{M_[t]}": round(ma[t], 4) for t in range(5)}, **{f"cc_{M_[t]}": round(mb[t], 4) for t in range(5)},
                   **{f"d_{M_[t]}": round(d[t], 4) for t in range(5)}, **{f"se_{M_[t]}": round(se[t], 4) for t in range(5)}))
    print(f"  {n:11s} cKG {ma[0]:.1f}/{ma[1]:.1f}/{ma[2]:.1f}/{ma[3]:.1f} | continuous Comb-BOIN12 {mb[0]:.1f}/{mb[1]:.1f}/{mb[2]:.1f}/{mb[3]:.1f} | diff correct {d[0]:+.1f} ({se[0]:.1f}) toxic {d[2]:+.1f} ({se[2]:.1f}) none {d[4]:+.1f}")
if AD: wcsv("FORMAL_APPD.csv", AD)
