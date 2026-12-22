#!/usr/bin/env python3
"""Comb-BOIN12 under two final rules, from stored trials: 'contour' (the version used in the paper) and
'rectangle' (Section 3.2 of Lu et al. 2025: not above the estimated MTD pair in either drug). The trials are the same; only the
recommendation differs, so participants at the target and above the limit are identical.
-> FORMAL_CB12RULE.csv (setting, cohort, version, rule, trials, levels, SEs, cKG minus it with paired SEs)."""
import csv, glob, math, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); sys.dont_write_bytecode = True
import run_fix as RF, run_cb12c as RC, cb12_m3_both as M3   # noqa: E402
K = ("correct", "best", "toxic", "above", "none")
def g(d, p): return sorted(glob.glob(str(H / d / p)))
def recs(paths, lo, hi, q=lambda r: True):
    R = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            k = int(r["replicate"])
            if q(r) and lo <= k < hi: assert not r.get("error") and k not in R, (p, k); R[k] = r
    assert len(R) == hi - lo, (paths[:1], len(R), hi - lo); return R
def meas(s, r, key, m):
    T = set(s.get("targets") or ([s["target"]] if s["target"] is not None and s["target"] >= 0 else [])); ab = np.array(s["above"], bool)
    al = [int(j) for j in r["alloc"].split() if int(j) >= 0]; k = int(r[key].split()[-1])
    return [100. * (k in T), m * sum(j in T for j in al), 100. * (k >= 0 and bool(ab[k])), m * sum(bool(ab[j]) for j in al), 100. * (k < 0)]
rows = []
def add(n, coh, ver, N, C, R, m, s):
    for rule in ("contour", "rectangle"):
        B = np.array([meas(s, R[i], rule, m) for i in range(N)]); D = C[:N] - B; row = dict(setting=n, cohort=coh, version=ver, rule=rule, trials=N)
        for j, k in enumerate(K):
            row[k] = round(B[:, j].mean(), 6); row[k + "_se"] = round(B[:, j].std(ddof=1) / math.sqrt(N), 6); row["ckg_" + k] = round(C[:N, j].mean(), 6)
            row["d_" + k] = round(D[:, j].mean(), 6); row["dse_" + k] = round(D[:, j].std(ddof=1) / math.sqrt(N), 6)
        rows.append(row)
for n in RF.SET:
    s, tau, _ = RF.SET[n]; t = f"{tau:.4f}"; f, q = RC.F[n][4]; five = n in RF.FIVE; N = 5000 if five else 1000
    c = recs(g("out_formal", f"{n}__cKG-onlineNB-H100__{t}__fix85__*.csv"), 0, 1000)
    if five: c.update(recs(g("out_rep5k", f"{n}__cKG-onlineNB-H100__{t}__fix85__*.csv"), 1000, 5000))
    C = np.array([meas(s, c[i], "selected", 2.) for i in range(N)])
    for ver, old, new, qq in (("binary", [f], "CB12-count", lambda r: r.get("setting", n) == n and q(r)), ("continuous", g("out_cb12c", f"{n}__*.csv"), "CB12-cont", lambda r: True)):
        b = recs(old, 0, 1000, qq)
        if five: b.update(recs(g("out_rep5k", f"{n}__{new}__{t}__fix85__*.csv"), 1000, 5000))
        add(n, 2, ver, N, C, b, 2., s)
    if five:
        c3 = recs(g("out_coh3", f"{n}__cKG3-H100__{t}__fix85__*.csv"), 0, 1000); C3 = np.array([meas(s, c3[i], "selected", 3.) for i in range(1000)])
        b3 = recs(g("out_cb12_m3", f"{n}__*.csv"), 0, 1000); s0, phi0, c0, _, _ = RC.F[n]; tb = RC.tab(n)     # the stored files hold only 'contour': replay each trial (deterministic) for both rules
        for i in range(1000):
            r3 = M3.trial_m(s0, phi0, c0, i, tb, 3, both=True); assert r3["alloc"] == b3[i]["alloc"] and str(r3["contour"]) == str(b3[i]["contour"]), (n, i); b3[i]["rectangle"] = r3["rectangle"]
        add(n, 3, "binary", 1000, C3, b3, 3., s)
with open(H / "FORMAL_CB12RULE.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
st = lambda r, k: f"{r['d_' + k]:+.1f}{'*' if abs(r['d_' + k]) > 2 * r['dse_' + k] else ' '}"
bad = []
for r in rows:
    if r["rule"] == "rectangle" or r["setting"] in RF.FIVE: print(f"{r['setting']:10s} m{r['cohort']} {r['version']:10s} {r['rule']:9s} correct {r['correct']:5.1f} toxic {r['toxic']:5.1f} none {r['none']:4.1f} | cKG minus: correct {st(r,'correct')} toxic {st(r,'toxic')} target {st(r,'best')} above {st(r,'above')}")
    sig = lambda k: 0 if abs(r["d_" + k]) <= 2 * r["dse_" + k] else (1 if r["d_" + k] > 0 else -1)
    if r["setting"] in RF.FIVE and sig("correct") < 0 and not (sig("toxic") < 0 or sig("above") < 0): bad.append((r["setting"], r["cohort"], r["version"], r["rule"], "more correct without more toxic or exposure"))
    if r["setting"] in RF.FIVE and sig("toxic") > 0 and not (sig("correct") > 0 or sig("above") < 0): bad.append((r["setting"], r["cohort"], r["version"], r["rule"], "less toxic at no cost"))
print("exceptions to the no-dominance sentence on the five surfaces:", bad or "none")
