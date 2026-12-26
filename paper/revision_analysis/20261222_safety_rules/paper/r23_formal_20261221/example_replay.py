#!/usr/bin/env python3
"""The worked trial of Section 3.4 and Appendix F, replayed from the stored record: the first cKG trial in severe sleep apnea that recommended the target.
The posteriors come from the model classes of the simulation code; the admissible set, the score and its two terms are recomputed here, and every choice and
every recommendation must equal the stored one. No new trial is simulated.
Writes EXAMPLE_PATH.csv (one row per cohort), EXAMPLE_DECISION.csv (every admissible pair at the decision for cohort 17) and EXAMPLE_SUMMARY.csv. usage: python3 -B example_replay.py"""
import csv, glob, math, os, sys, types
from pathlib import Path
os.environ["NUMBA_CACHE_DIR"] = os.path.join(__import__("tempfile").gettempdir(), "numba_cache"); sys.dont_write_bytecode = True
import numpy as np
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_formal as FM, engine_split_v3 as V   # noqa: E402
C, E, RV = V.C, V.E, FM.NB.R; n = "OSA-severe"; S, tau0, tau1 = FM.RF.SET[n]; e, h, sf, tgt = np.asarray(S["e"], float), np.asarray(S["h"], float), float(S["sf"]), int(S["target"])
T = {int(r["replicate"]): r for p in ("out_formal", "out_rep5k") for f in glob.glob(str(D / p / f"{n}__cKG-onlineNB-H100__{tau0:.4f}__fix85__*.csv")) for r in csv.DictReader(open(f))}; assert sorted(T) == list(range(5000))
def path(r): return [int(v) for v in r["alloc"].split() if int(v) >= 0]
def final(r): return int(r["selected"].split()[-1])
hit = [final(T[r]) == tgt for r in range(5000)]; first = hit.index(True); row = T[first]; a = path(row); z = np.random.default_rng(first).standard_normal(120).reshape(-1, 2); E.configure(S)
lev = np.array(S["levels"]); up = (lev[:, None] <= lev[None]).all(2); step = np.abs(lev[:, None] - lev[None]).sum(2) == 1; ids = np.arange(len(lev)); name = lambda j: f"{2.5 * lev[j][0]:g} and {25 * lev[j][1]:g}"
nn, kk, gone, X, Y, th, ls, P, DEC, allkg, short = np.zeros(len(lev)), np.zeros(len(lev)), np.zeros(len(lev), bool), [], [], None, None, [], [], [], []; last = []
for c, j in enumerate(a):
    y = int((z[2 * c:2 * c + 2, 1] > -h[j]).sum()); f = [e[j] + sf * z[i, 0] for i in (2 * c, 2 * c + 1)]; nn[j] += 2; kk[j] += y; X += [E.G[j]] * 2; Y += f; r = dict(cohort=c + 1, pair=name(j), dlts=y, mean_fall=round(float(np.mean(f)), 4), P="", own="", recommendation="", mu_rec="", P_rec="", eliminated="")
    last = (last if c == 1 else []) + ([j] if y else []); P.append(r)
    if c == 0: continue
    ex = nn > 0; at = np.flatnonzero(ex); eff = C.Eff(np.array(X), np.array(Y), theta0=th); th = eff.theta; tox = C.Tox(at, nn[at], kk[at], ls0=ls); ls = tox.ls; own = np.array([V.own_pf(S, nn[q], kk[q]) if ex[q] else 0. for q in ids])
    new = np.zeros(len(lev), bool)
    for q in np.flatnonzero(ex & (nn >= 3) & (1 - tox.pf >= .95)): new |= up[q] & ~gone
    for q in S["start"]:
        if ex[q] and nn[q] >= 3 and 1 - tox.pf[q] >= .85: new |= up[q] & ~gone
    gone |= new; ok = ex & ~gone & (tox.pf >= tau0); rec = int(np.argmax(np.where(ok, eff.mu, -np.inf))) if ok.any() else -1
    assert rec == int(row["selected"].split()[c - 1]), (c + 1, rec); r.update(P=round(float(tox.pf[j]), 5), own=round(float(own[j]), 5), recommendation=name(rec) if rec >= 0 else "", mu_rec=round(float(eff.mu[rec]), 4), P_rec=round(float(tox.pf[rec]), 5), eliminated="; ".join(name(q) for q in np.flatnonzero(new)))
    if c == len(a) - 1: break
    coh = np.ones(len(lev), bool)
    for q in last: coh &= ~(up[q] & (ids != q))
    adm = ((~ex) & (step & up)[ex].any(0) & (tox.pf >= tau0) | ex & (tox.pf >= tau1) & (own >= tau1)) & coh & ~gone; L = 30 - (c + 1) - 1; kg = RV.product(types.SimpleNamespace(mu=eff.mu - 0., cov=eff.cov, noise_var=eff.noise_var), tox, ex & ~gone, adm)
    one = eff.mu * tox.pf; sc = one + (L + 50) * kg; m = sc[adm].max(); pick = int(np.flatnonzero(adm & (sc >= m - max(1e-3 * abs(m), 1e-9 * math.sqrt(eff.noise_var))))[0]); assert pick == a[c + 1], (c + 2, pick, a[c + 1])
    allkg += list(kg[adm]); short += list((L + 50) * kg[adm]); two = np.sort(sc[adm])[::-1]; r["margin"] = float(two[0] - two[1]) if len(two) > 1 else float("inf")
    if c + 2 == 17:
        for q in sorted(np.flatnonzero(adm), key=lambda q: -sc[q]): DEC.append(dict(pair=name(q), treated="Yes" if ex[q] else "No", mu=round(float(eff.mu[q]), 5), P=round(float(tox.pf[q]), 5), first_term=round(float(one[q]), 5), KG=round(float(kg[q]), 6), weight=L + 50, second_term=round(float((L + 50) * kg[q]), 5), score=round(float(sc[q]), 5)))
low = -min(short); at_t = [2 * path(T[r]).count(tgt) for r in range(5000)]; ev = [int(float(T[r]["events"])) for r in range(5000)]; nf = ag = rc = 0
for r in range(5000):
    al = path(T[r])
    if tgt not in al: continue
    i = al.index(tgt); zz = np.random.default_rng(r).standard_normal(120).reshape(-1, 2)
    if (zz[2 * i:2 * i + 2, 1] > -h[tgt]).any(): nf += 1; ag += al.count(tgt) > 1; rc += hit[r]
top = h > float(__import__("scipy.special", fromlist=["ndtri"]).ndtri(S["phi"])) + 1e-9
SUM = dict(replicate=first, pct_recommending_target=round(100 * np.mean(hit), 4), at_target=at_t[first], above_limit=2 * int(sum(top[j] for j in a)), dlts=int(sum(p["dlts"] for p in P)), mu_final=P[-1]["mu_rec"], P_final=P[-1]["P_rec"], kg_values=len(allkg), kg_below_zero=int(sum(k < 0 for k in allkg)), kg_lowest=round(min(allkg), 6),
           largest_shortfall_in_score=round(low, 5), cohorts_with_smaller_margin=" ".join(str(p["cohort"] + 1) for p in P if p.get("margin", 9e9) < low), at_target_if_recommended=round(float(np.mean([t for t, x in zip(at_t, hit) if x])), 4), dlts_if_recommended=round(float(np.mean([t for t, x in zip(ev, hit) if x])), 4),
           median_at_target=float(np.median(at_t)), mean_at_target=round(float(np.mean(at_t)), 4), trials_with_dlt_in_first_cohort_at_target=nf, pct_treated_again=round(100 * ag / nf, 4), pct_recommended=round(100 * rc / nf, 4))
for f, R in (("EXAMPLE_PATH.csv", [{k: v for k, v in p.items() if k != "margin"} for p in P]), ("EXAMPLE_DECISION.csv", DEC), ("EXAMPLE_SUMMARY.csv", [SUM])):
    with open(H / f, "w", newline="") as fh: w = csv.DictWriter(fh, list(R[0]), lineterminator="\n"); w.writeheader(); w.writerows(R)
print(SUM); print(len(DEC), "admissible pairs at the decision for cohort 17"); [print(d) for d in DEC[:5]]
