#!/usr/bin/env python3
"""Worked example for the paper: one stored simulated trial of cKG (cKG-onlineNB-H100, design fix85, 60
participants) followed cohort by cohort. The trial is replayed with the code of record; nothing in an engine is edited. Recording wrappers around
C.scores and C.final keep what the engine computed at every decision; the replay must return the stored record (alloc, selected, events), or the
script stops. Which trial: replicate REP of surface NAME. The paper uses replicate 7 of severe sleep apnea (arguments OSA-severe 7),
the first stored trial that recommended the target (EXAMPLE_CONTEXT.csv places it among the 5,000).
Writes EXAMPLE_PATH.csv (one row per cohort), EXAMPLE_DECISIONS.csv (one row per admissible pair at every decision) and EXAMPLE_SUMMARY.txt.
usage: trace_example.py [NAME REP]"""
import csv, sys, types
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; DF = H.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); sys.dont_write_bytecode = True
import run_fix as RF, engine_split_v3 as V   # noqa: E402
import run_formal as FM   # noqa: E402
NAME, REP = (sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else ("OSA-severe", 0)
C, NB, CK, HH = V.C, FM.NB, FM.CK, 100.
s, tau0, tau1 = RF.SET[NAME]; lev = np.array(s["levels"]); e = np.asarray(s["e"], float); h = np.asarray(s["h"], float); sf = float(s["sf"]); ab = np.array(s["above"], bool)
T = set(s.get("targets") or [s["target"]]); from scipy.special import ndtr   # noqa: E402
LOOKS, DEC = [], []; _sc, _fi = C.scores, C.final


def scores(rule, eff, tox, tau, ex, adm):
    out = _sc(rule, eff, tox, tau, ex, adm); M = NB.NB_M[0]; L = NB.O.left(tox)
    e2 = types.SimpleNamespace(mu=eff.mu - M, cov=eff.cov, noise_var=eff.noise_var); kg = NB.R.product(e2, tox, ex, adm); first = e2.mu * tox.pf
    assert np.allclose(np.asarray(out)[adm], (first + (L + HH / 2) * kg)[adm], rtol=0, atol=1e-10), "score is not first term + (L + H/2) KG"
    DEC.append(dict(L=L, mu=np.array(eff.mu), pf=np.array(tox.pf), kg=np.array(kg), first=np.array(first), score=np.array(out), adm=np.array(adm), live=np.array(ex), n=float(np.sum(tox.n)))); return out


def final(mu, pf, tau, ex):
    out = _fi(mu, pf, tau, ex); LOOKS.append(dict(mu=np.array(mu), pf=np.array(pf), live=np.array(ex), pick=out)); return out


C.scores, C.final = scores, final
row = FM.trial(NAME, CK, "fix85", REP); C.scores, C.final = _sc, _fi
held = RF.stored(DF / "out_formal" / f"{NAME}__{CK}__{tau0:.4f}__fix85__*.csv", REP)
F = ["alloc", "selected", "sel_fallback", "assigned_by_score", "events", "given_up", "given_up_seq", "stopped"]
assert all(str(row[k]) == str(held[k]) for k in F), [k for k in F if str(row[k]) != str(held[k])]

g = np.random.default_rng(REP).standard_normal(120).reshape(-1, 2)              # the engine's draws: column 0 efficacy deviation, column 1 latent DLT variable
alloc = [int(j) for j in row["alloc"].split()]; sel = [int(j) for j in row["selected"].split()]; hit = [int(x) for x in row["assigned_by_score"].split()]
k0 = len(s["start"]); n = np.zeros(len(e)); k = np.zeros(len(e)); path = []
gone_at = {}
for tok in row["given_up_seq"].split():
    j, at = tok.rstrip("s").split("@"); gone_at.setdefault(int(at) // 2, []).append(int(j))
dose = lambda j: (2.5 * lev[j, 0], 25 * lev[j, 1])
for c, j in enumerate(alloc):
    if j < 0: break
    z = g[2 * c:2 * c + 2]; dl = int((z[:, 1] > -h[j]).sum()); y = e[j] + sf * z[:, 0]; n[j] += 2; k[j] += dl
    lk = c - k0 + 1                                                            # index of the look made after this cohort (the first look follows the starting cohorts)
    r = dict(cohort=c + 1, pair=j, aroxybutynin_mg=dose(j)[0], atomoxetine_mg=dose(j)[1], true_dlt_prob=round(float(ndtr(h[j])), 4), true_efficacy=round(float(e[j]), 3),
             kind="target" if j in T else ("above limit" if ab[j] else "acceptable"), dlts=dl, efficacy_1=round(float(y[0]), 2), efficacy_2=round(float(y[1]), 2),
             assigned_by="start" if c < k0 else ("score" if hit[c - k0] else "fallback"), n_at_pair=int(n[j]), dlts_at_pair=int(k[j]))
    if lk >= 0:
        L_ = LOOKS[lk]; a = sel[lk]
        r.update(recommended=a, rec_aroxybutynin_mg=dose(a)[0] if a >= 0 else "", rec_atomoxetine_mg=dose(a)[1] if a >= 0 else "", mu_recommended=round(float(L_["mu"][a]), 2) if a >= 0 else "",
                 P_recommended=round(float(L_["pf"][a]), 3) if a >= 0 else "", mu_assigned=round(float(L_["mu"][j]), 2), P_assigned=round(float(L_["pf"][j]), 3),
                 own_P_assigned=round(V.own_pf(s, n[j], k[j]), 3), eliminated_now=" ".join(map(str, gone_at.get(c + 1, []))))
    path.append(r)
fields = list(path[-1])
with open(H / "EXAMPLE_PATH.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fields, lineterminator="\n", restval=""); w.writeheader(); w.writerows(path)

rows = []
for d, D in enumerate(DEC):                                                     # decision d chooses the pair of cohort k0 + d + 1
    c = k0 + d + 1; ch = alloc[c - 1]; ad = np.flatnonzero(D["adm"]); bf = ad[np.argmax(D["first"][ad])]
    for j in ad:
        rows.append(dict(for_cohort=c, cohorts_left_after=D["L"], pair=int(j), aroxybutynin_mg=dose(j)[0], atomoxetine_mg=dose(j)[1], treated=int(bool(D["live"][j])), mu=round(float(D["mu"][j]), 3),
                         P=round(float(D["pf"][j]), 4), first_term=round(float(D["first"][j]), 4), KG=round(float(D["kg"][j]), 5), weight=D["L"] + HH / 2,
                         second_term=round(float((D["L"] + HH / 2) * D["kg"][j]), 4), score=round(float(D["score"][j]), 4), chosen=int(j == ch), largest_first_term=int(j == bf)))
with open(H / "EXAMPLE_DECISIONS.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

import collections, glob   # noqa: E402  which trial: the recommendations of all stored trials of this surface (replicates 0-4999)
ALL = {}
for d_ in ("out_formal", "out_rep5k"):
    for f in glob.glob(str(DF / d_ / f"{NAME}__{CK}__{tau0:.4f}__fix85__*.csv")):
        for r_ in csv.DictReader(open(f)): ALL[int(r_["replicate"])] = int(r_["selected"].split()[-1])
assert sorted(ALL) == list(range(5000)), len(ALL)
cnt = collections.Counter(ALL.values()); (m1, c1), (m2, c2) = cnt.most_common(2); firstT = min(i for i in ALL if ALL[i] in T)
a = sel[-1]; nd = len(DEC); diff =sum(1 for d, D in enumerate(DEC) if alloc[k0 + d] != int(np.flatnonzero(D["adm"])[np.argmax(D["first"][np.flatnonzero(D["adm"])])]))
with open(H / "EXAMPLE_SUMMARY.txt", "w") as fh:
    print(f"{NAME} replicate {REP}: replay equals the stored record on {F}", file=fh)
    print(f"tau0 {tau0:.4f} tau1 {tau1:.4f} M {NB.NB_M[0]:.4f} H {HH:.0f} | start pairs {s['start']} | target {sorted(T)} dose {dose(s['target'])} e {e[s['target']]:.2f} pi {ndtr(h[s['target']]):.3f}", file=fh)
    print(f"participants {int(n.sum())} | DLTs {int(k.sum())} | at target {int(sum(n[j] for j in T))} | above limit {int(n[ab].sum())} | distinct pairs {int((n > 0).sum())}", file=fh)
    print(f"recommended {a} dose {dose(a) if a >= 0 else None} ({'target' if a in T else 'above limit' if a >= 0 and ab[a] else 'acceptable' if a >= 0 else 'none'}) | eliminated {row['given_up']} ({row['given_up_seq']})", file=fh)
    print(f"decisions by score {sum(hit)} of {len(hit)}; decisions recorded {nd}; chosen pair differs from the pair of largest first term in {diff} decisions", file=fh)
    print(f"stored trials 5000: most frequent recommendation pair {m1} ({100 * c1 / 5000:.2f}%), second pair {m2} ({100 * c2 / 5000:.2f}%); first replicate recommending the target: {firstT}; "
          f"this replicate is that one: {firstT == REP}; minimum KG among admissible pairs over all decisions {min(float(D['kg'][D['adm']].min()) for D in DEC):.5f}", file=fh)
    print("pairs treated (index: aroxybutynin mg, atomoxetine mg, n, DLTs, kind): " + "; ".join(f"{j}: {dose(j)[0]:g}, {dose(j)[1]:g}, {int(n[j])}, {int(k[j])}, {'target' if j in T else 'above' if ab[j] else 'ok'}" for j in np.flatnonzero(n > 0)), file=fh)
print(open(H / "EXAMPLE_SUMMARY.txt").read())
