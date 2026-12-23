#!/usr/bin/env python3
"""Check of the fallback rule. Stored trials only, no new trial. For the trials behind the safety-rule paragraph of
Appendix A (22 scenarios; cKG, cEI, tMSE, entropy reduction from out_formal; greedy and Thompson sampling from out_more and out_more_held; replicates
0-999; final design fix85): cohort decisions made with no admissible pair (the rule "the treated pair of largest P(d) that the restriction allows"),
the own data of the pair that then received the cohort, and whether that pair failed tau_1. DLTs are rebuilt from the seed as run_trial does.
usage: check_fallback.py > CHECK_FALLBACK.out"""
import csv, glob, sys
from collections import Counter
from pathlib import Path
import numpy as np
DF = Path(__file__).resolve().parent.parent / "design_fix_20261220"; sys.path.insert(0, str(DF)); import run_fix as RF, engine_split_v3 as V   # noqa: E402
CK = "cKG-onlineNB-H100"
def load(pat): return {int(r["replicate"]): r for f in glob.glob(str(pat)) for r in csv.DictReader(open(f)) if not r.get("error") and int(r["replicate"]) < 1000}
SETS = [("A", d, "out_formal") for d in (CK, "cEI", "tMSE", "entropy")] + [("B", d, None) for d in ("greedyM", "thompson")]
OUT = []; TOT = {"A": Counter(), "B": Counter()}; BY = Counter()
for n, (s, tau, td) in RF.SET.items():
    V.E.configure(s); lev = np.array(s["levels"]); up = (lev[:, None] <= lev[None]).all(2); h = np.array(s["h"]); k0 = len(s["start"])
    for grp, d, folder in SETS:
        folder = folder or ("out_more" if n in RF.FIVE else "out_more_held"); R = load(DF / folder / f"{n}__{d}__{tau:.4f}__fix85__*.csv"); assert len(R) == 1000, (n, d, len(R))
        c = Counter()
        for i, r in R.items():
            al = [int(x) for x in r["alloc"].split()]; hit = [int(x) for x in r["assigned_by_score"].split()]; g = np.random.default_rng(i).standard_normal(120).reshape(-1, 2)
            nn = np.zeros(len(lev)); kk = np.zeros(len(lev)); seen = False
            for t, j in enumerate(al):
                if j < 0: break
                if t >= k0:
                    c["decisions"] += 1
                    if hit[t - k0] == 0:
                        assert nn[j] > 0, "fallback to an untried pair"
                        fail = V.own_pf(s, nn[j], kk[j]) < td; c["fb"] += 1; c["fb_fail"] += fail; c["fb_start"] += j in s["start"]; seen = True
                        c["fb_22"] += nn[j] == 2 and kk[j] == 2; c["fb_22_start"] += nn[j] == 2 and kk[j] == 2 and j in s["start"]; BY[(grp, int(nn[j]), int(kk[j]))] += 1
                        c["fb_n2"] += nn[j] == 2; c["fb_n3plus"] += nn[j] >= 3
                ev = int((g[2 * t:2 * t + 2, 1] > -h[j]).sum()); nn[j] += 2; kk[j] += ev
            assert int(kk.sum()) == int(r["events"]), (n, d, i); c["trials"] += 1; c["trials_fb"] += seen
        TOT[grp].update(c); OUT.append(dict(setting=n, design=d, **{k: c[k] for k in ("trials", "decisions", "fb", "fb_fail", "fb_start", "fb_22", "fb_22_start", "fb_n2", "fb_n3plus", "trials_fb")}))
for grp, lab in (("A", "cKG, cEI, tMSE, entropy reduction"), ("B", "greedy, Thompson sampling")):
    T = TOT[grp]
    print(f"{lab}: trials {T['trials']}, decisions {T['decisions']}; with no admissible pair {T['fb']} ({100 * T['fb'] / T['decisions']:.3f}%), in {T['trials_fb']} trials ({100 * T['trials_fb'] / T['trials']:.2f}%)")
    print(f"   cohort then given to a starting pair {T['fb_start']}; to a pair failing tau_1 on its own data {T['fb_fail']}; to a pair with 2 DLTs among its 2 participants {T['fb_22']} (starting pair {T['fb_22_start']}); pair had 2 participants {T['fb_n2']}, 3 or more {T['fb_n3plus']}")
    print("   own data (participants, DLTs) of the pair before the cohort:", sorted(((k[1], k[2]), v) for k, v in BY.items() if k[0] == grp))
print("\nby scenario, cKG only (decisions, no admissible pair, to a pair failing tau_1, to a pair with 2 of 2, trials with any):")
for o in OUT:
    if o["design"] == CK: print(f"  {o['setting']:11s} {o['decisions']:6d} {o['fb']:5d} {o['fb_fail']:5d} {o['fb_22']:5d} {o['trials_fb']:5d}")
ex = [o for o in OUT if o["setting"] != "CB12-S9"]
for grp_d, lab in (((CK, "cEI", "tMSE", "entropy"), "A"), (("greedyM", "thompson"), "B")):
    e = [o for o in ex if o["design"] in grp_d]; print(f"\n{lab} without Scenario 9 (no acceptable pair): decisions {sum(o['decisions'] for o in e)}, no admissible pair {sum(o['fb'] for o in e)}, 2 of 2 {sum(o['fb_22'] for o in e)}, trials with any {sum(o['trials_fb'] for o in e)} of {sum(o['trials'] for o in e)}")
with open(Path(__file__).resolve().parent / "CHECK_FALLBACK.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(OUT[0]), lineterminator="\n"); w.writeheader(); w.writerows(OUT)
