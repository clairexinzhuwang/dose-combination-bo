#!/usr/bin/env python3
"""Trial-by-trial summaries of the five scores with 60 participants, from the stored trials (5,000 per score and scenario; greedy allocation 1,000).
FORMAL_REACH: share of trials that treated the target, and that recommended it among those. FORMAL_REC_PAIRS: the pairs recommended. FORMAL_MISSES: among
trials that missed the target, the share that recommended a pair of lower DLT probability. FORMAL_SEVERE_PAIRS: severe sleep apnea, trials that treated or
recommended one of the two more effective pairs one level above the target. FORMAL_SHARE: trials with over 25%, or at least half, of the participants above the limit."""
import csv, glob, math, os, sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; os.chdir(H); sys.path.insert(0, str(H))
import run_fix as RF, numpy as np   # noqa: E402
SCORES = ("cKG-onlineNB-H100", "cEI", "thompson", "tMSE", "entropy", "greedyM"); O = {k: [] for k in ("REACH", "REC_PAIRS", "MISSES", "SEVERE_PAIRS", "SHARE")}
pct = lambda x: round(100 * float(np.mean(x)), 2); mean = lambda x: round(float(np.mean(x)), 2) if len(x) else float("nan")
for n in RF.FIVE:
    s, tau, _ = RF.SET[n]; T = set(s.get("targets", [s["target"]])); ab = np.array(s["above"], bool)
    p = np.array([.5 * (1 + math.erf(float(h) / 2 ** .5)) for h in s["h"]]); r0 = None
    for d in SCORES:
        R = {int(r["replicate"]): r for q in ("out_formal", "out_more", "out_rep5k") for f in glob.glob(f"{q}/{n}__{d}__{tau:.4f}__fix85__*.csv")
             for r in csv.DictReader(open(f)) if not r.get("error")}
        NT = 1000 if d == "greedyM" else 5000; assert len(R) == NT, (n, d, len(R)); R = [R[i] for i in sorted(R)]
        al = [[int(j) for j in r["alloc"].split() if int(j) >= 0] for r in R]; sel = [int(r["selected"].split()[-1]) for r in R]
        reach = np.array([any(j in T for j in a) for a in al], float); cor = np.array([x in T for x in sel], float); at = np.array([2. * sum(j in T for j in a) for a in al])
        assert np.all(reach >= cor); m = reach > 0; r0 = reach if r0 is None else r0; dr = r0[:NT] - reach
        O["REACH"].append(dict(setting=n, score=d, trials=NT, correct=pct(cor), reach=pct(reach), choose_if_reached=mean(100 * cor[m]), at_target=round(at.mean(), 3), at_target_if_reached=mean(at[m]),
                               d_reach=pct(dr), se_reach=round(100 * dr.std(ddof=1) / math.sqrt(NT), 3), distinct_pairs=round(np.mean([len(set(a)) for a in al]), 2)))
        O["REC_PAIRS"] += [dict(setting=n, score=d, pair=j, share=round(100 * v / NT, 2), target=int(j in T), above=int(j >= 0 and bool(ab[j]))) for j, v in Counter(sel).most_common()]
        if d == "greedyM": continue
        miss = [x for x in sel if x not in T]; O["MISSES"].append(dict(setting=n, score=d, trials=NT, missed=round(100 * len(miss) / NT, 2), safer_among_missed=pct([x >= 0 and p[x] < p[s["target"]] for x in miss])))
        if n == "OSA-severe": O["SEVERE_PAIRS"].append(dict(score=d, treated=pct([bool({13, 17} & set(a)) for a in al]), recommended=pct([x in (13, 17) for x in sel])))
        x = np.array([2 * sum(float(ab[j]) for j in a) / 60 for a in al])
        O["SHARE"].append(dict(setting=n, score=d, trials=NT, mean_share=pct(x), trials_over_25=pct(x > .25), trials_half_or_more=pct(x >= .5 - 1e-9)))
for k, o in O.items():
    with open(H / f"FORMAL_{k}.csv", "w", newline="") as f: w = csv.DictWriter(f, list(o[0]), lineterminator="\n"); w.writeheader(); w.writerows(o)
    print("wrote", k, len(o))
