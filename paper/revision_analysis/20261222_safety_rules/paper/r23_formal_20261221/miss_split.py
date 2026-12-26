#!/usr/bin/env python3
"""Where a trial misses the target, main scenarios, cKG and Comb-BOIN12 with continuous efficacy: never treated; treated but kept out of the recommendation by the design's
own final rule; allowed but another pair recommended; recommended; and the share kept out if the final rule of cKG were applied to the same final data. Reads the per-trial table of ../../runs_20261224/final_rule/split.py (final data of every stored trial,
picks rebuilt and equal to the stored ones). Also copies the picks of both designs under one common final rule. Writes MISS_SPLIT.csv and SAME_RULE.csv."""
import csv, math
from pathlib import Path
H = Path(__file__).resolve().parent; C = H.parents[1] / "runs_20261224" / "final_rule"
SC = ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"); PASS = {"cKG": "pass_tau", "CB12-cont": "pass_cont"}; PICK = {"cKG": "tau_mu", "CB12-cont": "cont_u"}
rows = [r for f in ("split_S12.csv", "split_main4.csv") for r in csv.DictReader(open(C / f))]
names = sorted({r["design"] for r in rows}); print("designs in the table:", names)
NM = {d: ("cKG" if d == "cKG" else "CB12-cont") for d in names}; assert set(NM.values()) == set(PASS), names
tg = {}
out = []
stored = {(r["setting"], NM[r["design"]]): [] for r in rows}
for r in rows: stored[r["setting"], NM[r["design"]]].append(r)
# target ids: the pair whose count of participants equals n_target in every trial of both designs
def cells(t): return {int(x.split(":")[0]): int(x.split(":")[1].split("/")[0]) for x in t.split()}
for s in SC:
    al = stored[s, "cKG"] + stored[s, "CB12-cont"]; ids = {j for r in al for j in cells(r["treated"])}; ok = [j for j in sorted(ids) if all(cells(r["treated"]).get(j, 0) == int(float(r["n_target"])) for r in al)]; assert len(ok) == 1, (s, ok); tg[s] = ok[0]
    for d in ("cKG", "CB12-cont"):
        R = stored[s, d]; n = len(R); kt = sum(int(float(r["n_target"])) > 0 and r["pass_tau"] != "1" for r in R); assert n == 5000 and len({r["replicate"] for r in R}) == n and all(r["same"] == "1" for r in R), (s, d, n); a = b = c = ok_ = 0
        for r in R:
            hit = int(r[PICK[d]]) == tg[s]
            if int(float(r["n_target"])) == 0: a += 1; assert not hit
            elif r[PASS[d]] != "1": b += 1; assert not hit
            elif not hit: c += 1
            else: ok_ += 1
        out.append(dict(setting=s, design=d, trials=n, never_treated=round(100 * a / n, 2), kept_out=round(100 * b / n, 2), kept_out_rule_of_ckg=round(100 * kt / n, 2), other_pair=round(100 * c / n, 2), correct=round(100 * ok_ / n, 2), se_max=round(max(100 * math.sqrt(p * (1 - p) / n) for p in (a / n, b / n, c / n, ok_ / n)), 2)))
with open(H / "MISS_SPLIT.csv", "w", newline="") as f: w = csv.DictWriter(f, out[0].keys()); w.writeheader(); w.writerows(out)
for o in out: print(o)
S = list(csv.DictReader(open(C / "cross_rules.csv"))); print(S[0].keys(), len(S))
with open(H / "SAME_RULE.csv", "w", newline="") as f: w = csv.DictWriter(f, S[0].keys()); w.writeheader(); w.writerows(S)
