"""FIRST_COHORT_FURTHER.csv: correct selection by the number of DLTs in the first cohort at the target, cKG and Comb-BOIN12 with continuous efficacy (contour), first 1,000 stored trials of the Comb-BOIN12 scenarios without a pair above the limit and with a target DLT probability of 18% to 25%. No new outcome: the DLTs are regenerated from the stored seed of each trial."""
import csv, glob, sys
from pathlib import Path
H = Path(__file__).resolve().parent; S = str(H.parents[1] / "design_fix_20261220") + "/"; sys.dont_write_bytecode = True
sys.path.insert(0, str(H.parents[1] / "runs_20261224" / "known_efficacy"))
import numpy as np, oracle as O
out = []
for s in ("CB12-S1", "CB12-S2", "CB12-S6", "CB12-S10", "CB12-S11", "CB12-S14", "CB12-S18"):
    x, tau, td, lev, T = O.setup(s); h = np.asarray(x["h"])
    for d, F, col in (("cKG", f"out_formal/{s}__{O.CK}__{tau:.4f}__fix85__0*.csv", "selected"), ("CB12-cont", f"out_cb12c/{s}__0*.csv", "contour")):
        C = {}
        for f in glob.glob(S + F):
            for r in csv.DictReader(open(f)):
                i = int(r["replicate"])
                if i >= 1000: continue
                al = [int(v) for v in r["alloc"].split() if int(v) >= 0]; t = next((k for k, v in enumerate(al) if v in T), None)
                c = "target not treated" if t is None else str(int((np.random.default_rng(i).standard_normal(120).reshape(-1, 2)[2 * t:2 * t + 2, 1] > -h[al[t]]).sum()))
                C.setdefault(c, []).append(int(r[col].split()[-1]) in T)
        assert sum(map(len, C.values())) == 1000, (s, d)
        out += [dict(setting=s, design=d, dlts_first_cohort=c, trials=len(v), correct=f"{100 * np.mean(v):.4f}", correct_se=f"{100 * np.std(v) / len(v) ** .5:.4f}") for c, v in sorted(C.items())]
with open(H / "FIRST_COHORT_FURTHER.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
