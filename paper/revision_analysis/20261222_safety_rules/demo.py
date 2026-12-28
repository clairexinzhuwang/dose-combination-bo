#!/usr/bin/env python3
"""One simulated sleep apnea trial with online cKG and the safety rules: 60 participants in cohorts of two.
usage: python demo.py [severe|mild] [SEED]"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent / "design_fix_20261220"))
import run_formal as F   # noqa: E402
from scipy.stats import norm   # noqa: E402

name = "OSA-" + (sys.argv[1] if len(sys.argv) > 1 else "severe"); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
s = F.RF.SET[name][0]; ARO, ATO = (0, 2.5, 5, 7.5, 10), (0, 25, 50, 75, 100)


def show(k):
    i, j = s["levels"][k]
    return f"{ARO[i]:>4g} mg aroxybutynin + {ATO[j]:>3g} mg atomoxetine  (true reduction {s['e'][k]:4.1f}, DLT probability {100 * norm.cdf(s['h'][k]):2.0f}%)"


r = F.trial(name, F.CK, "fix85", seed)
for c, k in enumerate(map(int, r["alloc"].split()), 1):
    if k >= 0: print(f"cohort {c:2d}  {show(k)}")
pick = int(r["selected"].split()[-1])
print("\nrecommended", show(pick) if pick >= 0 else "none"); print("target     ", show(s["target"]))
