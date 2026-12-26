#!/usr/bin/env python3
"""Seconds per simulated trial of cKG (60 participants, model fits included), from the stored records of the 5,000 trials of Table 2; run on one core. Writes SECONDS.csv. usage: python3 -I -B seconds.py"""
import csv, glob
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parents[1] / "design_fix_20261220"; O = []
for n in ("CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"):
    T = {int(r["replicate"]): float(r["seconds"]) for sub in ("out_formal", "out_rep5k") for f in glob.glob(str(D / sub / f"{n}__cKG-onlineNB-H100__*__fix85__*.csv")) for r in csv.DictReader(open(f))}
    assert sorted(T) == list(range(5000)), (n, len(T)); O.append(dict(setting=n, trials=len(T), seconds_mean=round(sum(T.values()) / len(T), 4), seconds_max=max(T.values())))
with open(H / "SECONDS.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
print(*O, sep="\n")
