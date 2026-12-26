"""PASSED_OVER.csv: decisions of stored cKG trials before the target was treated, in the Comb-BOIN12 scenarios without a pair above the limit and with a target DLT probability of 18% to 25%.
Source: the replay blocks written by runs_20261224/known_efficacy/door_paper.py (first 200 stored trials; every replayed allocation equals the stored one; no new outcome).
open = an untested pair at or below the target in both drugs was admissible; taken = such a pair was chosen; higher = among the open decisions in which it was not, the chosen pair had the higher posterior mean efficacy than the best-scoring of them."""
import csv, glob
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parents[1] / "runs_20261224" / "known_efficacy" / "out_door"; out = []
for s in ("CB12-S1", "CB12-S2", "CB12-S6", "CB12-S10", "CB12-S11", "CB12-S14", "CB12-S18"):
    R = [r for f in sorted(glob.glob(str(W / f"{s}__*.csv"))) for r in csv.DictReader(open(f))]; T = {int(r["replicate"]) for r in R}; assert T == set(range(200)), (s, len(T))
    o = [r for r in R if r["open"] == "1"]; p = [r for r in o if r["taken"] == "0"]; hi = [r for r in p if r["lower"] == "1"]
    out.append(dict(setting=s, trials=len(T), decisions=len(R), open=len(o), taken=len(o) - len(p), passed_over=len(p), higher=len(hi), pct_open=f"{100 * len(o) / len(R):.2f}", pct_taken=f"{100 * (len(o) - len(p)) / len(o):.2f}", pct_higher=f"{100 * len(hi) / len(p):.2f}"))
with open(H / "PASSED_OVER.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
