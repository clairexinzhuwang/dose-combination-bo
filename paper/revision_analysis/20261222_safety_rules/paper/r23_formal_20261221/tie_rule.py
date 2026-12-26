#!/usr/bin/env python3
"""How often the 0.1% tie rule of Appendix A changed the pair chosen. Reads the decisions of 200 replayed trials per score and main scenario (tie_rule_20261223/rep200.csv.gz, written by replay.py there; its log RESULTS.txt records
that all 4,000 replayed trials were identical to the stored ones). No new simulation. Writes TIE_RULE.csv. usage: python3 -I -B tie_rule.py."""
import csv, gzip
from pathlib import Path
H = Path(__file__).resolve().parent; Q = H.parents[1] / "tie_rule_20261223"; N = {}
assert "replayed 4000 identical to stored 4000" in (Q / "RESULTS.txt").read_text()
for r in csv.DictReader(gzip.open(Q / "rep200.csv.gz", "rt")):
    k = (r["setting"], r["rule"]); a = N.setdefault(k, [0, 0, set(), 0.]); ch = r["chosen"] != r["best"]; a[0] += 1; a[1] += ch; a[2].add(r["rep"])
    if ch: a[3] = max(a[3], float(r["gap"]) / abs(float(r["top"])))
out = [dict(setting=s, score=u, trials=len(a[2]), decisions=a[0], changed=a[1], pct=round(100 * a[1] / a[0], 4), largest_relative_gap=round(a[3], 6)) for (s, u), a in sorted(N.items())]
assert len(out) == 20 and all(r["trials"] == 200 and r["largest_relative_gap"] <= .001 for r in out)
with open(H / "TIE_RULE.csv", "w", newline="") as f: w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
[print(r) for r in out]
