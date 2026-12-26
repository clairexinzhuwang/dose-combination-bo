#!/usr/bin/env python3
"""The nine simulation scenarios of Willard et al. in the stored preliminary simulations: correct and toxic selection of every design with 60 participants (1,000 trials per scenario), recounted from the trial records
(BOIN: from its stored table). Writes WILLARD_MAX.csv: per design and version, the lowest and highest correct selection over the nine scenarios, the highest toxic selection, and the toxic selection where correct selection is highest.
No simulation. usage: python3 -I -B willard_max.py"""
import csv, json
from pathlib import Path
csv.field_size_limit(10**9); H = Path(__file__).resolve().parent; B = H.parents[1]
RUNS = ("new_sims_20261216/willard9/out", "new_sims_20261216/review_runs_20261217/out", "design_fix_20261220/out"); CB = "mainline_20261219/near_limit_20261219/cb12_nine.csv"; BOIN = "new_sims_20261216/willard9/TABLE_ALL.csv"
S = {s["name"]: s for s in json.loads((B / "new_sims_20261216/review_runs_20261217/SETTINGS_REV.json").read_text())}; NINE = sorted(n for n in S if n.startswith("J9-") and not n.endswith("-A")); assert len(NINE) == 9
last = lambda x: int(x.split()[-1]); G = {}
for d in RUNS:
    for f in sorted((B / d).glob("J9-*.csv")):
        for r in csv.DictReader(open(f)):
            if r["setting"] in NINE: assert len(r["alloc"].split()) == 30; G.setdefault(({"cKG-product": "cKG"}.get(r["rule"], r["rule"]), f"cutoff {r['cutoff']}" + (f", second cutoff {r['tau_d']}" if r.get("tau_d") else "")), {}).setdefault(r["setting"], {})[int(r["replicate"])] = last(r["selected"])
for r in csv.DictReader(open(B / CB)):
    for k, u in (("contour", "contour"), ("rectangle", "stated rule")): G.setdefault(("Comb-BOIN12 binary, " + u, f"threshold {float(r['c']):g}"), {}).setdefault(r["setting"], {})[int(r["replicate"])] = last(r[k])
O = []
def add(design, version, v): m = max(v); O.append(dict(design=design, version=version, scenarios=len(v), trials=1000, lowest_correct=f"{min(v)[0]:.1f}", highest_correct=f"{m[0]:.1f}", toxic_there=f"{m[1]:.1f}", highest_toxic=f"{max(x[1] for x in v):.1f}", setting=m[2]))
for (design, version), g in sorted(G.items()):
    assert set(g) == set(NINE) and all(len(x) == 1000 for x in g.values()), (design, version)
    add(design, version, [(100 * sum(s == S[n]["target"] for s in g[n].values()) / 1000, 100 * sum(s >= 0 and bool(S[n]["above"][s]) for s in g[n].values()) / 1000, n) for n in NINE])
T = [r for r in csv.DictReader(open(B / BOIN)) if r["setting"] in NINE and r["N"] == "60" and r["trials"] == "1000"]
for q in ("5%", "10%", "15%", "20%", "25%", "30%"): add("BOIN", "target " + q, [(float(r["PCS"]), float(r["PTS"]), r["setting"]) for r in T if r["design"] == "BOIN " + q])
c0 = [r for r in T if r["design"] == "cKG"]; assert all(abs(float(r["PCS"]) - 100 * sum(s == S[r["setting"]]["target"] for s in G["cKG", "cutoff 0.7065"][r["setting"]].values()) / 1000) < .051 and abs(float(r["PTS"]) - 100 * sum(s >= 0 and bool(S[r["setting"]]["above"][s]) for s in G["cKG", "cutoff 0.7065"][r["setting"]].values()) / 1000) < .051 for r in c0) and len(c0) == 9   # the columns PCS and PTS of the BOIN table are correct and toxic selection
with open(H / "WILLARD_MAX.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(O[0]), lineterminator="\n"); w.writeheader(); w.writerows(O)
for o in O: print(o)
