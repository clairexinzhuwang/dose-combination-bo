#!/usr/bin/env python3
"""Table S17 from the trial records (allocation of every cohort and the final recommendation): trials 1000 to 4999, paired by trial number.
Writes TABLE_S17.csv (values, differences, SEs) and tab_effmodel.tex (the rows of the table)."""
import csv, sys, glob
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.stats import norm
from decimal import Decimal, ROUND_HALF_UP
H = Path(__file__).resolve().parent; D = H.parent / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_fix as RF                                                            # noqa: E402   scenario settings: true surfaces, limits, targets
MAIN = [("CB12-S12", "Cancer 1"), ("CANCER", "Cancer 2"), ("CB12-S4", "Cancer 3"), ("OSA-severe", "Sleep apnea, severe"), ("OSA-mild", "Sleep apnea, mild to moderate")]
ARMS = [("G", "Gaussian process"), ("D1", "normal, n0 = 1"), ("D0", "normal, n0 = 0.01"), ("B", "Gaussian process, no correlation"), ("AT", "Gaussian process, unknown variance"), ("CB", "Comb-BOIN12, continuous")]
MEAS = [("correct", "Correct selection (\\% of trials)"), ("target", "Participants at the target (mean)"), ("toxic", "Toxic selection (\\% of trials)"), ("above", "Participants above the limit (mean)")]


def read(n, arm):
    """trial number -> (allocation by cohort, final recommendation or -1)"""
    if arm == "G": F = sorted(glob.glob(str(D / "out_rep5k" / f"{n}__cKG-onlineNB-H100__*__fix85__[0-9]*.csv")))
    elif arm == "CB": F = sorted(glob.glob(str(D / "out_rep5k" / f"{n}__CB12-cont__*__fix85__[0-9]*.csv")))
    else: F = sorted(glob.glob(str(H / "out" / f"{n}__{arm}__[0-9]*.csv")))
    o = {}
    for f in F:
        for r in csv.DictReader(open(f)):
            i = int(r["replicate"])
            if not 1000 <= i < 5000: continue
            assert i not in o, (n, arm, i)
            sel = int(r["contour"].split()[-1]) if arm == "CB" else int(r["final"]) if "final" in r else int(r["selected"].split()[-1])
            o[i] = ([int(x) for x in r["alloc"].split() if int(x) >= 0], sel)
    assert sorted(o) == list(range(1000, 5000)), (n, arm, len(o)); return o


def r1(x, k=6):
    """one decimal, half up, from the exact mean (multiples of 1/4000 of whole numbers)"""
    return str(Decimal(str(round(float(x), k))).quantize(Decimal("0.1"), ROUND_HALF_UP))


rows, V = [], {}
for n, name in MAIN:
    s = RF.SET[n][0]; T = set(s.get("targets") or [s["target"]]); tox = norm.cdf(np.asarray(s["h"], float)) > s["phi"] + 1e-9; e = np.asarray(s["e"], float)
    assert T == {int(np.argmax(np.where(tox, -np.inf, e)))}, (n, T)                                   # the target is the most effective acceptable combination
    X = {}
    for a, _ in ARMS:
        o = read(n, a); X[a] = np.array([[100. * (f in T), 2. * sum(c in T for c in al), 100. * (f >= 0 and tox[f]), 2. * sum(tox[c] for c in al), len(set(al)), 100. * bool(T & set(al))] for al, f in (o[i] for i in range(1000, 5000))])
    for a, lab in ARMS:
        for j, k in enumerate(["correct", "target", "toxic", "above", "tried", "treated"]):
            d = X[a][:, j] - X["G"][:, j]; se = d.std(ddof=1) / len(d) ** .5; c = X[a][:, j] - X["CB"][:, j]; sc = c.std(ddof=1) / len(c) ** .5
            V[n, a, k] = (X[a][:, j].mean(), d.mean(), se, c.mean(), sc)
            rows.append(dict(scenario=name, model=lab, measure=k, trials=len(d), value=round(X[a][:, j].mean(), 4), minus_gaussian_process=round(d.mean(), 4), se=round(se, 4), beyond_two_se=int(abs(d.mean()) > 2 * se and a != "G"), minus_comb_boin12=round(c.mean(), 4), se_comb=round(sc, 4)))
with open(H / "TABLE_S17.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
L = []
for k, head in MEAS:
    L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{head}}}}}\\\\")
    for n, name in MAIN:
        L.append(f"\\quad {name} & " + " & ".join(r1(V[n, a, k][0]) + ("$^{\\ast}$" if a not in ("G", "CB") and abs(V[n, a, k][1]) > 2 * V[n, a, k][2] else "") for a, _ in ARMS) + "\\\\")
(H / "tab_effmodel.tex").write_text("\n".join(L) + "\n")
if __name__ == "__main__":
    print("\n".join(L)); print()
    for k in ("correct", "target", "toxic", "above", "tried", "treated"):
        print(k)
        for a, _ in ARMS[1:]: print("  ", a, " ".join(f"{V[n, a, k][1]:+.2f}({V[n, a, k][2]:.2f}){'*' if abs(V[n, a, k][1]) > 2 * V[n, a, k][2] else ' '}" for n, _ in MAIN))
    print("minus Comb-BOIN12, correct")
    for a, _ in ARMS[:5]: print("  ", a, " ".join(f"{V[n, a, 'correct'][3]:+.2f}({V[n, a, 'correct'][4]:.2f})" for n, _ in MAIN))
    print("largest SE of a paired difference from the Gaussian process:", {k: round(max(V[n, a, k][2] for n, _ in MAIN for a, _ in ARMS[1:5]), 3) for k in ("correct", "target", "toxic", "above", "tried")})
    print("combinations tried:", {a: [round(V[n, a, 'tried'][0], 1) for n, _ in MAIN] for a, _ in ARMS})
