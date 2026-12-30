#!/usr/bin/env python3
"""Table S18 from the trial records (allocation of every cohort and the final recommendation): trials 0 to 999 in the scenarios of Table S16 outside the
main five, paired by trial number. Writes TABLE_S18.csv (values, differences, SEs) and tab_effother.tex (the rows of the table)."""
import csv, sys, glob
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.stats import norm
from decimal import Decimal, ROUND_HALF_UP
H = Path(__file__).resolve().parent; D = H.parent / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_fix as RF                                                            # noqa: E402   scenario settings: true surfaces, limits, targets
GROUPS = [("No combination above the limit (DLT probability of the target)", ["CB12-S19", "CB12-S8", "CB12-S10", "CB12-S11", "CB12-S1", "CB12-S2", "CB12-S18", "CB12-S6", "CB12-S14"]),
          ("Combinations above the limit, all less effective than the target", ["CB12-S13", "CB12-S15", "CB12-S3"]),
          ("Highest efficacy reached above the limit", ["CB12-S7", "CB12-S16", "CB12-S17", "CB12-S5"])]
ARMS = [("G", "Gaussian process"), ("D1", "normal, n0 = 1"), ("D0", "normal, n0 = 0.01"), ("CB", "Comb-BOIN12, continuous")]
LO, HI = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1000); K = ["correct", "target", "toxic", "above", "tried", "treated"]


def read(n, arm):
    """trial number -> (allocation by cohort, final recommendation or -1)"""
    tau = RF.SET[n][1]
    F = {"G": D / "out_formal" / f"{n}__cKG-onlineNB-H100__{tau:.4f}__fix85__[0-9]*.csv", "CB": D / "out_cb12c" / f"{n}__0*.csv"}.get(arm, H / "out" / f"{n}__{arm}__[0-9]*.csv")
    o = {}
    for f in sorted(glob.glob(str(F))):
        for r in csv.DictReader(open(f)):
            i = int(r["replicate"])
            if not LO <= i < HI: continue
            assert i not in o, (n, arm, i)
            sel = int(r["contour"].split()[-1]) if arm == "CB" else int(r["final"]) if "final" in r else int(r["selected"].split()[-1])
            o[i] = ([int(x) for x in r["alloc"].split() if int(x) >= 0], sel)
    assert sorted(o) == list(range(LO, HI)), (n, arm, len(o)); return o


def r1(x): return str(Decimal(str(round(float(x), 6))).quantize(Decimal("0.1"), ROUND_HALF_UP))


rows, V, L = [], {}, []
for head, names in GROUPS:
    L.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{head}}}}}\\\\")
    for n in names:
        s = RF.SET[n][0]; T = set(s.get("targets") or [s["target"]]); p = norm.cdf(np.asarray(s["h"], float)); tox = p > s["phi"] + 1e-9
        X = {}
        for a, _ in ARMS:
            o = read(n, a); X[a] = np.array([[100. * (f in T), 2. * sum(c in T for c in al), 100. * (f >= 0 and tox[f]), 2. * sum(tox[c] for c in al), len(set(al)), 100. * bool(T & set(al))] for al, f in (o[i] for i in range(LO, HI))])
        for a, lab in ARMS:
            for j, k in enumerate(K):
                d = X[a][:, j] - X["G"][:, j]; se = d.std(ddof=1) / len(d) ** .5; c = X[a][:, j] - X["CB"][:, j]; sc = c.std(ddof=1) / len(c) ** .5
                V[n, a, k] = (X[a][:, j].mean(), d.mean(), se, c.mean(), sc)
                rows.append(dict(scenario=n.replace("CB12-S", "Scenario "), model=lab, measure=k, trials=len(d), value=round(X[a][:, j].mean(), 4), minus_gaussian_process=round(d.mean(), 4), se=round(se, 4), beyond_two_se=int(abs(d.mean()) > 2 * se and a != "G"),
                                 minus_comb_boin12=round(c.mean(), 4), se_comb=round(sc, 4)))
        star = lambda a, k: "$^{\\ast}$" if a in ("D1", "D0") and abs(V[n, a, k][1]) > 2 * V[n, a, k][2] else ""
        lab = f"Scenario {n[6:]}" + (f" ({round(100 * p[sorted(T)[0]])}\\%)" if head.startswith("No ") else "")
        L.append(f"\\quad {lab} & " + " & ".join(f"{r1(V[n, a, 'correct'][0])}{star(a, 'correct')}" + (f" ({r1(V[n, a, 'toxic'][0])})" if tox.any() else "") for a, _ in ARMS) + " & " + " & ".join(r1(V[n, a, "target"][0]) + star(a, "target") for a, _ in ARMS) + "\\\\")
if len(sys.argv) <= 2:
    with open(H / "TABLE_S18.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    (H / "tab_effother.tex").write_text("\n".join(L) + "\n")
if __name__ == "__main__":
    print("\n".join(L)); print()
    for k in K:
        print(k, "minus Gaussian process (SE)")
        for a in ("D1", "D0"): print("  ", a, " ".join(f"{n[6:]}:{V[n, a, k][1]:+.1f}({V[n, a, k][2]:.1f}){'*' if abs(V[n, a, k][1]) > 2 * V[n, a, k][2] else ' '}" for _, N in GROUPS for n in N))
    print("minus Comb-BOIN12, correct")
    for a in ("G", "D1", "D0"): print("  ", a, " ".join(f"{n[6:]}:{V[n, a, 'correct'][3]:+.1f}({V[n, a, 'correct'][4]:.1f})" for _, N in GROUPS for n in N))
    print("minus Comb-BOIN12, toxic")
    for a in ("G", "D1", "D0"): print("  ", a, " ".join(f"{n[6:]}:{V[n, a, 'toxic'][3]:+.1f}({V[n, a, 'toxic'][4]:.1f})" for _, N in GROUPS for n in N))
    print("combinations tried:", {a: [round(V[n, a, 'tried'][0], 1) for _, N in GROUPS for n in N] for a, _ in ARMS})
    print("largest SE of a paired difference from the Gaussian process:", {k: round(max(V[n, a, k][2] for _, N in GROUPS for n in N for a in ("D1", "D0")), 3) for k in K})
