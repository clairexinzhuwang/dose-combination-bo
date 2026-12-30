"""95% bootstrap intervals of w* = 1 + difference in correct selection / difference in toxic selection, cKG with the Gaussian process against the version without
correlation between combinations (Appendix G), over the 4,000 paired trials of Table S17: the joint counts of the two designs are resampled from their multinomial
distribution, 200,000 times. Writes W_STAR_INTERVAL.csv."""
import csv, glob, sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from scipy.stats import norm
H = Path(__file__).resolve().parent; D = H.parent / "design_fix_20261220"; sys.path.insert(0, str(D))
import run_fix as RF   # noqa: E402
rng = np.random.default_rng(20261230); rows = []
def finals(fs):
    o = {}
    for f in fs:
        for r in csv.DictReader(open(f)):
            i = int(r["replicate"])
            if 1000 <= i < 5000: o[i] = int(r["final"]) if "final" in r else int(r["selected"].split()[-1])
    assert sorted(o) == list(range(1000, 5000)), len(o); return o
for n, lab in (("CANCER", "Cancer 2"), ("CB12-S4", "Cancer 3"), ("OSA-severe", "Sleep apnea, severe"), ("OSA-mild", "Sleep apnea, mild to moderate")):
    s = RF.SET[n][0]; tox = norm.cdf(np.asarray(s["h"], float)) > s["phi"] + 1e-9
    a = finals(glob.glob(str(D / "out_rep5k" / f"{n}__cKG-onlineNB-H100__*__fix85__[0-9]*.csv"))); b = finals(glob.glob(str(H / "out" / f"{n}__B__[0-9]*.csv")))
    k = lambda j: 0 if j == s["target"] else 1 if j >= 0 and tox[j] else 2
    C = np.zeros((3, 3)); [C.__setitem__((k(a[i]), k(b[i])), C[k(a[i]), k(b[i])] + 1) for i in a]
    c = C.ravel(); N = c.sum(); X = rng.multinomial(int(N), c / N, 200000).reshape(-1, 3, 3); dC = X[:, 0].sum(1) - X[:, :, 0].sum(1); dT = X[:, 1].sum(1) - X[:, :, 1].sum(1)
    w = np.where(dT > 0, 1 + dC / np.where(dT > 0, dT, 1), np.inf); d0, t0 = C[0].sum() - C[:, 0].sum(), C[1].sum() - C[:, 1].sum()
    print(f"{lab:30s} difference in correct selection {100*d0/N:.2f}, toxic {100*t0/N:.2f}, w* {1+d0/t0:.3f}, 95% interval {np.quantile(w,.025):.2f} to {np.quantile(w,.975):.2f}; resamples without a toxic difference {np.mean(dT<=0):.4f}")
    rows.append((lab, f"{100*d0/N:.3f}", f"{100*t0/N:.3f}", f"{1+d0/t0:.3f}", f"{np.quantile(w,.025):.2f}", f"{np.quantile(w,.975):.2f}"))
with open(H / "W_STAR_INTERVAL.csv", "w", newline="") as f:
    csv.writer(f).writerows([("scenario", "difference_correct", "difference_toxic", "w_star", "lower_95", "upper_95")] + rows)
