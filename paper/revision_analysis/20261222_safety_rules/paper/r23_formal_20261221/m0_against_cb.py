"""M0_CB.csv: correct selection of cKG with M at its default (a response rate of 20%) and with M = 0 (50%) and of Comb-BOIN12 with continuous efficacy (contour) in the Comb-BOIN12 scenarios without a pair above the limit, on the same random outcomes (seeds 0 to 199). Stored trials only: design_fix_20261220/out_formal (default), design_fix_20261220/out_fix (M = 0) and design_fix_20261220/out_cb12c."""
import csv, glob, sys
from pathlib import Path
H = Path(__file__).resolve().parent; B = str(H.parents[1]) + "/"; sys.dont_write_bytecode = True
sys.path.insert(0, B + "runs_20261224/known_efficacy")
import numpy as np, oracle as O
def rows(pat, col, T):
    R = {}
    for f in glob.glob(pat):
        for r in csv.DictReader(open(f)):
            if not r.get("error") and int(r["replicate"]) < 200: R[int(r["replicate"])] = 100. * (int(r[col].split()[-1]) in T)
    assert sorted(R) == list(range(200)), (pat, len(R)); return np.array([R[i] for i in range(200)])
out = []
for s in ("CB12-S1", "CB12-S2", "CB12-S6", "CB12-S8", "CB12-S10", "CB12-S11", "CB12-S14", "CB12-S18", "CB12-S19"):
    x, tau, td, lev, T = O.setup(s); assert not any(x["above"]); a = rows(f"{B}design_fix_20261220/out_fix/{s}__cKG-online-H100__{tau:.4f}__fix85__*.csv", "selected", T); c = rows(f"{B}design_fix_20261220/out_cb12c/{s}__0*.csv", "contour", T); k = rows(f"{B}design_fix_20261220/out_formal/{s}__cKG-onlineNB-H100__{tau:.4f}__fix85__0*.csv", "selected", T); d = a - c; e = k - c; f = lambda v: (f"{v.mean():.4f}", f"{v.std(ddof=1) / 200 ** .5:.4f}")
    out.append(dict(setting=s, trials=200, ckg_default=f(k)[0], ckg_m0=f(a)[0], cb12_continuous=f(c)[0], default_minus_cb12=f(e)[0], default_se=f(e)[1], m0_minus_cb12=f(d)[0], m0_se=f(d)[1], m0_minus_default=f(a - k)[0]))
with open(H / "M0_CB.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
