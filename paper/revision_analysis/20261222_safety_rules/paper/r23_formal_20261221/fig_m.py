#!/usr/bin/env python3
"""Small multiples in the form of fig_h.py: cKG against the utility M of an unacceptable pair, in outcome SDs from the default, one panel per scenario; top row correct selection, bottom row toxic selection; bars +-2 Monte Carlo SE; default filled. Uses every M value
with 1,000 trials in design_fix_20261220/FORMAL_MCURVE.csv (ana_mcurve.py)."""
import csv, sys, math
from pathlib import Path
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(H))
import fig_common as FC   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
try: from audit_panel_alignment import require_matplotlib_panel_alignment   # optional external layout check
except ImportError:
    def require_matplotlib_panel_alignment(*a, **k): return None
plt.rcParams.update({"axes.spines.left": True, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "ytick.color": "0.2", "ytick.labelsize": 6.5})
MC = [r for r in csv.DictReader(open(DF / "FORMAL_MCURVE.csv")) if int(r["trials"]) == 1000]
KS = sorted({float(r["k"]) for r in MC}); V = {(r["setting"], float(r["k"])): r for r in MC}
assert all((n, k) in V for n, _ in FC.SC for k in KS), "missing M cells"
ROWS = [("correct", "Correct selection\n(% of trials)"), ("toxic", "Toxic selection\n(% of trials)")]
fig, axs = plt.subplots(2, 5, figsize=(6.5, 3.1))
fig.subplots_adjust(left=0.105, right=0.99, top=0.86, bottom=0.13, wspace=0.42, hspace=0.32)
def nice(v):
    for s in (0.5, 1, 2, 5, 10, 20, 25, 50):
        if v / s <= 4: return s, s * max(1, math.ceil(v / s))
for i, (key, lab) in enumerate(ROWS):
    for j, (n, name) in enumerate(FC.SC):
        ax = axs[i, j]; y = [float(V[(n, k)][key]) for k in KS]; e = [2 * float(V[(n, k)][key + "_se"]) for k in KS]
        ax.errorbar(KS, y, yerr=e, color=FC.HI, lw=0.9, elinewidth=0.6, capsize=0, marker="o", ms=3.4, mfc="white", mec=FC.HI, mew=0.8, zorder=3)
        ax.plot(0, y[KS.index(0.0)], "o", ms=4.2, mfc=FC.HI, mec=FC.HI, zorder=4)
        st, top = nice(max(a + b for a, b in zip(y, e)) * 1.05); ax.set_ylim(0, top); ax.set_yticks([st * q for q in range(int(round(top / st)) + 1)])
        w = max(abs(KS[0]), abs(KS[-1])); ax.set_xlim(-w - 0.35 * w, w + 0.35 * w)
        ax.set_xticks([k for k in KS if float(k).is_integer()]); ax.set_xticklabels([f"{k:+g}".replace("+0", "0").replace("-", "\u2212") for k in KS if float(k).is_integer()], fontsize=6)
        ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
        if i == 0: ax.set_title(name.replace("\nmild to\nmoderate", "\nmild to moderate"), fontsize=6.8, pad=4, color="0.1")
    axs[i, 0].set_ylabel(lab, labelpad=3)
fig.text(0.547, 0.015, "$M$, in outcome SDs from the default", ha="center", fontsize=7)
for ax, l in zip(axs[:, 0], "ab"): ax.text(-0.62, 1.12, l, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
fig.canvas.draw()
require_matplotlib_panel_alignment(fig, json_out=str(H / "fig_m.alignment.json"), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
fig.savefig(H / "fig_m.pdf"); fig.savefig(H / "fig_m.png", dpi=220); print("fig_m.pdf written; M values (SDs):", KS)
