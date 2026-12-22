#!/usr/bin/env python3
"""Figure 2 (small multiples, calibration-curve form as in Lee and Cheung 2011, Fig. 1): cKG against the patient horizon H
(0, 30, 100, 300, 1000, infinity), one panel per scenario; top row correct selection, bottom row participants at the target; bars +-2 Monte Carlo SE;
H = 100 filled. Data: design_fix_20261220/FORMAL_H.csv (ana_formal.py [6]), 1,000 trials per point."""
import csv, sys, math
from pathlib import Path
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(H))
import fig_common as FC   # noqa: E402  (rcParams, colours, scenario names)
import matplotlib.pyplot as plt   # noqa: E402
try: from audit_panel_alignment import require_matplotlib_panel_alignment   # optional external layout check
except ImportError:
    def require_matplotlib_panel_alignment(*a, **k): return None
plt.rcParams.update({"axes.spines.left": True, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "ytick.color": "0.2", "ytick.labelsize": 6.5})
# Every H labelled, axis broken before infinity (a different rule: second term only), infinity not joined;
# rows in the order of Figure 1 (correct selection first) and the same y-labels.
HS = ["0", "30", "100", "300", "1000", "inf"]; XP = [0, 1, 2, 3, 4, 5.4]; XT = ["0", "30", "100", "300", "1,000", "\u221e"]
R = {(r["setting"], r["H"]): r for r in csv.DictReader(open(DF / "FORMAL_H.csv"))}
assert all(int(R[(n, h)]["trials"]) == 1000 for n, _ in FC.SC for h in HS)
ROWS = [("correct", "Correct selection\n(% of trials)"), ("best", "Participants at\nthe target")]
fig, axs = plt.subplots(2, 5, figsize=(6.5, 3.2))
fig.subplots_adjust(left=0.105, right=0.99, top=0.86, bottom=0.17, wspace=0.42, hspace=0.22)
def nice(v):
    for s in (2, 5, 10, 20, 25, 50):
        if v / s <= 4: return s, s * math.ceil(v / s)
for i, (key, lab) in enumerate(ROWS):
    for j, (n, name) in enumerate(FC.SC):
        ax = axs[i, j]; y = [float(R[(n, h)][key]) for h in HS]; e = [2 * float(R[(n, h)][key + "_se"]) for h in HS]; x = XP
        ax.errorbar(x[:5], y[:5], yerr=e[:5], color=FC.HI, lw=0.9, elinewidth=0.6, capsize=0, marker="o", ms=3.4, mfc="white", mec=FC.HI, mew=0.8, zorder=3)
        ax.errorbar(x[5:], y[5:], yerr=e[5:], color=FC.HI, lw=0, elinewidth=0.6, capsize=0, marker="o", ms=3.4, mfc="white", mec=FC.HI, mew=0.8, zorder=3)
        ax.plot(2, y[2], "o", ms=4.2, mfc=FC.HI, mec=FC.HI, zorder=4)
        st, top = nice(max(a + b for a, b in zip(y, e)) * 1.05); ax.set_ylim(0, top); ax.set_yticks(range(0, top + 1, st))
        ax.set_xlim(-0.4, 5.8); ax.set_xticks(x); ax.set_xticklabels(XT if i == 1 else [""] * 6, fontsize=5.8, rotation=45, ha="right", rotation_mode="anchor")
        for xb in (4.62, 4.78): ax.plot([xb - 0.06, xb + 0.06], [-0.035, 0.035], transform=ax.get_xaxis_transform(), color="0.2", lw=0.6, clip_on=False, zorder=5)
        ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
        if i == 0: ax.set_title(name.replace("\nmild to\nmoderate", "\nmild to moderate"), fontsize=6.8, pad=4, color="0.1")
    axs[i, 0].set_ylabel(lab, labelpad=3)
fig.text(0.547, 0.015, "Patients after the trial, $H$", ha="center", fontsize=7)
for ax, l in zip(axs[:, 0], "ab"): ax.text(-0.62, 1.12, l, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
fig.canvas.draw()
require_matplotlib_panel_alignment(fig, json_out=str(H / "fig_h.alignment.json"), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
fig.savefig(H / "fig_h.pdf"); fig.savefig(H / "fig_h.png", dpi=220); print("fig_h.pdf written")
