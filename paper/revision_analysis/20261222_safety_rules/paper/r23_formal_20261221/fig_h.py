#!/usr/bin/env python3
"""Figure S1: cKG by the number of patients after the trial, H (FORMAL_H.csv). Trials of 60 participants; filled: H = 100; bars: 2 Monte Carlo SEs."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.edgecolor": "0.3", "axes.spines.right": False, "axes.spines.top": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.color": "0.2", "ytick.color": "0.2", "ytick.labelsize": 7})
SC = [("CB12-S12", "Cancer 1", ""), ("CANCER", "Cancer 2", ""), ("CB12-S4", "Cancer 3", ""), ("OSA-severe", "Sleep apnea,\nsevere", ""), ("OSA-mild", "Sleep apnea,\nmild to moderate", "")]
HS = ["0", "30", "100", "300", "1000", "inf"]; XP = [0, 1, 2, 3, 4, 5.4]; XT = ["0", "30", "100", "300", "1,000", "\u221e"]; C = "#1F5FA8"
R = {(r["setting"], r["H"]): r for r in csv.DictReader(open(D.parents[1] / "design_fix_20261220/FORMAL_H.csv"))}
ROWS = [("correct", "Correct selection\n(% of trials)", 60, 20, None), ("best", "At the target\n(% of participants)", 40, 10, None), ("toxic", "Toxic selection\n(% of trials)", 40, 10, 30.), ("above", "Above the limit\n(% of participants)", 40, 10, 25.)]
W, HT = 6.5, 5.45; fig = plt.figure(figsize=(W, HT)); L, RT, GX = 0.70, 6.44, 0.13; pw = (RT - L - 4 * GX) / 5; ph = 0.86; bot = [3.60, 2.62, 1.46, 0.48]; ax = {}
for i, (key, lab, top, st, ref) in enumerate(ROWS):
    for j, (n, name, adv) in enumerate(SC):
        a = fig.add_axes([(L + j * (pw + GX)) / W, bot[i] / HT, pw / W, ph / HT]); ax[i, j] = a; k = 100 / 60 if key in ("best", "above") else 1
        y = [k * float(R[(n, h)][key]) for h in HS]; e = [2 * k * float(R[(n, h)][key + "_se"]) for h in HS]; assert max(p + q for p, q in zip(y, e)) <= top
        for u in (slice(0, 5), slice(5, 6)): a.errorbar(XP[u], y[u], yerr=e[u], color=C, lw=1.0, elinewidth=0.7, marker="o", ms=3.5, mfc="white", mec=C, mew=0.9, zorder=3)
        a.plot(2, y[2], "o", ms=4.4, mfc=C, mec=C, zorder=4)
        a.set_ylim(0, top); a.set_yticks(range(0, top + 1, st)); a.set_xlim(-0.4, 5.8); a.set_xticks(XP); a.grid(axis="y", color="0.9", lw=0.5); a.set_axisbelow(True)
        a.set_xticklabels(XT if i == 3 else [""] * 6, fontsize=6.6, rotation=45, ha="right", rotation_mode="anchor")
        for xb in (4.62, 4.78): a.plot([xb - 0.06, xb + 0.06], [-0.04, 0.04], transform=a.get_xaxis_transform(), color="0.2", lw=0.6, clip_on=False, zorder=5)
        if ref: a.axhline(ref, color="0.35", lw=0.7, ls=(0, (3, 2)), zorder=2)
        if ref and j == 0: a.text(-0.3, ref + 1, f"{ref:.0f}% of " + ("trials" if key == "toxic" else "participants"), fontsize=6.2, color="0.3", va="bottom")
        if j: a.set_yticklabels([])
        if i == 0:
            a.text(0.5, 1.50, name, transform=a.transAxes, ha="center", va="center", fontsize=7.8, color="0.1", linespacing=1.05); a.text(0.5, 1.78, adv, transform=a.transAxes, ha="center", va="center", fontsize=7.8, color="0.1", fontweight="bold")
    ax[i, 0].text(-0.42, 0.5, lab, transform=ax[i, 0].transAxes, rotation=90, ha="center", va="center", fontsize=7.1, color="0.1", linespacing=1.1); ax[i, 0].text(-0.60, 1.08, "abcd"[i], transform=ax[i, 0].transAxes, fontsize=9, fontweight="bold", va="center")
x, y = (lambda v: v / W), (lambda v: v / HT); hd = dict(fontsize=7.8, fontweight="bold", color="0.1", va="center")
c0 = lambda j: L + j * (pw + GX)
for p, q, s in ((c0(0), c0(0) + pw, "Most effective combination\nwithin the toxicity limit"), (c0(1), RT, "Most effective combination\nabove the toxicity limit")):
    fig.text(x((p + q) / 2), y(bot[0] + ph + 0.77), s, fontsize=7.8, fontweight="bold", color="0.1", ha="center", va="center", linespacing=1.15)
    fig.add_artist(Line2D([x(p), x(q)], [y(bot[0] + ph + 0.615)] * 2, color="0.35", lw=0.8))
fig.text(x(L), y(bot[0] + ph + 0.13), "Target combination (higher is better)", **hd); fig.text(x(L), y(bot[2] + ph + 0.13), "Combinations above the limit (lower is better)", **hd)
fig.text(x((L + RT) / 2), y(0.08), "Number of patients after the trial, $H$", ha="center", va="center", fontsize=7.8)
fig.savefig(D / "fig_h.pdf"); print("ok")
