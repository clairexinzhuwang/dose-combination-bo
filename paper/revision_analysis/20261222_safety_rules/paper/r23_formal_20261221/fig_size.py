#!/usr/bin/env python3
"""Figure 2: operating characteristics with 20 to 60 participants. Five acquisition functions: FORMAL_SIZE.csv and FORMAL_MORE.csv; Comb-BOIN12 with
continuous efficacy: SIZE_CB12C.csv. 1,000 trials per point."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "0.3",
                     "axes.spines.right": False, "axes.spines.top": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.color": "0.2", "ytick.color": "0.2", "xtick.labelsize": 7, "ytick.labelsize": 7})
R = [r for r in csv.DictReader(open(DF / "FORMAL_SIZE.csv")) if int(r["trials"]) == 1000] + list(csv.DictReader(open(DF / "FORMAL_MORE.csv")))
V = {(r["setting"], r["design"], int(r["N"])): r for r in R}
for r in csv.DictReader(open(H / "SIZE_CB12C.csv")):
    if r["version"] == "continuous" and r["rule"] == "contour": V[(r["setting"], "CB12C", int(r["N"]))] = {k: r["cb_" + k] for k in ("correct", "best", "toxic", "above")}
NS = (20, 30, 40, 50, 60)
SC = [("CB12-S12", "Cancer 1", ""), ("CANCER", "Cancer 2", ""), ("CB12-S4", "Cancer 3", ""), ("OSA-severe", "Sleep apnea,\nsevere", ""), ("OSA-mild", "Sleep apnea,\nmild to moderate", "")]
D = [("cKG", "cKG", "#1F5FA8", "o", 1.5, 3.7, "-"), ("cEI", "cEI", "#2A8C6A", "s", 0.9, 3.1, (0, (5, 1.6))), ("thompson", "Thompson sampling", "#7A5BA6", "D", 0.9, 2.8, (0, (1.2, 1.2))),
     ("tMSE", "tMSE", "#C4500A", "^", 0.9, 3.5, (0, (6, 1.4, 1.2, 1.4))), ("entropy", "Entropy reduction", "#C99A2E", "v", 0.9, 3.5, (0, (2.6, 1.2))),
     ("CB12C", "Comb-BOIN12", "0.1", "x", 1.3, 3.6, "-")]
ROWS = [("correct", "Correct selection\n(% of trials)", 80, 20, None), ("best", "At the target\n(% of participants)", 40, 10, None),
        ("toxic", "Toxic selection\n(% of trials)", 60, 20, 30.), ("above", "Above the limit\n(% of participants)", 40, 10, 25.)]
W, HT = 6.5, 6.25; fig = plt.figure(figsize=(W, HT)); L, RT, GX = 0.70, 6.44, 0.13; pw = (RT - L - 4 * GX) / 5; ph = 0.95
bot = [3.78, 2.71, 1.45, 0.38]; ax = {}
for i, (key, lab, top, st, ref) in enumerate(ROWS):
    for j, (n, name, adv) in enumerate(SC):
        a = fig.add_axes([(L + j * (pw + GX)) / W, bot[i] / HT, pw / W, ph / HT]); ax[i, j] = a
        for d, dl, c, m, lw, ms, ls in D:
            y = [float(V[(n, d, N)][key]) * (100. / N if key in ("best", "above") else 1.) for N in NS]; assert max(y) < top
            a.plot(NS, y, color=c, lw=lw, ls=ls, marker=m, ms=ms, mfc=c if d == "cKG" else "white", mec=c, mew=0.9 if d != "CB12C" else 1.1, zorder={"cKG": 5, "CB12C": 4}.get(d, 3), clip_on=False)
        a.set_ylim(0, top); a.set_yticks(range(0, top + 1, st)); a.set_xlim(16, 64); a.set_xticks(NS); a.grid(axis="y", color="0.9", lw=0.5); a.set_axisbelow(True)
        if ref: a.axhline(ref, color="0.35", lw=0.7, ls=(0, (3, 2)), zorder=2)
        if ref and j == 0: a.text(17, ref + (1.5 if top == 60 else 1), f"{ref:.0f}% of " + ("trials" if key == "toxic" else "participants"), fontsize=6.2, color="0.3", va="bottom")
        if j: a.set_yticklabels([])
        if i < 3: a.set_xticklabels([])
        if i == 0:
            a.text(0.5, 1.45, name, transform=a.transAxes, ha="center", va="center", fontsize=7.8, color="0.1", linespacing=1.05)
            a.text(0.5, 1.70, adv, transform=a.transAxes, ha="center", va="center", fontsize=7.8, color="0.1", fontweight="bold")
    ax[i, 0].text(-0.42, 0.5, lab, transform=ax[i, 0].transAxes, rotation=90, ha="center", va="center", fontsize=7.4, color="0.1", linespacing=1.1)
    ax[i, 0].text(-0.60, 1.08, "abcd"[i], transform=ax[i, 0].transAxes, fontsize=9, fontweight="bold", va="center")
x, y = (lambda v: v / W), (lambda v: v / HT); hd = dict(fontsize=7.8, fontweight="bold", color="0.1", va="center")
c0 = lambda j: L + j * (pw + GX)
for p, q, s in ((c0(0), c0(0) + pw, "Most effective combination\nwithin the toxicity limit"), (c0(1), RT, "Most effective combination\nabove the toxicity limit")):
    fig.text(x((p + q) / 2), y(bot[0] + ph + 0.77), s, fontsize=7.8, fontweight="bold", color="0.1", ha="center", va="center", linespacing=1.15)
    fig.add_artist(Line2D([x(p), x(q)], [y(bot[0] + ph + 0.615)] * 2, color="0.35", lw=0.8))
fig.text(x(L), y(bot[0] + ph + 0.13), "Target combination (higher is better)", **hd); fig.text(x(L), y(bot[2] + ph + 0.13), "Combinations above the limit (lower is better)", **hd)
fig.text(x((L + RT) / 2), y(0.09), "Participants in the trial", ha="center", va="center", fontsize=7.8)
h = [Line2D([], [], color=c, lw=lw, ls=ls, marker=m, ms=ms, mfc=c if d == "cKG" else "white", mec=c, mew=0.9) for d, dl, c, m, lw, ms, ls in D]
g1, g2 = L + 4.02, L + 4.36
fig.text(x((L + g1) / 2), y(HT - 0.09), "Bayesian optimization, by acquisition function", ha="center", **hd); fig.text(x((g2 + RT) / 2), y(HT - 0.09), "Model-assisted design", ha="center", **hd)
for p, q in ((L, g1), (g2, RT)): fig.add_artist(Line2D([x(p), x(q)], [y(HT - 0.20)] * 2, color="0.35", lw=0.8))
fig.legend(h[:5], [q[1] for q in D[:5]], loc="center", ncol=5, bbox_to_anchor=(x((L + g1) / 2), y(HT - 0.34)), fontsize=7.2, frameon=False, handlelength=2.3, columnspacing=0.9, borderpad=0, handletextpad=0.45)
fig.legend(h[5:], [D[5][1]], loc="center", bbox_to_anchor=(x((g2 + RT) / 2), y(HT - 0.34)), fontsize=7.2, frameon=False, handlelength=2.3, borderpad=0, handletextpad=0.45)
fig.savefig(H / "fig_size.pdf"); print("ok")
