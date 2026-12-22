#!/usr/bin/env python3
"""Supporting Information figure: Comb-BOIN12 in sleep apnea at response thresholds c = 2.5 to 15 events per hour (published binary
response; REVIEW2_C.csv, ana_review2.py) against cKG at its prespecified default M, which does not use c
(FORMAL_MCURVE.csv k = 0 = Table 1). Rows: correct and toxic selection; columns: the two sleep apnea scenarios. Dotted line: mean fall at the
target (run_fix.SET e[target]: 7.68 and 13.21). Style of fig_common.py."""
import csv, sys
from pathlib import Path
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(H))
import fig_common as FC   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402
try: from audit_panel_alignment import require_matplotlib_panel_alignment   # optional external layout check
except ImportError:
    def require_matplotlib_panel_alignment(*a, **k): return None
plt.rcParams.update({"axes.spines.left": True, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "ytick.color": "0.2", "ytick.labelsize": 6.5})
MC = {r["setting"]: r for r in csv.DictReader(open(DF / "FORMAL_MCURVE.csv")) if int(r["trials"]) == 1000 and float(r["k"]) == 0}
CC = [r for r in csv.DictReader(open(DF / "REVIEW2_C.csv")) if int(r["trials"]) == 1000 and r["version"] == "count"]
PAN = [("OSA-mild", "Sleep apnea, mild to moderate", 7.68), ("OSA-severe", "Sleep apnea, severe", 13.21)]
ROWS = [("correct", "Correct selection\n(% of trials)"), ("toxic", "Toxic selection\n(% of trials)")]
YMAX = {("OSA-mild", "correct"): (20, 5), ("OSA-severe", "correct"): (40, 10), ("OSA-mild", "toxic"): (50, 10), ("OSA-severe", "toxic"): (30, 10)}
CS = (2.5, 5, 7.5, 10, 12.5, 15)
fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.0))
fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.11, wspace=0.25, hspace=0.42)
for i, (key, ylab) in enumerate(ROWS):
    for j, (n, title, fall) in enumerate(PAN):
        ax = axs[i, j]
        k = MC[n]; v, se = float(k[key]), float(k[key + "_se"])
        ax.axhspan(v - 2 * se, v + 2 * se, color=FC.HI, alpha=0.13, lw=0, zorder=1)
        ax.axhline(v, color=FC.HI, lw=1.4, zorder=2)
        ax.axvline(fall, color="0.5", lw=0.7, ls=(0, (1, 2)), zorder=1)
        p = sorted((float(r["c"]), float(r[key]), float(r[key + "_se"])) for r in CC if r["setting"] == n)
        ax.errorbar([q[0] for q in p], [q[1] for q in p], yerr=[2 * q[2] for q in p], fmt="none", ecolor="0.25", elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
        ax.plot([q[0] for q in p], [q[1] for q in p], color="0.25", lw=1.0, marker="D", ms=3.2, mfc="0.25", mec="0.25", zorder=4)
        top, st = YMAX[(n, key)]; ax.set_ylim(0, top); ax.set_yticks(range(0, top + 1, st))
        ax.set_xlim(1.5, 16); ax.set_xticks(CS); ax.set_xticklabels([f"{c:g}" for c in CS], fontsize=6.5)
        if i == 0: ax.set_title(title, fontsize=7.5, pad=4)
        if i == 1: ax.set_xlabel("Response threshold $c$ of Comb-BOIN12 (events per hour)", fontsize=7)
        if j == 0: ax.set_ylabel(ylab, fontsize=7)
        ax.text(-0.15 if j == 0 else -0.10, 1.04, "abcd"[2 * i + j], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
h = [Line2D([], [], color="0.25", lw=1.0, marker="D", ms=3.2, label="Comb-BOIN12 at threshold $c$"),
     Line2D([], [], color=FC.HI, lw=1.4, label="cKG at its default $M$ (does not use $c$)"),
     Patch(facecolor=FC.HI, alpha=0.13, label="cKG $\\pm$2 SE"),
     Line2D([], [], color="0.5", lw=0.7, ls=(0, (1, 2)), label="Mean fall at the target")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=6.5, handlelength=2.2, columnspacing=1.5)
fig.canvas.draw()
require_matplotlib_panel_alignment(fig, json_out=str(H / "fig_thr.alignment.json"), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
fig.savefig(H / "fig_thr.pdf"); fig.savefig(H / "fig_thr.png", dpi=220); print("wrote fig_thr.pdf")
