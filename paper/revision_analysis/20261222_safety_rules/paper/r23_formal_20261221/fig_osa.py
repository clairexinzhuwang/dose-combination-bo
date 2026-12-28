#!/usr/bin/env python3
"""Figure 1: the two sleep apnea surfaces of Willard et al. as used in the simulations. Shading and upper number: mean reduction of the
apnea-hypopnea index; lower number: DLT probability (%). Red line: the 30% limit; solid frame: the target; dashed frame: the most effective combination."""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; E = H.parents[1] / "design_fix_20261220"; os.chdir(E); sys.path.insert(0, str(E))
sys.path.insert(0, str(H))
import fig_common as FC   # noqa: E402,F401
import run_fix as RF   # noqa: E402
from scipy.stats import norm   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Rectangle   # noqa: E402
plt.rcParams.update({"axes.spines.left": False, "axes.spines.bottom": False})
CM = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#DCE8F4", "#A9C8E4", "#6FA3D0"]); LIM = "#C0392B"
AX_, AT = ["0", "2.5", "5", "7.5", "10"], ["0", "25", "50", "75", "100"]
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.05), sharey=True); fig.subplots_adjust(left=0.075, right=0.905, top=0.83, bottom=0.135, wspace=0.09)
for ax, n, t, l in zip(axs, ("OSA-severe", "OSA-mild"), ("Severe disease", "Mild to moderate disease"), "ab"):
    s = RF.SET[n][0]; ab = {tuple(p): a for p, a in zip(s["levels"], s["above"])}; ab[(0, 0)] = False
    for k, (i, j) in enumerate(s["levels"]):
        e, p = s["e"][k], 100 * norm.cdf(s["h"][k]); assert (p > 30) == bool(s["above"][k])
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=CM(min(e, 21) / 21), ec="white", lw=1.2, zorder=1))
        tg = k == s["target"]
        ax.text(j, i + .13, f"{e:.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold" if tg else "normal", color="0.05", zorder=4)
        ax.text(j, i - .23, f"{p:.0f}%", ha="center", va="center", fontsize=6.2, color=LIM if ab[(i, j)] else "0.3", fontweight="bold" if tg else "normal", zorder=4)
        if tg: ax.add_patch(Rectangle((j - .47, i - .47), .94, .94, fc="none", ec="0.05", lw=1.7, zorder=5))
        if k == max(range(len(s["e"])), key=lambda q: s["e"][q]): assert s["above"][k]; ax.add_patch(Rectangle((j - .45, i - .45), .90, .90, fc="none", ec="0.05", lw=1.1, ls=(0, (3, 2)), zorder=5)); print(n, s["levels"][k], round(float(e), 1), round(float(p)))
    for (i, j), a in ab.items():   # the limit: edges between a combination above it and an acceptable one
        for di, dj in ((1, 0), (0, 1)):
            q = (i + di, j + dj)
            if q in ab and ab[q] != a:
                x = [j - .5, j + .5] if di else [j + .5] * 2; y = [i + .5] * 2 if di else [i - .5, i + .5]
                ax.plot(x, y, color=LIM, lw=1.7, zorder=6, solid_capstyle="projecting")
    ax.set_xlim(-.52, 4.52); ax.set_ylim(-.52, 4.52); ax.set_xticks(range(5)); ax.set_xticklabels(AT); ax.set_yticks(range(5)); ax.set_yticklabels(AX_); ax.tick_params(length=0, labelsize=7, pad=3)
    ax.text(0, 0, "no drug", ha="center", va="center", fontsize=5.8, color="0.55", zorder=2)
    ax.set_xlabel("Atomoxetine (mg)", labelpad=3); ax.set_title(t, fontsize=7.6, pad=5, color="0.1"); ax.text(-.02, 1.035, l, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")
axs[0].set_ylabel("Aroxybutynin (mg)", labelpad=3)
cax = fig.add_axes([0.925, 0.2, 0.014, 0.56]); cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 21), CM), cax=cax); cb.outline.set_visible(False); cb.set_ticks([0, 5, 10, 15, 20]); cb.ax.tick_params(labelsize=6.2, length=0, pad=2)
cb.set_label("Mean reduction (events per hour)", fontsize=6.4, labelpad=3)
fig.legend([Rectangle((0, 0), 1, 1, fc="none", ec="0.05", lw=1.6), Rectangle((0, 0), 1, 1, fc="none", ec="0.05", lw=1.1, ls=(0, (3, 2))), Line2D([], [], color=LIM, lw=1.7)], ["Target (most effective combination within the limit)", "Most effective combination", "Toxicity limit (30%)"], loc="upper center", bbox_to_anchor=(0.49, 1.0), ncol=3, fontsize=6.8, frameon=False, handlelength=1.5, columnspacing=2.2)
fig.savefig(H / "fig_osa.pdf"); print("wrote fig_osa.pdf")
