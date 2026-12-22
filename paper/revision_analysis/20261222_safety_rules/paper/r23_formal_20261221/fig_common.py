"""Shared settings of the figure scripts, and figure(), a forest-style dot plot that the current figures do not use. Each scenario is a block of five named rows
(cKG first, in blue; the other designs in grey); columns = measures, one common axis per column; thin rules only, no frame, no tints.
cKG markers: open circle = low end of the design input, filled circle = value used, open square = high end, joined by a thin line."""
import matplotlib as mpl
mpl.use("agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False, "axes.linewidth": 0.6, "axes.edgecolor": "0.3",
                     "xtick.major.width": 0.6, "xtick.major.size": 2.5, "xtick.color": "0.2", "axes.labelcolor": "0.1"})
HI = "#1F5FA8"; GR = "0.4"
SC = [("CB12-S12", "4\u00d74 grid,\nlimit 30%"), ("CANCER", "Cancer"), ("CB12-S4", "4\u00d74 grid,\nlimit 35%"), ("OSA-severe", "Sleep apnea,\nsevere"), ("OSA-mild", "Sleep apnea,\nmild to\nmoderate")]
COMP = [("cEI", "cEI", "s"), ("tMSE", "tMSE", "^"), ("entropy", "Entropy reduction", "v"), ("Comb-BOIN12", "Comb-BOIN12", "D")]
CK_MARK = [dict(marker="o", ms=4.4, mfc="white", mec=HI, mew=1.0), dict(marker="o", ms=5.8, mfc=HI, mec=HI, mew=0.8), dict(marker="s", ms=4.2, mfc="white", mec=HI, mew=1.0)]


def figure(cols, ck, other, ck_labels):
    """cols: list of (key, axis label, xmax). ck[n][key] = (low, used, high); other[n][key][design] = value."""
    rows = ["cKG"] + [dl for _, dl, _ in COMP]; nb = len(rows); gap = 0.9
    fig, axs = plt.subplots(1, len(cols), figsize=(6.5, 4.35), sharey=True)
    fig.subplots_adjust(left=0.29, right=0.985, top=0.9, bottom=0.1, wspace=0.1)
    Y = {}; y = 0.0
    for n, _ in SC[::-1]:
        for j in range(nb)[::-1]: Y[(n, j)] = y; y += 1
        y += gap
    top = y - gap
    for ax, (key, lab, xmax) in zip(axs, cols):
        for b, (n, name) in enumerate(SC):
            lo, us, hi = ck[n][key]; yc = Y[(n, 0)]
            ax.plot([min(lo, us, hi), max(lo, us, hi)], [yc] * 2, color=HI, lw=1.0, zorder=3, solid_capstyle="butt")
            for v, st in zip((lo, us, hi), CK_MARK): ax.plot(v, yc, ls="none", zorder=5 if st is CK_MARK[1] else 4, **st)
            for j, (d, dl, m) in enumerate(COMP, start=1):
                ax.plot(other[n][key][d], Y[(n, j)], "o", color=GR, ms=3.6, mec="white", mew=0.3, ls="none", zorder=3)
            if b: ax.axhline(Y[(n, 0)] + 0.5 + gap / 2, color="0.8", lw=0.5, zorder=0)
        ax.set_xlim(0, xmax); ax.set_ylim(-0.8, top + 0.2); ax.set_xlabel(lab)
        ax.grid(axis="x", color="0.9", lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0, labelsize=6.3, pad=3)
    axs[0].set_yticks([Y[(n, j)] for n, _ in SC for j in range(nb)]); axs[0].set_yticklabels([r for _ in SC for r in rows])
    for t, j in zip(axs[0].get_yticklabels(), [j for _ in SC for j in range(nb)]): t.set_color(HI if j == 0 else "0.3")
    for n, name in SC:                                                            # scenario name to the left of its block
        yc = (Y[(n, 0)] + Y[(n, nb - 1)]) / 2
        axs[0].annotate(name, (0, yc), xycoords=("figure fraction", "data"), xytext=(0.012, 0), textcoords=("figure fraction", "offset points"),
                        ha="left", va="center", fontsize=7, color="0.05", annotation_clip=False, linespacing=1.15)
    for ax, t in zip(axs, "abcd"): ax.text(0.0, 1.015, t, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
    h = [Line2D([], [], ls="none", **st) for st in CK_MARK]
    fig.legend(h, ck_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.63, 1.0), fontsize=6.6, frameon=False, handlelength=1.0, handletextpad=0.4, columnspacing=1.6)
    return fig, axs
