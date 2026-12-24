#!/usr/bin/env python3
"""Trial-size figures of the paper, on the final design.
fig_size.pdf (main text): rows = correct selection, participants at the target, toxic selection, participants above the limit; columns = the
five scenarios; x = 20 to 60 participants; one line per design. fig_loss.pdf (Supporting Information): the loss of Willard et al., same layout,
one row. Values from design_fix_20261220/FORMAL_SIZE.csv (ana_size.py); same style as fig_h.py / fig_m.py (fig_common.py).
Rows b and d in % of participants. Dashed reference levels: 30% toxic selection (Willard et al. 2026) and 25% of participants above the limit
(escalation with overdose control: Babb et al. 1998; Shi and Yin 2013)."""
import csv, sys
from pathlib import Path
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"; sys.path.insert(0, str(H))
import fig_common as FC   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
try: from audit_panel_alignment import require_matplotlib_panel_alignment   # optional external layout check
except ImportError:
    def require_matplotlib_panel_alignment(*a, **k): return None
plt.rcParams.update({"axes.spines.left": True, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "ytick.color": "0.2", "ytick.labelsize": 6.5})
R = [r for r in csv.DictReader(open(DF / "FORMAL_SIZE.csv")) if int(r["trials"]) == 1000]
R += list(csv.DictReader(open(DF / "FORMAL_MORE.csv"))) if (DF / "FORMAL_MORE.csv").exists() else []   # greedy and Thompson sampling (ana_more.py)
V = {(r["setting"], r["design"], int(r["N"])): r for r in R}
NS = (20, 30, 40, 50, 60)
# Okabe-Ito hues; cKG keeps the blue of Figures 2 and 3. Markers carry identity too (print, colour vision).
# Main figure = cKG and the four published scores; greedy (ablation) only in SI tables. Distinct shapes.
MAIN = [("cKG", "cKG", FC.HI, "o", 1.4, 3.6), ("cEI", "cEI", "#E69F00", "s", 0.9, 3.0), ("thompson", "Thompson sampling", "#CC79A7", "D", 0.9, 2.8),
        ("tMSE", "tMSE", "#D55E00", "^", 0.9, 3.4), ("entropy", "Entropy reduction", "#56B4E9", "v", 0.9, 3.4)]
D = MAIN


def nice(v):
    for s in (0.5, 1, 2, 5, 10, 20, 25, 50):
        if v / s <= 4: return s, s * max(1, -(-v // s))


def draw(rows, path, height, legend_y, D=MAIN):
    fig, axs = plt.subplots(len(rows), 5, figsize=(6.5, height), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.99, top=1 - 0.62 / height, bottom=0.42 / height, wspace=0.42, hspace=0.36)
    for i, (key, lab) in enumerate(rows):
        for j, (n, name) in enumerate(FC.SC):
            ax = axs[i, j]; top = 0
            for d, dl, c, m, lw, ms in D:
                pts = [(N, float(V[(n, d, N)][key]) * (100. / N if key in PCT else 1.)) for N in NS if (n, d, N) in V]
                if not pts: continue
                x, y = zip(*pts); top = max(top, max(y))
                ax.plot(x, y, color=c, lw=lw, marker=m, ms=ms, mfc=c if d == "cKG" else "white", mec=c, mew=0.8, zorder=4 if d == "cKG" else 3)
            ref = REF.get(key)
            if ref: assert top < 40; ax.set_ylim(0, 40); ax.set_yticks([0, 10, 20, 30, 40]); ax.axhline(ref, color="0.35", lw=0.7, ls=(0, (3, 2)), zorder=2)
            else: st, tp = nice(top * 1.08 if top > 0 else 1); ax.set_ylim(0, tp); ax.set_yticks([st * q for q in range(int(round(tp / st)) + 1)])
            if ref and j == 0: ax.text(17, ref + 0.8, f"{ref:.0f}% reference", fontsize=5.6, color="0.3", va="bottom", ha="left")
            ax.set_xlim(16, 64); ax.set_xticks(NS); ax.set_xticklabels([str(N) for N in NS], fontsize=6)
            ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
            if i == 0: ax.set_title(name.replace("\nmild to\nmoderate", "\nmild to moderate"), fontsize=6.8, pad=4, color="0.1")
        axs[i, 0].set_ylabel(lab, labelpad=3)
    fig.text(0.547, 0.1 / height, "Participants in the trial", ha="center", fontsize=7)
    if len(rows) > 1:
        for ax, l in zip(axs[:, 0], "abcd"): ax.text(-0.62, 1.1, l, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
    h = [Line2D([], [], color=c, lw=lw, marker=m, ms=ms, mfc=c if d == "cKG" else "white", mec=c, mew=0.8) for d, dl, c, m, lw, ms in D]
    fig.legend(h, [dl for _, dl, *_ in D], loc="upper center", ncol=len(D), bbox_to_anchor=(0.547, legend_y), fontsize=6.6, frameon=False, handlelength=2.0, columnspacing=1.4)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(path.with_suffix(".alignment.json")), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(path); fig.savefig(path.with_suffix(".png"), dpi=220); print("wrote", path.name)


PCT = ("best", "above"); REF = {"toxic": 30., "above": 25.}
ROWS = [("correct", "Correct selection\n(% of trials)"), ("best", "At the target\n(% of participants)"), ("toxic", "Toxic selection\n(% of trials)"),
        ("above", "At pairs above the\nlimit (% of participants)")]
draw(ROWS, H / "fig_size.pdf", 5.6, 1.0)
draw([("loss", "Mean loss")], H / "fig_loss.pdf", 2.0, 1.0)
