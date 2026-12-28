"""Shared settings of the figure scripts."""
import matplotlib as mpl
mpl.use("agg")
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False, "axes.linewidth": 0.6, "axes.edgecolor": "0.3",
                     "xtick.major.width": 0.6, "xtick.major.size": 2.5, "xtick.color": "0.2", "axes.labelcolor": "0.1"})
HI = "#1F5FA8"
