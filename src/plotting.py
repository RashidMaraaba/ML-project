"""One plotting style for every figure in the report (white background, thin marks, quiet grid)."""
import matplotlib.pyplot as plt

# Categorical colours in a FIXED order (slot 1 = first series, slot 2 = second, ...)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"        # titles, values
INK_2 = "#666666"      # axis labels, ticks, notes
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def setup():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 9, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def save(fig, name, folder):
    path = folder / name
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)
