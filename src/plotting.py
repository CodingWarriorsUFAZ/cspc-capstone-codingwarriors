"""Shared figure style so all figures in the paper look consistent."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed (works on servers)
import matplotlib.pyplot as plt  # noqa: E402

# Fixed colour per battery and per model (colour-blind-checked categorical
# palette).  A battery or model always keeps the same colour in every figure.
BATTERY_COLORS = {"B0005": "#257de0", "B0006": "#f47230",
                  "B0007": "#00b894", "B0018": "#f2a600"}
BATTERY_MARKERS = {"B0005": "o", "B0006": "s", "B0007": "^", "B0018": "D"}
MODEL_COLORS = {"linear": "#257de0", "exponential": "#f47230",
                "power": "#00b894", "quadratic": "#6a4ce2"}
MODEL_STYLES = {"linear": "-", "exponential": "--", "power": "-.",
                "quadratic": ":"}
GREY = "#6f6f6f"

SINGLE_COLUMN_WIDTH = 3.4  # inches, one column of the two-column template
DOUBLE_COLUMN_WIDTH = 7.0


def setup_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "savefig.dpi": 300,
        "savefig.bbox": "tight", "figure.dpi": 100,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
