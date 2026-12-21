"""Shared look for the figures: colors, fonts and two small helpers."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK_2, MUTED, GRID, AXIS, PAPER = "#0f1b33", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

for ttf in (HERE / "assets" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 10, "text.color": INK, "mathtext.fontset": "cm",
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "figure.figsize": (7.2, 4.2), "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.18,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2, "axes.labelsize": 9.5,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "ytick.major.size": 0,
    "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
})


def title(ax, headline, subtitle):
    """The finding as the title; what is plotted as a smaller line beneath it."""
    ax.set_title(headline, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color=INK_2)


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.png")
    plt.close(fig)
