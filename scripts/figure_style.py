"""Typography, ink colours and line weights for the manuscript figures."""

import matplotlib as mpl
from matplotlib.ticker import AutoMinorLocator

BLUE = "#22699D"
INK = "#252A2E"
INNER = "#579CCD"
OUTER = "#CFE3F1"
TEAL = "#168273"
ORANGE = "#BA612A"
PURPLE = "#77569C"


def apply_style():
    """Set the print style before constructing the Matplotlib figure."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 9,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.size": 1.7,
        "ytick.minor.size": 1.7,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "ytick.direction": "in",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "lines.linewidth": 1.4,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def add_half_ticks(ax):
    """Give linear axes one unlabeled subdivision per major interval."""
    if ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
