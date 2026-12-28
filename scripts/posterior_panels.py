"""Shared publication layout for the transition and shared-parameter triangles."""
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

from figure_style import apply_style, BLUE, INK, INNER, OUTER

MASSES = (0.6827, 0.9545)
LCDM_STYLE = (0, (3.6, 2.2))
REFERENCE_STYLE = (0, (1.0, 2.0))
LCDM_BAND = "#E8E9E9"


class Parameter(NamedTuple):
    name: str
    label: str
    limits: tuple
    ticks: tuple
    ticklabels: tuple


HUBBLE = Parameter("H0", r"$H_0$", (67.7, 71.3),
                   (68, 69, 70, 71), ("68", "69", "70", "71"))


def new_triangle(parameters):
    """Use identical panel sizes and margins in both single-column figures."""
    apply_style()
    fig, axes = plt.subplots(3, 3, figsize=(3.40, 3.02))
    fig.subplots_adjust(left=.159, right=.969, bottom=.140, top=.962,
                        wspace=.092, hspace=.090)
    for row, ypar in enumerate(parameters):
        for col, xpar in enumerate(parameters):
            ax = axes[row, col]
            if col > row:
                ax.set_visible(False)
                continue
            ax.grid(False)
            ax.spines[:].set_visible(True)
            ax.tick_params(which="both", direction="in", top=True, right=True,
                           labeltop=False, labelright=False, labelsize=7.8, pad=2.2)
            ax.tick_params(which="major", width=.63, length=2.9)
            ax.tick_params(which="minor", width=.48, length=1.55)
            ax.set_xticks(xpar.ticks, xpar.ticklabels)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_xlim(*xpar.limits)
            ax.tick_params(labelbottom=(row == 2))
            if row == 2:
                ax.set_xlabel(xpar.label, fontsize=10.5, labelpad=2.3)
                # Keep endpoint labels on their own side of each panel gutter.
                for value, label in zip(xpar.ticks, ax.get_xticklabels()):
                    if value == xpar.limits[0]:
                        label.set_horizontalalignment("left")
                    elif value == xpar.limits[1]:
                        label.set_horizontalalignment("right")
            if row == col:
                ax.set_yticks([])
                continue
            ax.set_yticks(ypar.ticks, ypar.ticklabels)
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.set_ylim(*ypar.limits)
            ax.tick_params(labelleft=(col == 0))
            if col == 0:
                ax.set_ylabel(ypar.label, fontsize=10.5, labelpad=2.3)
    return fig, axes


def draw_posterior(axes, parameters, samples, *, filled):
    """Draw full-domain KDEs, integrating the untrimmed grid for each level."""
    color, linestyle = (BLUE, "-") if filled else (INK, LCDM_STYLE)
    for row, ypar in enumerate(parameters):
        for col in range(row + 1):
            xpar = parameters[col]
            ax = axes[row, col]
            if row == col:
                density = samples.get1DDensity(xpar.name)
                density.normalize("integral")
                ax.plot(density.x, density.P, color=color, ls=linestyle,
                        lw=1.35, solid_capstyle="round", gid="posterior-density")
            else:
                density = samples.get2DDensity(xpar.name, ypar.name)
                levels = sorted(density.getContourLevels(MASSES))
                if filled:
                    ax.contourf(density.x, density.y, density.P,
                                [*levels, density.P.max() * 1.001],
                                colors=[OUTER, INNER])
                ax.contour(density.x, density.y, density.P, levels,
                           colors=color, linestyles=[linestyle], linewidths=.80)


def finish_marginals(axes):
    """Give every displayed diagonal density enough headroom on the shared ordinate."""
    for ax in axes.diagonal():
        peaks = [line.get_ydata().max() for line in ax.lines
                 if line.get_gid() == "posterior-density"]
        ax.set_ylim(0, 1.065 * max(peaks))


def add_key(fig, *, transition):
    """Use the unused upper triangle for the model and reference keys."""
    handles = [Patch(facecolor=INNER, edgecolor=BLUE, linewidth=.8,
                     label="MGCG–gDE")]
    if transition:
        handles += [(Patch(facecolor=LCDM_BAND, edgecolor="none"),
                     Line2D([], [], color=INK, ls=LCDM_STYLE, lw=1.0)),
                    Line2D([], [], color=INK, ls=REFERENCE_STYLE, lw=1.0,
                           label=r"Ly$\alpha$ $z_{\rm eff}$")]
    else:
        handles += [Line2D([], [], color=INK, ls=LCDM_STYLE, lw=1.2,
                           label=r"$\Lambda$CDM")]
    labels = (["MGCG–gDE", r"$\Lambda$CDM $H_0$", r"Ly$\alpha$ $z_{\rm eff}$"]
              if transition else ["MGCG–gDE", r"$\Lambda$CDM"])
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)},
               loc="center left", bbox_to_anchor=(.55, .83),
               fontsize=8.8, frameon=False, borderaxespad=0,
               handlelength=2.0, handleheight=.63, handletextpad=.68,
               labelspacing=.43)
