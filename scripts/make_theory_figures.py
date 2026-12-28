#!/usr/bin/env python3
"""Generate the exact density histories and the gravitational-source diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from figure_style import BLUE, INK, ORANGE, PURPLE, TEAL, apply_style, add_half_ticks


OUT = Path(__file__).resolve().parents[1] / "figures"
Z_TRANSITION = 3.0
L = np.log1p(Z_TRANSITION)
GUIDE = "#AFB7BB"
DOTTED = (0, (1.0, 1.7))
LONG_DASH = (0, (5.0, 2.25))
DASH_DOT = (0, (4.5, 1.9, 1.2, 1.9))
FAMILY = [
    (-2/3, PURPLE, DOTTED, r"$\zeta=3$"),
    (0, "#886A21", LONG_DASH, r"$\zeta=1$"),
    (2, ORANGE, DASH_DOT, r"$\zeta=1/3$"),
    (20, BLUE, "-", r"$\zeta=1/21$"),
]


def history(F, alpha):
    """Return the normalized density, pressure, inertial and active densities."""
    zeta = 1 / (1 + alpha)
    rho = np.sign(F) * np.abs(F)**zeta
    inertial = -(zeta / (3 * L)) * np.abs(F)**(zeta - 1)
    return rho, inertial - rho, inertial, 3 * inertial - 2 * rho


def plot_family(density, inertial):
    for ax in (density, inertial):
        ax.set(xlim=(0, 8), xticks=[0, 2, 4, 6, 8])
        ax.axvline(Z_TRANSITION, ls=(0, (2, 2.5)), color=GUIDE, lw=.65, zorder=0)
    density.axhline(0, color=GUIDE, lw=.55, zorder=0)
    density.set(ylabel=r"$\rho/\rho_0$", ylim=(-1.12, 1.12), yticks=[-1, -.5, 0, .5, 1])
    inertial.set(ylabel=r"$-\mathcal{I}/\rho_0$", ylim=(-.04, .84),
                 yticks=[0, .2, .4, .6, .8])
    inertial.text(.96, .96, r"$z_\dagger=3$", transform=inertial.transAxes,
                  ha="right", va="top", color=INK, fontsize=8)

    density.axhline(1, color="#6C777D", lw=1.0, ls=DOTTED, zorder=1)
    # The constant-density and positive abrupt branches coincide up to z_dagger.
    # The two open endpoints at the switch mark the one-sided limits.
    density.plot([0, Z_TRANSITION], [1, 1], color=INK, lw=1.12, ls="--", zorder=2)
    density.plot([Z_TRANSITION, 8], [-1, -1], color=INK, lw=1.12, ls="--", zorder=2)
    density.plot([Z_TRANSITION]*2, [-1, 1], marker="o", ms=3.4, mfc="white", mec=INK,
                 mew=.8, ls="none", zorder=5)

    left = np.unique(np.r_[np.linspace(0, Z_TRANSITION-.04, 650),
                           Z_TRANSITION-np.geomspace(1e-10, .04, 900)])
    right = np.unique(np.r_[Z_TRANSITION+np.geomspace(1e-10, .04, 900),
                            np.linspace(Z_TRANSITION+.04, 8, 650)])
    for alpha, color, style, _ in FAMILY:
        zeta = 1 / (1 + alpha)
        # Combine z- and density-space sampling. A nearly abrupt *continuous*
        # transition is resolved even where adjacent redshifts round to the
        # same float. Only the inertial density needs two open branches.
        rho_samples = []
        for z in (left, right):
            rho, _, mass, _ = history(1 - np.log1p(z)/L, alpha)
            inertial.plot(z, -mass, color=color, ls=style, lw=1.48)
            rho_samples.append(rho)
        if alpha < 0:
            inertial.plot(Z_TRANSITION, 0, marker="o", ms=3.1,
                          color=color, zorder=4)
        rho = np.unique(np.r_[*rho_samples, np.linspace(rho_samples[1][-1], 1, 2201), 0.0])[::-1]
        F = np.sign(rho) * np.abs(rho)**(1/zeta)
        density.plot(np.expm1(L*(1-F)), rho, color=color, ls=style, lw=1.48)

    handles = [Line2D([], [], color=c, ls=ls, lw=1.6, label=label)
               for _, c, ls, label in FAMILY]
    handles.extend([Line2D([], [], color=INK, lw=1.12, ls="--",
                           label=r"$\Lambda_{\rm s}$CDM ($\zeta\to0^+$)"),
                    Line2D([], [], color="#6C777D", lw=1.0, ls=DOTTED, label=r"$\Lambda$CDM")])
    inertial.set_xlabel("Redshift  $z$")
    return handles


def plot_sources(source, pressure, density):
    # The zero of active mass precedes the pressure and density zeroes in time.
    alpha = 2.0
    zeta = 1 / (1 + alpha)
    x_active, x_p = -zeta/2, -zeta/3
    branches = [
        np.unique(np.r_[np.linspace(-.36, -.006, 600), -np.geomspace(1e-8, .006, 600), x_active, x_p]),
        np.unique(np.r_[np.geomspace(1e-8, .006, 600), np.linspace(.006, .13, 500)]),
    ]
    for ax in (source, pressure, density):
        ax.axhline(0, color="#90999D", lw=.65, zorder=0)
        for pos in (x_active, x_p, 0):
            ax.axvline(pos, ls=(0, (2, 2.5)), lw=.6, color=GUIDE, zorder=0)
    for x in branches:
        rho, p, inertial, active = history(x/L, alpha)
        source.plot(x, active, color=PURPLE, lw=1.45)
        source.plot(x, inertial, color=TEAL, ls=LONG_DASH, lw=1.35)
        pressure.plot(x, p, color=ORANGE, lw=1.45)
        density.plot(x, rho, color=BLUE, lw=1.45)
    source.set(ylim=(-3.15, 1.15), yticks=[-3, -2, -1, 0, 1])
    source.set_ylabel(r"Density / $\rho_0$", fontsize=9)
    pressure.set(ylabel=r"$p/\rho_0$", ylim=(-1.60, .65),
                 yticks=[-1.5, -1.0, -.5, 0, .5])
    density.set(ylabel=r"$\rho/\rho_0$", ylim=(-.7, .57), yticks=[-.5, 0, .5],
                xlabel=r"$x=\ln(a/a_\dagger)$", xlim=(-.36, .13),
                xticks=[-.3, -.2, -.1, 0, .1])
    density.text(.04, .88, r"$\zeta=1/3$", transform=density.transAxes,
                 ha="left", va="top", color=INK, fontsize=8)
    source.legend([Line2D([], [], color=PURPLE, lw=1.45),
                   Line2D([], [], color=TEAL, ls=LONG_DASH, lw=1.35)],
                  [r"$\mathcal{M}/\rho_0$", r"$\mathcal{I}/\rho_0$"], loc="lower left", ncol=2,
                  frameon=False, borderaxespad=.15, fontsize=7.3,
                  columnspacing=.8, handletextpad=.35, handlelength=1.6)
    for ax, pos, col, label, offset in [
        (source, x_active, PURPLE, r"$\mathcal{M}=0$", (5, 2.4)),
        (pressure, x_p, ORANGE, r"$p=0$", (5, 2.4)),
        (density, 0, BLUE, r"$\rho=0$", (-5, 8)),
    ]:
        ax.plot(pos, 0, marker="o", ls="none", ms=3.65, mfc="white", mec=col, mew=1.0, zorder=5)
        ax.annotate(label, (pos, 0), xytext=offset, textcoords="offset points",
                    color=col, ha="left" if offset[0] >= 0 else "right", va="bottom", fontsize=8.1,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .2})

def make_figure():
    """Use separate abscissae for the redshift family and the ordered zero crossings."""
    fig = plt.figure(figsize=(7.05, 3.10))
    columns = fig.add_gridspec(1, 2, left=.079, right=.986, bottom=.145, top=.973,
                               width_ratios=[1.04, 1], wspace=.28)
    family_rows = columns[0].subgridspec(2, 1, hspace=.13)
    rho = fig.add_subplot(family_rows[0])
    inertial = fig.add_subplot(family_rows[1], sharex=rho)
    rho.tick_params(labelbottom=False)
    handles = plot_family(rho, inertial)

    source_rows = columns[1].subgridspec(3, 1, hspace=.15)
    active = fig.add_subplot(source_rows[0])
    pressure = fig.add_subplot(source_rows[1], sharex=active)
    density = fig.add_subplot(source_rows[2], sharex=active)
    active.tick_params(labelbottom=False)
    pressure.tick_params(labelbottom=False)
    plot_sources(active, pressure, density)

    rho.legend(handles=handles, loc="upper right", bbox_to_anchor=(.994, .92),
               ncol=2, fontsize=7.9, frameon=False, borderaxespad=0, handlelength=1.85,
               handletextpad=.35, columnspacing=.55, labelspacing=.15)
    for ax in fig.axes:
        add_half_ticks(ax)
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"theory_branches.{extension}", dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    apply_style()
    OUT.mkdir(exist_ok=True)
    make_figure()
