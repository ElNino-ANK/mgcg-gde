#!/usr/bin/env python3
"""Regenerate the MGCG–gDE transition-parameter triangle from the weighted chains."""
import argparse
from pathlib import Path

import numpy as np
from getdist import loadMCSamples

from posterior_panels import (HUBBLE, INK, LCDM_BAND, LCDM_STYLE, REFERENCE_STYLE,
                              Parameter, add_key, draw_posterior, finish_marginals, new_triangle, plt)

PARAMETERS = (
    Parameter("zdagger", r"$z_\dagger$", (2, 4), (2.0, 2.5, 3, 3.5, 4),
              ("2", "", "3", "", "4")),
    Parameter("n", r"$\zeta$", (0, .34), (0, .1, .2, .3), ("0", "0.1", "0.2", "0.3")),
    HUBBLE,
)


def make_plot(chain_dir, output):
    samples = loadMCSamples(str(chain_dir / "mgcg_pps_zd"), no_cache=True,
                            settings={"ignore_rows": .30, "smooth_scale_1D": .25,
                                      "smooth_scale_2D": .2, "fine_bins_2D": 256})
    samples.setRanges({"zdagger": (1., 4.), "n": (0., 1.)})
    samples.updateBaseStatistics()
    reference = loadMCSamples(str(chain_dir / "lcdm_pps"), no_cache=True,
                              settings={"ignore_rows": .30})
    h0 = reference.getParams().H0
    order = np.argsort(h0)
    weights = reference.weights[order]
    cdf = (np.cumsum(weights) - .5 * weights) / weights.sum()
    lo, median, hi = np.interp([.15865525, .5, .84134475], cdf, h0[order])

    fig, axes = new_triangle(PARAMETERS)
    for row in (0, 1, 2):
        axes[row, 0].axvline(2.33, color=INK, ls=REFERENCE_STYLE, lw=.80, zorder=3)
    for col in (0, 1):
        axes[2, col].axhspan(lo, hi, color=LCDM_BAND, lw=0, zorder=0)
        axes[2, col].axhline(median, color=INK, ls=LCDM_STYLE, lw=.85, zorder=3)
    axes[2, 2].axvspan(lo, hi, color=LCDM_BAND, lw=0, zorder=0)
    axes[2, 2].axvline(median, color=INK, ls=LCDM_STYLE, lw=.85, zorder=3)
    draw_posterior(axes, PARAMETERS, samples, filled=True)
    finish_marginals(axes)
    add_key(fig, transition=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plot(args.chain_dir, args.output)
