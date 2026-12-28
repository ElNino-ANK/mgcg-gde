#!/usr/bin/env python3
"""Plot the shared cosmological parameters of the two weighted Cobaya chains."""
import argparse
from pathlib import Path

from getdist import MCSamples
import numpy as np

from posterior_panels import Parameter, HUBBLE, add_key, draw_posterior, finish_marginals, new_triangle, plt

PARAMETERS = (
    HUBBLE,
    Parameter("omegam", r"$\Omega_{\rm m,0}$", (.281, .312),
              (.29, .30), ("0.29", "0.30")),
    Parameter("omegab", r"$\Omega_{\rm b,0}$", (.0438, .0490),
              (.045, .048), ("0.045", "0.048")),
)


def load_chain(path):
    with path.open() as stream:
        names = stream.readline().lstrip("#").split()
    cols = [names.index(name) for name in ("weight", "H0", "omegam", "ombh2")]
    records = np.loadtxt(path, usecols=cols)
    weight, h0, omega_m, omega_b_h2 = records[int(.30 * len(records)):].T
    values = np.column_stack((h0, omega_m, omega_b_h2 / (h0 / 100.) ** 2))
    return MCSamples(samples=values, weights=weight, names=[p.name for p in PARAMETERS],
                     settings={"ignore_rows": 0, "fine_bins_2D": 384})


def make_plot(chain_dir, output):
    fig, axes = new_triangle(PARAMETERS)
    for filename, filled in [("mgcg_pps_zd.1.txt", True), ("lcdm_pps.1.txt", False)]:
        draw_posterior(axes, PARAMETERS, load_chain(chain_dir / filename),
                       filled=filled)
    finish_marginals(axes)
    add_key(fig, transition=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plot(args.chain_dir, args.output)
