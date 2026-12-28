#!/usr/bin/env python3
"""Evaluate DESI DR2 BAO for the four distance-matched backgrounds of Fig. 2.

Run alongside make_background_response.py. The two positional arguments are
desi_gaussian_bao_ALL_GCcomb_mean.txt and desi_gaussian_bao_ALL_GCcomb_cov.txt
from desi_bao_dr2/ in https://github.com/CobayaSampler/bao_data (v2.6,
commit b7b8a36e9bccb063081f811f323cada21ab5fbdd).
"""

import argparse

import numpy as np

from make_background_response import (
    C_KM_S,
    PLOT_ZD,
    SHAPES,
    dm_direct,
    hubble,
    match_benchmark,
    match_distance,
)


def bao_prediction(redshift, observable, model):
    z_dagger, zeta, q = model["z_dagger"], model["zeta"], model["q"]
    dm = dm_direct(redshift, z_dagger, zeta, q)
    dh = C_KM_S / hubble(redshift, z_dagger, zeta, q)
    distances = {
        "DM_over_rs": dm,
        "DH_over_rs": dh,
        "DV_over_rs": (redshift * dm**2 * dh) ** (1 / 3),
    }
    return distances[observable] / 147.09  # fixed drag horizon in Mpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mean", help="DESI DR2 combined mean file")
    parser.add_argument("covariance", help="DESI DR2 combined covariance file")
    args = parser.parse_args()
    data = np.loadtxt(args.mean, dtype=[("z", "f8"), ("value", "f8"), ("kind", "U16")])
    covariance = np.loadtxt(args.covariance)
    if len(data) != 13 or covariance.shape != (13, 13):
        parser.error("the combined DESI DR2 files should contain 13 measurements")

    print("zeta          z_dagger      chi2_BAO")
    for zeta in SHAPES:
        model = match_benchmark(zeta)
        predicted = [bao_prediction(row["z"], row["kind"], model) for row in data]
        residual = predicted - data["value"]
        chi2 = residual @ np.linalg.solve(covariance, residual)
        print(f'{zeta:.9f}   {model["z_dagger"]:.9f}   {chi2:.6f}')

    # LCDM reference with the same anchors and the same fixed ruler. Its density is constant,
    # so the z_dagger entry only places a harmless split in the distance quadrature.
    reference = match_distance(PLOT_ZD, None)
    reference["z_dagger"] = PLOT_ZD
    predicted = [bao_prediction(row["z"], row["kind"], reference) for row in data]
    residual = predicted - data["value"]
    chi2 = residual @ np.linalg.solve(covariance, residual)
    print(f'LCDM reference, H0 = {reference["H0_km_s_Mpc"]:.6f}:   {chi2:.6f}')


if __name__ == "__main__":
    main()
