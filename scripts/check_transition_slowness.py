#!/usr/bin/env python3
"""Summarize the MGCG distance-fit posterior and the fixed-z_dagger shape comparison.

The input is the archived Cobaya text chain. Quantiles and correlations use the
multiplicity weights after discarding the first 30 percent of the stored rows.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from make_background_response import Z_STAR, dm_direct, match_distance


ROOT = Path(__file__).resolve().parents[1]
CMB_TERM = "chi2__likelihood_cmb3_zw.CMB3ZW"


def quantile(x, weight, probability):
    order = np.argsort(x, kind="stable")
    sorted_weight = weight[order]
    position = (np.cumsum(sorted_weight) - 0.5 * sorted_weight) / sorted_weight.sum()
    return np.interp(probability, position, x[order])


def posterior_summary(chain):
    with chain.open() as stream:
        names = stream.readline().lstrip("#").split()
    fields = ("weight", "n", "zdagger", "H0", "omegam", "chi2", "chi2__BAO", CMB_TERM)
    rows = np.loadtxt(chain, usecols=[names.index(name) for name in fields])
    retained = rows[int(0.30 * len(rows)):]
    weight, zeta, z_dagger, h0, omega_m0, chi2, chi2_bao, chi2_cmb = retained.T
    omega_m = omega_m0 * (h0 / 100) ** 2
    values = [zeta, z_dagger, h0, omega_m0, omega_m, chi2_bao, chi2_cmb]
    covariance = np.cov(values, aweights=weight, ddof=0)
    sigma = np.sqrt(np.diag(covariance))
    r = covariance / np.outer(sigma, sigma)

    # Correlation of the two weighted linear residuals after adjusting for z_dagger.
    partial = (r[0, 2] - r[0, 1] * r[1, 2]) / np.sqrt((1 - r[0, 1]**2) * (1 - r[1, 2]**2))
    q25, q75, q95 = quantile(zeta, weight, [0.25, 0.75, 0.95])
    quartiles = {}
    for label, select in [("fastest", zeta <= q25), ("slowest", zeta >= q75)]:
        quartiles[label] = {
            "H0_median": quantile(h0[select], weight[select], 0.5),
            "Omega_m0_median": quantile(omega_m0[select], weight[select], 0.5),
        }

    bao_cmb = chi2_bao + chi2_cmb
    bin_minima = {}
    for center in (69, 71):
        mask = abs(h0 - center) < 0.2
        bin_minima[str(center)] = float(np.min(bao_cmb[mask]))
    return {
        "chain": chain.name,
        "rows_raw": len(rows),
        "rows_retained": len(retained),
        "weight_retained": float(weight.sum()),
        "zeta_q25_q75_q95": [q25, q75, q95],
        "zdagger_q05": quantile(z_dagger, weight, 0.05),
        "rapidity_q05": 1/q95,
        "active_mass_lead_efolds_q95": q95/2,
        "pearson": {
            "zeta_H0": r[0, 2], "zeta_Omega_m0": r[0, 3], "Omega_m0_H0": r[3, 2],
            "zeta_omega_m": r[0, 4], "zeta_zdagger": r[0, 1], "zdagger_H0": r[1, 2],
            "H0_chi2_BAO": r[2, 5], "H0_chi2_PLK18": r[2, 6],
        },
        "partial_pearson_zeta_H0_given_zdagger": partial,
        "omega_m_fractional_sd": sigma[4] / np.average(omega_m, weights=weight),
        "zeta_quartile_conditional_medians": quartiles,
        "minimum_sampled_chi2_BAO_plus_PLK18_in_H0_bins_halfwidth_0.2": bin_minima,
        "minimum_sampled_chi2_data_at_zeta_lt_0.005": float(np.min(chi2[zeta < 0.005])),
    }


def local_posterior_comparison():
    directory = ROOT / "analysis" / "optimized_points"
    selected = {}
    starts = {}
    archived = json.loads((directory / "fit_summary.json").read_text())["models"]
    for model in ("lcdm_pps", "mgcg_pps_zd"):
        candidates = []
        for path in sorted(directory.glob(f"{model}_*/result.json")):
            result = json.loads(path.read_text())
            candidates.append((result["seed_label"], result["best_finite_candidate"]))
        if len(candidates) != 2:
            raise ValueError(f"Expected two local posterior refinements for {model}")
        start_name, best = min(candidates, key=lambda pair: pair[1]["minuslogpost"])
        if not np.isclose(best["minuslogpost"], archived[model]["minuslogpost"], atol=1e-8, rtol=0):
            raise ValueError(f"Selected local posterior point for {model} differs from fit_summary.json")
        starts[model] = start_name
        selected[model] = best
    mgcg, lcdm = selected["mgcg_pps_zd"], selected["lcdm_pps"]
    differences = {k: mgcg["chi2_components"][k] - v for k, v in lcdm["chi2_components"].items()}
    total = mgcg["chi2_data"] - lcdm["chi2_data"]
    if not np.isclose(sum(differences.values()), total, atol=1e-8, rtol=0):
        raise ValueError("Likelihood components do not sum to the reported difference")
    return {
        "selected_start": starts,
        "chi2_data_at_selected_points": {k: v["chi2_data"] for k, v in selected.items()},
        "delta_chi2_data_MGCG_minus_LCDM": total,
        "delta_chi2_components_MGCG_minus_LCDM": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain", type=Path, help="Full MGCG Cobaya chain (mgcg_pps_zd.1.txt)")
    args = parser.parse_args()
    z_dagger, gradual_shape = 3.0, 1.0 / 13
    abrupt = match_distance(z_dagger, 0.0)
    gradual = match_distance(z_dagger, gradual_shape)
    matched = [
        {"zeta": p["zeta"], "H0": p["H0_km_s_Mpc"], "Omega_m0": p["Omega_m0"]}
        for p in (abrupt, gradual)
    ]
    # Vary only the shape at the abrupt model's H0 and density normalization.
    q = abrupt["q"]
    distance_changes = {}
    for redshift in (z_dagger, Z_STAR):
        distance_changes[f"z_{redshift:g}"] = (dm_direct(redshift, z_dagger, gradual_shape, q)
                                             - dm_direct(redshift, z_dagger, 0.0, q))
    report = {
        "posterior": posterior_summary(args.chain),
        "local_posterior_points": local_posterior_comparison(),
        "fixed_zdagger_3_lower_amplitude_distance_matched_roots": matched,
        "delta_DM_Mpc_at_abrupt_H0_gradual_minus_abrupt": distance_changes,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
