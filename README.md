# Resurrecting the modified generalized Chaplygin gas as a sign-switching dark energy model

Code, weighted chains and numerical checks for the Letter by Özgür Akarsu, Mariam Bouhmadi-López, Nihan Katırcı, Javier Ortega del Río and J. Alberto Vazquez.

The Letter fits flat ΛCDM and the sign-switching MGCG–gDE family to the Planck 2018 distance priors (PLK18), DESI DR2 BAO and Pantheon+ supernovae with the SH0ES calibration (PPS). The dark-energy density of the family is

```math
\frac{\rho}{\rho_0}=\mathrm{sgn}(F)\,|F|^{\zeta},\qquad F(z)=1-\frac{\ln(1+z)}{\ln(1+z_\dagger)}.
```

In the code and the chains, `n` is the transition slowness $\zeta$ and `zdagger` is the transition redshift $z_\dagger$.

## Contents

| Location | Contents |
| --- | --- |
| `chains/` | Full weighted MGCG–gDE and ΛCDM chains, sampling configurations, covariance matrices and sampler progress |
| `inference/mgcg_code/` | Background implementation for CAMB 1.6.5, compressed-CMB likelihood and configuration templates |
| `inference/run_checks/` | Physical-domain checks and local posterior-refinement workflow |
| `analysis/` | Final optimized points with their solver output, numerical checks and software versions |
| `scripts/` | Figure generation, analytic checks and chain post-processing |
| `figures/` | The three figures of the Letter |

## Reproduce the figures

Run these commands from the top folder in a Python 3.12 environment. The requirements file records the package versions used for the figures. CAMB and external data are not needed.

```sh
python -m pip install -r requirements-plots.txt
python scripts/make_theory_figures.py
python scripts/make_background_response.py
python scripts/make_posterior_figure.py chains figures/posterior_constraints.pdf
```

| Figure | Script | Output |
| --- | --- | --- |
| 1: density family and order of the sign changes | `make_theory_figures.py` | `figures/theory_branches.pdf` |
| 2: distance-matched backgrounds | `make_background_response.py` | `figures/background_response.pdf` |
| 3: posterior constraints | `make_posterior_figure.py` | `figures/posterior_constraints.pdf` |

The first two figures use the analytic background. The third uses the weighted chains after discarding the first 30% of the stored rows. The commands overwrite the supplied figure files.

## Locate the calculations used in the Letter

| Result | Script | Stored output |
| --- | --- | --- |
| Real powers and dense admissible exponents (Table 1) | `scripts/check_branches.py` | `branch_checks.json` |
| Order of the sign changes, maximum negative-density ratio and limiting cosmologies (Eqs. 9–11, Table 2) | `scripts/check_theory.py` | `theory_checks.json` |
| Pressure impulse in proper time (Eq. 13) | `scripts/check_extensions.py` | `extension_checks.json` |
| Distance-matched histories (Fig. 2) | `scripts/make_background_response.py` | `background_response_checks.json` |
| Response of $H_0$ to the slowness (Eq. 15) | `scripts/check_slowness_response.py` | `analysis/slowness_response.json` |
| BAO chi-square of the Fig. 2 histories at a fixed drag horizon | `scripts/check_bao_benchmarks.py` | `analysis/bao_benchmarks.txt` |
| Posterior medians, intervals, burn-in and nearly abrupt samples (Table 3) | `analysis/statistics_audit.py` | `analysis/statistics_audit.json` |
| Selected local posterior maxima and data chi-square (Table 3) | `inference/run_checks/run_checks.py` | `analysis/optimized_points/fit_summary.json` |
| One-sided bounds, correlations and chi-square differences | `scripts/check_transition_slowness.py` | `analysis/transition_slowness.json` |
| Upper bound on the negative-density ratio of the retained samples | `analysis/physical_audit.py` | `analysis/physical_results.json` |
| Likelihood reproduction at 25 retained points | `analysis/likelihood/reproduce_samples.py` | `analysis/likelihood/sample_reproduction.json` |
| Split quadrature for 11 histories | `analysis/background_runtime/check_runtime.py` | `analysis/background_runtime/results.json` |

The checks below use the existing samples and analytic relations only.

```sh
python scripts/verify_chains.py chains
python scripts/check_transition_slowness.py chains/mgcg_pps_zd.1.txt
python scripts/check_slowness_response.py
python scripts/check_theory.py
python scripts/check_branches.py
python scripts/check_extensions.py
python analysis/statistics_audit.py
python analysis/physical_audit.py
```

For the BAO test, download `desi_gaussian_bao_ALL_GCcomb_mean.txt` and `desi_gaussian_bao_ALL_GCcomb_cov.txt` from the [Cobaya BAO data v2.6 release](https://github.com/CobayaSampler/bao_data/tree/v2.6/desi_bao_dr2) and pass the two paths in that order.

```sh
python scripts/check_bao_benchmarks.py path/to/desi_gaussian_bao_ALL_GCcomb_mean.txt path/to/desi_gaussian_bao_ALL_GCcomb_cov.txt
```

## Run the inference

[inference/README.md](inference/README.md) explains how to build the patched CAMB, install the public BAO and supernova data with Cobaya, repeat the posterior refinements and prepare new sampling runs. The released chains were sampled with Cobaya 3.6.1. The refinements used Cobaya 3.6.2. Both used the patched CAMB 1.6.5. The implementation is restricted to the homogeneous background.

The conventions of the chain files are given in [chains/README.txt](chains/README.txt), and the numerical checks are described in [analysis/README.md](analysis/README.md).

## Licence of the CAMB files

The files in `inference/mgcg_code/camb_patch/` are modified CAMB 1.6.5 source files. They remain under the CAMB licence, which is included there as `LICENCE.txt`. The observational data are not redistributed here.
