# Numerical reproduction

All paths below are relative to the top folder of the repository. These files
support the distance comparison, posterior summaries and numerical checks in the Letter.

- `statistics_audit.py` / `.json`: weighted posterior summaries, burn-in
  comparisons, parameter mappings and within-trajectory diagnostics.
- `physical_audit.py` / `physical_results.json`: physical-domain checks of
  the retained samples.
- `likelihood/`: likelihood reproduction and integration-accuracy checks.
- `background_runtime/`: independent distance quadrature compared with CAMB.
- `implementation/`: algebraic and CMB-convention check results.
- `optimized_points/`: four local posterior refinements, physical-support
  checks, settings, result files and computational logs.
- `run_environment.json`: software versions of the final refinement run.

`optimized_points/fit_summary.json` identifies the selected point for each
model. Its MGCG-minus-LCDM data chi-square difference is approximately -9.39.
The BBN prior contributes to the optimization objective but not to the
reported data-only chi-square. The two local starts do not establish a global
optimum or complete posterior exploration.

The original chain point files used in `likelihood/` and
`background_runtime/` are preliminary reference points. They are distinct
from the final refined points used in the manuscript table. The corresponding
script outputs retain this distinction.

## Slowness and the distance fit

`transition_slowness.json` is the output of `scripts/check_transition_slowness.py`. The script discards the first 30% of stored MGCG rows and weights each retained row by its Cobaya multiplicity. The chain coordinate `n` is the slowness parameter $\zeta$. The reported correlations use weighted covariances, and the physical matter density is reconstructed as $\omega_{\rm m}=\Omega_{\rm m,0}h^2$, including massive neutrinos. The partial correlation adjusts linearly for $z_\dagger$. The fastest and slowest quartiles use the 25th and 75th weighted percentiles of $\zeta$. The program computes the PLK18 plus BAO data-chi-square minima among retained points in bins of half-width 0.2 centred on $H_0=69$ and 71 km s⁻¹ Mpc⁻¹. It also selects the better of the two archived local posterior refinements for each model and checks the selection against `optimized_points/fit_summary.json`.

The fixed-redshift calculation in the same output uses $z_\dagger=3$ and the physical densities and distance anchor of Fig. 2 of the Letter. It evaluates the distance change on replacing the abrupt solution by $\alpha=12$ while holding $H_0$ fixed, then solves for the $H_0$ that restores the distance to last scattering. These are deterministic background calculations.

`bao_benchmarks.txt` is the output of `scripts/check_bao_benchmarks.py` for the four distance-matched $H_0=73.5$ backgrounds and the matched ΛCDM reference with fixed $r_d=147.09$ Mpc, using the combined DESI DR2 mean vector and covariance. The reference gives 33.246785 for the fixed-ruler BAO chi-square. The joint fit evaluates the drag horizon separately for each cosmology. The commands and input file paths for both scripts are in the root README.

## Likelihood checks

Install the patched CAMB, Cobaya and observational data as described in
`inference/README.md`. Replace the example paths with local installations.
Run in this order because the final script reads the preceding JSON outputs:

```sh
python analysis/likelihood/reproduce_points.py /path/to/CAMB /path/to/cobaya_packages
python analysis/likelihood/reproduce_samples.py /path/to/CAMB /path/to/cobaya_packages
python analysis/likelihood/accuracy_and_domain.py /path/to/CAMB /path/to/cobaya_packages
```

For the independent background-distance check, ensure the patched CAMB is
importable and add the custom likelihood module to the import path:

```sh
PYTHONPATH="/path/to/CAMB:$PWD/inference/mgcg_code/cmb_spa${PYTHONPATH:+:$PYTHONPATH}" python analysis/background_runtime/check_runtime.py --chains chains --out analysis/background_runtime/results.json
```

For physical-support checks and new local posterior refinements, follow
`inference/run_checks/README.txt`. These computations require external
likelihood data.

Machine paths in the packaged optimized-point records are replaced by
project-relative paths or `<CAMB_DIR>` / `<PACKAGES_DIR>` labels. Recorded
YAML files and logs describe the completed calculation; use the inference
wrapper to generate runnable configurations for a new installation.
