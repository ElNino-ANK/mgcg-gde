# Inference and numerical reproduction

This directory contains the MGCG background implementation, likelihood,
configuration templates and the code for the Letter's numerical checks.

## Requirements

Install the Python inference dependencies with
`python -m pip install -r inference/requirements.txt` from the project root,
then build the patched CAMB separately.

- Python with NumPy, SciPy, PyYAML and Cobaya; Py-BOBYQA for optimization.
- A Fortran compiler and patched CAMB 1.6.5, built as described in
  `mgcg_code/README.txt`.
- The DESI DR2 BAO and Pantheon+SH0ES likelihood data installed in a Cobaya
  packages directory. These external likelihood datasets are not bundled.
- The chains in `../chains/`. The compressed Planck likelihood is included.

Install the public BAO and supernova likelihood data into a chosen directory
with Cobaya's installer:

```sh
cobaya-install bao.desi_dr2.desi_bao_all sn.pantheonplusshoes -p /absolute/path/to/cobaya_packages
```

The released chains were sampled with Cobaya 3.6.1. The requirements file
installs Cobaya 3.6.2 for the local posterior refinements. Both stages use
patched CAMB 1.6.5. The chain YAML files and `analysis/run_environment.json`
record the respective configurations.
No full CMB power-spectrum or perturbation calculation is implemented here.

## Reproduce the checks and local comparison points

From the project root:

```bash
python inference/run_checks/run_checks.py \
  --camb /absolute/path/to/patched/camb-1.6.5 \
  --packages /absolute/path/to/cobaya_packages \
  --chains ./chains
```

This command checks the retained samples and background likelihood, then runs
two local posterior refinements per model. It uses the BBN prior,
positive-present-dark-energy support factor and CAMB `AccuracyBoost=3`.
It creates a fresh results directory and ZIP. It does not launch MCMC or
estimate Bayesian evidence. Add `--checks-only` to omit the optimizations.
See `run_checks/README.txt` for details and statistical interpretation.

## Prepare configurations for separate inference runs

```bash
python inference/prepare_configs.py \
  --camb /absolute/path/to/patched/camb-1.6.5 \
  --packages /absolute/path/to/cobaya_packages \
  --chains ./chains --out ./configured_runs
```

This writes four configured YAML files with absolute local paths and separate
future output prefixes. It does not run them. The templates preserve the
sampler settings associated with the included source configuration, including
the optimizer settings in the `_min.yaml` files. To reproduce the paper's
reported local comparison points, use `run_checks.py` instead.

The base chain configuration has no explicit positive-present-density
support factor. Pass `--positive-de` to prepare configurations with that
restriction for a separate run. This does not alter the stored chains or
posterior summaries and does not establish a normalized restricted evidence.

After reviewing a generated configuration, it can be run explicitly with,
for example, `cobaya-run configured_runs/mgcg_pps_zd.yaml`.
Do not pass `-f` against the bundled chains. The configuration helper creates
new output prefixes and refuses to reuse an existing destination directory.
