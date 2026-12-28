MGCG background checks and local posterior refinements

RUN FROM THE PROJECT ROOT
python inference/run_checks/run_checks.py \
  --camb /absolute/path/to/patched/camb-1.6.5 \
  --packages /absolute/path/to/cobaya_packages \
  --chains ./chains

Use patched CAMB 1.6.5 with MGCGBackground, NumPy, SciPy, Cobaya and
Py-BOBYQA. The reported local refinements used Cobaya 3.6.2. The packages
directory must contain the DESI DR2 BAO and Pantheon+SH0ES likelihood data.
The chain directory must contain lcdm_pps.1.txt and mgcg_pps_zd.1.txt with
unaltered column headers and without prior burn-in removal. The script
removes the first 30% of stored rows when selecting retained samples.

The required baseline YAMLs, covariance matrices, initial optimizer points,
and compressed-CMB likelihood are included. Local paths in the YAMLs are
set by the runner. The stored initial points are optimization seeds, not
the final comparison points quoted in the manuscript.

OPERATIONS
- Check the retained samples and select the recorded initial optimizer point
  and the highest-posterior retained sample as two starts per model.
- Verify the explicit CAMB-calculated Omega_DE(a=1)>0 support factor at
  valid points and at a specified negative-present-density example.
- Check rejection of one specified history with invalid H^2.
- Run the likelihood-consistent MGCG background diagnostic.
- Run four local posterior refinements, retaining BBN and using
  AccuracyBoost=3; record data chi-square components separately from priors.
- Write configurations with the explicit support restriction for possible
  future MCMC runs. No MCMC or evidence calculation is launched.

OUTPUT
A new results/<timestamp>/ directory and <timestamp>_results.zip contain
SUMMARY.json, sample diagnostics, component likelihoods and optimizer
outputs. Existing inputs are not overwritten. Inspect the termination
status of each optimization independently of the workflow completion flag.

OPTIONS
--checks-only: omit the local optimizations.
--max-evals 2000: evaluation cap per local start (default 2000).
--out /new/directory: use a specified new output directory.

INTERPRETATION
A local solver's stopping criterion does not establish global optimality.
The selected posterior points need not minimize the data-only chi-square.
The sufficient H^2 certificate is a diagnostic, not an extra prior; its
failure requires exact inspection and is not proof of an unphysical row.
Passing stored samples does not establish global posterior coverage.
The explicit support factor leaves the accepted likelihood unchanged but
is not, by itself, prior-normalization bookkeeping for Bayesian evidence.
The invalid-H^2 check tests one specified history, not the entire prior.
