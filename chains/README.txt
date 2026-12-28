Weighted Cobaya chains

lcdm_pps.1.txt: LCDM chain.
mgcg_pps_zd.1.txt: MGCG-gDE chain in zdagger and n (= zeta) coordinates.

The sample tables, covariance matrices, point records and sampler progress
files retain their original bytes. sha256.json lists the checksums of all
packaged chain products, including the YAML files as distributed.
The manuscript discards the first 30% of stored rows and uses their weights.
Rows and summed weights are not numbers of independent posterior draws.

The .input.yaml and .updated.yaml files record the sampling configuration.
Only the installation paths have been replaced: <CAMB_DIR>, <PACKAGES_DIR>
and inference/mgcg_code/cmb_spa stand for the CAMB source, Cobaya packages
and compressed-CMB likelihood directory. See inference/README.md for
configuration of a new run.

The *_min.minimum.txt files are preliminary reference points used by the
likelihood/background reproduction scripts. The final refined comparison
points used in the manuscript are in analysis/optimized_points/.

The original chains use rectangular parameter priors. Local refinements add
an explicit positive-present-dark-energy support check. All retained samples
pass the physical checks; none were removed or reweighted for that reason.
No new MCMC under a restricted prior or Bayesian-evidence calculation is
implied by these checks.
