MGCG background, compressed-CMB likelihood and configuration templates

MODEL
rho_DE(a)/rho_DE,0 = sign(F) |F|^zeta, F = 1 - Psi ln(a),
zeta = 1/(1+alpha), Psi = -1/ln(1+zdagger), Atilde = -Psi*zeta/3.
The code parameter n in the YAML files denotes the manuscript's zeta.
The Fortran class is parameterized by Atilde and Psi. It implements only
homogeneous background evolution; WantCls and WantTransfer must be false.
At Atilde=Psi=0 the code uses the native cosmological-constant branch.

CONTENTS
camb_patch/mgcg.diff: implementation patch against CAMB 1.6.5.
camb_patch/camb/dark_energy.py and camb_patch/fortran/DarkEnergyFluid.f90:
  complete modified source files corresponding to that patch.
camb_patch/LICENCE.txt: original distribution notice from CAMB 1.6.5.
cmb_spa/likelihood_cmb3_zw.py: Planck 2018 distance-prior likelihood.
yaml/: chain and optimizer configuration templates; use ../prepare_configs.py
  to set the local paths before running them.
The likelihood-consistent background test is
  ../run_checks/test_mgcg_consistent.py, which run_checks.py calls.

PATCHED CAMB
Obtain the CAMB 1.6.5 source distribution and apply camb_patch/mgcg.diff
from the source root, then build/install the patched package:

  python -m pip download camb==1.6.5 --no-binary :all: --no-deps
  tar xzf camb-1.6.5.tar.gz
  cd camb-1.6.5
  patch -p0 < /absolute/path/to/inference/mgcg_code/camb_patch/mgcg.diff
  python -m pip install -e .

The build requires a compatible Fortran compiler. The complete modified
files are also included if manual source replacement is preferred.
Stock CAMB does not contain MGCGBackground. Use the patched source directory
for the --camb option of the configuration helper and diagnostic runner.

LIKELIHOOD CONVENTION
The CMB component implements the flat Planck 2018 distance priors of
Zhai and Wang, JCAP 07 (2019) 005, arXiv:1811.07425. It marginalizes over
n_s by taking the (R,l_a,omega_b) sub-block of the covariance. The recombination
redshift follows the Hu--Sugiyama fit used in the distance-prior convention;
CAMB supplies distances and sound horizons at that redshift. The massive
neutrino contribution is included in Omega_m. The YAML files use one massive
species with mnu=0.06 eV and N_eff=3.044.

STATISTICAL SCOPE
The posterior objective includes the BBN prior. The manuscript's data
chi-square excludes prior terms. The four final local refinements are run
by ../run_checks/run_checks.py; the _min.yaml templates are separate source
optimizer configurations and are not the recipe for those final points.
Local optimizer termination does not establish a global likelihood minimum.
The prior zdagger in [1,4] and sampled n=zeta coordinates are explicit in
the configuration files.
