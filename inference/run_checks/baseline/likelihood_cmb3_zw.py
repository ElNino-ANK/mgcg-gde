# Planck 2018 CMB distance priors of Zhai & Wang 2019 (JCAP 07, 005; arXiv:1811.07425),
# flat case, Eq. (31), derived from the chain base_plikHM_TTTEEE_lowl_lowE_lensing.
#
# The published vector is 4-dimensional, (R, l_a, omega_b, n_s).  A background-only run
# has no n_s, so we MARGINALISE over it: for a Gaussian that is simply the 3x3 sub-block
# of the COVARIANCE (not of the inverse).  Taking the sub-block of the inverse instead
# would condition on n_s and shrink sigma_R from 0.0040 to 0.0029, i.e. a 36% too tight
# prior.
#
# z_* follows Zhai & Wang, who use the Hu & Sugiyama (1996) fitting formula rather than
# the Boltzmann-code value, so we do the same here: the priors were derived under that
# convention and mixing conventions introduces a systematic.
import numpy as np
from cobaya.conventions import Const
from cobaya.likelihood import Likelihood

mnu = 0.06  # eV; must match CAMB (num_massive_neutrinos=1, nnu=3.044)

# Eq. (31): v = (R, l_a, omega_b), n_s marginalised out
obs = np.array([1.74963, 301.80845, 0.02237])
cov = np.array([
    [1.59895540e-05,  1.71120070e-04, -3.63111790e-07],
    [1.71120070e-04,  8.11208450e-03, -4.94798130e-06],
    [-3.63111790e-07, -4.94798130e-06, 2.12421820e-08],
])
invcov = np.linalg.inv(cov)


def z_star(ombh2, omh2):
    """Hu & Sugiyama (1996) fitting formula for the photon-decoupling redshift."""
    g1 = 0.0783 * ombh2 ** (-0.238) / (1.0 + 39.5 * ombh2 ** 0.763)
    g2 = 0.560 / (1.0 + 21.1 * ombh2 ** 1.81)
    return 1048.0 * (1.0 + 0.00124 * ombh2 ** (-0.738)) * (1.0 + g1 * omh2 ** g2)


def observables(data):
    p = data.Params
    h = p.H0 / 100.0
    omnuh2 = mnu / 93.14
    zs = z_star(p.ombh2, p.ombh2 + p.omch2)   # CDM + baryons, as in Hu & Sugiyama
    DM = (1.0 + zs) * data.angular_diameter_distance(zs)   # comoving distance r(z_*)
    rs = data.sound_horizon(zs)
    Om = (p.ombh2 + p.omch2 + omnuh2) / h ** 2             # present-day matter density
    R = np.sqrt(Om) * p.H0 * DM / Const.c_km_s
    la = np.pi * DM / rs
    return np.array([R, la, p.ombh2])


def log_likelihood(v):
    d = np.asarray(v, dtype=float) - obs
    return float(-0.5 * (d @ invcov @ d))


class CMB3ZW(Likelihood):

    def get_requirements(self):
        return {"CAMBdata": None}

    def logp(self, **params_values):
        return log_likelihood(observables(self.provider.get_CAMBdata()))
