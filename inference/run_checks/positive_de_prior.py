"""Exact present-positive-DE support indicator for background-only Cobaya runs.

This is not a data likelihood and supplies no evidence normalization. It does
not impose the conservative analytic H^2 bound used in the diagnostic report.
CAMB background failures remain handled by its existing stop_at_error=False.
"""
import numpy as np
from cobaya.likelihood import Likelihood


class PositiveDE(Likelihood):
    def get_requirements(self):
        return {"CAMBdata": None}

    def logp(self, **params_values):
        omega_de = float(self.provider.get_CAMBdata().get_Omega("de"))
        return 0.0 if np.isfinite(omega_de) and omega_de > 0.0 else -np.inf
