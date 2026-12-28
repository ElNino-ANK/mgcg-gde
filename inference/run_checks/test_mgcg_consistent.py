#!/usr/bin/env python3
"""Smoke-test the patched CAMB with the actual supplied CMB likelihood.

Run in an environment containing patched CAMB 1.6.5, Cobaya and NumPy:
  python test_mgcg_consistent.py --chains CHAIN_DIRECTORY \
      --cmb-code PATH/TO/likelihood_cmb3_zw.py [--json results.json]

The named .minimum.txt rows are used as recorded comparison points, not as
certified global optima. No minimization, chain generation or evidence
calculation is performed. This checks algebra, exact Lambda equivalence and
CMB-observable bookkeeping; it is not a quadrature-convergence audit.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import camb
from camb.dark_energy import MGCGBackground


def read_point(path: Path) -> dict[str, float]:
    with path.open() as stream:
        names = stream.readline().lstrip('#').split()
    array = np.atleast_2d(np.loadtxt(path))
    if array.shape != (1, len(names)):
        raise ValueError(f'Expected one named comparison point in {path}')
    point = dict(zip(names, map(float, array[0])))
    if not all(np.isfinite(point[k]) for k in ('H0', 'ombh2', 'omch2')):
        raise ValueError(f'Nonfinite cosmological parameters in {path}')
    return point


def load_cmb_module(path: Path):
    if path.is_dir():
        path = path / 'likelihood_cmb3_zw.py'
    spec = importlib.util.spec_from_file_location('supplied_cmb3zw_smoke', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load CMB likelihood from {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('observables', 'log_likelihood', 'z_star', 'obs', 'cov'):
        if not hasattr(module, name):
            raise AttributeError(f'The supplied likelihood has no {name}')
    return module


def background(point, model, *, Atilde=None, Psi=None):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=point['H0'], ombh2=point['ombh2'],
                       omch2=point['omch2'], mnu=0.06,
                       num_massive_neutrinos=1, nnu=3.044)
    if model == 'MGCG':
        pars.DarkEnergy = MGCGBackground().set_params(Atilde=Atilde, Psi=Psi)
    pars.WantCls = False
    pars.WantTransfer = False
    pars.WantTensors = False
    pars.WantVectors = False
    return camb.get_background(pars)


def max_relative(a, b):
    a, b = np.asarray(a), np.asarray(b)
    mask = np.abs(b) > 1e-14
    return float(np.max(np.abs((a[mask] - b[mask]) / b[mask]))) if np.any(mask) else 0.0


def describe_cmb(module, data, point):
    values = np.asarray(module.observables(data))
    zstar_hs = float(module.z_star(point['ombh2'], point['ombh2'] + point['omch2']))
    chi2 = float(-2 * module.log_likelihood(values))
    key = 'chi2__likelihood_cmb3_zw.CMB3ZW'
    saved = point.get(key)
    return {
        'H0': point['H0'],
        'z_star_Hu_Sugiyama_used_by_likelihood': zstar_hs,
        'CMB_observables_R_la_omega_b': values.tolist(),
        'chi2_CMB_recomputed_default_accuracy': chi2,
        'chi2_CMB_stored_rounded_point': saved,
        'chi2_CMB_recomputed_minus_stored': None if saved is None else chi2 - saved,
        'rdrag_Mpc': float(data.get_derived_params()['rdrag']),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chains', type=Path, required=True)
    parser.add_argument('--cmb-code', type=Path, required=True)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    module = load_cmb_module(args.cmb_code)
    lcdm = read_point(args.chains / 'lcdm_pps_min.minimum.txt')
    mgcg = read_point(args.chains / 'mgcg_pps_zd_min.minimum.txt')
    # Derive inputs from the sampled coordinates, exactly as in the YAML.
    psi = -1.0 / np.log1p(mgcg['zdagger'])
    atilde = -psi * mgcg['n'] / 3.0
    mapping = {
        'Psi_recomputed': float(psi), 'Atilde_recomputed': float(atilde),
        'Psi_minus_stored_rounded': float(psi - mgcg['Psi']),
        'Atilde_minus_stored_rounded': float(atilde - mgcg['Atilde']),
    }
    # Separate rounding of saved derived columns must not be interpreted as
    # a discrepancy of the implemented mapping or density equation.
    np.testing.assert_allclose(psi, mgcg['Psi'], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(atilde, mgcg['Atilde'], rtol=1e-7, atol=1e-10)
    native = background(lcdm, 'LCDM')
    zero_mgcg = background(lcdm, 'MGCG', Atilde=0.0, Psi=0.0)
    model = background(mgcg, 'MGCG', Atilde=atilde, Psi=psi)
    # Avoid evaluating rho*w at F=0: the code's divergent w placeholder is
    # not a finite pressure there. Probe both open branches near the crossing.
    adag = 1.0 / (1.0 + mgcg['zdagger'])
    near = adag * (1 + np.array([-1e-2, -1e-4, -1e-6, 1e-6, 1e-4, 1e-2]))
    scales = np.unique(np.r_[np.geomspace(1e-8, 1.0, 300), near, 1.0])
    F = 1 - psi * np.log(scales)
    expected = np.sign(F) * np.abs(F) ** mgcg['n']
    rho, w = model.get_dark_energy_rho_w(scales)
    np.testing.assert_allclose(rho, expected, rtol=2e-9, atol=2e-10)
    w_expected = -1 - atilde / F
    np.testing.assert_allclose(w, w_expected, rtol=2e-9, atol=2e-9)
    density = {
        'tested_scale_factors': len(scales),
        'minimum_abs_F': float(np.min(np.abs(F))),
        'density_max_abs_error': float(np.max(np.abs(rho - expected))),
        'density_max_relative_error': max_relative(rho, expected),
        'w_max_relative_error': max_relative(w, w_expected),
        'density_rtol': 2e-9, 'density_atol': 2e-10,
        'note': 'Direct compiled point values only; no pressure at F=0 or distance-accuracy claim.',
    }
    z = np.unique(np.r_[0.0, np.geomspace(1e-5, 1100.0, 100)])
    h_native, h_zero = native.hubble_parameter(z), zero_mgcg.hubble_parameter(z)
    d_native, d_zero = native.angular_diameter_distance(z), zero_mgcg.angular_diameter_distance(z)
    np.testing.assert_allclose(h_zero, h_native, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(d_zero, d_native, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(module.observables(zero_mgcg), module.observables(native), rtol=1e-12, atol=1e-12)
    result = {
        'CAMB_version': camb.__version__,
        'CMB_targets_R_la_omega_b': np.asarray(module.obs).tolist(),
        'CMB_covariance': np.asarray(module.cov).tolist(),
        'MGCG_mapping_rounding_check': mapping,
        'compiled_density_check': density,
        'MGCG_zero_equals_native_LCDM': {
            'H_max_relative_error': max_relative(h_zero, h_native),
            'D_A_max_relative_error': max_relative(d_zero, d_native),
            'CMB_observable_max_abs_error': float(np.max(np.abs(module.observables(zero_mgcg) - module.observables(native)))),
        },
        'LCDM_recorded_comparison_point': describe_cmb(module, native, lcdm),
        'MGCG_recorded_comparison_point': describe_cmb(module, model, mgcg),
        'checks_passed': True,
        'scope': 'No fit rerun; CMB residuals printed, not asserted to roundoff because saved coordinates and integration precision are finite.',
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
