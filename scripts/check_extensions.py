#!/usr/bin/env python3
"""Targeted numerical checks of the new MGCG manuscript extensions.

Scope: shape/location derivatives, auxiliary fixed-H0 H/distance ordering,
and the proper-time abrupt-limit pressure impulse. No chains, observations,
parameter estimation, perturbations, or claims of exhaustive model validation.
The fixed-H0 identity here is not the CMB normalization of Fig. 2 of the Letter.
Units throughout are 8*pi*G/3 = 1; distances also use c = 1.

Dependency: scipy. Run:
    python scripts/check_extensions.py

The proper-time test integrates in the dark-energy density variable, retaining
the varying dust and radiation densities across the finite-zeta transition.
It compares a sequence of finite-zeta integrals with the predicted limit;
finite-zeta deviations are kept separate from quadrature error estimates.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import warnings

import scipy
from scipy.integrate import IntegrationWarning, quad


def density_fraction(z: float, zeta: float, zdag: float) -> float:
    f = 1.0 - math.log1p(z) / math.log1p(zdag)
    if f == 0.0:
        return 0.0
    if zeta == 0.0:
        return math.copysign(1.0, f)
    return math.copysign(abs(f) ** zeta, f)


def derivative_checks() -> dict:
    zdag = 3.0
    ell = math.log1p(zdag)
    # Both density branches, |F| > 1, and a regular-crossing exponent.
    cases = [(1 / 21, 0.5), (1 / 21, 3.5), (1 / 5, 20.0),
             (1.0, 3.5), (3.0, 0.5)]
    rows = []
    for zeta, z in cases:
        f = 1.0 - math.log1p(z) / ell
        analytic_shape = density_fraction(z, zeta, zdag) * math.log(abs(f))
        analytic_location = (zeta * abs(f) ** (zeta - 1.0) * math.log1p(z)
                             / ((1.0 + zdag) * ell ** 2))
        dzeta = 1e-5
        dzdag = 1e-5
        numeric_shape = (density_fraction(z, zeta + dzeta, zdag)
                         - density_fraction(z, zeta - dzeta, zdag)) / (2 * dzeta)
        numeric_location = (density_fraction(z, zeta, zdag + dzdag)
                            - density_fraction(z, zeta, zdag - dzdag)) / (2 * dzdag)
        shape_error = abs(numeric_shape - analytic_shape) / abs(analytic_shape)
        location_error = abs(numeric_location - analytic_location) / abs(analytic_location)
        rows.append({
            "zeta": zeta, "z": z, "F": f,
            "shape_analytic": analytic_shape, "shape_finite_difference": numeric_shape,
            "shape_relative_error": shape_error,
            "location_analytic": analytic_location,
            "location_finite_difference": numeric_location,
            "location_relative_error": location_error,
            "passed": shape_error < 1e-6 and location_error < 1e-6
                      and analytic_location > 0.0,
        })
    return {
        "method": "Independent central finite differences away from F=0.",
        "zdag": zdag, "shape_step": 1e-5, "location_step": 1e-5,
        "relative_error_tolerance": 1e-6,
        "cases": rows, "passed": all(row["passed"] for row in rows),
    }


def matched_background_checks() -> dict:
    zdag = 3.0
    ell = math.log1p(zdag)
    matter, radiation = 0.30, 9e-5
    de = 1.0 - matter - radiation

    def h(z: float, zeta: float | None) -> float:
        density = de if zeta is None else de * density_fraction(z, zeta, zdag)
        h2 = matter * (1 + z) ** 3 + radiation * (1 + z) ** 4 + density
        if h2 <= 0.0:
            raise ValueError("The numerical test encountered a nonexpanding domain.")
        return math.sqrt(h2)

    def distance(z: float, zeta: float | None) -> tuple[float, float]:
        # Split at the cusp/jump; no interpolation or sampled chains are used.
        edges = [0.0] + ([zdag] if z > zdag else []) + [z]
        value, error = 0.0, 0.0
        for left, right in zip(edges[:-1], edges[1:]):
            part, uncertainty = quad(lambda zz: 1.0 / h(zz, zeta), left, right,
                                     epsabs=2e-11, epsrel=2e-10, limit=300)
            value += part
            error += uncertainty
        return value, error

    redshifts = [0.5, 2.5, 3.5, 6.0]
    references = {z: distance(z, None) for z in redshifts}
    rows = []
    for zeta in [1 / 21, 1 / 5, 1.0, 0.0]:
        # This analytic dust-only bound also ensures positivity with radiation.
        dust_ratio = de / (matter * (1 + zdag) ** 3)
        if zeta > 0.0:
            dust_ratio *= (zeta / (3 * ell * math.e)) ** zeta
        for z in redshifts:
            hh, hlambda = h(z, zeta), h(z, None)
            dd, derror = distance(z, zeta)
            dlambda, lerror = references[z]
            expected_equal = zeta == 0.0 and z < zdag
            rho_ratio = density_fraction(z, zeta, zdag)
            if expected_equal:
                passed = (abs(rho_ratio - 1.0) < 1e-14
                          and abs(hh - hlambda) < 1e-14
                          and abs(dd - dlambda) < 1e-12)
            else:
                passed = (rho_ratio < 1.0 and hh < hlambda
                          and dd - dlambda > 10 * (derror + lerror))
            rows.append({
                "zeta": zeta, "z": z,
                "expected": "equality below abrupt switch" if expected_equal
                            else "rho_DE < rho0; H < H_Lambda; D_M > D_M_Lambda",
                "rho_DE_over_rho0": rho_ratio,
                "H_minus_H_Lambda": hh - hlambda,
                "D_M_minus_D_M_Lambda": dd - dlambda,
                "distance_combined_quadrature_error_estimate": derror + lerror,
                "maximum_dust_ratio_or_abrupt_bound": dust_ratio,
                "passed": passed and dust_ratio < 1.0,
            })
    return {
        "method": "Matched physical densities, direct Friedmann evaluation, and split quadrature.",
        "parameters": {"zdag": zdag, "rho_m0": matter, "rho_r0": radiation,
                       "rho_DE0": de, "H0": 1.0, "c": 1.0},
        "scope_note": "Checks representative points; analytic inequalities, not sampling, establish the general ordering.",
        "cases": rows, "passed": all(row["passed"] for row in rows),
    }


def proper_time_impulse_checks() -> dict:
    rho0, matter_dag, radiation_dag = 1.0, 2.0, 0.2
    ell, half_width = math.log(4.0), 0.2
    background_dag = matter_dag + radiation_dag
    hminus = math.sqrt(background_dag - rho0)
    hplus = math.sqrt(background_dag + rho0)
    expected = -(2.0 / 3.0) * (hplus - hminus)
    incorrect_central_h = -2.0 * rho0 / (3.0 * math.sqrt(background_dag))
    minimum_background = (matter_dag * math.exp(-3 * half_width)
                          + radiation_dag * math.exp(-4 * half_width))
    if not (half_width < ell and minimum_background > rho0):
        raise ValueError("The impulse test lacks a common positive-H neighborhood.")

    def integrate(zeta: float, frozen: bool) -> tuple[float, float]:
        # rho = sign*R*q, x = sign*d*q^(1/zeta), q in [0,1].
        # This is a density-variable integral, not a singular x-space quadrature.
        endpoint_density = rho0 * (half_width / ell) ** zeta
        points = sorted({1.0 - factor * zeta for factor in [20, 10, 5, 2, 1, .5, .1]
                         if 0.0 < 1.0 - factor * zeta < 1.0})
        total, error = 0.0, 0.0
        for sign in [-1.0, 1.0]:
            def integrand(q: float) -> float:
                x = sign * half_width * q ** (1.0 / zeta)
                background = background_dag if frozen else (
                    matter_dag * math.exp(-3.0 * x)
                    + radiation_dag * math.exp(-4.0 * x))
                rho = sign * endpoint_density * q
                return -endpoint_density / (3.0 * math.sqrt(background + rho))

            value, uncertainty = quad(integrand, 0.0, 1.0, points=points,
                                      epsabs=1e-12, epsrel=1e-11, limit=300)
            total += value
            error += uncertainty
        return total, error

    rows = []
    for zeta in [.05, .01, .002, .0004]:
        value, uncertainty = integrate(zeta, frozen=False)
        frozen_value, frozen_uncertainty = integrate(zeta, frozen=True)
        endpoint_density = rho0 * (half_width / ell) ** zeta
        frozen_exact = -(2.0 / 3.0) * (
            math.sqrt(background_dag + endpoint_density)
            - math.sqrt(background_dag - endpoint_density))
        rows.append({
            "zeta": zeta, "endpoint_density": endpoint_density,
            "finite_zeta_proper_time_integral": value,
            "quadrature_error_estimate": uncertainty,
            "absolute_deviation_from_abrupt_limit": abs(value - expected),
            "relative_deviation_from_abrupt_limit": abs(value - expected) / abs(expected),
            "frozen_background_control_numeric": frozen_value,
            "frozen_background_control_exact": frozen_exact,
            "frozen_background_control_absolute_error": abs(frozen_value - frozen_exact),
            "actual_background_minus_frozen_integral": value - frozen_value,
            "quadrature_control_passed": (abs(frozen_value - frozen_exact) < 1e-10
                                          and uncertainty < 1e-9
                                          and frozen_uncertainty < 1e-9),
        })
    deviations = [row["absolute_deviation_from_abrupt_limit"] for row in rows]
    monotone = all(later < earlier for earlier, later in zip(deviations[:-1], deviations[1:]))
    terminal = rows[-1]["relative_deviation_from_abrupt_limit"]
    distinguishes_wrong_coefficient = deviations[-1] < 0.1 * abs(expected - incorrect_central_h)
    return {
        "method": "Density-variable quadrature of -(1/3) integral d(rho)/H_zeta, retaining B(x).",
        "units": "8*pi*G/3 = 1; hence 1/(4*pi*G) = 2/3.",
        "parameters": {"rho0": rho0, "rho_m_dagger": matter_dag,
                       "rho_r_dagger": radiation_dag, "L": ell,
                       "fixed_x_window": [-half_width, half_width]},
        "background": "B(x) = rho_m_dagger*exp(-3*x) + rho_r_dagger*exp(-4*x)",
        "common_H_squared_lower_bound": minimum_background - rho0,
        "H_minus": hminus, "H_plus": hplus,
        "predicted_abrupt_coefficient": expected,
        "incorrect_coefficient_using_central_H": incorrect_central_h,
        "terminal_relative_deviation_tolerance": 0.0011,
        "convergence_deviation_note": "Finite-zeta deviation is physical truncation error, not quadrature uncertainty.",
        "cases": rows,
        "deviations_decrease": monotone,
        "distinguishes_incorrect_central_H_conversion": distinguishes_wrong_coefficient,
        "passed": (all(row["quadrature_control_passed"] for row in rows)
                   and monotone and terminal < 0.0011 and distinguishes_wrong_coefficient),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "extension_checks.json")
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        report = {
            "schema_version": 1,
            "scope": "Only new derivative, matched-background ordering, and proper-time impulse checks.",
            "excluded": ["chains", "likelihoods", "parameter inference", "perturbation stability"],
            "runtime": {"python": platform.python_version(), "scipy": scipy.__version__},
            "derivatives": derivative_checks(),
            "matched_background": matched_background_checks(),
            "proper_time_impulse": proper_time_impulse_checks(),
        }
    report["passed"] = all(report[key]["passed"] for key in
                           ["derivatives", "matched_background", "proper_time_impulse"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "report": str(args.output),
                      "terminal_impulse_relative_deviation": report["proper_time_impulse"]["cases"][-1]["relative_deviation_from_abrupt_limit"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
