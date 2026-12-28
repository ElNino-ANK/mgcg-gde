#!/usr/bin/env python3
"""Check original real-power MGCG branches independently of the figure code.

Uses exact Fraction arithmetic to choose the real branch, and floating-point
values only for evaluating magnitudes and finite differences. No cosmological
inference or perturbative-stability calculation is performed.
"""
from fractions import Fraction
from pathlib import Path
import json
import math


ROOT = Path(__file__).resolve().parents[1]
L = math.log(4.0)  # Fixed transition redshift z_dagger = 3.


def real_power(base, exponent):
    """Ordinary real rational power, preserving reduced numerator parity."""
    if not isinstance(exponent, Fraction):
        raise TypeError("The exponent must be an exact Fraction.")
    if base == 0.0:
        if exponent < 0:
            raise ValueError("A negative power is singular at zero.")
        return 1.0 if exponent == 0 else 0.0
    if base > 0.0:
        return base ** float(exponent)
    if exponent.denominator % 2 == 0:
        raise ValueError("No ordinary real power for this negative base.")
    sign = -1.0 if exponent.numerator % 2 else 1.0
    return sign * (-base) ** float(exponent)


def admissible(alpha):
    return (alpha > -1 and alpha.numerator % 2 == 0
            and alpha.denominator % 2 == 1)


def odd_over_odd(exponent):
    return (exponent > 0 and exponent.numerator % 2 == 1
            and exponent.denominator % 2 == 1)


def central_derivative(function, point, step=1e-6):
    return (function(point + step) - function(point - step)) / (2 * step)


def signed_magnitude(base, exponent):
    # Used only for testing the continuously completed density family.
    return math.copysign(abs(base) ** exponent, base) if base else 0.0


def run_checks():
    results = {}

    # Exhaustive finite sample of reduced fractions, including negative alpha.
    candidates = {Fraction(r, s) for s in range(1, 20)
                  for r in range(-20, 41) if Fraction(r, s) > -1}
    for alpha in candidates:
        zeta = 1 / (1 + alpha)
        assert admissible(alpha) == odd_over_odd(zeta), (alpha, zeta)
        if alpha.denominator % 2:
            value = real_power(-2.0, -alpha)
            assert (value > 0.0) == (alpha.numerator % 2 == 0)
        else:
            try:
                real_power(-2.0, -alpha)
            except ValueError:
                pass
            else:
                raise AssertionError("An even-denominator branch was accepted.")
    results["parity_map"] = {
        "status": "passed",
        "distinct_reduced_exponents_checked": len(candidates),
        "admissible_exponents_checked": sum(map(admissible, candidates)),
    }

    # Test conservation using the ORIGINAL EOS, with no modulus inserted.
    # rho_0 = 1; F(N) = 1 + N/L; Atilde = zeta/(3L).
    conservation = {}
    for alpha in [Fraction(-2, 3), Fraction(0), Fraction(2, 3),
                  Fraction(2), Fraction(20)]:
        assert admissible(alpha)
        zeta = 1 / (1 + alpha)
        atilde = float(zeta) / (3 * L)

        def rho(n):
            return real_power(1 + n / L, zeta)

        residuals = []
        inverse_errors = []
        for f in [-0.8, -0.3, 0.3, 0.8]:
            n = L * (f - 1)
            density = rho(n)
            pressure = -density - atilde * real_power(density, -alpha)
            derivative = central_derivative(rho, n)
            residuals.append(abs(derivative + 3 * (density + pressure))
                             / (1 + abs(derivative)))
            inverse_errors.append(abs(real_power(density, 1 + alpha) - f))
        assert max(residuals) < 2e-8, (alpha, residuals)
        assert max(inverse_errors) < 2e-13, (alpha, inverse_errors)
        conservation[str(alpha)] = {
            "zeta": str(zeta),
            "max_relative_conservation_residual": max(residuals),
            "max_signed_inversion_error": max(inverse_errors),
            "density_signs_checked": ["negative", "positive"],
        }
    results["original_eos_conservation"] = conservation

    # A real algebraic continuation is not automatically a solution:
    # alpha=-1/2 gives formal rho=F^2, but its F<0 derivative is negative.
    alpha = Fraction(-1, 2)
    zeta = 1 / (1 + alpha)
    atilde = float(zeta) / (3 * L)
    n = L * (-0.25 - 1)
    formal_rho = lambda point: real_power(1 + point / L, zeta)
    density = formal_rho(n)
    derivative = central_derivative(formal_rho, n)
    required_derivative = 3 * atilde * real_power(density, -alpha)
    assert derivative < 0 < required_derivative
    assert abs(derivative + required_derivative) < 1e-8
    assert abs(derivative - required_derivative) > 0.1
    results["false_positive_density_continuation"] = {
        "alpha": str(alpha),
        "zeta": str(zeta),
        "F": -0.25,
        "formal_density_derivative": derivative,
        "derivative_required_by_original_eos": required_derivative,
        "status": "opposite signs confirmed",
    }

    # Dense admissible exponents do not reproduce the original odd-integer
    # constitutive law at the limiting exponent on a negative density.
    sequence = []
    for j in [1, 2, 10, 100, 1000, 100000]:
        alpha = Fraction(2 * j, 2 * j + 1)
        assert admissible(alpha)
        value = real_power(-1.0, -alpha)
        assert value == 1.0
        sequence.append({"j": j, "alpha": str(alpha),
                         "distance_to_one": float(1 - alpha),
                         "negative_unit_base_power": value})
    limit_value = real_power(-1.0, Fraction(-1))
    assert limit_value == -1.0
    results["exponent_class_discontinuity"] = {
        "sequence": sequence,
        "original_power_at_alpha_one": limit_value,
        "status": "discontinuity confirmed",
    }

    # Representative dense sequences. A mean-value bound gives a uniform
    # density error on |F|<=2, including F=0, for each positive target zeta.
    # This tests the density completion only, not pressure at a singular point.
    convergence = {}
    grid = [0.0, -2.0, -0.75, -0.25, 0.25, 0.75, 2.0]
    grid += [sign * 10.0 ** (-k) for sign in [-1, 1] for k in range(9)]
    for label, target in [("1/2", 0.5), ("sqrt(2)", math.sqrt(2)), ("2", 2.0)]:
        rows = []
        for denominator in [101, 1001, 10001, 100001]:
            numerator = 2 * round((target * denominator - 1) / 2) + 1
            zeta = Fraction(numerator, denominator)
            assert odd_over_odd(zeta)
            assert admissible(1 / zeta - 1)
            value = float(zeta)
            lower, upper = min(value, target), max(value, target)
            delta = abs(value - target)
            bound = delta * max(1 / (math.e * lower),
                                2.0 ** upper * math.log(2.0))
            sampled_error = max(abs(signed_magnitude(f, value)
                                    - signed_magnitude(f, target)) for f in grid)
            assert sampled_error <= bound + 2e-15
            rows.append({"admissible_zeta": str(zeta),
                         "exponent_error": delta,
                         "sampled_density_error": sampled_error,
                         "uniform_density_error_bound_abs_F_le_2": bound})
        assert rows[-1]["uniform_density_error_bound_abs_F_le_2"] < 5e-5
        convergence[label] = rows
    results["positive_target_dense_completion"] = convergence
    results["scope"] = (
        "Original rational branches, background conservation and density completion; "
        "no inference rerun, pressure-point regularization or perturbation check."
    )
    return results


if __name__ == "__main__":
    output = run_checks()
    path = ROOT / "branch_checks.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"All branch checks passed; results written to {path}")
