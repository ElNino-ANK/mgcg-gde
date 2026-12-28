#!/usr/bin/env python3
"""Local H0 response to slowness at fixed crossing redshift and CMB distance.

The ratio of two integrals has identical units in numerator and denominator.
We use H/100 in both integrals to keep their magnitudes close to unity.
The finite-difference test rematches H0 at each of the two displaced exponents.
"""
import math
from scipy.integrate import quad
from make_background_response import Z_STAR, hubble, match_distance


def response(zd=3.0, zeta=1.0/13.0, step=1.e-5):
    if not (0 < zd < Z_STAR and 0 < step < zeta):
        raise ValueError("Require a late switch and 0 < step < zeta.")
    sol = match_distance(zd, zeta)
    L = math.log1p(zd)
    # f ln|F| changes sign at F=0 and F=-1. Split the integral there.
    cuts = [0., zd]
    if math.expm1(2*L) < Z_STAR:
        cuts.append(math.expm1(2*L))
    cuts.append(Z_STAR)

    def kernel(z, derivative):
        F = -math.log1p((z-zd)/(1+zd))/L
        if F == 0:
            return 0.
        f = math.copysign(abs(F)**zeta, F)
        factor = math.log(abs(F)) if derivative else 1.
        return f*factor*(100./hubble(z, zd, zeta, sol['q']))**3

    def contributions(derivative):
        return [quad(kernel, lo, hi, args=(derivative,), epsabs=2.e-11,
                     epsrel=2.e-11, limit=500)[0]
                for lo, hi in zip(cuts[:-1], cuts[1:])]

    numerator = contributions(True)
    denominator = contributions(False)
    if abs(sum(denominator)) < 1.e-12:
        raise ValueError("The implicit distance match is singular here.")
    slope = (-0.5 * sol['H0_km_s_Mpc'] * sol['Omega_DE0']
             * sum(numerator)/sum(denominator))
    plus = match_distance(zd, zeta+step)['H0_km_s_Mpc']
    minus = match_distance(zd, zeta-step)['H0_km_s_Mpc']
    check = (plus-minus)/(2*step)
    if not math.isclose(check, slope, rel_tol=1.e-6, abs_tol=1.e-6):
        raise ArithmeticError("Integral response disagrees with rematched distances.")
    return {'z_dagger': zd, 'zeta': zeta, 'H0_km_s_Mpc': sol['H0_km_s_Mpc'],
            'redshift_edges': cuts, 'numerator_by_interval': numerator,
            'denominator_by_interval': denominator, 'dH0_dzeta_km_s_Mpc': slope,
            'symmetric_step': step, 'rematched_finite_difference_km_s_Mpc': check}


if __name__ == '__main__':
    import json
    print(json.dumps(response(), indent=2, allow_nan=False))
