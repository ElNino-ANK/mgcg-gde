#!/usr/bin/env python3
"""Distance-ladder benchmark with CMB-matched MGCG/gDE backgrounds.

The physical matter density, radiation density and distance to a fixed
last-scattering redshift are common anchors. Flatness and the distance
constraint determine the transition redshift for a fixed H0 benchmark.
The LCDM reference H0 is determined from the same early-distance anchors. No data likelihood, MCMC, posterior,
Boltzmann perturbation calculation or recombination calculation is performed.
The idealized radiation convention uses massless neutrinos; it is not the
massive-neutrino background used in the supplied cosmological fits.
"""
from pathlib import Path
import json
import math
import warnings
import numpy as np
from scipy.integrate import quad, IntegrationWarning
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figure_style import add_half_ticks, apply_style, BLUE, INK, TEAL, ORANGE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'figures'
OUT.mkdir(parents=True,exist_ok=True)
C_KM_S = 299792.458
OMEGA_M_PHYSICAL = 0.14314
OMEGA_GAMMA_PHYSICAL = 2.469e-5
N_EFF = 3.046
RADIATION_FACTOR = (7.0/8.0)*(4.0/11.0)**(4.0/3.0)
OMEGA_R_PHYSICAL = OMEGA_GAMMA_PHYSICAL*(1.0+RADIATION_FACTOR*N_EFF)
Z_STAR = 1090.0
DM_STAR_MPC = 13869.57
PLOT_ZD = 3.0
SHAPES = [0.0,1.0/21.0,1.0/5.0,1.0/3.0]
BENCHMARK_H0 = 73.5
BENCHMARK_Q = (BENCHMARK_H0/100.0)**2-OMEGA_M_PHYSICAL-OMEGA_R_PHYSICAL
Z_DAGGER_BRACKET = (1.0,4.0)
CMB_ROOT_TOL = 1e-13


def background_term(zp1):
    return OMEGA_M_PHYSICAL*zp1**3+OMEGA_R_PHYSICAL*zp1**4


def density_from_x(x,zeta,L):
    """rho/rho0; x=ln[(1+z)/(1+zd)] increases towards the past.

    zeta=None denotes the positive constant-density LCDM reference.
    The value at the abrupt discontinuity does not affect the integral.
    """
    if zeta is None:
        return 1.0
    if x == 0.0:
        return 0.0
    sign=-1.0 if x>0.0 else 1.0
    return sign if zeta==0.0 else sign*math.exp(zeta*math.log(abs(x)/L))


def h_over_100_x(x,zd,zeta,q):
    zp1=(1.0+zd)*math.exp(x)
    h2=background_term(zp1)+q*density_from_x(x,zeta,math.log1p(zd))
    if h2<=0.0:
        raise ValueError('Non-positive H^2 encountered')
    return math.sqrt(h2)


def hubble(z,zd,zeta,q):
    x=math.log1p((float(z)-zd)/(1.0+zd))
    return 100.0*h_over_100_x(x,zd,zeta,q)


def h0_from_q(q):
    return 100.0*math.sqrt(OMEGA_M_PHYSICAL+OMEGA_R_PHYSICAL+q)


def dm_direct(z,zd,zeta,q,tol=1e-11):
    """Direct z quadrature split exactly at the density crossing."""
    if z==0.0:
        return 0.0
    cuts=[0.0]+([zd] if z>zd else [])+[float(z)]
    ans=sum(quad(lambda zz:100.0/hubble(zz,zd,zeta,q),lo,hi,
                 epsabs=tol,epsrel=tol,limit=600)[0]
            for lo,hi in zip(cuts[:-1],cuts[1:]) if hi>lo)
    return C_KM_S/100.0*ans


def dm_transformed(z,zd,zeta,q,tol=1e-12,power=8):
    """Independent log-redshift quadrature with |x|=X*t**power.

    The Jacobian t**(power-1) regularizes the finite-zeta cusp endpoint.
    This transformation is applied independently on either side of x=0.
    """
    if z==0.0:
        return 0.0
    L=math.log1p(zd)
    xend=math.log1p((float(z)-zd)/(1.0+zd))
    def primitive(X,sign):
        if X==0.0:
            return 0.0
        def integrand(t):
            if t==0.0:
                return 0.0
            x=sign*X*t**power
            jac=X*power*t**(power-1)
            return (1.0+zd)*math.exp(x)/h_over_100_x(x,zd,zeta,q)*jac
        return quad(integrand,0.0,1.0,epsabs=tol,epsrel=tol,limit=600)[0]
    low=primitive(L,-1.0)
    ans=low-primitive(-xend,-1.0) if xend<0 else low+primitive(xend,1.0)
    return C_KM_S/100.0*ans


def critical_amplitude(zd,zeta):
    """Exact maximum positive q for H^2>0 on the negative-density branch.

    For finite zeta>0 minimize B(z)/|F|**zeta with u=ln[(1+z)/(1+zd)].
    The minimizer solves 3+wr*(1+zd)*exp(u)/(wm+wr*(1+zd)*exp(u))=zeta/u.
    For zeta=0 the infimum is approached immediately above the switch.
    """
    if zeta is None:
        return {'q_critical':None,'z_at_critical_minimum':None}
    if zeta==0.0:
        return {'q_critical':background_term(1.0+zd),'z_at_critical_minimum':zd}
    def deriv(u):
        rat=OMEGA_R_PHYSICAL*(1.0+zd)*math.exp(u)
        return 3.0+rat/(OMEGA_M_PHYSICAL+rat)-zeta/u
    u=brentq(deriv,zeta/4.0,zeta/3.0,xtol=1e-15)
    zp1=(1.0+zd)*math.exp(u)
    qcrit=background_term(zp1)/(u/math.log1p(zd))**zeta
    return {'q_critical':qcrit,'z_at_critical_minimum':zp1-1.0}


def dust_ratio_max(zd,zeta,q):
    if zeta is None:
        return 0.0
    pre=q/(OMEGA_M_PHYSICAL*(1.0+zd)**3)
    return pre if zeta==0 else pre*(zeta/(3.0*math.e*math.log1p(zd)))**zeta


def abrupt_endpoint_distance(zd,tol=1e-12):
    """Finite q -> qcritical- distance limit for the abrupt history.

    Above the switch, at qcritical=B(zd), use x=X*t^2 and evaluate
    B(z)-B(zd) with expm1. The Jacobian cancels the inverse-square-root
    endpoint singularity without subtracting nearly equal numbers.
    """
    zp1=1.0+zd
    bm=OMEGA_M_PHYSICAL*zp1**3
    br=OMEGA_R_PHYSICAL*zp1**4
    qc=bm+br
    low=quad(lambda z:1.0/math.sqrt(background_term(1.0+z)+qc),
             0.0,zd,epsabs=tol,epsrel=tol,limit=600)[0]
    X=math.log((1.0+Z_STAR)/zp1)
    def upper(t):
        if t==0.0:
            return 2.0*zp1*math.sqrt(X)/math.sqrt(3.0*bm+4.0*br)
        x=X*t*t
        h2=bm*math.expm1(3.0*x)+br*math.expm1(4.0*x)
        return zp1*math.exp(x)*(2.0*X*t)/math.sqrt(h2)
    high=quad(upper,0.0,1.0,epsabs=tol,epsrel=tol,limit=600)[0]
    return C_KM_S/100.0*(low+high)


def match_distance(zd,zeta):
    """Select the lowest positive-q root, with a reproducible initial bracket.

    D_M(q) is strictly convex on the positive-H^2 interval because its
    second derivative is a positive integral of f(z)^2/[B(z)+q f(z)]**(5/2).
    With D_M(0)>target, a bracket from q=0 to a negative residual contains
    exactly one root: the lower-amplitude branch used here.
    """
    crit=critical_amplitude(zd,zeta)
    qcrit=crit['q_critical']
    def residual(q):
        return dm_direct(Z_STAR,zd,zeta,q,tol=1e-12)-DM_STAR_MPC
    r0=residual(0.0)
    if r0<=0:
        raise ValueError('Anchors do not select the stated positive-q branch')
    high=OMEGA_M_PHYSICAL
    limit=100.0 if qcrit is None else .9*qcrit
    while high<limit and residual(high)>0:
        high=min(2.0*high,limit)
    if residual(high)>=0:
        raise ValueError('No lower-branch root bracket found')
    q=brentq(residual,0.0,high,xtol=CMB_ROOT_TOL,rtol=4*np.finfo(float).eps)
    H0=h0_from_q(q)
    h2=(H0/100.0)**2
    out={'z_dagger':zd if zeta is not None else None,'zeta':zeta,
         'alpha':None if zeta is None or zeta==0 else 1.0/zeta-1.0,
         'q':q,'H0_km_s_Mpc':H0,'Omega_m0':OMEGA_M_PHYSICAL/h2,
         'Omega_r0':OMEGA_R_PHYSICAL/h2,'Omega_DE0':q/h2,
         'DM_star_Mpc':dm_direct(Z_STAR,zd,zeta,q,tol=1e-12),
         'distance_anchor_residual_Mpc':residual(q),
         'root_bracket_q':[0.0,high],
         'selected_branch':'lowest positive q; unique root within the recorded bracket',
         'physical_domain':crit,
         'max_negative_dark_energy_to_dust_ratio':dust_ratio_max(zd,zeta,q)}
    if zeta is None:
        out['other_branches']='LCDM distance is strictly decreasing in q; no additional positive-q root.'
    elif zeta>0:
        # The qcrit minimum is interior and nondegenerate; D_M diverges
        # logarithmically at qcrit if it lies within the integration interval.
        # Strict convexity + the low-q crossing then imply one more root.
        out['other_branches']=(
            'An additional high-q root exists when the interior H^2=0 critical point is below z_star: '
            'strict convexity and logarithmic D_M divergence at q_critical imply a second root. '
            'It lies on a near-loitering branch and is not selected or plotted. '
            'Its value is not determined by this script.')
        out['second_root_existence_conditions_met']=(crit['z_at_critical_minimum']<Z_STAR)
    else:
        endpoint_distance=abrupt_endpoint_distance(zd)
        endpoint_residual=endpoint_distance-DM_STAR_MPC
        out['abrupt_qcritical_distance_limit_Mpc']=endpoint_distance
        out['residual_at_abrupt_qcritical_limit_Mpc']=endpoint_residual
        # Convexity and negative residual at the finite one-sided endpoint
        # exclude another root over the full physically allowed interval.
        out['other_branches']=(
            'No additional positive-q root: strict convexity, the lower crossing, '
            'and negative residual in the exact finite q->qcritical- limit '
            'exclude a second root for these anchors.' if endpoint_residual<0 else
            'Only the lower root is selected; another root has not been excluded.')
    return out


def early_bounds(model,reference):
    """Geometric early-expansion and sound-horizon integral bounds.

    No baryon density, sound speed or recombination model is introduced.
    If the same positive c_s(z) and fixed z_star are used, the sup-norm
    inverse-H bound controls the fractional difference of the positive
    sound-horizon integrals. It is not a computed Boltzmann sound horizon.
    """
    q=model['q'];zeta=model['zeta'];zd=model['z_dagger']
    B=background_term(1.0+Z_STAR)
    u=math.log((1.0+Z_STAR)/(1.0+zd))
    fmag=1.0 if zeta==0 else (u/math.log1p(zd))**zeta
    rmod=q*fmag/B
    rref=reference['q']/B
    logratio=.5*(math.log1p(rref)-math.log1p(-rmod))
    invbound=math.expm1(logratio)
    hbound=-math.expm1(-logratio)
    # q |F|^zeta/B decreases for z>=z_star if zeta/u_star<3.
    assert zeta/u<3.0 and rmod<1.0
    return {'abs_rho_DE_over_matter_plus_radiation_at_zstar':rmod,
        'rho_Lambda_over_matter_plus_radiation_at_zstar':rref,
        'abs_H_model_over_H_Lambda_minus_one_at_zstar':hbound,
        'sup_z_ge_zstar_abs_H_Lambda_over_H_model_minus_one':invbound,
        'conditional_sound_horizon_fractional_bound':invbound,
        'monotonicity_condition_zeta_over_u_star_lt_3':zeta/u,
        'assumptions':'same early sound-speed function and same fixed z_star; idealized massless-neutrino radiation. Bound follows from positive integral weights, not a recombination/Boltzmann calculation.'}


def match_benchmark(zeta):
    """Unique transition-redshift root at fixed H0 and CMB-distance anchor.

    At fixed q>0 and z>0, F=1-ln(1+z)/ln(1+zd) increases with zd.
    The signed power is increasing in F, so H grows and D_M strictly
    decreases with zd on the accessible branch. The abrupt step has the
    same monotonicity. Thus an endpoint sign change brackets a unique root.
    """
    q=BENCHMARK_Q
    lo,hi=Z_DAGGER_BRACKET
    def residual(zd):
        return dm_direct(Z_STAR,zd,zeta,q,tol=1e-12)-DM_STAR_MPC
    rlo,rhi=residual(lo),residual(hi)
    assert rlo>0 and rhi<0, 'Benchmark does not have the claimed root in [1,4]'
    zd=brentq(residual,lo,hi,xtol=1e-12,rtol=4*np.finfo(float).eps)
    L=math.log1p(zd)
    h2=(BENCHMARK_H0/100.0)**2
    At=zeta/(3.0*L)
    crit=critical_amplitude(zd,zeta)
    out={'z_dagger':zd,'zeta':zeta,'alpha':None if zeta==0 else 1.0/zeta-1.0,
         'endpoint':'abrupt limit' if zeta==0 else 'finite exact MGCG sector',
         'A_tilde':At,'Psi':-1.0/L,'w0':-1.0-At,
         'q':q,'H0_km_s_Mpc':BENCHMARK_H0,
         'Omega_m0':OMEGA_M_PHYSICAL/h2,'Omega_r0':OMEGA_R_PHYSICAL/h2,
         'Omega_DE0':q/h2,'DM_star_Mpc':dm_direct(Z_STAR,zd,zeta,q,tol=1e-12),
         'distance_anchor_residual_Mpc':residual(zd),
         'root_bracket_z_dagger':[lo,hi],
         'distance_residual_at_bracket_Mpc':[rlo,rhi],
         'root_description':'unique z_dagger root in [1,4] at fixed benchmark H0; D_M strictly decreases with z_dagger',
         'physical_domain':crit,
         'max_negative_dark_energy_to_dust_ratio':dust_ratio_max(zd,zeta,q)}
    assert q<crit['q_critical']
    assert out['max_negative_dark_energy_to_dust_ratio']<1.0
    return out


def main():
    apply_style()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',IntegrationWarning)
        reference=match_distance(PLOT_ZD,None)
        models=[match_benchmark(zeta) for zeta in SHAPES]
        for model in models:
            model['early_background_bounds']=early_bounds(model,reference)
        styles = [
            (INK, (0, (2.8, 1.7)), r'$\zeta\to0^+$ ($\Lambda_{\rm s}$CDM)'),
            (BLUE, '-', r'$\zeta=1/21$'),
            (TEAL, (0, (6.0, 2.2)), r'$\zeta=1/5$'),
            (ORANGE, '-.', r'$\zeta=1/3$'),
        ]
        zdist=np.unique(np.r_[np.linspace(0,5,400),[m['z_dagger'] for m in models]])
        dref=np.array([dm_direct(z,PLOT_ZD,None,reference['q']) for z in zdist[1:]])
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.50))
        fig.subplots_adjust(left=.085, right=.988, top=.964, bottom=.203, wspace=.29)
        for model, (color, linestyle, name) in zip(models, styles):
            zeta = model['zeta']
            q = model['q']
            zd = model['z_dagger']
            label = name + rf', $z_\dagger={zd:.3f}$'
            close=np.geomspace(1e-13,.1,450)
            left=np.unique(np.r_[np.linspace(0,zd-.1,500),zd-close])
            right=np.unique(np.r_[zd+close,np.linspace(zd+.1,5,400)])
            all_h=[]
            for zpart in (left, right):
                vals=np.array([100*(hubble(z,zd,zeta,q)/hubble(z,PLOT_ZD,None,reference['q'])-1) for z in zpart])
                all_h.extend(vals.tolist())
                axes[0].plot(zpart, vals, color=color, ls=linestyle, lw=1.4)
            if zeta==0:
                B=background_term(1.0+zd)
                vals=[100*(100*math.sqrt(B+q)/hubble(zd,PLOT_ZD,None,reference['q'])-1),
                      100*(100*math.sqrt(B-q)/hubble(zd,PLOT_ZD,None,reference['q'])-1)]
                # Mark the two one-sided limits without connecting the jump.
                axes[0].plot([zd, zd], vals, ls='none', marker='o', ms=3.5,
                             mec=color, mfc='white', mew=.85, zorder=5)
            else:
                zz=[left[-1],zd,right[0]]
                vals=[100*(hubble(z,zd,zeta,q)/hubble(z,PLOT_ZD,None,reference['q'])-1) for z in zz]
                axes[0].plot(zz, vals, color=color, ls=linestyle, lw=1.4)
            ds=np.array([dm_direct(z,zd,zeta,q) for z in zdist[1:]])
            dlim=reference['H0_km_s_Mpc']/model['H0_km_s_Mpc']-1.0
            frac=np.r_[100*dlim,100*(ds/dref-1.0)]
            axes[1].plot(zdist, frac, color=color, ls=linestyle, lw=1.4, label=label)
            model['DM_ratio_minus_one_limit_z_to_zero']=dlim
            model['DM_at_z5_Mpc']=float(ds[-1])
            model['DM_fractional_difference_at_z5']=float(frac[-1]/100)
            model['H_ratio_minus_one_at_z0']=model['H0_km_s_Mpc']/reference['H0_km_s_Mpc']-1.0
            model['H_fractional_difference_at_z5']=hubble(5,zd,zeta,q)/hubble(5,PLOT_ZD,None,reference['q'])-1.0
            model['minimum_H_fractional_difference_on_plotted_grid']=min(all_h)/100.0
        axes[0].set(ylabel=r'$\Delta H/H_{\Lambda}$ (%)', ylim=(-16.0, 16.0),
                    yticks=[-15, -10, -5, 0, 5, 10, 15])
        axes[1].set(ylabel=r'$\Delta D_{\rm M}/D_{{\rm M},\Lambda}$ (%)',
                    ylim=(-9.2, .5), yticks=[-8, -6, -4, -2, 0])
        for ax in axes:
            ax.set(xlabel=r'Redshift $z$', xlim=(0, 5), xticks=range(6))
            add_half_ticks(ax)
            ax.axhline(0, color='#92999D', lw=.65, zorder=0)
        handles, labels = axes[1].get_legend_handles_labels()
        for ax, location in zip(axes, ('upper right', 'lower right')):
            ax.legend(handles, labels, loc=location, frameon=False, fontsize=8.2,
                      handlelength=2.2, handletextpad=.6, labelspacing=.45,
                      borderaxespad=.55)
        fig.savefig(OUT/'background_response.pdf')
        fig.savefig(OUT/'background_response.png', dpi=255)
        plt.close(fig)

        # Verify the actual plotted transition roots using an independently
        # transformed integral and independently solve the transformed roots.
        root_checks=[]
        for model in models:
            zeta=model['zeta'];q=model['q'];zd=model['z_dagger']
            alt=dm_transformed(Z_STAR,zd,zeta,q,tol=1e-12,power=8)
            alt12=dm_transformed(Z_STAR,zd,zeta,q,tol=1e-12,power=12)
            bracket=model['root_bracket_z_dagger']
            zdalt=brentq(lambda az:dm_transformed(Z_STAR,az,zeta,q,tol=1e-12,power=8)-DM_STAR_MPC,
                         bracket[0],bracket[1],xtol=1e-12,rtol=4*np.finfo(float).eps)
            root_checks.append({'zeta':zeta,'z_dagger':zd,
                'transformed_DMstar_residual_Mpc':alt-DM_STAR_MPC,
                'power8_vs12_DMstar_relative':abs(alt-alt12)/alt12,
                'direct_vs_transformed_z_dagger_difference':abs(zdalt-zd)})
        checks=[]
        # Test each plotted curve, including points immediately on either side
        # of its own switch. These checks directly validate the delivered figure.
        for model in models:
            zd=model['z_dagger'];zeta=model['zeta'];q=model['q']
            rows=[]
            for z in [.01,1.0,zd-1e-6,zd,zd+1e-6,3.0,5.0,Z_STAR]:
                lo=dm_direct(z,zd,zeta,q,tol=1e-8)
                hi=dm_direct(z,zd,zeta,q,tol=1e-12)
                alt=dm_transformed(z,zd,zeta,q,tol=1e-12,power=8)
                alt12=dm_transformed(z,zd,zeta,q,tol=1e-12,power=12)
                rows.append({'z':z,'DM_tight_Mpc':hi,'ordinary_vs_tight_relative':abs(lo-hi)/hi,
                    'direct_vs_transformed_relative':abs(hi-alt)/alt,
                    'power8_vs12_relative':abs(alt-alt12)/alt12})
            checks.append({'z_dagger':zd,'zeta':zeta,'H0_km_s_Mpc':BENCHMARK_H0,
                'q':q,'max_negative_dark_energy_to_dust_ratio':dust_ratio_max(zd,zeta,q),
                'distance_checks':rows})
        integration_warnings=[str(w.message) for w in caught]
    err=max(row[k] for check in checks for row in check['distance_checks']
            for k in ['ordinary_vs_tight_relative','direct_vs_transformed_relative','power8_vs12_relative'])
    report={'scope':'Distance-ladder-H0 benchmark under shared CMB-distance anchors; deterministic idealized background examples, no cosmological fit, posterior, likelihood or perturbation calculation.',
        'anchors':{'omega_m':OMEGA_M_PHYSICAL,'omega_gamma':OMEGA_GAMMA_PHYSICAL,
            'N_eff':N_EFF,'radiation_neutrino_factor':RADIATION_FACTOR,
            'omega_r':OMEGA_R_PHYSICAL,'z_star':Z_STAR,'DM_star_Mpc':DM_STAR_MPC,
            'radiation_convention':'omega_r=2.469e-5*[1+(7/8)*(4/11)^(4/3)*3.046]; massless neutrinos',
            'c_km_s':C_KM_S,'source_arxiv':['2606.11062','2502.14667']},
        'H0_benchmark':{'H0_km_s_Mpc':BENCHMARK_H0,'q':BENCHMARK_Q,
            'source_DOI':'10.1051/0004-6361/202557993',
            'interpretation':'Fixed central-value illustration. The quoted observational uncertainty is not propagated; no additional likelihood or measurement is imposed.'},
        'flat_background':'H(z)^2/100^2=omega_m*(1+z)^3+omega_r*(1+z)^4+q*f(z); q=h^2-omega_m-omega_r',
        'LCDM_reference':reference,'plot':{'z_range':[0,5],'models':models,
            'distance_ratio_at_zero':'limit H0_LCDM/H0_benchmark, not zero fractional difference'},
        'root_validation':root_checks,'quadrature_validation':checks,
        'largest_relative_distance_disagreement':err,'integration_warnings':integration_warnings,
        'method':'At fixed H0=73.5 and fixed physical densities, solve the unique z_dagger root in [1,4]. Direct scipy quad in z, split at z_dagger; independent log-redshift endpoint transformation |x|=X*t^k with k=8,12.',
        'interpretation':'The common distance and physical densities isolate the late-time background response while preserving the chosen early anchors. They do not constitute a full CMB fit or validate compressed likelihoods, perturbative stability, or the inference implementation. Early sound-horizon statements are conditional integral bounds only.'}
    (ROOT/'background_response_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    assert err<1e-7
    assert max(abs(x['transformed_DMstar_residual_Mpc']) for x in root_checks)<1e-6
    assert all(m['max_negative_dark_energy_to_dust_ratio']<1 for m in models)
    print(json.dumps({'reference_H0':reference['H0_km_s_Mpc'],
        'models':[{'zeta':m['zeta'],'alpha':m['alpha'],'z_dagger':m['z_dagger'],
            'A_tilde':m['A_tilde'],'Psi':m['Psi'],'w0':m['w0'],'H0':m['H0_km_s_Mpc'],
            'early_inverse_H_bound':m['early_background_bounds']['sup_z_ge_zstar_abs_H_Lambda_over_H_model_minus_one'],
            'DM_fractional_difference_z5':m['DM_fractional_difference_at_z5'],
            'q_over_qcritical':m['q']/m['physical_domain']['q_critical']} for m in models],
        'max_distance_relative_disagreement':err,'root_validation':root_checks,
        'integration_warnings':integration_warnings},indent=2))

if __name__=='__main__':
    main()
