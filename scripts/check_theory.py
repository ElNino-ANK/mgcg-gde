#!/usr/bin/env python3
"""Independent finite-difference and limit checks; this does not rerun inference."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize_scalar

root=Path(__file__).resolve().parents[1]
L=np.log(4.0)
checks={}
for alpha in [-0.5,0,2,20]:
    zeta=1/(1+alpha)
    At=zeta/(3*L)
    def rho(x):
        F=np.asarray(x)/L
        return np.sign(F)*np.abs(F)**zeta
    x=np.array([-0.7,-0.25,-0.04,0.04,0.3,0.6])
    step=1e-7
    dr=(rho(x+step)-rho(x-step))/(2*step)
    p=-rho(x)-At*np.abs(rho(x))**(-alpha)
    residual=np.max(np.abs(dr+3*(rho(x)+p))/(1+np.abs(dr)))
    assert residual<2e-8,(alpha,residual)
    checks[f'conservation_relative_residual_alpha_{alpha}']=float(residual)
    def pressure_from_rho(r):return -r-At*np.abs(r)**(-alpha)
    r=np.array([-0.8,-0.3,0.3,0.8])
    numeric=(pressure_from_rho(r+step)-pressure_from_rho(r-step))/(2*step)
    F=np.sign(r)*np.abs(r)**(1+alpha)
    expected=-1+alpha*At/F
    err=np.max(np.abs(numeric-expected)/(1+np.abs(expected)))
    assert err<1e-7,(alpha,err)
    checks[f'sound_speed_relative_residual_alpha_{alpha}']=float(err)
    x_active=-zeta/2
    x_p=-zeta/3
    p_active=pressure_from_rho(rho(x_active))
    p_zero=pressure_from_rho(rho(x_p))
    assert abs(rho(x_active)+3*p_active)<1e-12
    assert abs(p_zero)<1e-12
    # Numerical location and value of the maximum of the negative-density/matter ratio.
    def ratio(u):return (u/L)**zeta*np.exp(-3*u)
    opt=minimize_scalar(lambda u:-ratio(u),bounds=(1e-12,max(5,2*zeta)),method='bounded',
                        options={'xatol':1e-13})
    assert abs(opt.x-zeta/3)<2e-7
    assert abs(-opt.fun-(At/np.e)**zeta)<1e-10
checks['crossing_events_and_matter_ratio']='passed for alpha=-0.5,0,2,20'

# Check the general MGCG limit at fixed Atilde and at fixed As by stable exponentiation.
alpha=2.0
At=0.07
N=np.array([-2.0,-0.6,0,0.8])
eps=1e-8
t=-3*eps*(1+alpha)*N
Y=np.exp(t)-At/eps*np.expm1(t)
Ylog=1+3*(1+alpha)*At*N
checks['fixed_A_log_limit_max_error']=float(np.max(np.abs(Y-Ylog)))
assert checks['fixed_A_log_limit_max_error']<3e-7
As=0.7
Yfixed=As+(1-As)*np.exp(t)
checks['fixed_As_constant_limit_max_error']=float(np.max(abs(Yfixed-1)))
assert checks['fixed_As_constant_limit_max_error']<1e-7

# Check the constant-w and step limits away from the switch.
s=1e-7
rw=np.exp(np.log1p(3*s*At*N)/s)
checks['constant_w_limit_max_error']=float(np.max(abs(rw-np.exp(3*At*N))))
assert checks['constant_w_limit_max_error']<1e-7
zeta=1e-7
x=np.array([-0.8,-0.05,0.05,0.8])
rs=np.sign(x)*(abs(x)/L)**zeta
checks['step_limit_max_error']=float(np.max(abs(rs-np.sign(x))))
assert checks['step_limit_max_error']<4e-7
checks['reported_MAP_sound_speed_today']=float(-1+(1-0.0414)/(3*np.log1p(2.331)))
checks['scope']='Analytic background checks only; no cosmological chains or likelihoods rerun.'
(root/'theory_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
