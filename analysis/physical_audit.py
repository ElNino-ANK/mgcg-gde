from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent.parent / 'chains'
results={}
for name in ('lcdm_pps','mgcg_pps_zd'):
 p=root/(name+'.1.txt')
 keys=p.read_text().splitlines()[0].lstrip('#').split()
 raw=np.loadtxt(p); kept=raw[int(.3*len(raw)):]
 c={k:kept[:,i] for i,k in enumerate(keys)}
 h=c['H0']/100
 ombc=(c['ombh2']+c['omch2'])/h**2
 r={'rows':len(raw),'retained_rows':len(kept), 'omega_m_range':[float(c['omegam'].min()),float(c['omegam'].max())],
    'positive_DE_lower_bound_min':float(np.min(1-c['omegam']-4.2e-5/h**2)),
    'neutrino_omega_inferred_range':[float(np.min(c['omegam']*h*h-c['ombh2']-c['omch2'])),float(np.max(c['omegam']*h*h-c['ombh2']-c['omch2']))],
    'max_chi2_component_sum_rounding_residual':float(np.max(np.abs(c['chi2']-c['chi2__BAO']-c['chi2__SN']-c['chi2__likelihood_cmb3_zw.CMB3ZW']))),
    'max_posterior_accounting_rounding_residual':float(np.max(np.abs(c['minuslogpost']-.5*c['chi2']-c['minuslogprior']))),
    'max_BBN_prior_rounding_residual':float(np.max(np.abs(c['minuslogprior__bbn']-.5*((c['ombh2']-.0222)/.0005)**2))),
    'flat_prior_constant_range':[float(c['minuslogprior__0'].min()),float(c['minuslogprior__0'].max())]}
 if name.startswith('mgcg'):
  zeta,zd=c['n'],c['zdagger'];L=np.log1p(zd)
  expected={'Psi':-1/L,'Atilde':zeta/(3*L),'alpha':1/zeta-1,'w0':-1-zeta/(3*L)}
  r['mapping_max_absolute_residual']={k:float(np.max(np.abs(c[k]-v))) for k,v in expected.items()}
  # A stronger conservative H^2 positivity bound omits all positive
  # neutrino/radiation densities and overestimates the DE amplitude as 1-Omega_bc.
  upper_DE=1-ombc
  conservative=upper_DE/(ombc*(1+zd)**3)*np.exp(zeta*(np.log(expected['Atilde'])-1))
  normal=(1-c['omegam']-4.18e-5/h**2)/(c['omegam']*(1+zd)**3)*np.exp(zeta*(np.log(expected['Atilde'])-1))
  r['stronger_conservative_all_redshift_positive_H2_bound_max']=float(conservative.max())
  r['manuscript_approx_bound_max']=float(normal.max())
  r['all_finite']=bool(np.all(np.isfinite(kept)))
  r['zeta_range']=[float(zeta.min()),float(zeta.max())]
  r['zdagger_range']=[float(zd.min()),float(zd.max())]
  r['prior_positive_DE_counterexample']={'H0':40,'ombh2':.0222,'omch2':.99,'Omega_bc':(.0222+.99)/.4**2,'remark':'Within rectangular priors but Omega_DE<0 by flatness.'}
 results[name]=r
out=Path(__file__).resolve().parent / 'physical_results.json'
out.write_text(json.dumps(results,indent=2))
print(out.read_text())
