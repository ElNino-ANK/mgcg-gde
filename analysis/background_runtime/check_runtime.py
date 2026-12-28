"""Check supplied CAMB background with independently split distance quadrature.
Requires the user's patched CAMB on PYTHONPATH and CMB3ZW plus Cobaya.
Run from project root with --chains DIR --out JSON.
"""
import argparse,json,warnings
from pathlib import Path
import numpy as np
from scipy.integrate import quad,IntegrationWarning
import camb
from camb.dark_energy import MGCGBackground
import likelihood_cmb3_zw as cmb
ap=argparse.ArgumentParser();ap.add_argument('--chains',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
def load(name):
 p=args.chains/(name+'.txt');keys=p.open().readline().lstrip('#').split();a=np.atleast_2d(np.loadtxt(p));return keys,a
keys,a=load('mgcg_pps_zd_min.minimum');mg=dict(zip(keys,a[0]));keys,a=load('lcdm_pps_min.minimum');lc=dict(zip(keys,a[0]));cases=[('lcdm',lc),('mgcg_optimized',mg)]
keys,a=load('mgcg_pps_zd.1');a=a[int(.3*len(a)):];idx={v:k for k,v in enumerate(keys)}
for name,k,fun in [('min_zeta','n',np.argmin),('max_H0','H0',np.argmax),('min_zdagger','zdagger',np.argmin)]:cases.append((name,dict(zip(keys,a[fun(a[:,idx[k]])]))))
for ze in [.005,.0001,0.0,1.0]:
 v=mg.copy();v.update(n=ze,Psi=-1/np.log1p(v['zdagger']),Atilde=ze/(3*np.log1p(v['zdagger'])));cases.append((f'zeta_{ze}',v))
for ze,zd in [(1/21,1.593477335427),(1/3,2.135480609476)]:
 v=mg.copy();v.update(H0=73.5,zdagger=zd,n=ze,Psi=-1/np.log1p(zd),Atilde=ze/(3*np.log1p(zd)));cases.append((f'high_H0_zeta_{ze}',v))
def make(v,boost=1):
 p=camb.CAMBparams();p.set_cosmology(H0=v['H0'],ombh2=v['ombh2'],omch2=v['omch2'],mnu=.06,nnu=3.044,num_massive_neutrinos=1)
 if 'Psi' in v:p.DarkEnergy=MGCGBackground().set_params(Atilde=v['Atilde'],Psi=v['Psi'])
 p.WantCls=False;p.WantTransfer=False;p.Accuracy.AccuracyBoost=boost
 return camb.get_background(p)
def splitdm(d,z,zd):
 cuts=[0.0,np.log1p(z)];xdag=np.log1p(zd) if zd is not None else np.inf
 if 0<xdag<cuts[-1]:cuts.insert(1,xdag)
 ans=0.;err=0.
 for aa,bb in zip(cuts[:-1],cuts[1:]):
  q,e=quad(lambda x:299792.458*np.exp(x)/d.hubble_parameter(np.expm1(x)),aa,bb,epsabs=1e-7,epsrel=2e-11,limit=400);ans+=q;err+=e
 return ans,err
out={'camb_version':camb.__version__,'cases':{}}
for name,v in cases:
 if 'zdagger' in v:
  v=v.copy();v['Psi']=-1/np.log1p(v['zdagger']);v['Atilde']=-v['Psi']*v['n']/3
 d=make(v);zd=v.get('zdagger');zs=cmb.z_star(v['ombh2'],v['ombh2']+v['omch2'])
 z=np.array([.1,.295,.51,.706,.93,1.317,1.491,2.33,5.,zs])
 with warnings.catch_warnings(record=True) as ww:
  warnings.simplefilter('always',IntegrationWarning)
  reference=np.array([splitdm(d,float(t),zd) for t in z])
 da=(1+z)*d.angular_diameter_distance(z)
 scalar=np.array([(1+t)*d.angular_diameter_distance(float(t)) for t in z])
 tight=d.comoving_radial_distance(z,tol=1e-9)
 ob=cmb.observables(d);obsplit=ob.copy();obsplit[:2]*=reference[-1,0]/scalar[-1]
 p=d.Params;znu=cmb.z_star(p.ombh2,p.ombh2+p.omch2+p.omnuh2)
 nuob=ob.copy();dmnu=splitdm(d,znu,zd)[0]
 nuob[0]=np.sqrt((p.ombh2+p.omch2+p.omnuh2)/(p.H0/100)**2)*p.H0*dmnu/299792.458
 nuob[1]=np.pi*dmnu/d.sound_horizon(znu)
 rhoerr=None
 if 'Psi' in v:
  scales=np.geomspace(1e-4,1,250);F=1-v['Psi']*np.log(scales);truth=np.sign(F)*np.abs(F)**v['n'];rho,w=d.get_dark_energy_rho_w(scales);rhoerr=float(np.max(np.abs(rho-truth)))
 out['cases'][name]={'params':{k:float(v[k]) for k in ['H0','ombh2','omch2','Psi','Atilde','zdagger','n'] if k in v},'z':z.tolist(),'DM_split':reference[:,0].tolist(),'quad_abs_error_max':float(reference[:,1].max()),'array_fractional_errors':(da/reference[:,0]-1).tolist(),'scalar_fractional_errors':(scalar/reference[:,0]-1).tolist(),'tight_array_fractional_errors':(tight/reference[:,0]-1).tolist(),'cmb_chi2_default':-2*cmb.log_likelihood(ob),'cmb_chi2_split_DM':-2*cmb.log_likelihood(obsplit),'cmb_delta_chi2_with_neutrinos_in_zstar_and_exact_nu_R':-2*(cmb.log_likelihood(nuob)-cmb.log_likelihood(obsplit)),'rho_abs_error_max':rhoerr,'integration_warnings':[str(x.message) for x in ww]}
 print(name,'DM scalar max',np.max(abs(scalar/reference[:,0]-1)),'array max',np.max(abs(da/reference[:,0]-1)),'CMB delta',-2*(cmb.log_likelihood(obsplit)-cmb.log_likelihood(ob)),flush=True)
 args.out.write_text(json.dumps(out,indent=2))
# Exact Lambda density limit agrees with native background.
v=lc.copy();v.update(Atilde=0.,Psi=0.);d0=make(v);dl=make(lc)
z=np.array([.1,1,2.33,1090.]);out['lambda_relative_DM_difference_max']=float(np.max(abs(d0.comoving_radial_distance(z)/dl.comoving_radial_distance(z)-1)))
# A past-positive H^2 background with negative present dark energy inside prior rectangle.
v=mg.copy();v.update(H0=40.,ombh2=.0222,omch2=.20,zdagger=2.8,n=.08,Psi=-1/np.log(3.8),Atilde=.08/(3*np.log(3.8)))
try:
 d=make(v);out['negative_present_DE_probe']={'accepted':True,'Omega_DE0':d.get_Omega('de'),'H0':d.hubble_parameter(0),'past_H_values':d.hubble_parameter(np.array([0,1,2.8,10,1090])).tolist()}
except Exception as e:out['negative_present_DE_probe']={'accepted':False,'error':str(e)}
args.out.write_text(json.dumps(out,indent=2));print(out['negative_present_DE_probe'],flush=True)
