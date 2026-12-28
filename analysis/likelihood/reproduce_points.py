#!/usr/bin/env python3
"""Evaluate original MGCG/LCDM posterior points using supplied code and official data.
Usage: python reproduce_points.py /absolute/path/to/patched-camb
No fitting or sampling is done. Inputs stay unchanged.
"""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
from cobaya.yaml import yaml_load_file
from cobaya.model import get_model
BASE=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CODE=BASE/'inference/mgcg_code'
CHAINS=BASE/'chains'
CAMB=Path(sys.argv[1]).resolve(); PACKAGES=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else BASE/'external_data'
results={}
for name in ['lcdm_pps','mgcg_pps_zd']:
 info=yaml_load_file(str(CODE/'yaml'/f'{name}.yaml'))
 info.pop('sampler',None);info.pop('output',None)
 info['packages_path']=str(PACKAGES)
 info['theory']['camb']['path']=str(CAMB)
 info['likelihood']['likelihood_cmb3_zw.CMB3ZW']['python_path']=str(CODE/'cmb_spa')
 # Keep every numerical/likelihood setting in the supplied YAML.
 f=CHAINS/f'{name}_min.minimum.txt'
 keys=f.read_text().splitlines()[0].lstrip('#').split()
 rec=dict(zip(keys,np.loadtxt(f)))
 model=get_model(info)
 params={k:float(rec[k]) for k in model.parameterization.sampled_params()}
 post=model.logposterior(params)
 likes=list(model.likelihood)
 r={'sampled_point':params,'chi2_reproduced':{k:float(-2*v) for k,v in zip(likes,post.loglikes)},'chi2_total':float(-2*sum(post.loglikes)), 'minuslogpost':float(-post.logpost), 'negative_logpriors':list(map(float,-np.asarray(post.logpriors))), 'stored':{k:float(v) for k,v in rec.items()}}
 r['delta_chi2']=r['chi2_total']-rec['chi2']
 for k in likes:
  sk='chi2__'+k
  if sk in rec:r['chi2_reproduced'][k+'_minus_stored']=r['chi2_reproduced'][k]-rec[sk]
 sn=model.likelihood['sn.pantheonplusshoes']
 r['PPS_retained_measurements']=len(sn.mag)
 r['PPS_calibrators']=int(np.sum(sn.is_calibrator))
 data=model.provider.get_CAMBdata()
 r['CAMB_params']={k:float(getattr(data.Params,k)) for k in ['H0','ombh2','omch2','omnuh2']}
 r['CAMB_derived']=dict(data.get_derived_params())
 r['BAO_observables']={str(z):{'H_km_s_Mpc':float(data.hubble_parameter(z)), 'DM_Mpc':float((1+z)*data.angular_diameter_distance(z))} for z in [.295,.51,.706,.934,1.321,1.484,2.33]}
 results[name]=r
 print(name,json.dumps(r,indent=2),flush=True)
 model.close()
results['inputs_sha256']={str(f.relative_to(PACKAGES)):hashlib.sha256(f.read_bytes()).hexdigest() for f in PACKAGES.rglob('*') if f.is_file() and f.suffix in ('.txt','.dat','.cov','.dataset') and ('desi_bao_dr2' in str(f) or 'PantheonPlus' in str(f))}
(HERE/'point_reproduction.json').write_text(json.dumps(results,indent=2))
