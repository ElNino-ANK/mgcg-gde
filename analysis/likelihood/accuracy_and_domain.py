#!/usr/bin/env python3
"""Whole-likelihood accuracy probes and a rectangular-prior domain counterexample.
This is evaluation only: no fit, sampler or optimizer is run.
"""
from pathlib import Path
import sys,json
import numpy as np
from cobaya.yaml import yaml_load_file
from cobaya.model import get_model
BASE=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
CODE=BASE/'inference/mgcg_code';CHAINS=BASE/'chains';CAMB=Path(sys.argv[1]).resolve(); PACKAGES=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else BASE/'external_data'
orig=json.loads((HERE/'point_reproduction.json').read_text());sample=json.loads((HERE/'sample_reproduction.json').read_text())
results={}
for name in ['lcdm_pps','mgcg_pps_zd']:
 info=yaml_load_file(str(CODE/'yaml'/f'{name}.yaml'));info.pop('sampler',None);info.pop('output',None)
 info['packages_path']=str(PACKAGES);info['theory']['camb']['path']=str(CAMB)
 info['likelihood']['likelihood_cmb3_zw.CMB3ZW']['python_path']=str(CODE/'cmb_spa')
 info['theory']['camb']['extra_args']['AccuracyBoost']=3.0
 model=get_model(info)
 rows=[('optimized_point',orig[name]['sampled_point'],orig[name])]
 if name.startswith('mgcg'):
  mn=next(x for x in sample[name]['evaluations'] if x['selection']=='min_n')
  rows.append(('min_retained_zeta',mn['sampled_point'],mn))
 results[name]=[]
 for label,params,ref in rows:
  post=model.logposterior(params);likes=list(model.likelihood)
  comps={k:float(-2*v) for k,v in zip(likes,post.loglikes)}
  data=model.provider.get_CAMBdata()
  q={'label':label,'sampled_point':params,'AccuracyBoost':float(data.Params.Accuracy.AccuracyBoost),'chi2':comps,'chi2_total':float(-2*sum(post.loglikes)),'reference_chi2_total':ref['chi2_total'],'delta_chi2_total':float(-2*sum(post.loglikes)-ref['chi2_total']),'delta_components':{k:comps[k]-ref['chi2_reproduced'][k] for k in likes},'rdrag':float(data.get_derived_params()['rdrag'])}
  results[name].append(q);print(json.dumps(q,indent=2),flush=True)
 model.close()
# Whole model check at one explicitly in-rectangle, negative-present-DE point.
name='mgcg_pps_zd';info=yaml_load_file(str(CODE/'yaml'/f'{name}.yaml'));info.pop('sampler',None);info.pop('output',None)
info['packages_path']=str(PACKAGES);info['theory']['camb']['path']=str(CAMB)
info['likelihood']['likelihood_cmb3_zw.CMB3ZW']['python_path']=str(CODE/'cmb_spa')
model=get_model(info)
params={'H0':40.0,'ombh2':.0222,'omch2':.20,'Mb':-19.37,'zdagger':2.8,'n':.08}
post=model.logposterior(params)
q={'sampled_point':params,'logpost':float(post.logpost),'finite_logpost':bool(np.isfinite(post.logpost)),'loglikes':{k:float(v) for k,v in zip(model.likelihood,post.loglikes)},'logpriors':list(map(float,post.logpriors))}
if np.isfinite(post.logpost):
 data=model.provider.get_CAMBdata();q['Omega_DE0_CAMB']=float(data.get_Omega('de'));q['Omega_m0_CAMB']=float(data.get_Omega('baryon')+data.get_Omega('cdm')+data.get_Omega('nu'));q['chi2_total']=float(-2*sum(post.loglikes))
results['negative_present_DE_counterexample']=q;print(json.dumps(q,indent=2),flush=True)
model.close()
(HERE/'accuracy_and_domain.json').write_text(json.dumps(results,indent=2))
