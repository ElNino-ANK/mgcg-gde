#!/usr/bin/env python3
"""Re-evaluate representative retained rows; no MCMC or optimization."""
from pathlib import Path
import json,sys
import numpy as np
from cobaya.yaml import yaml_load_file
from cobaya.model import get_model
BASE=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
CODE=BASE/'inference/mgcg_code';CHAINS=BASE/'chains';CAMB=Path(sys.argv[1]).resolve(); PACKAGES=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else BASE/'external_data'
results={}
for name in ['lcdm_pps','mgcg_pps_zd']:
 info=yaml_load_file(str(CODE/'yaml'/f'{name}.yaml'));info.pop('sampler',None);info.pop('output',None)
 info['packages_path']=str(PACKAGES);info['theory']['camb']['path']=str(CAMB)
 info['likelihood']['likelihood_cmb3_zw.CMB3ZW']['python_path']=str(CODE/'cmb_spa')
 model=get_model(info)
 f=CHAINS/f'{name}.1.txt';keys=f.open().readline().lstrip('#').split();allrows=np.loadtxt(f);burn=int(.3*len(allrows));a=allrows[burn:];c={k:a[:,i] for i,k in enumerate(keys)}
 selected={'first_retained':0,'middle_retained':len(a)//2,'last_retained':len(a)-1,'min_H0':int(np.argmin(c['H0'])),'max_H0':int(np.argmax(c['H0'])),'min_chi2':int(np.argmin(c['chi2'])),'max_chi2':int(np.argmax(c['chi2'])),'min_minuslogpost':int(np.argmin(c['minuslogpost']))}
 if name.startswith('mgcg'):
  for k in ['n','zdagger']:
   selected['min_'+k]=int(np.argmin(c[k]));selected['max_'+k]=int(np.argmax(c[k]))
 for j,i in enumerate(np.random.default_rng(1729).choice(len(a),3,replace=False)):selected['random_'+str(j)]=int(i)
 rows=[];likes=list(model.likelihood)
 for label,i in selected.items():
  record=dict(zip(keys,a[i]));params={k:float(record[k]) for k in model.parameterization.sampled_params()};post=model.logposterior(params)
  item={'selection':label,'stored_row_zero_based':burn+i,'sampled_point':params,'chi2_reproduced':{k:float(-2*v) for k,v in zip(likes,post.loglikes)},'chi2_total':float(-2*sum(post.loglikes)), 'stored_chi2':float(record['chi2']), 'delta_chi2_total':float(-2*sum(post.loglikes)-record['chi2']), 'delta_minuslogpost':float(-post.logpost-record['minuslogpost'])}
  item['delta_components']={k:item['chi2_reproduced'][k]-record['chi2__'+k] for k in likes}
  rows.append(item);print(name,label,item['delta_chi2_total'],item['delta_components'],flush=True)
 results[name]={'retained_rows':len(a),'evaluations':rows,'max_abs_total_delta':max(abs(x['delta_chi2_total']) for x in rows),'max_abs_component_delta':max(abs(v) for x in rows for v in x['delta_components'].values())}
 model.close()
(HERE/'sample_reproduction.json').write_text(json.dumps(results,indent=2))
