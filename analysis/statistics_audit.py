#!/usr/bin/env python3
"""Independent descriptive audit of supplied, compressed Metropolis chains.

No posterior mode-search, likelihood evaluation, or evidence computation is
performed.  Serial ESS below uses integer-weight expansion and an initial
positive/monotone paired-autocorrelation estimate; it is a diagnostic of the
supplied trajectory, not proof of convergence or exploration of other modes.
"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import rankdata, norm

ROOT = Path(__file__).resolve().parent
CHAINS = ROOT.parent / 'chains'

def quantiles(x, w, q):
    ix = np.argsort(x, kind='stable')
    xs, ws = x[ix], w[ix]
    positions = (np.cumsum(ws) - ws / 2) / ws.sum()
    return np.interp(q, positions, xs)

def summary(x, w):
    q = quantiles(x, w, [.025, .05, .15865525, .5, .84134475, .95, .975])
    return dict(zip(['q025','q05','q15865525','median','q84134475','q95','q975'], map(float,q))) | {
        'mean':float(np.average(x,weights=w)),
        'sd':float(np.sqrt(np.average((x-np.average(x,weights=w))**2,weights=w))),
        'error_plus':float(q[4]-q[3]), 'error_minus':float(q[3]-q[2])}

def trajectory_diagnostics(x, w):
    assert np.all(w == np.rint(w))
    y=np.repeat(x,w.astype(int))
    # Rank-normalized, four-contiguous-segment Rhat and folded counterpart.
    n=len(y)//4
    def rhat(v):
        rank=rankdata(v)
        z=norm.ppf((rank-3/8)/(len(v)+1/4)).reshape(4,n)
        W=np.var(z,axis=1,ddof=1).mean()
        B=n*np.var(z.mean(axis=1),ddof=1)
        return np.sqrt(((n-1)/n*W+B/n)/W)
    y4=y[:4*n]
    rr=max(rhat(y4),rhat(np.abs(y4-np.median(y4))))
    centered=y-y.mean()
    acov=fftconvolve(centered,centered[::-1],mode='full')[len(y)-1:]/len(y)
    rho=acov/acov[0]
    pair=rho[:2*(len(rho)//2)].reshape(-1,2).sum(axis=1)
    stop=np.flatnonzero(pair<=0)
    pair=pair[:stop[0]] if len(stop) else pair
    pair=np.minimum.accumulate(pair)
    tau=max(1.,-1+2*pair.sum())
    return {'expanded_steps':len(y),'four_segment_rank_folded_rhat':float(rr),
            'serial_ess_approx':float(len(y)/tau),'tau_int_approx':float(tau),
            'four_segment_means':y4.reshape(4,n).mean(axis=1).tolist()}

results={}
for name in ['lcdm_pps','mgcg_pps_zd']:
    file=CHAINS/f'{name}.1.txt'
    cols=file.open().readline().lstrip('#').split()
    data=np.loadtxt(file)
    raw={col:data[:,i] for i,col in enumerate(cols)}
    raw['Ob']=raw['ombh2']/(raw['H0']/100)**2
    n=len(data); w=raw['weight']
    residual=raw['minuslogpost']-raw['chi2']/2-raw['minuslogprior']
    r={'rows':n,'total_weight':float(w.sum()),'max_posterior_identity_residual':float(abs(residual).max())}
    for fraction in [0,.1,.2,.3,.4,.5]:
        keep=np.arange(n)>=int(n*fraction)
        pars=['H0','ombh2','omch2','Mb','omegam','Ob'] + (['zdagger','n','alpha','Atilde','Psi','w0'] if name.startswith('mgcg') else [])
        r[f'row_burn_{fraction:g}']={k:summary(raw[k][keep],w[keep]) for k in pars}
    keep=np.arange(n)>=int(.3*n)
    v={k:x[keep] for k,x in raw.items()}; wr=v['weight']
    keep_weight=np.cumsum(w)>.3*w.sum()
    r['weight_burn_0.3']={k:summary(raw[k][keep_weight],w[keep_weight]) for k in pars}
    r['retained_rows']=int(keep.sum()); r['retained_weight']=float(wr.sum())
    r['weight_only_kish']=float(wr.sum()**2/(wr**2).sum())
    r['trajectory_diagnostics']={k:trajectory_diagnostics(v[k],wr) for k in ['H0','ombh2','omch2','Mb']+(['zdagger','n'] if name.startswith('mgcg') else [])}
    minimum=np.loadtxt(CHAINS/f'{name}_min.minimum.txt',ndmin=2)[0]
    opt=dict(zip(cols,map(float,minimum)))
    r['optimizer_record']=opt
    imin=v['chi2'].argmin(); ipost=v['minuslogpost'].argmin()
    r['retained_min_data_chi2']={k:float(x[imin]) for k,x in v.items()}
    r['retained_min_posterior']={k:float(x[ipost]) for k,x in v.items()}
    r['H0_range']=[float(v['H0'].min()),float(v['H0'].max())]
    r['H0_tail_probabilities']={str(t):float(wr[v['H0']>t].sum()/wr.sum()) for t in [70,71,71.5,71.7,72,73.5]}
    if name.startswith('mgcg'):
        r['mapping_residuals']={
            'alpha':float(abs(v['alpha']-(1/v['n']-1)).max()),
            'Atilde':float(abs(v['Atilde']-v['n']/(3*np.log1p(v['zdagger']))).max()),
            'Psi':float(abs(v['Psi']+1/np.log1p(v['zdagger'])).max()),
            'w0':float(abs(v['w0']+1+v['Atilde']).max())}
        r['zdagger_range']=[float(v['zdagger'].min()),float(v['zdagger'].max())]
        r['zeta_range']=[float(v['n'].min()),float(v['n'].max())]
        r['zdagger_below_probabilities']={str(t):float(wr[v['zdagger']<t].sum()/wr.sum()) for t in [2,2.1,2.3,2.33,2.38,2.5]}
        r['zeta_tail_probabilities']={str(t):float(wr[v['n']>t].sum()/wr.sum()) for t in [.2,.3,.5]}
        r['zeta_below_probabilities']={str(t):float(wr[v['n']<t].sum()/wr.sum()) for t in [.005,.01,.02]}
        mask=v['n']<.005
        r['near_abrupt_min_data_chi2']=float(v['chi2'][mask].min())
        r['near_abrupt_min_posterior']=float(v['minuslogpost'][mask].min())
        r['near_abrupt_delta_data_from_optimizer']=float(v['chi2'][mask].min()-opt['chi2'])
    results[name]=r

o=[results[k]['optimizer_record'] for k in ['lcdm_pps','mgcg_pps_zd']]
results['optimizer_deltas_mgcg_minus_lcdm']={k:o[1][k]-o[0][k] for k in ['chi2','chi2__BAO','chi2__SN','chi2__likelihood_cmb3_zw.CMB3ZW','minuslogprior__bbn','minuslogpost']}
(ROOT/'statistics_audit.json').write_text(json.dumps(results,indent=2))
for model in ['lcdm_pps','mgcg_pps_zd']:
 r=results[model]
 print(model,r['rows'],r['retained_rows'],r['retained_weight'])
 for k,s in r['row_burn_0.3'].items():print(k,s['median'],s['error_plus'],s['error_minus'])
 print('Trajectory',r['trajectory_diagnostics'])
 print('H0 tail',r['H0_tail_probabilities'])
 if model.startswith('mgcg'):
  print('zeta tails',r['zeta_tail_probabilities'],'zdag tails',r['zdagger_below_probabilities'])
  print('near abrupt delta',r['near_abrupt_delta_data_from_optimizer'])
print('Optimizer deltas',results['optimizer_deltas_mgcg_minus_lcdm'])
