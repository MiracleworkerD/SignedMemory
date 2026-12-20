'eSiP Q1: signs of fitted finite-start colored Fisher kernels at supported positions, and comparison with the best nonnegative kernel under the same fitted moments.'
import json,sys,importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
REPO=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('fc',REPO/'scripts/finite_colored.py');fc=importlib.util.module_from_spec(spec);spec.loader.exec_module(fc)
SET=['general7b','math1p5b','prefix_prm_math','gsm_general7b','gsm_math1p5b','prefix_prm_gsm']
out=[]
for s in SET:
    ev=json.loads((REPO/f'results/snr/evaluation_{s}.json').read_text())
    for f in ev['folds']:
        p=f['parameters'];D=p['D_eff'];al=p['alpha_ols_clipped'];lam,eps,p0,nu=p['lambda'],p['epsilon'],p['p_first'],p['nu']
        for pos in f['eligible_positions']:
            t=pos-1
            if t==0: continue
            a=fc.fisher_linear(p0,lam,eps,.5,t,al,D);k=a/a[0]
            m=fc.moments(p0,lam,eps,.5,t);j=np.arange(t+1)
            N=m['K']+(2/D)*al**np.abs(j[:,None]-j);g=m['g']
            crit=max(g[i]**(1/i) for i in range(1,t+1))
            snr=lambda v:2*g@v/np.sqrt(v@N@v)
            # best nonnegative kernel: min v'Nv s.t. g'v=1, v>=0 via NNLS on Cholesky form with large-penalty equality
            L=np.linalg.cholesky(N);A=np.vstack([L.T,1e4*g]);b=np.r_[np.zeros(t+1),1e4]
            v,_=nnls(A,b)
            out.append(dict(setting=s,fold=f['fold'],position=pos,alpha=al,nu=nu,p0=p0,alpha_crit=float(crit),min_hist=float(k[1:].min()),n_negative=int((k[1:]<0).sum()),snr_signed=float(snr(a)),snr_nonneg=float(snr(v)),snr_current=float(snr(np.eye(t+1)[0]))))
neg=[o for o in out if o['n_negative']>0]
print('cells',len(out),'with negative weights',len(neg))
for s in SET:
    r=[o for o in out if o['setting']==s]
    print(s,'alpha range %.3f-%.3f'%(min(o['alpha'] for o in r),max(o['alpha'] for o in r)),'alpha_crit min %.3f'%min(o['alpha_crit'] for o in r),'min hist coef %.4f'%min(o['min_hist'] for o in r),'max |signed-nonneg| %.2e'%max(abs(o['snr_signed']-o['snr_nonneg']) for o in r))
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=1))
