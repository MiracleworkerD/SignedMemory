'Fully nested, problem-grouped evaluation of memory choices and finite-start filters.'
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
SEED=20260912

def stationary_rho(lam,eps,d,w):
    nu=1-lam-eps
    if not 0<nu<1: raise ValueError('The persistent-regime theorem does not apply')
    a=w*eps*(1-eps)+(1-w)*lam*(1-lam)
    b=nu*(w*eps*(1-lam)+(1-w)*lam*(1-eps))
    def q(r): return 2*(1-r*nu)**2/(1-r*r)+d*4*r*r*(a-b*r*r)/((1-r*r)*(1-nu*r*r))
    return float(minimize_scalar(q,bounds=(0,nu),method='bounded',options={'xatol':1e-10}).x)

def paths(groups,step):
    return [np.flatnonzero(groups==g)[np.argsort(step[groups==g])] for g in np.unique(groups)]

def fit_chain(y,seqs):
    count=np.full((2,2),.5); initial=[]
    for ids in seqs:
        z=y[ids]; initial.append(z[0]); np.add.at(count,(z[:-1],z[1:]),1)
    return float(count[0,1]/count[0].sum()),float(count[1,0]/count[1].sum()),float((sum(initial)+.5)/(len(initial)+1))

def ewma(x,seqs,rho):
    out=np.empty(len(x))
    for ids in seqs:
        h=0.
        for i in ids: h=rho*h+x[i]; out[i]=h
    return out

def finite_filters(x,seqs,lam,eps,pfirst,m0,m1,R):
    nu=1-lam-eps; delta=m1-m0
    hmm=np.empty(len(x)); linear=hmm.copy(); prior=hmm.copy()
    for ids in seqs:
        mean=pfirst; cov=pfirst*(1-pfirst); probability=pfirst; marginal=pfirst
        for t,i in enumerate(ids):
            if t:
                next_marg=lam+nu*marginal
                q=next_marg*(1-next_marg)-nu*nu*marginal*(1-marginal)
                mean=lam+nu*mean; cov=nu*nu*cov+q
                probability=lam+nu*probability; marginal=next_marg
            prior[i]=marginal
            gain=delta*cov/(delta*delta*cov+R)
            mean=mean+gain*(x[i]-m0-delta*mean); cov=(1-gain*delta)*cov
            linear[i]=mean
            llr=delta*(x[i]-(m0+m1)/2)/R
            probability=expit(logit(np.clip(probability,1e-12,1-1e-12))+llr); hmm[i]=probability
    return linear,hmm,prior

def probe(): return make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=1000,tol=1e-4,solver='lbfgs'))

def attribution_filters(x,seqs,lam,eps,pfirst,m0,m1,R,rho_stationary):
    """Controls sharing the same train-fitted working model."""
    nu=1-lam-eps; delta=m1-m0
    gain=(1-rho_stationary/nu)/delta
    memoryless=np.empty(len(x)); fixed=np.empty(len(x))
    for ids in seqs:
        marginal=pfirst; mean=pfirst
        for t,i in enumerate(ids):
            if t:
                marginal=lam+nu*marginal
                mean=lam+nu*mean
            variance=marginal*(1-marginal)
            point_gain=delta*variance/(delta*delta*variance+R)
            memoryless[i]=marginal+point_gain*(x[i]-m0-delta*marginal)
            mean=mean+gain*(x[i]-m0-delta*mean)
            fixed[i]=mean
    return memoryless,fixed

def auc_position(y,s,step):
    numer=denom=0.
    for t in np.unique(step):
        sel=step==t; n1=y[sel].sum(); n0=sel.sum()-n1
        if n1 and n0:
            weight=n1*n0; numer+=weight*roc_auc_score(y[sel],s[sel]); denom+=weight
    return float(numer/denom) if denom else None

def snr(y,s):
    return float((s[y==1].mean()-s[y==0].mean())/np.sqrt((s[y==1].var()+s[y==0].var())/2))

def auc_precompute(y,s,g):
    order=np.argsort(s,kind='stable'); vals=s[order]
    starts=np.r_[0,np.flatnonzero(np.diff(vals)!=0)+1]
    return y[order],g[order],starts

def weighted_auc(pre,multiplicity):
    y,g,starts=pre; weights=multiplicity[g]
    pos=np.add.reduceat(weights*y,starts); neg=np.add.reduceat(weights*(1-y),starts)
    denom=pos.sum()*neg.sum()
    return float(np.sum(pos*(np.cumsum(neg)-neg+.5*neg))/denom) if denom else np.nan

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--name',required=True); ap.add_argument('--bootstrap',type=int,default=2000); args=ap.parse_args()
    directory=ROOT/'results/probes'; dat=np.load(directory/f'features_{args.name}.npz')
    X,y,g,step=[dat[k] for k in ['X','y','group','step_idx']]
    unique=np.unique(g); folds=np.array_split(np.random.default_rng(SEED).permutation(unique),5)
    names=['per_step','ewma_0.5','theory_balanced','theory_stationary','tuned_ewma','finite_lmmse','hmm','position_prior','memoryless_prior','fixed_gain']
    scores={n:np.empty(len(y)) for n in names}; fold_id=np.empty(len(y),dtype=int); stats=[]; start=time.time()
    with threadpool_limits(limits=4):
        for fold,test_groups in enumerate(folds):
            train=np.flatnonzero(~np.isin(g,test_groups)); test=np.flatnonzero(np.isin(g,test_groups))
            inner_groups=np.array_split(np.random.default_rng(SEED+fold+1).permutation(np.unique(g[train])),3)
            inner=np.empty(len(train)); train_g=g[train]
            for val_groups in inner_groups:
                iv=np.isin(train_g,val_groups); fit=probe(); fit.fit(X[train[~iv]],y[train[~iv]])
                inner[iv]=fit.decision_function(X[train[iv]])
                assert not set(g[train[~iv]]) & set(test_groups)
            m0,m1=[float(inner[y[train]==c].mean()) for c in [0,1]]
            v0,v1=[float(inner[y[train]==c].var()) for c in [0,1]]; R=(v0+v1)/2
            delta=m1-m0
            if delta<=0 or R<=0: raise ValueError('Uninformative or reversed probe')
            d=delta*delta/(2*R)
            seq_train=paths(g[train],step[train]); seq_test=paths(g[test],step[test])
            lam,eps,pfirst=fit_chain(y[train],seq_train); nu=1-lam-eps; pi1=lam/(lam+eps)
            rhob=stationary_rho(lam,eps,d,.5); rhos=stationary_rho(lam,eps,d,pi1)
            inner_llr=delta*(inner-(m0+m1)/2)/R
            grid=np.r_[np.arange(0,1,.05),.98]
            vals=[roc_auc_score(y[train],ewma(inner_llr,seq_train,r)) for r in grid]
            selected=float(grid[int(np.argmax(vals))])
            fit=probe(); fit.fit(X[train],y[train]); raw=fit.decision_function(X[test])
            llr=delta*(raw-(m0+m1)/2)/R
            scores['per_step'][test]=raw
            for name,rho in [('ewma_0.5',.5),('theory_balanced',rhob),('theory_stationary',rhos),('tuned_ewma',selected)]: scores[name][test]=ewma(llr,seq_test,rho)
            lin,hmm,prior=finite_filters(raw,seq_test,lam,eps,pfirst,m0,m1,R)
            scores['finite_lmmse'][test]=lin; scores['hmm'][test]=hmm; scores['position_prior'][test]=prior
            memoryless,fixed=attribution_filters(raw,seq_test,lam,eps,pfirst,m0,m1,R,rhos)
            scores['memoryless_prior'][test]=memoryless; scores['fixed_gain'][test]=fixed
            fold_id[test]=fold
            residual=inner-np.where(y[train]==1,m1,m0)
            left=np.concatenate([ids[:-1] for ids in seq_train]); right=np.concatenate([ids[1:] for ids in seq_train])
            stats.append({'fold':fold,'train_problems':len(np.unique(g[train])),'test_problems':len(test_groups),'train_steps':len(train),'test_steps':len(test),'lambda':lam,'epsilon':eps,'p_first':pfirst,'nu':nu,'D_eff':d,'m0':m0,'m1':m1,'R':R,'class_variance_ratio':v1/v0,'residual_lag1':float(np.corrcoef(residual[left],residual[right])[0,1]),'rho_balanced':rhob,'rho_stationary':rhos,'rho_tuned':selected,'auc':{name:float(roc_auc_score(y[test],scores[name][test])) for name in names},'position_auc':{name:auc_position(y[test],scores[name][test],step[test]) for name in names},'snr':{name:snr(y[test],scores[name][test]) for name in names}})
            print(f'{args.name} fold {fold}: '+json.dumps(stats[-1]['auc'])+f' ({time.time()-start:.1f}s)',flush=True)
    pre={name:[auc_precompute(y[fold_id==k],scores[name][fold_id==k],g[fold_id==k]) for k in range(5)] for name in names}
    boots={name:[] for name in names}; rng=np.random.default_rng(SEED+99)
    for _ in range(args.bootstrap):
        mult=np.zeros(len(unique),dtype=int)
        for fold_groups in folds:
            sampled=rng.choice(fold_groups,size=len(fold_groups),replace=True); mult+=np.bincount(sampled,minlength=len(unique))
        for name in names: boots[name].append(np.nanmean([weighted_auc(p,mult) for p in pre[name]]))
    summary={}
    for name in names:
        b=np.array(boots[name]); diff=b-np.array(boots['per_step']); diff_tuned=b-np.array(boots['tuned_ewma'])
        summary[name]={'auc':float(np.mean([s['auc'][name] for s in stats])),'auc_ci95':np.quantile(b,[.025,.975]).tolist(),'delta_per_step_ci95':np.quantile(diff,[.025,.975]).tolist(),'delta_tuned_ci95':np.quantile(diff_tuned,[.025,.975]).tolist(),'delta_memoryless_prior_ci95':np.quantile(b-np.array(boots['memoryless_prior']),[.025,.975]).tolist(),'delta_fixed_gain_ci95':np.quantile(b-np.array(boots['fixed_gain']),[.025,.975]).tolist(),'position_auc':float(np.nanmean([s['position_auc'][name] for s in stats])),'snr':float(np.mean([s['snr'][name] for s in stats]))}
    out={'model':args.name,'n_problems':len(unique),'n_steps':len(y),'outer_seed':SEED,'inner_folds':3,'bootstrap':args.bootstrap,'bootstrap_scope':'paired problem resampling within fixed outer folds, conditional on fitted models','probe':{'C':.01,'max_iter':1000,'scaler':'StandardScaler'},'seconds':time.time()-start,'summary':summary,'folds':stats,'by_position':[{'position':int(t+1),'n':int((step==t).sum()),'error_fraction':float(y[step==t].mean())} for t in np.unique(step)]}
    (directory/f'evaluation_{args.name}.json').write_text(json.dumps(out,indent=2)+'\n')
    np.savez_compressed(directory/f'predictions_{args.name}.npz',y=y,group=g,step_idx=step,fold_id=fold_id,**scores)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
