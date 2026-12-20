'Grouped, nested evaluation; cached embeddings and original probe are frozen.'
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate_probes import (ROOT,SEED,paths,fit_chain,probe,stationary_rho,ewma,
 finite_filters,attribution_filters,auc_position,auc_precompute,weighted_auc,snr)

ORIGINAL=['per_step','ewma_0.5','theory_balanced','theory_stationary','tuned_ewma','finite_lmmse','hmm','position_prior','memoryless_prior','fixed_gain']
NEW=['ar1_balanced','ar1_stationary','kernel_balanced','kernel_stationary','lag_logistic','lag_logistic_position','per_step_position','cusum','signed_ar1_two_tap','tuned_ewma_position','tuned_fixed_gain','ewma_position_logistic','colored_kernel_balanced','colored_kernel_stationary']

def colored_rho(lam,eps,d,w,alpha):
    """Global one-dimensional search for Eq. (colored-objective), including boundary."""
    nu=1-lam-eps
    if not 0<=alpha<1: raise ValueError('alpha outside modeled range')
    if alpha>=nu: return 0.
    a=w*eps*(1-eps)+(1-w)*lam*(1-lam)
    b=nu*(w*eps*(1-lam)+(1-w)*lam*(1-eps))
    def objective(r):
        return 2*(1-r*nu)**2*(1+alpha*r)/((1-r*r)*(1-alpha*r))+d*4*r*r*(a-b*r*r)/((1-r*r)*(1-nu*r*r))
    grid=np.linspace(0,1-1e-7,1001); value=np.array([objective(r) for r in grid])
    candidates=[(value[0],0.)]
    for i in range(1,len(grid)-1):
        if value[i]<=value[i-1] and value[i]<=value[i+1]:
            result=minimize_scalar(objective,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-13})
            candidates.append((result.fun,float(result.x)))
    return min(candidates)[1]

def signed_two_tap_coefficient(lam,eps,d,w,alpha):
    nu=1-lam-eps; cw=4*(w*eps*(1-eps)+(1-w)*lam*(1-lam))
    return 2*(nu-alpha)/(cw*d+2*(1-alpha*nu))

def causal_kernel(lam,eps,d,w,length,finite=False):
    """Normalized theorem-2 kernel; remote information initialized at its fixed point.

    finite=True instead implements the exact finite covariance inverse for tests.
    Infinite kernel uses an adaptive remote lag with nu**padding <= 1e-13.
    """
    nu=1-lam-eps; pi=lam/(lam+eps); c=4*pi*(1-pi)*(1-nu*nu)
    padding=0 if finite else max(32,int(np.ceil(np.log(1e-13)/np.log(nu))))
    size=length+padding; j=np.arange(size)
    q=c+4*(eps-lam)*(w-pi)*nu**j
    J=np.empty(size)
    b=1-nu*nu-c*d/2
    J[-1]=d/2 if finite else (-b+np.sqrt(b*b+2*c*d))/(2*c)
    for k in range(size-2,-1,-1): J[k]=d/2+nu*nu*J[k+1]/(1+q[k+1]*J[k+1])
    return np.r_[1.,np.cumprod(nu/(1+q[1:length]*J[1:length]))]

def colored_causal_kernel(lam,eps,d,w,alpha,length,finite=False,return_info=False):
    """Full AR1 Fisher direction via O(L) auxiliary-ratio recursion.

    Infinite prefix: constant-innovation remote fixed point, nu-controlled
    innovation padding, then doubled-horizon convergence verification.
    """
    if length<1 or not 0<=alpha<1: raise ValueError('Invalid length or alpha')
    nu=1-lam-eps; pi=lam/(lam+eps); c=4*pi*(1-pi)*(1-nu*nu)
    beta=4*(eps-lam)*(w-pi); variance=2*(1-alpha*alpha)/d
    def calculate(horizon,finite_end):
        if horizon==0: return np.ones(1)
        q=c+beta*nu**np.arange(1,horizon+1); tau=np.empty(horizon)
        if finite_end: tau[-1]=(nu*variance/q[-1]+alpha)/(variance/q[-1]+1)
        else:
            A=(1+nu*nu)*variance/c+1+alpha*alpha; B=nu*variance/c+alpha
            tau[-1]=2*B/(A+np.sqrt(max(0.,A*A-4*B*B)))
        for k in range(horizon-2,-1,-1):
            tau[k]=(nu*variance/q[k]+alpha)/(variance/q[k]+nu*nu*variance/q[k+1]+1+alpha*alpha-(nu*variance/q[k+1]+alpha)*tau[k+1])
        x=np.r_[1.,np.cumprod(tau)]; a=np.empty(horizon+1)
        a[0]=1-alpha*x[1]
        a[1:-1]=(1+alpha*alpha)*x[1:-1]-alpha*x[:-2]-alpha*x[2:]
        a[-1]=x[-1]-alpha*x[-2]
        return a/a[0]
    if finite:
        values=calculate(length-1,True); info={'horizon':length-1,'finite':True}
    else:
        pad=max(32,int(np.ceil(np.log(1e-13)/np.log(nu))))
        horizon=max(2,length+pad); values=calculate(horizon,False)[:length]
        for _ in range(8):
            next_values=calculate(2*horizon,False)[:length]
            error=float(np.max(np.abs(next_values-values)))
            if error<=1e-12:
                values=next_values; info={'horizon':2*horizon,'prefix_convergence_error':error,'nu_padding':pad,'finite':False}; break
            values=next_values; horizon*=2
        else: raise RuntimeError('Colored infinite kernel prefix failed convergence')
    if alpha==nu: values=np.r_[1.,np.zeros(length-1)]
    return (values,info) if return_info else values

def kernel_score(x,seqs,kernel):
    out=np.empty(len(x))
    for ids in seqs: out[ids]=np.convolve(x[ids],kernel)[:len(ids)]
    return out

def cusum_score(x,seqs,drift):
    out=np.empty(len(x))
    for ids in seqs:
        state=0.
        for i in ids: state=max(0.,state+x[i]-drift); out[i]=state
    return out

def lag_design(raw,seqs,L,position=False):
    out=np.zeros((len(raw),L+(18 if position else 0)))
    for ids in seqs:
        for t,i in enumerate(ids):
            n=min(t+1,L); out[i,:n]=raw[ids[t-n+1:t+1]][::-1]
            if position:
                out[i,L+min(t,15)]=1.; out[i,L+16]=t; out[i,L+17]=np.log1p(t)
    return out

def aggregator(C):
    return make_pipeline(StandardScaler(),LogisticRegression(C=C,solver='lbfgs',max_iter=1000,tol=1e-5))

def position_pre(y,s,g,step):
    return [auc_precompute(y[step==t],s[step==t],g[step==t]) for t in np.unique(step)]

def weighted_position(pre,mult):
    numerator=denominator=0.
    for p in pre:
        y,g,_=p; n1=np.sum(mult[g]*y); n0=np.sum(mult[g]*(1-y)); weight=n1*n0
        if weight: numerator+=weight*weighted_auc(p,mult); denominator+=weight
    return numerator/denominator if denominator else np.nan

def uncertainty(y,g,step,fold_id,scores,folds,B):
    """Mean fold-wise pooled / position AUROC; stratified paired cluster bootstrap."""
    names=list(scores); points=np.empty((2,len(names))); boots=np.empty((B,2,len(names)))
    pres=[]
    for name in names:
        parts=[]
        for f in range(5):
            ids=fold_id==f
            parts.append((auc_precompute(y[ids],scores[name][ids],g[ids]),position_pre(y[ids],scores[name][ids],g[ids],step[ids])))
        pres.append(parts)
    one=np.ones(int(g.max())+1,dtype=int)
    def calculate(mult):
        return np.array([[np.nanmean([weighted_auc(p[0],mult) if metric==0 else weighted_position(p[1],mult) for p in parts]) for parts in pres] for metric in range(2)])
    points=calculate(one); rng=np.random.default_rng(SEED+99)
    for b in range(B):
        mult=np.zeros_like(one)
        for groups in folds: mult+=np.bincount(rng.choice(groups,len(groups),replace=True),minlength=len(one))
        boots[b]=calculate(mult)
    # One joint family per setting, both metrics, all methods and three reference contrasts.
    contrasts=np.concatenate([points-points[:,[names.index(ref)]] for ref in ['per_step','tuned_ewma','tuned_ewma_position']],axis=1)
    bcontr=np.concatenate([boots-boots[:,:,[names.index(ref)]] for ref in ['per_step','tuned_ewma','tuned_ewma_position']],axis=2)
    se=bcontr.std(axis=0,ddof=1); valid=se>1e-12
    max_t=np.max(np.abs((bcontr-contrasts)[...,valid]/se[valid]),axis=1)
    critical=float(np.quantile(max_t,.95))
    # Bonferroni over four settings, bootstrap max-t within each setting.
    critical_four=float(np.quantile(max_t,1-.05/4))
    critical_six=float(np.quantile(max_t,1-.05/6)); critical_two=float(np.quantile(max_t,1-.05/2))
    summary={}
    for j,name in enumerate(names):
        result={}
        for m,metric in enumerate(['auc','position_auc']):
            result[metric]=float(points[m,j]); result[metric+'_ci95']=np.quantile(boots[:,m,j],[.025,.975]).tolist()
            for r,ref in enumerate(['per_step','tuned_ewma','tuned_ewma_position']):
                k=r*len(names)+j; center=contrasts[m,k]; sd=se[m,k]
                key=metric+'_delta_'+ref
                result[key]=float(center)
                result[key+'_ci95']=np.quantile(bcontr[:,m,k],[.025,.975]).tolist()
                result[key+'_simultaneous95']=[float(center-critical*sd),float(center+critical*sd)]
                result[key+'_four_setting95']=[float(center-critical_four*sd),float(center+critical_four*sd)]
                result[key+'_six_setting95']=[float(center-critical_six*sd),float(center+critical_six*sd)]
                result[key+'_two_setting95']=[float(center-critical_two*sd),float(center+critical_two*sd)]
        summary[name]=result
    return summary,boots,{'setting_max_t_critical':critical,'four_setting_max_t_critical':critical_four,'six_setting_max_t_critical':critical_six,'two_setting_max_t_critical':critical_two,'family':'all evaluated methods x 2 metrics x 3 reference differences; two/four/six-setting bands use Bonferroni at setting level; six-setting family is four local probes plus two frozen PRM streams','interpretation':'Exploratory bootstrap bands conditional on fixed fitted models, not confirmatory post-selection inference'}

def extend_existing(name,B):
    start=time.time(); outdir=ROOT/'results/auroc'
    result=json.loads((outdir/f'evaluation_{name}.json').read_text())
    saved=np.load(outdir/f'predictions_{name}.npz'); y,g,step,fold_id=[saved[k] for k in ['y','group','step_idx','fold_id']]
    scores={n:saved[n] for n in ORIGINAL+NEW if n in saved}
    for n in ['colored_kernel_balanced','colored_kernel_stationary']: scores[n]=np.empty(len(y))
    for f in result['folds']:
        cache=np.load(outdir/f"raw_{name}_fold{f['fold']}.npz"); test=cache['test_indices']; raw=cache['test_raw']
        llr=(f['m1']-f['m0'])*(raw-(f['m0']+f['m1'])/2)/f['R']; seq=paths(g[test],step[test]); length=max(map(len,seq))
        pi=f['lambda']/(f['lambda']+f['epsilon']); f['colored_kernel_convergence']={}
        for n,w,label in [('colored_kernel_balanced',.5,'balanced'),('colored_kernel_stationary',pi,'stationary')]:
            kernel,info=colored_causal_kernel(f['lambda'],f['epsilon'],f['D_eff'],w,f['alpha_ols_clipped'],length,return_info=True)
            scores[n][test]=kernel_score(llr,seq,kernel); f[n]=kernel.tolist(); f['colored_kernel_convergence'][label]=info
            f['auc'][n]=float(roc_auc_score(y[test],scores[n][test])); f['position_auc'][n]=auc_position(y[test],scores[n][test],step[test])
            omega=f['same_position_pair_fraction']; f['cross_position_auc'][n]=float((f['auc'][n]-omega*f['position_auc'][n])/(1-omega))
    folds=np.array_split(np.random.default_rng(SEED).permutation(np.unique(g)),5)
    summary,boots,band=uncertainty(y,g,step,fold_id,scores,folds,B)
    result.update(summary=summary,simultaneous_bands=band,method_names=list(scores),bootstrap=B,extension_seconds=time.time()-start)
    result.setdefault('method_protocol',{})['full_colored_kernels']='Full AR1 balanced and stationary Fisher direction from O(L) auxiliary ratio recursion; constant-innovation remote fixed point, nu^padding <=1e-13, doubled-horizon prefix check <=1e-12. Same zero-start LLR convention and alpha fit as AR1 exponential.'
    (outdir/f'evaluation_{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    (outdir/f'parameters_{name}.json').write_text(json.dumps(result['folds'],indent=2)+'\n')
    np.savez_compressed(outdir/f'predictions_{name}.npz',y=y,group=g,step_idx=step,fold_id=fold_id,**scores)
    np.savez_compressed(outdir/f'bootstrap_{name}.npz',values=boots,names=np.array(list(scores)),metrics=np.array(['auc','position_auc']))
    print(name,'colored extension seconds',time.time()-start,flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--name',required=True); ap.add_argument('--bootstrap',type=int,default=2000); ap.add_argument('--extend-existing',action='store_true',help='Append full colored kernels to existing cached predictions and recompute joint uncertainty'); ap.add_argument('--raw-input',type=Path,help='Fixed pretrained scalar scores: NPZ raw,y,group,step_idx; higher raw means error'); args=ap.parse_args()
    if args.extend_existing: return extend_existing(args.name,args.bootstrap)
    start=time.time(); outdir=ROOT/'results/auroc'; outdir.mkdir(exist_ok=True)
    data=np.load(args.raw_input if args.raw_input else ROOT/f'results/probes/features_{args.name}.npz')
    y,g,step=[data[k] for k in ['y','group','step_idx']]
    X=data['raw'][:,None] if args.raw_input else data['X']
    folds=np.array_split(np.random.default_rng(SEED).permutation(np.unique(g)),5)
    names=ORIGINAL+NEW; scores={n:np.empty(len(y)) for n in names}; fold_id=np.empty(len(y),int); stats=[]
    with threadpool_limits(limits=4):
      for fold,test_groups in enumerate(folds):
        foldstart=time.time(); train=np.flatnonzero(~np.isin(g,test_groups)); test=np.flatnonzero(np.isin(g,test_groups))
        tg=g[train]; ty=y[train]; seqtrain=paths(tg,step[train]); seqtest=paths(g[test],step[test])
        inner_groups=np.array_split(np.random.default_rng(SEED+fold+1).permutation(np.unique(tg)),3)
        cache=outdir/f'raw_{args.name}_fold{fold}.npz'
        if args.raw_input:
            inner=X[train,0].copy(); raw=X[test,0].copy()
            np.savez_compressed(cache,train_indices=train,test_indices=test,inner_raw=inner,test_raw=raw,train_y=ty,train_group=tg,train_step_idx=step[train],test_y=y[test],test_group=g[test],test_step_idx=step[test])
        elif cache.exists():
            cached=np.load(cache); assert np.array_equal(cached['train_indices'],train); assert np.array_equal(cached['test_indices'],test)
            inner=cached['inner_raw']; raw=cached['test_raw']
        else:
            inner=np.empty(len(train))
            for vg in inner_groups:
                iv=np.isin(tg,vg); fitted=probe().fit(X[train[~iv]],ty[~iv]); inner[iv]=fitted.decision_function(X[train[iv]])
            fitted=probe().fit(X[train],ty); raw=fitted.decision_function(X[test])
            np.savez_compressed(cache,train_indices=train,test_indices=test,inner_raw=inner,test_raw=raw,train_y=ty,train_group=tg,train_step_idx=step[train],test_y=y[test],test_group=g[test],test_step_idx=step[test])
        m0,m1=[float(inner[ty==c].mean()) for c in [0,1]]; v0,v1=[float(inner[ty==c].var()) for c in [0,1]]
        R=(v0+v1)/2; delta=m1-m0
        if delta<=0 or R<=0: raise ValueError('Uninformative/reversed score or zero residual variance; orient raw scores toward error')
        d=delta*delta/(2*R)
        lam,eps,pfirst=fit_chain(ty,seqtrain); nu=1-lam-eps; pi=lam/(lam+eps)
        rb=stationary_rho(lam,eps,d,.5); rs=stationary_rho(lam,eps,d,pi)
        illr=delta*(inner-(m0+m1)/2)/R; llr=delta*(raw-(m0+m1)/2)/R
        grid=np.r_[np.arange(0,1,.05),.98]; selected=float(grid[np.argmax([roc_auc_score(ty,ewma(illr,seqtrain,r)) for r in grid])])
        selected_position=float(grid[np.argmax([auc_position(ty,ewma(illr,seqtrain,r),step[train]) for r in grid])])
        scores['tuned_ewma_position'][test]=ewma(llr,seqtest,selected_position)
        scores['per_step'][test]=raw
        for name,rho in [('ewma_0.5',.5),('theory_balanced',rb),('theory_stationary',rs),('tuned_ewma',selected)]: scores[name][test]=ewma(llr,seqtest,rho)
        lin,hmm,prior=finite_filters(raw,seqtest,lam,eps,pfirst,m0,m1,R)
        for name,values in [('finite_lmmse',lin),('hmm',hmm),('position_prior',prior)]: scores[name][test]=values
        mem,fixed=attribution_filters(raw,seqtest,lam,eps,pfirst,m0,m1,R,rs)
        scores['memoryless_prior'][test]=mem; scores['fixed_gain'][test]=fixed
        gain_grid=np.linspace(0,nu,21)
        gain_rho=float(gain_grid[np.argmax([roc_auc_score(ty,attribution_filters(inner,seqtrain,lam,eps,pfirst,m0,m1,R,r)[1]) for r in gain_grid])])
        scores['tuned_fixed_gain'][test]=attribution_filters(raw,seqtest,lam,eps,pfirst,m0,m1,R,gain_rho)[1]
        residual=inner-np.where(ty,m1,m0); left=np.concatenate([a[:-1] for a in seqtrain]); right=np.concatenate([a[1:] for a in seqtrain])
        alpha_raw=float(np.dot(residual[left],residual[right])/np.dot(residual[left],residual[left])); alpha=float(np.clip(alpha_raw,0,1-1e-6))
        ra=colored_rho(lam,eps,d,.5,alpha); ras=colored_rho(lam,eps,d,pi,alpha)
        signed_b=signed_two_tap_coefficient(lam,eps,d,.5,alpha)
        scores['signed_ar1_two_tap'][test]=kernel_score(llr,seqtest,np.array([1.,signed_b]))
        scores['ar1_balanced'][test]=ewma(llr,seqtest,ra); scores['ar1_stationary'][test]=ewma(llr,seqtest,ras)
        length=max(map(len,seqtest)); kb=causal_kernel(lam,eps,d,.5,length); ks=causal_kernel(lam,eps,d,pi,length)
        scores['kernel_balanced'][test]=kernel_score(llr,seqtest,kb); scores['kernel_stationary'][test]=kernel_score(llr,seqtest,ks)
        kcb,kcbi=colored_causal_kernel(lam,eps,d,.5,alpha,length,return_info=True); kcs,kcsi=colored_causal_kernel(lam,eps,d,pi,alpha,length,return_info=True)
        scores['colored_kernel_balanced'][test]=kernel_score(llr,seqtest,kcb); scores['colored_kernel_stationary'][test]=kernel_score(llr,seqtest,kcs)
        drift_grid=np.array([0,.1,.25,.5,1,2,4])*np.sqrt(2*d)
        drift=float(drift_grid[np.argmax([roc_auc_score(ty,cusum_score(illr,seqtrain,k)) for k in drift_grid])])
        scores['cusum'][test]=cusum_score(llr,seqtest,drift)
        # Meta-validation probe training is disjoint from meta-validation groups.
        # Its meta-training features are themselves two-fold group cross-fitted.
        candidate_scores={key:[] for key in [(L,C,pos) for L in [1,2,4,8] for C in [.01,.1,1,10] for pos in [False,True]]}
        calibration_candidates={(r,C):[] for r in grid for C in [.01,.1,1,10]}
        for innerfold,vg in enumerate(inner_groups):
            valid=np.isin(tg,vg); subtrain=train[~valid]; suby=ty[~valid]; subg=tg[~valid]
            nestedcache=outdir/f'meta_{args.name}_fold{fold}_inner{innerfold}.npz'
            if args.raw_input: nested=X[subtrain,0].copy()
            elif nestedcache.exists():
                cached=np.load(nestedcache); assert np.array_equal(cached['indices'],subtrain); nested=cached['raw']
            else:
                nested=np.empty(len(subtrain))
                parts=np.array_split(np.random.default_rng(SEED+1000+fold*10+innerfold).permutation(np.unique(subg)),2)
                for part in parts:
                    mask=np.isin(subg,part); fitted=probe().fit(X[subtrain[~mask]],suby[~mask]); nested[mask]=fitted.decision_function(X[subtrain[mask]])
                np.savez_compressed(nestedcache,indices=subtrain,raw=nested)
            assert not set(subg).intersection(vg) and not set(subg).intersection(test_groups)
            subpaths=paths(subg,step[subtrain]); validpaths=paths(tg[valid],step[train[valid]])
            for r in grid:
                # Raw-score centering for memory is estimated in meta-training only.
                center=float(nested.mean())
                trainmemory=ewma(nested-center,subpaths,r); valmemory=ewma(inner[valid]-center,validpaths,r)
                traindesign=lag_design(trainmemory,subpaths,1,True); valdesign=lag_design(valmemory,validpaths,1,True)
                for C in [.01,.1,1,10]:
                    fitted=aggregator(C).fit(traindesign,suby)
                    calibration_candidates[r,C].append(float(roc_auc_score(ty[valid],fitted.decision_function(valdesign))))
            for L in [1,2,4,8]:
              for pos in [False,True]:
                design=lag_design(nested,subpaths,L,pos); valdesign=lag_design(inner[valid],validpaths,L,pos)
                for C in [.01,.1,1,10]:
                    fitted=aggregator(C).fit(design,suby); val=fitted.decision_function(valdesign)
                    candidate_scores[L,C,pos].append(float(roc_auc_score(ty[valid],val)))
        chosen={}
        for name,pos,onlyone in [('lag_logistic',False,False),('lag_logistic_position',True,False),('per_step_position',True,True)]:
            candidates=[key for key in candidate_scores if key[2]==pos and (not onlyone or key[0]==1)]
            key=max(candidates,key=lambda k:np.mean(candidate_scores[k])); L,C,_=key
            fitted=aggregator(C).fit(lag_design(inner,seqtrain,L,pos),ty)
            scores[name][test]=fitted.decision_function(lag_design(raw,seqtest,L,pos))
            chosen[name]={'L':L,'C':C,'meta_validation_auc':float(np.mean(candidate_scores[key])),'standardizer_mean':fitted[0].mean_.tolist(),'standardizer_scale':fitted[0].scale_.tolist(),'coefficients':fitted[1].coef_[0].tolist(),'intercept':float(fitted[1].intercept_[0])}
        calrho,calC=max(calibration_candidates,key=lambda k:np.mean(calibration_candidates[k]))
        calcenter=float(inner.mean())
        calfit=aggregator(calC).fit(lag_design(ewma(inner-calcenter,seqtrain,calrho),seqtrain,1,True),ty)
        scores['ewma_position_logistic'][test]=calfit.decision_function(lag_design(ewma(raw-calcenter,seqtest,calrho),seqtest,1,True))
        chosen['ewma_position_logistic']={'rho':float(calrho),'C':calC,'center':calcenter,'meta_validation_auc':float(np.mean(calibration_candidates[calrho,calC])),'standardizer_mean':calfit[0].mean_.tolist(),'standardizer_scale':calfit[0].scale_.tolist(),'coefficients':calfit[1].coef_[0].tolist(),'intercept':float(calfit[1].intercept_[0])}
        fold_id[test]=fold
        stats.append({'fold':fold,'lambda':lam,'epsilon':eps,'p_first':pfirst,'nu':nu,'D_eff':d,'m0':m0,'m1':m1,'R':R,'variance_ratio':v1/v0,'alpha_ols_raw':alpha_raw,'alpha_ols_clipped':alpha,'residual_lag1_correlation':float(np.corrcoef(residual[left],residual[right])[0,1]),'rho_balanced':rb,'rho_stationary':rs,'rho_tuned':selected,'rho_tuned_position':selected_position,'rho_tuned_fixed_gain':gain_rho,'rho_ar1_balanced':ra,'rho_ar1_stationary':ras,'kernel_balanced':kb.tolist(),'kernel_stationary':ks.tolist(),'colored_kernel_balanced':kcb.tolist(),'colored_kernel_stationary':kcs.tolist(),'colored_kernel_convergence':{'balanced':kcbi,'stationary':kcsi},'cusum_drift':drift,'signed_two_tap_b':signed_b,'aggregators':chosen,'auc':{n:float(roc_auc_score(y[test],scores[n][test])) for n in names},'position_auc':{n:auc_position(y[test],scores[n][test],step[test]) for n in names},'seconds':time.time()-foldstart})
        (outdir/f'parameters_{args.name}.json').write_text(json.dumps(stats,indent=2)+'\n')
        print(args.name,'fold',fold,'seconds',round(time.time()-foldstart,1),flush=True)
    np.savez_compressed(outdir/f'predictions_{args.name}.npz',y=y,group=g,step_idx=step,fold_id=fold_id,**scores)
    summary,boots,band=uncertainty(y,g,step,fold_id,scores,folds,args.bootstrap)
    if args.raw_input: differences=None
    else:
        original=np.load(ROOT/f'results/probes/predictions_{args.name}.npz')
        differences={n:float(np.max(np.abs(scores[n]-original[n]))) for n in ORIGINAL}
    for f in stats:
        ids=fold_id==f['fold']; yy=y[ids]; tt=step[ids]
        total=float(yy.sum()*(len(yy)-yy.sum()))
        same=sum(float(yy[tt==t].sum()*((tt==t).sum()-yy[tt==t].sum())) for t in np.unique(tt))
        omega=same/total; f['same_position_pair_fraction']=omega
        f['cross_position_auc']={n:float((f['auc'][n]-omega*f['position_auc'][n])/(1-omega)) for n in names}
    result={'method_names':names,'method_protocol':{'tuned_ewma_position':'Same 21-value rho grid as tuned_ewma, selected by train OOF within-position AUROC','tuned_fixed_gain':'Finite-start fixed-gain recursion; rho selected from 21 equally spaced points in [0,nu] by train OOF pooled AUROC','ewma_position_logistic':'Joint rho grid {0,.05,...,.95,.98} and C {.01,.1,1,10}; same strictly nested meta-validation as lag aggregator. One EWMA of raw scores centered by meta-training raw-score mean plus same 18 position features. Final mean uses outer-train OOF scores.','signed_ar1_two_tap':'llr_t+b*llr_(t-1), zero start; b=2(nu-alpha)/(c_w D+2(1-alpha nu)), w=.5; train fitted alpha identical to AR1 baseline','kernel_centering':'Theorem2 optimal coefficient direction applied to uncentered Gaussian working LLR, exactly as existing EWMA. Pre-trace LLRs set to zero; no position-dependent stationary centering. This makes stationary kernel equal stationary exponential for every trace.','residual_alpha':'No-intercept OLS of adjacent class-mean-centered train OOF residuals, only same-problem pairs. Clip to [0,1-1e-6]; diagnostic correlation and unclipped slope retained. Single slope is a working AR1 fit, not proof residual assumptions hold.'},'model':args.name,'fixed_raw_input':str(args.raw_input) if args.raw_input else None,'n_problems':len(np.unique(g)),'n_steps':len(y),'outer_seed':SEED,'bootstrap':args.bootstrap,'seconds':time.time()-start,'probe_score_max_absolute_difference':differences,'summary':summary,'folds':stats,'simultaneous_bands':band,'metric_definition':'Unweighted mean over five outer folds. Pooled AUROC compares all steps within a fold; within-position AUROC combines positions weighted by n_positive*n_negative. Bootstrap resamples whole problems within fixed outer folds; paired resamples across methods and metrics. Models are not refitted in bootstrap.','protocol':'Probe StandardScaler + logistic C=.01, 5 outer problem folds, 3 inner problem folds. Train OOF raw scores fit all working-model parameters. AR1 OLS residual slope clipped to [0,1-1e-6]. Infinite stationary kernels truncated only by available history and applied to same LLR zero-start stream as EWMA. Lag logistic grid L={1,2,4,8}, C={.01,.1,1,10}; 3 grouped meta-validation folds, each meta-training raw score cross-fitted in 2 further grouped folds; choose mean meta-validation pooled AUROC. Final aggregators fit outer-train 3-fold OOF raw scores. Position features: indicators t=0..14 and t>=15, t and log(1+t). CUSUM drift grid {0,.1,.25,.5,1,2,4} times sqrt(2D), tuned on outer-train OOF pooled AUROC; continuous CUSUM score evaluates current-state discrimination, not detection delay/optimal stopping.'}
    (outdir/f'evaluation_{args.name}.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(outdir/f'bootstrap_{args.name}.npz',values=boots,names=np.array(names),metrics=np.array(['auc','position_auc']))
    print(json.dumps({n:{k:v for k,v in summary[n].items() if k in ['auc','position_auc']} for n in names},indent=2),flush=True)

if __name__=='__main__': main()
