'Matched-SNR bridge and held-out observation-model diagnostics from frozen caches.'
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import argparse,importlib.util,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate_probes import ROOT,SEED,paths,ewma,auc_position

SOURCE=ROOT/'results/auroc'
OUT=ROOT/'results/snr'
SETTINGS=['general7b','math1p5b','gsm_general7b','gsm_math1p5b','prefix_prm_math','prefix_prm_gsm']
RHO_GRID=np.r_[np.arange(0,1,.05),.98]
MIN_TRAIN_CLASS=80
METRICS=['pooled_snr','position_snr']
CONTRASTS=[('colored_minus_per_step','colored_kernel_balanced','per_step'),
 ('colored_minus_white','colored_kernel_balanced','kernel_balanced'),
 ('colored_minus_snr_tuned','colored_kernel_balanced','matched_snr_tuned'),
 ('finite_minus_colored','finite_colored_fisher','colored_kernel_balanced'),
 ('finite_minus_snr_tuned','finite_colored_fisher','matched_snr_tuned')]

def signed_snr(y,s):
    """Signed balanced SNR with ddof=1 class variances; no held-out sign reversal."""
    a=s[y==1]; b=s[y==0]
    if min(len(a),len(b))<2: return np.nan
    a_constant=np.ptp(a)==0; b_constant=np.ptp(b)==0
    ma=float(a[0]) if a_constant else float(a.mean())
    mb=float(b[0]) if b_constant else float(b.mean())
    va=0. if a_constant else float(a.var(ddof=1))
    vb=0. if b_constant else float(b.var(ddof=1))
    gap=ma-mb; variance=(va+vb)/2
    if variance==0: return 0. if gap==0 else np.nan
    return gap/np.sqrt(variance)

def eligible_positions(y,step):
    return np.array([t for t in np.unique(step) if all(np.sum((step==t)&(y==c))>=MIN_TRAIN_CLASS for c in [0,1])],dtype=int)

def position_snr(y,s,step,eligible):
    numer=denom=0.
    for t in eligible:
        sel=step==t; n1=int(y[sel].sum()); n0=int(sel.sum()-n1)
        if n1*n0==0: continue
        value=signed_snr(y[sel],s[sel])
        if not np.isfinite(value): return np.nan
        numer+=n1*n0*value; denom+=n1*n0
    return numer/denom if denom else np.nan

def metrics(y,s,step,eligible):
    sel=np.isin(step,eligible)
    return {'pooled_snr':float(signed_snr(y,s)), 'position_snr':float(position_snr(y,s,step,eligible)),
      'pooled_auc':float(roc_auc_score(y,s)),
      'supported_position_auc':auc_position(y[sel],s[sel],step[sel]),
      'all_position_auc':auc_position(y,s,step),
      'position_snr_by_position':[{ 'position':int(t+1),'n0':int(np.sum((step==t)&(y==0))), 'n1':int(np.sum((step==t)&(y==1))), 'snr':float(signed_snr(y[step==t],s[step==t]))} for t in eligible]}

def moments_bootstrap(y,s,g,multiplicity):
    """Whole-problem weighted SNR from sufficient statistics, all score columns.

    multiplicity has columns for original group IDs. All score columns are
    shifted by one common per-column constant for numerical stability only.
    """
    s=np.asarray(s); s=s[:,None] if s.ndim==1 else s
    centered=s-s.mean(axis=0,keepdims=True)
    means=[]; variances=[]; counts=[]
    for c in [0,1]:
        ids=np.flatnonzero(y==c); gg=g[ids]; N=multiplicity.shape[1]
        count=np.bincount(gg,minlength=N); sums=np.zeros((N,s.shape[1])); squares=np.zeros_like(sums)
        np.add.at(sums,gg,centered[ids]); np.add.at(squares,gg,centered[ids]**2)
        weights=multiplicity[:,np.unique(g)].astype(float,copy=False); present=np.unique(g)
        n=weights@count[present]; first=weights@sums[present]; second=weights@squares[present]
        with np.errstate(invalid='ignore',divide='ignore'):
            means.append(first/n[:,None]); variances.append(np.maximum(0.,(second-first**2/n[:,None])/(n[:,None]-1)))
        counts.append(n)
    gap=means[1]-means[0]; variance=(variances[0]+variances[1])/2
    with np.errstate(invalid='ignore',divide='ignore'): result=gap/np.sqrt(variance)
    result[(variance==0)&(gap==0)]=0.
    # Exactly constant observed score columns have SNR=0 under any resampling.
    constant=np.ptp(s,axis=0)==0; result[:,constant]=0.
    invalid=(counts[0]<2)|(counts[1]<2); result[invalid]=np.nan
    result[~np.isfinite(result)]=np.nan
    return result,counts[0]*counts[1]

def bootstrap_metrics(y,g,step,fold_id,scores,eligibility,B):
    names=list(scores); matrix=np.column_stack([scores[n] for n in names]); unique=np.unique(g)
    folds=np.array_split(np.random.default_rng(SEED).permutation(unique),5)
    rng=np.random.default_rng(SEED+99); mult=np.zeros((B,int(g.max())+1),dtype=np.int16)
    for b in range(B):
        for groups in folds: mult[b]+=np.bincount(rng.choice(groups,len(groups),replace=True),minlength=mult.shape[1]).astype(np.int16)
    values=np.zeros((B,2,len(names)))
    for f in range(5):
        ids=fold_id==f; local_g=g[ids]; local_y=y[ids]; local_s=matrix[ids]; local_step=step[ids]
        values[:,0]+=moments_bootstrap(local_y,local_s,local_g,mult)[0]/5
        numerator=np.zeros((B,len(names))); denominator=np.zeros(B)
        for t in eligibility[f]:
            sel=local_step==t; v,w=moments_bootstrap(local_y[sel],local_s[sel],local_g[sel],mult)
            numerator+=np.where(w[:,None]>0,v*w[:,None],0.); denominator+=w
        values[:,1]+=(numerator/denominator[:,None])/5
    return values,names

def summary_and_contrasts(foldstats,boots,names):
    point=np.array([[np.mean([f['metrics'][n][m] for f in foldstats]) for n in names] for m in METRICS])
    summary={}
    for j,n in enumerate(names):
        summary[n]={}
        for m,metric in enumerate(METRICS):
            valid=np.isfinite(boots[:,m,j]); summary[n][metric]={'estimate':float(point[m,j]),'ci95':np.quantile(boots[valid,m,j],[.025,.975]).tolist() if valid.any() else None,'undefined_bootstrap_replicates':int((~valid).sum())}
        for m in ['pooled_auc','supported_position_auc','all_position_auc']:summary[n][m]=float(np.mean([f['metrics'][n][m] for f in foldstats]))
    contrast_points=[]; contrast_boot=[]; labels=[]
    for label,left,right in CONTRASTS:
        if left not in names: continue
        for m,metric in enumerate(METRICS):
            ref=('ewma_tuned_pooled_snr' if m==0 else 'ewma_tuned_position_snr') if right=='matched_snr_tuned' else right
            j,k=names.index(left),names.index(ref); contrast_points.append(point[m,j]-point[m,k]);contrast_boot.append(boots[:,m,j]-boots[:,m,k]);labels.append((label,metric,left,ref))
    cb=np.stack(contrast_boot,axis=1); cp=np.array(contrast_points)
    complete=np.isfinite(cb).all(axis=1);excluded=np.flatnonzero(~complete);cb=cb[complete]
    if len(cb)<2:raise ValueError('Insufficient jointly defined primary bootstrap replicates')
    sd=cb.std(axis=0,ddof=1); nonzero=sd>1e-12
    max_t=np.max(np.abs((cb-cp)[:,nonzero]/sd[nonzero]),axis=1);critical=float(np.quantile(max_t,1-.05/6))
    contrasts=[]
    for i,(label,metric,left,right) in enumerate(labels):
        contrasts.append({'contrast':label,'metric':metric,'left':left,'right':right,'difference':float(cp[i]),'ci95':np.quantile(cb[:,i],[.025,.975]).tolist(),'simultaneous_six_setting95':[float(cp[i]-critical*sd[i]),float(cp[i]+critical*sd[i])]})
    return summary,contrasts,{'critical':critical,'effective_bootstrap_draws':len(cb),'undefined_bootstrap_draw_indices':excluded.tolist(),'undefined_policy':'Exclude an undefined draw jointly across the entire primary family; retain original bootstrap values and counts for audit. No variance floor.','family_complete':len(labels)==10,'family':'Five fixed contrasts x two SNR metrics x six settings; max-t within each setting, Bonferroni across six settings. AUROC results descriptive and outside the AUROC uncertainty family.','actual_contrasts_per_setting':len(labels),'conditional_on':'Fixed observed problems, fitted models and training-selected hyperparameters; no refits in bootstrap.'}

def undefined_support_records(y,g,step,fold_id,eligibility,indices):
    if not indices:return []
    folds=np.array_split(np.random.default_rng(SEED).permutation(np.unique(g)),5)
    rng=np.random.default_rng(SEED+99); wanted=set(indices);records=[]
    for b in range(max(indices)+1):
        draws=[rng.choice(groups,len(groups),replace=True) for groups in folds]
        if b not in wanted:continue
        mult=np.bincount(np.concatenate(draws),minlength=int(g.max())+1)
        for f in range(5):
            for t in eligibility[f]:
                counts=[int(mult[g[(fold_id==f)&(step==t)&(y==c)]].sum()) for c in [0,1]]
                if min(counts)<2:records.append({'draw_index_zero_based':int(b),'outer_fold_zero_based':f,'position_one_based':int(t+1),'resampled_clean_count':counts[0],'resampled_error_count':counts[1],'reason':'Unbiased sample variance undefined with fewer than two resampled observations in a class.'})
    return records

def observation_diagnostics(raw,y,g,step,params):
    seq=paths(g,step); m0,m1,R=params['m0'],params['m1'],params['R']; delta=m1-m0; alpha=params['alpha_ols_clipped']; nu=params['nu']
    residual=raw-np.where(y,m1,m0); lags=[]
    for lag in range(6):
        left=np.concatenate([ids if lag==0 else ids[:-lag] for ids in seq if len(ids)>lag]);right=np.concatenate([ids if lag==0 else ids[lag:] for ids in seq if len(ids)>lag])
        a,b=residual[left],residual[right]; cov=float(np.mean((a-a.mean())*(b-b.mean())));cor=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and a.std()>0 and b.std()>0 else None
        n0=int(np.sum(y[right]==0));n1=int(np.sum(y[right]==1));gap=float(raw[left][y[right]==1].mean()-raw[left][y[right]==0].mean()) if n0 and n1 else None
        gap0=float(raw[right][y[right]==1].mean()-raw[right][y[right]==0].mean()) if n0 and n1 else None
        lags.append({'lag':lag,'n_pairs':len(left),'n_anchor_clean':n0,'n_anchor_error':n1,'mean_gap_minimum_class_10_supported':min(n0,n1)>=10,'residual_covariance':cov,'covariance_over_train_balanced_variance':cov/R,'residual_correlation':cor,'ar1_covariance_prediction':R*alpha**lag,'ar1_correlation_prediction':alpha**lag,'conditional_lag_raw_mean_gap':gap,'gap_over_train_current_gap':gap/delta if gap is not None else None,'gap_over_same_anchor_current_gap':gap/gap0 if gap0 is not None and gap0!=0 else None,'stationary_gap_prediction':delta*nu**lag,'stationary_gap_ratio_prediction':nu**lag})
    by_position=[]
    for t in np.unique(step):
      for c in [0,1]:
        sel=(step==t)&(y==c); n=int(sel.sum())
        if not n:continue
        mean=float(residual[sel].mean());classmean=float(residual[y==c].mean())
        by_position.append({'position':int(t+1),'state':c,'n_steps':n,'n_problems':len(np.unique(g[sel])),'mean_residual':mean,'mean_residual_over_train_sd':mean/np.sqrt(R),'mean_excess_over_same_class':mean-classmean,'variance_over_train_balanced_variance':float(residual[sel].var(ddof=1)/R) if n>1 else None})
    left=np.concatenate([ids[:-1] for ids in seq]);right=np.concatenate([ids[1:] for ids in seq]);transitions=[]
    for previous in [0,1]:
      for current in [0,1]:
        sel=(y[left]==previous)&(y[right]==current);ids=right[sel];prev=left[sel];n=len(ids)
        transitions.append({'previous':previous,'current':current,'n_pairs':n,'n_problems':len(np.unique(g[ids])),'mean_current_residual':float(residual[ids].mean()) if n else None,'mean_previous_residual':float(residual[prev].mean()) if n else None,'mean_current_residual_over_train_sd':float(residual[ids].mean()/np.sqrt(R)) if n else None,'mean_current_excess_over_same_class':float(residual[ids].mean()-residual[y==current].mean()) if n else None})
    return {'lags':lags,'by_position_and_state':by_position,'by_observed_transition':transitions,'class_residual_summary':[{'state':c,'n':int((y==c).sum()),'mean':float(residual[y==c].mean()),'variance':float(residual[y==c].var(ddof=1))} for c in [0,1]]}

def finite_extension(raw,seqs,params,module):
    """Reserved adapter: module.score(raw, seqs, fitted_parameters) -> 1-D scores."""
    if module is None:return None
    if hasattr(module,'score'):
        output=np.asarray(module.score(raw,seqs,params),dtype=float)
    else:
        delta=params['m1']-params['m0'];D=params['D_eff'];alpha=params['alpha_ols_clipped']
        llr=delta*(raw-(params['m0']+params['m1'])/2)/params['R'];output=np.empty_like(raw)
        kernels=[]
        for t in range(max(map(len,seqs))):
            a=module.fisher_linear(params['p_first'],params['lambda'],params['epsilon'],.5,t,alpha,D)
            m=module.moments(params['p_first'],params['lambda'],params['epsilon'],.5,t)
            kappa=a/a[0];center=D*((2*m['p'][::-1]-1)+m['g']*(1-2*m['p'][-1]))
            kernels.append((kappa,center))
        for ids in seqs:
            for t,i in enumerate(ids):
                kappa,center=kernels[t];output[i]=np.dot(kappa,llr[ids[:t+1]][::-1]-center)
    if output.shape!=raw.shape or not np.isfinite(output).all():raise ValueError('Invalid finite-colored output')
    return output

def working_model_position_predictions(params,selected,y,step,eligible,module):
    """Exact supported-position SNR predictions for the same finite coefficients.

    Both stationary and fitted finite initial laws retain colored AR1 covariance.
    Empirical pair counts only weight the metric; parameters remain train fitted.
    """
    if module is None or not hasattr(module,'moments'): return {}
    D=params['D_eff'];alpha=params['alpha_ols_clipped'];nu=params['nu'];lam=params['lambda'];eps=params['epsilon'];pi=lam/(lam+eps)
    names=['per_step','kernel_balanced','colored_kernel_balanced','finite_colored_fisher','ewma_tuned_pooled_snr','ewma_tuned_position_snr'];out={n:[] for n in names}
    for t_ in eligible:
        t=int(t_);j=np.arange(t+1);g=nu**j;p1=pi+(1-pi)*g;p0=pi-pi*g;U=2*(p1*(1-p1)+p0*(1-p0));U[0]=0
        distance=np.abs(j[:,None]-j);K=nu**distance*U[np.minimum(j[:,None],j)];noise=(2/D)*alpha**distance
        finite=module.moments(params['p_first'],lam,eps,.5,t);Nfinite=finite['K']+noise;Nstationary=K+noise
        a=module.fisher_linear(params['p_first'],lam,eps,.5,t,alpha,D);a/=a[0]
        kernels={'per_step':np.r_[1.,np.zeros(t)],'kernel_balanced':np.array(params['kernel_balanced'][:t+1]),'colored_kernel_balanced':np.array(params['colored_kernel_balanced'][:t+1]),'finite_colored_fisher':a,'ewma_tuned_pooled_snr':selected['pooled']['rho']**j,'ewma_tuned_position_snr':selected['position']['rho']**j}
        n1=int(np.sum((step==t)&(y==1)));n0=int(np.sum((step==t)&(y==0)))
        for name,k in kernels.items():
            out[name].append({'position':t+1,'pair_weight':n0*n1,'stationary_ar_model_snr':float(2*np.dot(g,k)/np.sqrt(k@Nstationary@k)),'finite_ar_model_snr':float(2*np.dot(finite['g'],k)/np.sqrt(k@Nfinite@k))})
    return {n:{'by_position':rows,'stationary_ar_model_snr':float(np.average([v['stationary_ar_model_snr'] for v in rows],weights=[v['pair_weight'] for v in rows])),'finite_ar_model_snr':float(np.average([v['finite_ar_model_snr'] for v in rows],weights=[v['pair_weight'] for v in rows]))} for n,rows in out.items()}

def evaluate(name,B,finite_module=None,skip_bootstrap=False):
    start=time.time(); original=json.loads((SOURCE/f'evaluation_{name}.json').read_text());pred=np.load(SOURCE/f'predictions_{name}.npz');y,g,step,fold_id=[pred[k] for k in ['y','group','step_idx','fold_id']]
    scores={n:pred[n].copy() for n in original['method_names']};scores['ewma_tuned_pooled_snr']=np.empty(len(y));scores['ewma_tuned_position_snr']=np.empty(len(y))
    if finite_module:scores['finite_colored_fisher']=np.empty(len(y))
    foldstats=[]; diagnostics=[];eligibility=[]
    for f in original['folds']:
        fold=f['fold'];cache=np.load(SOURCE/f'raw_{name}_fold{fold}.npz');train=cache['train_indices'];test=cache['test_indices'];inner=cache['inner_raw'];raw=cache['test_raw'];ty=cache['train_y'];tg=cache['train_group'];ts=cache['train_step_idx'];seqtrain=paths(tg,ts);seqtest=paths(g[test],step[test]);eligible=eligible_positions(ty,ts);eligibility.append(eligible)
        delta=f['m1']-f['m0'];llr=delta*(raw-(f['m0']+f['m1'])/2)/f['R'];illr=delta*(inner-(f['m0']+f['m1'])/2)/f['R'];grid_scores=[ewma(illr,seqtrain,r) for r in RHO_GRID]
        objectives={'pooled':[signed_snr(ty,s) for s in grid_scores],'position':[position_snr(ty,s,ts,eligible) for s in grid_scores]}; selected={}
        for metric,values in objectives.items():
            i=int(np.nanargmax(values));rho=float(RHO_GRID[i]);selected[metric]={'rho':rho,'training_objective':float(values[i]),'grid_objectives':list(map(float,values))};scores[f'ewma_tuned_{metric}_snr'][test]=ewma(llr,seqtest,rho)
        finite=finite_extension(raw,seqtest,f,finite_module)
        if finite is not None:scores['finite_colored_fisher'][test]=finite
        foldstats.append({'fold':fold,'model_position_snr':working_model_position_predictions(f,selected,y[test],step[test],eligible,finite_module),'eligible_positions':(eligible+1).tolist(),'selection':selected,'metrics':{n:metrics(y[test],s[test],step[test],eligible) for n,s in scores.items()},'parameters':{k:f[k] for k in ['lambda','epsilon','p_first','nu','D_eff','m0','m1','R','alpha_ols_clipped']}})
        diagnostics.append({'fold':fold,'training':observation_diagnostics(inner,ty,tg,ts,f),'heldout':observation_diagnostics(raw,y[test],g[test],step[test],f)})
    np.savez_compressed(OUT/f'predictions_{name}.npz',y=y,group=g,step_idx=step,fold_id=fold_id,**scores)
    (OUT/f'diagnostics_{name}.json').write_text(json.dumps({'setting':name,'description':'Training-fitted moments and alpha; training OOF and held-out observation diagnostics. Lag gaps condition the historical raw observation on the current label. Ratios use training current gap or same-anchor heldout current gap. Residual covariances use pair-specific means and population covariance normalization. These diagnostics are descriptive; sparse counts and no-recovery cells are explicit.','folds':diagnostics},indent=2)+'\n')
    result={'setting':name,'n_problems':len(np.unique(g)),'n_steps':len(y),'method_names':list(scores),'folds':foldstats,'eligibility':'Each outer-training class has at least 80 steps at the position. Fixed for all scores and all bootstrap draws; positions are one-based in outputs.','finite_extension':getattr(finite_module,'__file__',None),'finite_score_convention':'Class-balanced finite-start Fisher a=N^-1 g, kappa=a/a0. At t, subtract D*((2*p_(t-j)-1)+g_j*(1-2*p_t)) from each lagged LLR, then dot with kappa. Model conditional-class midpoint centering; no future labels, no posterior interpretation.','bootstrap':B}
    if finite_module:
        result['model_snr_predictions']={method:{key:float(np.mean([f['model_position_snr'][method][key] for f in foldstats])) for key in ['stationary_ar_model_snr','finite_ar_model_snr']} for method in foldstats[0]['model_position_snr']}
    if not skip_bootstrap:
        boots,names=bootstrap_metrics(y,g,step,fold_id,scores,eligibility,B);summary,contrasts,family=summary_and_contrasts(foldstats,boots,names);family['undefined_class_support_records']=undefined_support_records(y,g,step,fold_id,eligibility,family['undefined_bootstrap_draw_indices']);result.update(summary=summary,contrasts=contrasts,simultaneous_family=family)
        np.savez_compressed(OUT/f'bootstrap_{name}.npz',values=boots,names=np.array(names),metrics=np.array(METRICS))
    result['seconds']=time.time()-start;(OUT/f'evaluation_{name}.json').write_text(json.dumps(result,indent=2)+'\n');print(name,'bridge seconds',round(time.time()-start,2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',choices=SETTINGS);ap.add_argument('--bootstrap',type=int,default=20000);ap.add_argument('--finite-module',type=Path,default=ROOT/'scripts/finite_colored.py');ap.add_argument('--skip-bootstrap',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True)
    module=None
    if args.finite_module:
        spec=importlib.util.spec_from_file_location('finite_bridge_extension',args.finite_module);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    protocol={'snr':'Signed class-mean gap divided by sqrt(mean of two unbiased ddof=1 class variances); no test sign reversal.','position_snr':'Average per-position signed SNR weighted by eligible positive-negative pair counts. Training-only >=80/class position eligibility, fixed in bootstrap. Not SNR of pooled position residuals.','undefined':'Fewer than two observations per class -> undefined. Exactly constant non-discriminating scores ->0. Nonzero mean gap with zero class variance ->undefined, not capped; retained as missing and audited. Primary bootstrap is conditional on jointly defined statistics: remove any class-support-undefined draw across the full contrast family, never by contrast magnitude.','snr_tuning':'EWMA rho grid 0,.05,...,.95,.98, selected only on outer-training cross-fitted raw scores; distinct pooled and within-position SNR objectives.','uncertainty':str(args.bootstrap)+' paired problem resamples within fixed outer folds. Five prespecified contrasts x two SNR metrics x six settings, max-t within setting and Bonferroni across settings. AUROC uses a separate uncertainty family.','contrasts':CONTRASTS,'diagnostics':'Lags0..5 residual covariance/correlation vs fitted R*alpha^lag and alpha^lag; historical conditional observation mean gap vs train delta*nu^lag; train/test class-centered residual means by observed transitions and positions. Counts and class support retained. Descriptive diagnostics, not verification of path-conditional model.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    with threadpool_limits(limits=4):
        for name in [args.name] if args.name else SETTINGS:evaluate(name,args.bootstrap,module,args.skip_bootstrap)

if __name__=='__main__':main()
