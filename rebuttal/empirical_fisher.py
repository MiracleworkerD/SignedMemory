'''eSiP Q2: regularized Fisher rule from training means and covariances over a short lag window.
Same folds, training out-of-fold scores, eligibility and paired problem bootstrap as the matched-SNR study.'''
import sys,json,time
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts'))
import evaluate_snr_bridge as E
from evaluate_probes import paths,ewma
SET=E.SETTINGS; LAGS=[1,2,3,4]; GAMMAS=[0.,.1,.3,.6,1.]

def windows(x,seqs,L):
    'X[i,j] = score j lags back (nan if unavailable).'
    W=np.full((len(x),L+1),np.nan)
    for ids in seqs:
        for t,i in enumerate(ids):
            for j in range(min(t,L)+1): W[i,j]=x[ids[t-j]]
    return W

def fit(W,y,step,eligible,L,gamma):
    'Position-matched moments: per position, class means and balanced within-class covariance; pair-count weights.'
    dirs={}
    for l in range(1,L+1):
        mu=np.zeros(l+1);S=np.zeros((l+1,l+1));wt=0.
        for t in eligible:
            if t<l: continue
            sel=step==t;X=W[sel][:,:l+1];yy=y[sel];n1=yy.sum();n0=len(yy)-n1
            w=n1*n0;mu+=w*(X[yy==1].mean(0)-X[yy==0].mean(0));S+=w*(np.cov(X[yy==1].T)+np.cov(X[yy==0].T))/2;wt+=w
        if wt==0: dirs[l]=None;continue
        mu/=wt;S/=wt;S=(1-gamma)*S+gamma*np.diag(np.diag(S))
        a=np.linalg.solve(S,mu);dirs[l]=a/a[0]
    return dirs

def apply(W,step,dirs,L):
    out=W[:,0].copy()
    for i in range(len(out)):
        l=min(step[i],L)
        while l>0 and dirs.get(l) is None: l-=1
        if l>0: out[i]=W[i,:l+1]@dirs[l]
    return out

def run(name,B):
    t0=time.time();orig=json.loads((E.SOURCE/f'evaluation_{name}.json').read_text());pred=np.load(E.SOURCE/f'predictions_{name}.npz')
    y,g,step,fold_id=[pred[k] for k in ['y','group','step_idx','fold_id']]
    names=['per_step','kernel_balanced','colored_kernel_balanced','ewma_tuned_position_snr','empirical_fisher']
    scores={n:np.empty(len(y)) for n in names};scores['per_step'][:]=pred['per_step'];scores['kernel_balanced'][:]=pred['kernel_balanced'];scores['colored_kernel_balanced'][:]=pred['colored_kernel_balanced']
    folds=[];elig=[]
    for f in orig['folds']:
        fold=f['fold'];c=np.load(E.SOURCE/f'raw_{name}_fold{fold}.npz');tr,te=c['train_indices'],c['test_indices']
        ty,tg,ts=c['train_y'],c['train_group'],c['train_step_idx'];eligible=E.eligible_positions(ty,ts);elig.append(eligible)
        delta=f['m1']-f['m0'];llr=delta*(c['test_raw']-(f['m0']+f['m1'])/2)/f['R'];illr=delta*(c['inner_raw']-(f['m0']+f['m1'])/2)/f['R']
        sq_tr=paths(tg,ts);sq_te=paths(g[te],step[te])
        # EWMA tuned on training within-position SNR (as in the paper)
        vals=[E.position_snr(ty,ewma(illr,sq_tr,r),ts,eligible) for r in E.RHO_GRID];rho=float(E.RHO_GRID[int(np.nanargmax(vals))])
        scores['ewma_tuned_position_snr'][te]=ewma(llr,sq_te,rho)
        # empirical Fisher: select (L, gamma) on training within-position SNR
        Wtr={L:windows(illr,sq_tr,L) for L in LAGS};best=None
        for L in LAGS:
            for gm in GAMMAS:
                d=fit(Wtr[L],ty,ts,eligible,L,gm);v=E.position_snr(ty,apply(Wtr[L],ts,d,L),ts,eligible)
                if best is None or v>best[0]: best=(v,L,gm,d)
        _,L,gm,d=best;Wte=windows(llr,sq_te,L);scores['empirical_fisher'][te]=apply(Wte,step[te],d,L)
        folds.append({'fold':fold,'rho':rho,'L':L,'gamma':gm,'kernels':{int(k):(v.tolist() if v is not None else None) for k,v in d.items()},
                      'metrics':{n:{k:v for k,v in E.metrics(y[te],scores[n][te],step[te],eligible).items() if k!='position_snr_by_position'} for n in names}})
    point={n:{m:float(np.mean([f['metrics'][n][m] for f in folds])) for m in ['pooled_snr','position_snr','pooled_auc','supported_position_auc']} for n in names}
    boots,bn=E.bootstrap_metrics(y,g,step,fold_id,scores,elig,B)
    return dict(setting=name,folds=folds,point=point,boot_names=bn),boots

if __name__=='__main__':
    B=int(sys.argv[1]) if len(sys.argv)>1 else 10000
    res=[];allb=[]
    for s in SET:
        r,b=run(s,B);res.append(r);allb.append(b);print(s,json.dumps({n:round(v['position_snr'],4) for n,v in r['point'].items()}),[ (f['L'],f['gamma'],f['rho']) for f in r['folds']],flush=True)
    # contrasts: empirical Fisher minus each reference, within-position SNR and pooled SNR; max-t over 2x3 per setting, Bonferroni over 6 settings
    out=[]
    for r,b in zip(res,allb):
        bn=r['boot_names'];j=bn.index('empirical_fisher');cp=[];cb=[];lab=[]
        for ref in ['per_step','colored_kernel_balanced','ewma_tuned_position_snr']:
            k=bn.index(ref)
            for m,metric in enumerate(['pooled_snr','position_snr']):
                cp.append(r['point']['empirical_fisher'][metric]-r['point'][ref][metric]);cb.append(b[:,m,j]-b[:,m,k]);lab.append((ref,metric))
        cb=np.stack(cb,1);ok=np.isfinite(cb).all(1);cb=cb[ok];cp=np.array(cp);sd=cb.std(0,ddof=1)
        crit=float(np.quantile(np.max(np.abs((cb-cp)/sd),1),1-.05/6))
        for i,(ref,metric) in enumerate(lab):
            out.append(dict(setting=r['setting'],reference=ref,metric=metric,difference=float(cp[i]),ci95=np.quantile(cb[:,i],[.025,.975]).tolist(),simultaneous=[float(cp[i]-crit*sd[i]),float(cp[i]+crit*sd[i])],draws=int(ok.sum())))
            print(f"{r['setting']:16s} EF-{ref:24s} {metric:12s} {cp[i]:+.4f} sim[{cp[i]-crit*sd[i]:+.4f},{cp[i]+crit*sd[i]:+.4f}]")
    Path(__file__).with_suffix('.json').write_text(json.dumps({'results':res,'contrasts':out,'bootstrap':B},indent=1))
