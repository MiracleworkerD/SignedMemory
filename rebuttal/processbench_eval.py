'''Expert-labelled evaluation on ProcessBench (Zheng et al., 2025) with frozen process reward models.

Two targets from the same scores and the same expert labels:
  state  : z_t = 1 once an error has occurred (t >= first error).  This is the paper's target.
  onset  : steps up to the first error; y_t = 1 iff step t is the first error.  This is ProcessBench's task.
The theory predicts smoothing for the persistent state target and cancellation for the onset target,
whose state has no persistence while the verifier's residuals do.  The sign is read from the
model-free covariance-column criterion (Proposition 1) on training moments.

Methods (all fitted on the four training folds of five problem folds):
  current        x_t
  ewma           nonnegative exponential memory, rho tuned on training within-position SNR
  fisher_nonneg  best nonnegative kernel under the same position-matched moments (NNLS)
  fisher_signed  regularized Fisher rule a = N^{-1} g from position-matched moments, 1-4 lags
Metrics: within-position balanced SNR and AUROC; for onset, ProcessBench F1 with a training-tuned threshold.
Uncertainty: paired problem bootstrap (fixed fitted scores), max-t simultaneous within each setting.
'''
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent
SEED=20261111;RHO=np.r_[np.arange(0,1,.05),.98];LAGS=[1,2,3,4];GAMMAS=[0.,.1,.3,.6,1.];MIN_CLASS=40

def paths(g,t): return [np.flatnonzero(g==k)[np.argsort(t[g==k])] for k in np.unique(g)]
def ewma(x,seqs,rho):
    out=np.empty(len(x))
    for ids in seqs:
        h=0.
        for i in ids: h=rho*h+x[i];out[i]=h
    return out
def snr(y,s):
    a,b=s[y==1],s[y==0]
    if min(len(a),len(b))<2: return np.nan
    v=(a.var(ddof=1)+b.var(ddof=1))/2
    return (a.mean()-b.mean())/np.sqrt(v) if v>0 else 0.
def eligible(y,t): return np.array([k for k in np.unique(t) if min(np.sum((t==k)&(y==1)),np.sum((t==k)&(y==0)))>=MIN_CLASS],int)
def pos_metric(y,s,t,el,fn):
    num=den=0.
    for k in el:
        m=t==k;n1=y[m].sum();n0=m.sum()-n1
        if n1 and n0: num+=n1*n0*fn(y[m],s[m]);den+=n1*n0
    return num/den if den else np.nan
def windows(x,seqs,L):
    W=np.full((len(x),L+1),np.nan)
    for ids in seqs:
        for k,i in enumerate(ids):
            for j in range(min(k,L)+1): W[i,j]=x[ids[k-j]]
    return W
def moments(W,y,t,el,l):
    mu=np.zeros(l+1);S=np.zeros((l+1,l+1));wt=0.
    for k in el:
        if k<l: continue
        m=t==k;X=W[m][:,:l+1];yy=y[m];w=yy.sum()*(len(yy)-yy.sum())
        mu+=w*(X[yy==1].mean(0)-X[yy==0].mean(0));S+=w*(np.cov(X[yy==1].T)+np.cov(X[yy==0].T))/2;wt+=w
    return (mu/wt,S/wt) if wt else (None,None)
def fit(W,y,t,el,L,gamma,signed=True):
    d={}
    for l in range(1,L+1):
        mu,S=moments(W,y,t,el,l)
        if mu is None: d[l]=None;continue
        S=(1-gamma)*S+gamma*np.diag(np.diag(S))
        if signed: a=np.linalg.solve(S,mu)
        else:  # min a'Sa s.t. mu'a=1, a>=0 (NNLS with a heavily weighted equality row)
            C=np.linalg.cholesky(S);a,_=nnls(np.vstack([C.T,1e4*mu]),np.r_[np.zeros(l+1),1e4])
        d[l]=a/a[0] if a[0]>0 else a
    return d
def apply(W,t,d,L):
    out=W[:,0].copy()
    for i in range(len(out)):
        l=min(t[i],L)
        while l>0 and d.get(l) is None: l-=1
        if l>0: out[i]=W[i,:l+1]@d[l]
    return out
def column_criterion(W,y,t,el,L):
    'Position-matched first-column diagnostic: sign of g_j - r_j (Prop. 1); positive favours adding history.'
    mu,S=moments(W,y,t,el,L)
    if mu is None: return None
    g=mu/mu[0];r=S[0]/S[0,0]
    return {'g':g[1:].tolist(),'r':r[1:].tolist(),'g_minus_r':(g[1:]-r[1:]).tolist()}

def pb_f1(first_error,group,t,s,thr):
    'ProcessBench F1: predicted first error = first step with score > thr (or none).'
    accE=[];accC=[]
    for ids in paths(group,t):
        fe=first_error[ids[0]];hit=np.flatnonzero(s[ids]>thr);pred=t[ids[hit[0]]] if len(hit) else -1
        (accE if fe>=0 else accC).append(pred==fe)
    a,b=np.mean(accE),np.mean(accC);return 2*a*b/(a+b) if a+b>0 else 0.,a,b
def standardize(s,t,ref_s,ref_t,ref_clean):
    'Per-position z-score using training clean steps (positions >= 8 pooled), so one threshold fits all positions.'
    out=np.empty(len(s))
    for k in np.unique(t):
        kk=min(k,8);m=ref_clean&(np.minimum(ref_t,8)==kk)
        if m.sum()<10: m=ref_clean
        out[t==k]=(s[t==k]-ref_s[m].mean())/ref_s[m].std()
    return out

def evaluate(x,group,step,first_error,target,B=2000):
    'x oriented so that higher means error.'
    if target=='state': keep=np.ones(len(x),bool);y=((first_error>=0)&(step>=first_error)).astype(int)
    else: keep=(first_error<0)|(step<=first_error);y=((first_error>=0)&(step==first_error)).astype(int)
    x,group,step,first_error,y=x[keep],group[keep],step[keep],first_error[keep],y[keep]
    ug=np.unique(group);rng=np.random.default_rng(SEED);folds=np.array_split(rng.permutation(ug),5)
    fold=np.empty(len(x),int)
    for f,gs in enumerate(folds): fold[np.isin(group,gs)]=f
    names=['current','ewma','fisher_nonneg','fisher_signed'];S={n:np.empty(len(x)) for n in names};info=[];els=[]
    Z={n:np.empty(len(x)) for n in names}
    for f in range(5):
        tr,te=fold!=f,fold==f;sq_tr=paths(group[tr],step[tr]);sq_te=paths(group[te],step[te])
        xtr,ytr,ttr=x[tr],y[tr],step[tr];el=eligible(ytr,ttr);els.append(el)
        S['current'][te]=x[te]
        v=[pos_metric(ytr,ewma(xtr,sq_tr,r),ttr,el,snr) for r in RHO];rho=float(RHO[int(np.nanargmax(v))]);S['ewma'][te]=ewma(x[te],sq_te,rho)
        Wtr={L:windows(xtr,sq_tr,L) for L in LAGS};sel={}
        for signed,name in [(False,'fisher_nonneg'),(True,'fisher_signed')]:
            best=None
            for L in LAGS:
                for gm in GAMMAS:
                    d=fit(Wtr[L],ytr,ttr,el,L,gm,signed);val=pos_metric(ytr,apply(Wtr[L],ttr,d,L),ttr,el,snr)
                    if np.isfinite(val) and (best is None or val>best[0]): best=(val,L,gm,d)
            _,L,gm,d=best;S[name][te]=apply(windows(x[te],sq_te,L),step[te],d,L);sel[name]={'L':L,'gamma':gm,'kernels':{int(k):(v.tolist() if v is not None else None) for k,v in d.items()}}
        crit=column_criterion(Wtr[4],ytr,ttr,el,4)
        # training-fitted scores of each method, for threshold tuning and standardization
        tr_scores={'current':xtr,'ewma':ewma(xtr,sq_tr,rho)}
        for name in ['fisher_nonneg','fisher_signed']:
            L=sel[name]['L'];d={int(k):(np.array(v) if v is not None else None) for k,v in sel[name]['kernels'].items()};tr_scores[name]=apply(windows(xtr,sq_tr,L),ttr,d,L)
        thr={}
        for n in names:
            ztr=standardize(tr_scores[n],ttr,tr_scores[n],ttr,ytr==0);Z[n][te]=standardize(S[n][te],step[te],tr_scores[n],ttr,ytr==0)
            if target=='onset':
                grid=np.quantile(ztr,np.linspace(.5,.995,120));fs=[pb_f1(first_error[tr],group[tr],ttr,ztr,c)[0] for c in grid];thr[n]=float(grid[int(np.argmax(fs))])
        info.append({'fold':f,'rho':rho,'eligible':el.tolist(),'selection':sel,'criterion':crit,'thresholds':thr})
    # point metrics (pooled over held-out folds; positions eligible in all training folds)
    el=np.array(sorted(set.intersection(*[set(e.tolist()) for e in els])),int)
    def metrics(idx):
        out={}
        for n in names:
            yy,ss,tt=y[idx],S[n][idx],step[idx]
            out[n]={'position_snr':pos_metric(yy,ss,tt,el,snr),'position_auc':pos_metric(yy,ss,tt,el,roc_auc_score)}
            if target=='onset':
                f1=[];ae=[];ac=[]
                # each fold uses its own training threshold on standardized scores
                for f in range(5):
                    m=idx[fold[idx]==f]
                    if len(m)==0: continue
                    r=pb_f1(first_error[m],group[m],step[m],Z[n][m],info[f]['thresholds'][n]);f1.append(r[0]);ae.append(r[1]);ac.append(r[2])
                out[n].update(f1=float(np.mean(f1)),acc_error=float(np.mean(ae)),acc_correct=float(np.mean(ac)))
        return out
    allidx=np.arange(len(x));point=metrics(allidx)
    for n in names:
        point[n]['by_position']=[{'position':int(k+1),'n1':int(np.sum((step==k)&(y==1))),'n0':int(np.sum((step==k)&(y==0))),'snr':float(snr(y[step==k],S[n][step==k])),'auc':float(roc_auc_score(y[step==k],S[n][step==k]))} for k in el]
    # paired problem bootstrap within folds
    rngb=np.random.default_rng(SEED+7);gidx={k:np.flatnonzero(group==k) for k in ug};boot=[]
    for b in range(B):
        idx=np.concatenate([gidx[k] for f in range(5) for k in rngb.choice(folds[f],len(folds[f]),replace=True)])
        boot.append(metrics(idx))
    mets=['position_snr','position_auc']+(['f1'] if target=='onset' else [])
    contrasts=[];cp=[];cb=[]
    for ref in ['current','ewma','fisher_nonneg']:
        for m in mets:
            cp.append(point['fisher_signed'][m]-point[ref][m]);cb.append([bb['fisher_signed'][m]-bb[ref][m] for bb in boot]);contrasts.append((ref,m))
    cb=np.array(cb).T;ok=np.isfinite(cb).all(1);cb=cb[ok];cp=np.array(cp);sd=cb.std(0,ddof=1);crit=float(np.quantile(np.max(np.abs((cb-cp)/np.where(sd>0,sd,1)),1),.95))
    con=[{'left':'fisher_signed','right':r,'metric':m,'difference':float(cp[i]),'ci95':np.quantile(cb[:,i],[.025,.975]).tolist(),'simultaneous95':[float(cp[i]-crit*sd[i]),float(cp[i]+crit*sd[i])]} for i,(r,m) in enumerate(contrasts)]
    return {'target':target,'n_problems':len(ug),'n_steps':len(x),'n_positive':int(y.sum()),'eligible_positions':(el+1).tolist(),'point':point,'contrasts':con,'folds':info,'bootstrap_draws':int(ok.sum())}

if __name__=='__main__':
    B=int(sys.argv[1]) if len(sys.argv)>1 else 2000
    models=sys.argv[2].split(',') if len(sys.argv)>2 else ['qwen','ms']
    res=[]
    for mdl in models:
        for sub in (sys.argv[3].split(',') if len(sys.argv)>3 else ['gsm8k','math','olympiadbench','omnimath','all']):
            f=HERE/'scores'/f'{mdl}_{sub}.npz'
            if not f.exists(): continue
            d=np.load(f)
            for target in ['state','onset']:
                t0=time.time();r=evaluate(d['raw'],d['group'],d['step_idx'],d['first_error'],target,B);r.update(model=mdl,subset=sub);res.append(r)
                p=r['point'];msg=' '.join(f"{n}:{p[n]['position_snr']:.3f}"+(f"/F1 {p[n]['f1']:.3f}" if 'f1' in p[n] else '') for n in p)
                ker=[v for fo in r['folds'] for v in fo['selection']['fisher_signed']['kernels'].values() if v]
                negs=sum(1 for k in ker for v in k[1:] if v<0);tot=sum(len(k)-1 for k in ker)
                cr=[c for fo in r['folds'] for c in (fo['criterion']['g_minus_r'] if fo['criterion'] else [])]
                print(f"{mdl:5s} {sub:13s} {target:5s} n={r['n_steps']} pos={r['n_positive']} | {msg} | signed-weights negative {negs}/{tot} | g-r<0 in {sum(c<0 for c in cr)}/{len(cr)} | {time.time()-t0:.0f}s",flush=True)
                for c in r['contrasts']: print('     ',c['right'],c['metric'],f"{c['difference']:+.4f}",'sim',[round(v,4) for v in c['simultaneous95']],flush=True)
    (HERE/(sys.argv[4] if len(sys.argv)>4 else 'processbench_eval.json')).write_text(json.dumps(res,indent=1))
