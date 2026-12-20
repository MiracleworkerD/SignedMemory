'''First-error target on ProcessBench: signed Fisher rule from measured moments versus the classical
measurement-differencing filter h_t = tau*h_{t-1} + x_t - a*x_{t-1}, with (tau, a) tuned on training
within-position SNR (a generous, two-parameter tuned version of the stationary-weight filter).'''
import sys,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import processbench_eval as P
TAU=np.r_[0,.1,.2,.3,.4,.5,.6,.7,.8,.9];A=np.round(np.arange(-.5,1.01,.1),2)
def diff_filter(x,seqs,tau,a):
    out=np.empty(len(x))
    for ids in seqs:
        h=0.;prev=None
        for i in ids:
            h=tau*h+x[i]-(a*prev if prev is not None else 0.);out[i]=h;prev=x[i]
    return out
def run(model,B):
    d=np.load(HERE/f'scores/{model}_all.npz');x,group,step,fe=d['raw'],d['group'],d['step_idx'],d['first_error']
    keep=(fe<0)|(step<=fe);y=((fe>=0)&(step==fe)).astype(int);x,group,step,fe,y=x[keep],group[keep],step[keep],fe[keep],y[keep]
    ug=np.unique(group);folds=np.array_split(np.random.default_rng(P.SEED).permutation(ug),5);fold=np.empty(len(x),int)
    for f,gs in enumerate(folds): fold[np.isin(group,gs)]=f
    S={n:np.empty(len(x)) for n in ['current','classical','fisher_signed']};els=[];sel=[]
    for f in range(5):
        tr,te=fold!=f,fold==f;sq_tr=P.paths(group[tr],step[tr]);sq_te=P.paths(group[te],step[te]);xtr,ytr,ttr=x[tr],y[tr],step[tr];el=P.eligible(ytr,ttr);els.append(el)
        S['current'][te]=x[te]
        best=max(((P.pos_metric(ytr,diff_filter(xtr,sq_tr,t,a),ttr,el,P.snr),t,a) for t in TAU for a in A),key=lambda z:z[0] if np.isfinite(z[0]) else -9)
        S['classical'][te]=diff_filter(x[te],sq_te,best[1],best[2])
        Wtr={L:P.windows(xtr,sq_tr,L) for L in P.LAGS};b2=None
        for L in P.LAGS:
            for gm in P.GAMMAS:
                dd=P.fit(Wtr[L],ytr,ttr,el,L,gm,True);v=P.pos_metric(ytr,P.apply(Wtr[L],ttr,dd,L),ttr,el,P.snr)
                if np.isfinite(v) and (b2 is None or v>b2[0]): b2=(v,L,gm,dd)
        S['fisher_signed'][te]=P.apply(P.windows(x[te],sq_te,b2[1]),step[te],b2[3],b2[1]);sel.append({'tau':float(best[1]),'a':float(best[2])})
    el=np.array(sorted(set.intersection(*[set(e.tolist()) for e in els])),int)
    def met(idx): return {n:{'snr':P.pos_metric(y[idx],S[n][idx],step[idx],el,P.snr),'auc':P.pos_metric(y[idx],S[n][idx],step[idx],el,roc_auc_score)} for n in S}
    point=met(np.arange(len(x)));rng=np.random.default_rng(P.SEED+7);gidx={k:np.flatnonzero(group==k) for k in ug};bs=[]
    for b in range(B): bs.append(met(np.concatenate([gidx[k] for f in range(5) for k in rng.choice(folds[f],len(folds[f]),replace=True)])))
    out={'model':model,'point':point,'selected':sel,'contrasts':[]}
    pairs=[('fisher_signed','classical',m) for m in ['snr','auc']]+[('classical','current',m) for m in ['snr','auc']]
    cp=np.array([point[a][m]-point[b][m] for a,b,m in pairs]);cb=np.array([[bb[a][m]-bb[b][m] for a,b,m in pairs] for bb in bs]);sd=cb.std(0,ddof=1)
    crit=float(np.quantile(np.max(np.abs((cb-cp)/np.where(sd>0,sd,1)),1),.95))
    for i,(a,b,m) in enumerate(pairs): out['contrasts'].append({'left':a,'right':b,'metric':m,'difference':float(cp[i]),'simultaneous95':[float(cp[i]-crit*sd[i]),float(cp[i]+crit*sd[i])]})
    return out
if __name__=='__main__':
    B=int(sys.argv[1]);res=[]
    for m in (sys.argv[2].split(',') if len(sys.argv)>2 else ['ms','local','qwen']):
        r=run(m,B);res.append(r);print(m,{n:round(v['snr'],4) for n,v in r['point'].items()},r['selected'],flush=True)
        for c in r['contrasts']: print('   ',c['left'],'-',c['right'],c['metric'],round(c['difference'],4),[round(v,4) for v in c['simultaneous95']],flush=True)
    (HERE/(sys.argv[3] if len(sys.argv)>3 else 'classical_differencing.json')).write_text(json.dumps(res,indent=1))
