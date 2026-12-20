'Change only train-fitted chain pseudocounts; retain all frozen OOF probe scores.'
from evaluate_probes import ROOT, paths, finite_filters, stationary_rho, ewma
import json
import numpy as np
from sklearn.metrics import roc_auc_score

def main():
    output={}
    for name in ['math1p5b','general7b','gsm_math1p5b','gsm_general7b']:
        ev=json.loads((ROOT/f'results/probes/evaluation_{name}.json').read_text())
        d=np.load(ROOT/f'results/probes/predictions_{name}.npz')
        y,g,t,fold,raw=[d[k] for k in ['y','group','step_idx','fold_id','per_step']]
        rows=[]
        for beta in [.1,.5,1.]:
            for k in range(5):
                tr=fold!=k; te=fold==k; z=y[tr]; trainseq=paths(g[tr],t[tr]); seq=paths(g[te],t[te]); counts=np.full((2,2),beta); init=[]
                for ids in trainseq:
                    a=z[ids]; init.append(a[0]); np.add.at(counts,(a[:-1],a[1:]),1)
                lam=counts[0,1]/counts[0].sum(); eps=counts[1,0]/counts[1].sum(); p=(sum(init)+beta)/(len(init)+2*beta)
                f=ev['folds'][k]; m0,m1,R=[f[v] for v in ['m0','m1','R']]; delta=m1-m0
                values=finite_filters(raw[te],seq,lam,eps,p,m0,m1,R)
                scores=dict(zip(['finite_lmmse','hmm','position_prior'],values))
                llr=delta*(raw[te]-(m0+m1)/2)/R
                for key,w in [('theory_balanced',.5),('theory_stationary',lam/(lam+eps))]:
                    scores[key]=ewma(llr,seq,stationary_rho(lam,eps,delta**2/(2*R),w))
                auc={key:float(roc_auc_score(y[te],score)) for key,score in scores.items()}
                rows.append({'pseudocount':beta,'fold':k,'lambda':lam,'epsilon':eps,'p_first':p,'auc':auc})
                if beta==.5:
                    for key,a in auc.items(): assert abs(a-f['auc'][key])<1e-12
        output[name]={'folds':rows,'mean_auc':{str(beta):{key:float(np.mean([r['auc'][key] for r in rows if r['pseudocount']==beta])) for key in rows[0]['auc']} for beta in [.1,.5,1.]}}
    (ROOT/'results/probes/smoothing_sensitivity.json').write_text(json.dumps({'design':'Pseudocount sensitivity diagnostic; probes, observations, splits and moment calibration held fixed; all pseudocount settings reported','results':output},indent=2)+'\n')
    for name,v in output.items(): print(name,v['mean_auc'])
if __name__=='__main__': main()
