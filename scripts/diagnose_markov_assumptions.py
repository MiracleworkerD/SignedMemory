'CPU-only, grouped out-of-fold diagnostics of observed label dynamics.'
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260912
MODELS = ('first_order', 'second_order', 'position_dependent', 'run_age_dependent')


def bin_id(t):
    return 0 if t <= 3 else 1 if t <= 6 else 2 if t <= 10 else 3


def extract(examples):
    rows, runs = [], []
    for g, ex in enumerate(examples):
        z = ex['labels']
        assert len(z) >= 2 and set(z) <= {0, 1}
        start = 0
        for t, state in enumerate(z):
            age = t - start + 1
            if t < len(z)-1:
                rows.append((g, state, z[t+1], z[t-1] if t else -1,
                             t+1, age, int(start == 0)))
            if t == len(z)-1 or z[t+1] != state:
                runs.append(dict(group=g, state=state, length=age,
                                 initial=start == 0, right_censored=t == len(z)-1))
                start = t+1
    return np.asarray(rows, dtype=int), runs


def key(row, name):
    if name == 'first_order': return (int(row[1]),)
    if name == 'second_order': return (int(row[1]), int(row[3]))
    if name == 'position_dependent': return (int(row[1]), bin_id(row[4]))
    return (int(row[1]), bin_id(row[5]), int(row[6]))


def fit_predict(train, test, name):
    counts = defaultdict(lambda: np.array([.5, .5]))
    for r in train: counts[key(r, name)][r[2]] += 1
    base = defaultdict(lambda: np.array([.5, .5]))
    for r in train: base[(int(r[1]),)][r[2]] += 1
    # Unseen refined contexts back off to the train-only current-state estimate.
    return np.asarray([(counts[key(r, name)] if key(r, name) in counts else base[(int(r[1]),)])[1] /
                       (counts[key(r, name)] if key(r, name) in counts else base[(int(r[1]),)]).sum()
                       for r in test])


def losses(y, p):
    return {'log_loss': -(y*np.log(p)+(1-y)*np.log1p(-p)), 'brier': (p-y)**2}


def descriptive(rows, runs):
    cells = []
    for axis, column in [('source_position', 4), ('observed_run_age', 5)]:
        for state in (0, 1):
            for initial in (0, 1):
                for value in sorted(set(rows[:, column])):
                    mask = (rows[:,1] == state) & (rows[:,6] == initial) & (rows[:,column] == value)
                    n = int(mask.sum())
                    if n:
                        changes = int((rows[mask,2] != state).sum())
                        cells.append(dict(axis=axis,state=state,initial_run=bool(initial),value=int(value),
                                          exposure=n,exits=changes,exit_rate=changes/n))
    run_table=[]
    for state in (0,1):
        for initial in (False,True):
            rr=[r for r in runs if r['state']==state and r['initial']==initial]
            run_table.append(dict(state=state,initial=initial,n_runs=len(rr),
                                  completed=sum(not r['right_censored'] for r in rr),
                                  right_censored=sum(r['right_censored'] for r in rr),
                                  observed_steps=sum(r['length'] for r in rr)))
    dwell_counts=Counter((r['state'],r['initial'],r['length'],r['right_censored']) for r in runs)
    dwell_table=[dict(state=k[0],initial_run=k[1],observed_length=k[2],right_censored=k[3],n_runs=v) for k,v in sorted(dwell_counts.items())]
    context_counts=Counter((int(r[3]),int(r[1]),int(r[2])) for r in rows)
    contexts=[dict(previous_label=k[0],current_label=k[1],next_label=k[2],count=v) for k,v in sorted(context_counts.items())]
    transitions=np.zeros((2,2),dtype=int)
    np.add.at(transitions,(rows[:,1],rows[:,2]),1)
    return dict(transition_counts=transitions.tolist(), transition_rates=(transitions/transitions.sum(1)[:,None]).tolist(),
                runs=run_table,dwell_observation_counts=dwell_table,second_order_counts=contexts,exposure_cells=cells,
                n_recovery_problems=len(set(rows[(rows[:,1]==1)&(rows[:,2]==0),0].tolist())))


def evaluate(examples, bootstrap):
    assert len({e['question'] for e in examples}) == len(examples), 'Expected distinct whole problems.'
    rows,runs=extract(examples); g=rows[:,0]; y=rows[:,2]; n=len(examples)
    folds=np.array_split(np.random.default_rng(SEED).permutation(np.arange(n)),5)
    predictions={name:np.empty(len(rows)) for name in MODELS}; stats=[]
    for f,groups in enumerate(folds):
        test=np.isin(g,groups)
        for name in MODELS: predictions[name][test]=fit_predict(rows[~test],rows[test],name)
        stats.append(dict(fold=f,n_test_problems=len(groups),n_test_transitions=int(test.sum()),
                          test_recoveries=int(((rows[test,1]==1)&(rows[test,2]==0)).sum()),
                          metrics={name:{m:float(v.mean()) for m,v in losses(y[test],p[test]).items()} for name,p in predictions.items()}))
    # All metrics aggregate transition loss; problem bootstrap preserves within-trajectory dependence.
    loss={name:losses(y,p) for name,p in predictions.items()}
    summary={name:{m:float(v.mean()) for m,v in ll.items()} for name,ll in loss.items()}
    by_state={str(s):{name:{m:float(v[rows[:,1]==s].mean()) for m,v in ll.items()} for name,ll in loss.items()} for s in (0,1)}
    counts=np.bincount(g,minlength=n)
    sums={name:{m:np.bincount(g,weights=v,minlength=n) for m,v in ll.items()} for name,ll in loss.items()}
    rng=np.random.default_rng(SEED+99); diffs={name:{m:[] for m in ('log_loss','brier')} for name in MODELS[1:]}
    for _ in range(bootstrap):
        sampled=np.concatenate([rng.choice(f,size=len(f),replace=True) for f in folds]); denom=counts[sampled].sum()
        for name in diffs:
            for m in diffs[name]: diffs[name][m].append(float((sums[name][m][sampled]-sums['first_order'][m][sampled]).sum()/denom))
    comparisons={name:{m:dict(delta=summary[name][m]-summary['first_order'][m],
                        conditional_problem_bootstrap_95_percentile=np.quantile(v,[.025,.975]).tolist()) for m,v in dd.items()} for name,dd in diffs.items()}
    return dict(n_problems=n,n_steps=sum(len(e['labels']) for e in examples),n_transitions=len(rows),
                trajectory_lengths=dict(sorted(Counter(len(e['labels']) for e in examples).items())),
                initial_error_fraction=float(np.mean([e['labels'][0] for e in examples])),
                descriptive=descriptive(rows,runs),heldout_summary=summary,heldout_by_source_state=by_state,
                paired_comparisons_to_first_order=comparisons,folds=stats)


def self_test():
    rows,runs=extract([{'labels':[0,0,1,1,0]}])
    assert rows[:,1:3].tolist()==[[0,0],[0,1],[1,1],[1,0]]
    assert rows[:,5].tolist()==[1,2,1,2]
    assert [(r['length'],r['right_censored'],r['initial']) for r in runs]==[(2,False,True),(2,False,False),(1,True,False)]
    rr,run=extract([{'labels':[1,1,1]}, {'labels':[0,1]}])
    d=descriptive(rr,run)
    assert d['transition_counts']==[[0,1],[0,2]]
    assert sum(r['right_censored'] for r in run)==2
    assert len(rr)==3  # no endpoint exits or cross-trajectory transitions
    train=np.array([[0,0,0,-1,1,1,1],[0,0,1,0,2,2,1]])
    test=np.array([[1,0,1,1,12,8,0]])
    assert fit_predict(train,test,'second_order')[0]==.5
    print('Counting, boundary, censoring and unseen-context tests passed.')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bootstrap',type=int,default=2000); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    self_test()
    if args.self_test:return
    out={'seed':SEED,'bootstrap':args.bootstrap,'protocol':{
        'split':'Same sample-order group IDs and five outer problem folds as evaluate_probes.py',
        'targets':'Next observed binary label conditional on gold preceding labels; no feature/classifier evaluation changes',
        'models':'Jeffreys-smoothed categorical transition probabilities; unseen refined contexts back off to first order. No tuning.',
        'contexts':{'first_order':'current label','second_order':'current and preceding label; separate start sentinel',
                    'position_dependent':'current label and absolute source-step bins 1-3,4-6,7-10,11+',
                    'run_age_dependent':'current label, observed run-age bins 1-3,4-6,7-10,11+, initial-run indicator'},
        'censoring':'Final runs are right censored. Only observed next-step transitions contribute exposures. Initial-run age means time since observation began, not true pre-trajectory dwell age.',
        'estimand':'Transition-weighted next-label loss on observed trajectories; conditional on a next label being observed. Censoring/termination need not be independent of labels.',
        'uncertainty':'Paired problem bootstrap within fixed outer folds, conditional on fitted models; overlapping training folds and refit uncertainty not modeled.',
        'limitations':'Rare recovery events and short/truncated trajectories limit power; failure to outperform first order does not establish geometric dwell times. Refined categorical models incur extra sparse-cell estimation error.'},'datasets':{}}
    for name,file in [('MATH','sample.json'),('GSM8K','sample_gsm8k.json')]:
        out['datasets'][name]=evaluate(json.loads((ROOT/'results/probes'/file).read_text())['examples'],args.bootstrap)
        print(name,json.dumps(out['datasets'][name]['heldout_summary']),flush=True)
    path=ROOT/'results/auroc/markov_diagnostics.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
