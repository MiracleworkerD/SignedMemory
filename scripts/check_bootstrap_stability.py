'Independent 10,000-draw Monte Carlo check of the nearest-to-zero AUROC contrast.'
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,json,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts'))
import evaluate_auroc as e
z=np.load(root/'results/auroc/predictions_prefix_prm_gsm.npz')
y,g,step,fold=[z[k] for k in ['y','group','step_idx','fold_id']]
r=json.loads((root/'results/auroc/evaluation_prefix_prm_gsm.json').read_text());scores={n:z[n] for n in r['method_names']}
folds=[np.unique(g[fold==f]) for f in range(5)]
e.SEED=20260912+500000
start=time.time();summary,boots,band=e.uncertainty(y,g,step,fold,scores,folds,10000)
out={'setting':'prefix_prm_gsm','draws':10000,'seed':e.SEED+99,'independent_of_primary_bootstrap_draws':True,'seconds':time.time()-start,'band':band,'summary':summary}
(root/'results/snr/bootstrap_extended_gsm_prm.json').write_text(json.dumps(out,indent=2)+'\n')
np.savez_compressed(root/'results/snr/bootstrap_extended_gsm_prm.npz',values=boots,names=np.array(list(scores)),metrics=np.array(['auc','position_auc']))
print(out['seconds']);print(summary['colored_kernel_balanced']['position_auc_delta_tuned_ewma_six_setting95']);print(band)
