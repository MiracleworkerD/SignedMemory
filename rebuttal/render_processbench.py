'Figure: fitted historical weights on ProcessBench expert labels, and first-error AUROC by step.'
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[0]/'scripts'))
from plot_style import apply_style,clean_spines,BLUE,RUST,PLUM,OCHRE,INK_SECONDARY
import glob
res=[r for f in sorted(glob.glob(str(HERE/'pb_parts/*.json'))) if not Path(f).name.startswith('classical_') for r in json.loads(Path(f).read_text())]
def get(model,target,subset='all'): return next(r for r in res if r['model']==model and r['target']==target and r['subset']==subset)
def mean_kernel(r):
    ks=[]
    for f in r['folds']:
        s=f['selection']['fisher_signed'];k=s['kernels'][str(s['L'])];ks.append(np.r_[k,np.zeros(5-len(k))])
    return np.mean(ks,0)
apply_style();plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','font.size':10,'axes.titlesize':10.1,'axes.titleweight':'normal','axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8.6,'pdf.fonttype':42,'ps.fonttype':42,'grid.alpha':.6,'grid.linewidth':.5,'axes.labelpad':3})
fig,axes=plt.subplots(1,2,figsize=(7.1,2.1),gridspec_kw={'width_ratios':[1,1.12]})
fig.subplots_adjust(left=.085,right=.985,bottom=.22,top=.87,wspace=.33)
ax=axes[0];lags=np.arange(1,5);w=.2
rows=[(get('qwen','state'),'Error state, Qwen PRM',BLUE),(get('qwen','onset'),'First error, Qwen PRM',OCHRE),(get('local','onset'),'First error, local verifier',RUST),(get('ms','onset'),'First error, Math-Shepherd PRM',PLUM)]
for i,(r,lab,c) in enumerate(rows): ax.bar(lags+(i-1.5)*w,mean_kernel(r)[1:],w,color=c,label=lab)
ax.axhline(0,color=INK_SECONDARY,lw=.8);ax.set_xticks(lags);ax.set_xlabel('Lag $j$');ax.set_ylabel(r'Weight $\kappa_j$ ($\kappa_0=1$)')
ax.set_title('(a) Fitted weights, expert labels');ax.set_ylim(-0.75,1.95);ax.set_yticks([-0.5,0,0.5,1]);ax.legend(loc='upper right',handlelength=1.0,labelspacing=.15,fontsize=7.6)
ax=axes[1]
for m,lab,c in [('ms','Math-Shepherd PRM',PLUM),('local','Local verifier',RUST),('qwen','Qwen PRM',OCHRE)]:
    r=get(m,'onset');cur=r['point']['current']['by_position'];sig=r['point']['fisher_signed']['by_position']
    ax.plot([p['position'] for p in cur][1:],[b['auc']-a['auc'] for a,b in zip(cur,sig)][1:],'o-',color=c,ms=3.2,label=lab)
ax.axhline(0,color=INK_SECONDARY,lw=.8);ax.set_xlabel('Step');ax.set_ylabel(r'$\Delta$AUROC, signed $-$ current');ax.set_title('(b) First error: gain from subtraction');ax.legend(loc='upper left',handlelength=1.4,labelspacing=.2)
for a in axes: clean_spines(a)
out=HERE.parents[0]/'paper/figures';out.mkdir(parents=True,exist_ok=True);fig.savefig(out/'processbench_memory.pdf');print('saved',[round(v,3) for v in mean_kernel(rows[3][0])])
