'Render manuscript vector figures and tables directly from recorded results.'
from pathlib import Path
import json
import shutil
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/markov-matplotlib")
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures'; OUT.mkdir(exist_ok=True)
GEN=ROOT/'paper/generated'; GEN.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
 'axes.labelsize':9,'legend.fontsize':8.5,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
 'axes.prop_cycle':plt.cycler(color=['#27658A','#C05C36','#4E8467','#8B658E','#79766C'])})
METHOD_COLORS={'finite_lmmse':'#27658A','gaussian_hmm':'#C05C36','hmm':'#C05C36',
 'per_step':'#797F89','theory_balanced':'#00887D','tuned_ewma':'#8B658E',
 'stationary_wiener':'#00887D','memoryless_linear':'#797F89','fixed_gain_matched_start':'#8B658E'}
METHOD_MARKERS={'per_step':'o','theory_balanced':'s','tuned_ewma':'^','finite_lmmse':'D','hmm':'s'}
def save(fig,name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E3E8EE',lw=.55)
        ax.spines['left'].set_color('#8B949E')
        ax.spines['bottom'].set_color('#8B949E')
        ax.title.set_fontweight('bold')
    for ext in ['pdf','svg']: fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)

s=json.loads((ROOT/'results/probes/synthetic.json').read_text())
fig,main_axes=plt.subplots(1,2,figsize=(7.1,2.55),layout='constrained')
curve_fig,curve_ax=plt.subplots(figsize=(5.3,2.6),layout='constrained')
axs=[main_axes[0],curve_ax,main_axes[1]]
for noise,marker in [('gaussian','o'),('uniform','s')]:
    rows=[r for r in s['stationary'] if r['lambda']==.2 and r['noise']==noise]
    ds=np.array([r['D'] for r in rows]); emp=np.array([r['rho_star_empirical_by_seed'] for r in rows])
    axs[0].errorbar(ds,emp.mean(1),yerr=emp.std(1,ddof=1),fmt=marker,ms=4,
        mfc='white',capsize=2,label=noise.capitalize())
rows=[r for r in s['stationary'] if r['lambda']==.2 and r['noise']=='gaussian']
axs[0].plot([r['D'] for r in rows],[r['rho_star_exact'] for r in rows],color='#303030',lw=1.2,label='Exact optimum')
axs[0].set(xscale='log',xlabel='Observation quality $D$',ylabel='Optimal memory $\\rho$',title='(a) The memory law')
axs[0].legend(frameon=False)
for r in rows:
    if r['D'] in [.1,.5,2]:
        line,=axs[1].plot(r['rhos'],r['exact_snr'],label=f"$D={r['D']}$")
        axs[1].plot(r['rhos'][::8],r['empirical_snr_mean'][::8],'.',color=line.get_color(),ms=3)
axs[1].set(xlabel='Memory $\\rho$',ylabel='Balanced SNR',title='Full objective curves')
axs[1].legend(frameon=False)
f=s['finite_start']
for method,label in [('stationary_wiener','Stationary Wiener'),('memoryless_linear','Memoryless linear'),
 ('fixed_gain_matched_start','Fixed gain, matched start'),('finite_lmmse','Finite LMMSE'),('gaussian_hmm','Gaussian HMM')]:
    row=f['methods'][method]; x=np.array(f['positions']); y=np.array(row['mse']); se=np.array(row['se'])
    line,=axs[2].plot(x,y,label=label,lw=1.6 if method=='finite_lmmse' else 1.2,
        color=METHOD_COLORS[method],ls='--' if method=='fixed_gain_matched_start' else '-')
    axs[2].fill_between(x,y-1.96*se,y+1.96*se,color=line.get_color(),alpha=.10,lw=0)
axs[2].plot(x,f['finite_lmmse_theory_mse'],'--',color='black',lw=.8,label='Exact linear MSE')
axs[2].set(xlabel='Step',ylabel='State estimation MSE',title='(b) A nonstationary start')
axs[2].legend(frameon=False,fontsize=7.1)
save(fig,'model_validation')
save(curve_fig,'model_objectives')

colored_path=ROOT/'results/probes/weighted_colored_synthetic.json'
if colored_path.exists():
    cr=json.loads(colored_path.read_text())['records']
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.6),layout='constrained')
    for w in [0.,.5,.8,1.]:
        rows=[r for r in cr if r['alpha']==0 and r['w']==w]
        ds=[r['D'] for r in rows]; emp=np.array([r['rho_star_empirical_by_seed'] for r in rows])
        line,=axs[0].plot(ds,[r['rho_star_exact'] for r in rows],label=f'$w={w:g}$')
        axs[0].errorbar(ds,emp.mean(1),yerr=emp.std(1,ddof=1),fmt='o',ms=3,mfc='white',color=line.get_color(),capsize=2)
    for alpha,marker in zip([0.,.4,.75,.9],['o','s','^','v']):
        rows=[r for r in cr if r['alpha']==alpha and r['w']==.5]
        ds=[r['D'] for r in rows]; emp=np.array([r['rho_star_empirical_by_seed'] for r in rows])
        line,=axs[1].plot(ds,[r['rho_star_exact'] for r in rows],label=f'$\\alpha={alpha:g}$')
        axs[1].errorbar(ds,emp.mean(1),yerr=emp.std(1,ddof=1),fmt=marker,ms=3,mfc='white',color=line.get_color(),capsize=2)
    for ax in axs:
        ax.set(xscale='log',xlabel='Observation quality $D$',ylabel='Optimal memory $\\rho$');ax.legend(frameon=False)
    axs[0].set_title('(a) Changing the class weight')
    axs[1].set_title('(b) Changing residual persistence')
    save(fig,'weighted_colored_validation')

kernel_path=ROOT/'results/probes/general_weight_verification.json'
if kernel_path.exists():
    kernel=json.loads(kernel_path.read_text())
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.6),layout='constrained')
    rows=[r for r in kernel['cases'] if r['lambda']==.2 and r['D']==2.]
    for r in rows:
        axs[0].plot(r['ratio_lags'],r['adjacent_ratios'],label=f"$w={r['w']:g}$",lw=1.6)
    axs[0].axhline(rows[0]['stationary_wiener_tail_ratio'],color='black',lw=.8,ls='--')
    axs[0].set(xlabel='Lag $j$',ylabel=r'Adjacent ratio $\kappa_j/\kappa_{j-1}$',title='(a) A common tail, different recent weights')
    axs[0].legend(frameon=False)
    for r in kernel['quality_ordering']:
        axs[1].plot(r['D_grid'],r['effective_histories'],label=f"$w={r['w']:g}$",lw=1.6)
    axs[1].set(xscale='log',xlim=(1e-4,1e4),xlabel='Observation quality $D$',ylabel=r'Normalized history weight $H_w$',title='(b) The all-causal memory law')
    axs[1].legend(frameon=False)
    save(fig,'general_kernel_validation')

names=['math1p5b','general7b','gsm_math1p5b','gsm_general7b']
if not all((ROOT/f'results/probes/evaluation_{n}.json').exists() for n in names):
    raise SystemExit('Synthetic figure rendered; waiting for all real-data evaluations')
ev=[json.loads((ROOT/f'results/probes/evaluation_{n}.json').read_text()) for n in names]
methods=[('per_step','Per-step probe'),('ewma_0.5',r'EWMA, $\rho=0.5$'),
 ('theory_balanced','Stationary, balanced SNR'),('theory_stationary','Stationary, frequency SNR'),
 ('tuned_ewma','Validation-tuned EWMA'),('finite_lmmse','Finite-start LMMSE'),
 ('hmm','Gaussian HMM'),('memoryless_prior','Current score + position prior'),('fixed_gain','Fixed gain, matched start'),('position_prior','Position prior only')]
lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'& \multicolumn{2}{c}{MATH} & \multicolumn{2}{c}{GSM8K} \\',
 r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r'Method & Math 1.5B & General 7B & Math 1.5B & General 7B \\',r'\midrule']
for key,label in methods:
    if key=='position_prior': lines.append(r'\midrule')
    lines.append(label+' & '+' & '.join(f"{e['summary'][key]['auc']:.3f}" for e in ev)+r' \\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(GEN/'main_results.tex').write_text('\n'.join(lines)+'\n')

lines=[]
for e,heading in zip(ev,['MATH, Math 1.5B','MATH, General 7B','GSM8K, Math 1.5B','GSM8K, General 7B']):
    lines.extend([r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{lrrr}',r'\toprule',
      r'Method & AUROC [95\% CI] & Position AUROC & $\Delta$ tuned [95\% CI] \\',r'\midrule'])
    for key,label in methods:
        r=e['summary'][key]; lo,hi=r['auc_ci95']; dl,dh=r['delta_tuned_ci95']
        lines.append(f"{label} & {r['auc']:.3f} [{lo:.3f}, {hi:.3f}] & {r['position_auc']:.3f} & [{dl:.3f}, {dh:.3f}]"+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',r'\caption{'+heading+r': full held-out evaluation. Difference intervals compare against tuned EWMA.}\end{table}'])
(GEN/'full_results.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrrr}',r'\toprule',
 r'Outer-training quantity & MATH 1.5B & MATH 7B & GSM8K 1.5B & GSM8K 7B \\',r'\midrule']
for key,label in [('lambda',r'$\widehat\lambda$'),('epsilon',r'$\widehat\varepsilon$'),('p_first',r'$\widehat p_1$'),
 ('D_eff',r'$\widehat D$'),('class_variance_ratio',r'$\widehat v_1/\widehat v_0$'),('residual_lag1','Residual lag-one correlation'),
 ('rho_balanced',r'$\rho$, balanced stationary'),('rho_stationary',r'$\rho$, frequency stationary'),('rho_tuned',r'$\rho$, validation-tuned')]:
    cells=[]
    for e in ev:
        vals=[r[key] for r in e['folds']]; precision=5 if key=='epsilon' else 3
        cells.append(f'{min(vals):.{precision}f}--{max(vals):.{precision}f}')
    lines.append(label+' & '+' & '.join(cells)+r' \\')
lines.extend([r'\bottomrule\end{tabular}',r'\caption{Ranges across the five outer training folds. Score moments and residual correlations use inner out-of-fold predictions.}\end{table}'])
(GEN/'diagnostics.tex').write_text('\n'.join(lines)+'\n')

sensitivity=ROOT/'results/probes/smoothing_sensitivity.json'
if sensitivity.exists():
    ss=json.loads(sensitivity.read_text())['results']
    lines=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',
      r'Task and encoder & Filter & $\beta=0.1$ & $\beta=0.5$ & $\beta=1$ \\',r'\midrule']
    for name,label in zip(names,['MATH 1.5B','MATH 7B','GSM8K 1.5B','GSM8K 7B']):
        for key,method in [('finite_lmmse','Finite LMMSE'),('hmm','Gaussian HMM')]:
            lines.append(label+' & '+method+' & '+' & '.join(f"{ss[name]['mean_auc'][beta][key]:.5f}" for beta in ['0.1','0.5','1.0'])+r' \\')
    lines.extend([r'\bottomrule\end{tabular}',r'\caption{Mean outer-fold AUROC under transition and initial-prior smoothing. Probe predictions and moment calibration remain fixed.}\label{tab:smoothing}\end{table}'])
    (GEN/'smoothing.tex').write_text('\n'.join(lines)+'\n')

fig,axs=plt.subplots(1,2,figsize=(7.1,2.55),layout='constrained')
labels=['MATH\nMath 1.5B','MATH\nGeneral 7B','GSM8K\nMath 1.5B','GSM8K\nGeneral 7B']
for offset,(key,label) in zip([-.09,.09],[('finite_lmmse','Finite LMMSE'),('hmm','Gaussian HMM')]):
    delta=np.array([e['summary'][key]['auc']-e['summary']['tuned_ewma']['auc'] for e in ev])*100
    ci=np.array([e['summary'][key]['delta_tuned_ci95'] for e in ev])*100
    axs[0].errorbar(np.arange(4)+offset,delta,yerr=np.stack([delta-ci[:,0],ci[:,1]-delta]),fmt=METHOD_MARKERS[key],ms=4,capsize=3,label=label,color=METHOD_COLORS[key])
axs[0].axhline(0,color='gray',ls='--',lw=.8); axs[0].set_xticks(range(4),labels,fontsize=8)
axs[0].set(ylabel='AUROC gain over tuned EWMA (pp)',title='(a) Paired problem bootstrap'); axs[0].legend(frameon=False)
for key,label in [('per_step','Per-step'),('theory_balanced','Stationary balanced'),('tuned_ewma','Tuned EWMA'),('finite_lmmse','Finite LMMSE')]:
    axs[1].plot(range(4),[e['summary'][key]['position_auc'] for e in ev],marker=METHOD_MARKERS[key],ms=4,label=label,color=METHOD_COLORS[key],lw=1.6 if key=='finite_lmmse' else 1.2)
axs[1].set_xticks(range(4),labels,fontsize=8)
axs[1].set(ylabel='Within-position AUROC',title='(b) Removing cross-position pairs');axs[1].legend(frameon=False,fontsize=8.5,loc='upper right')
for ax in axs:
    ax.axvspan(-.35,1.35,color='#EDF3F9',alpha=.65,zorder=-2,lw=0)
    ax.axvspan(1.65,3.35,color='#F5F1EC',alpha=.65,zorder=-2,lw=0)
save(fig,'real_validation')
print('Rendered vector figures and main result table.')
