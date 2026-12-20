#!/usr/bin/env python3
'Native vector theory figures from analytic formulas and fixed simulation results.'
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/memory-mpl')
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
from pathlib import Path
import importlib.util,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from plot_style import apply_style,clean_spines
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/figures'
spec=importlib.util.spec_from_file_location('kernel_solver',ROOT/'scripts/verify_kernel_structure.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
BLUE='#27658A';TEAL='#00887D';RUST='#C05C36';PLUM='#8B658E';INK='#30343B'
COLORS=[BLUE,TEAL,RUST,PLUM]


def kernel(lam,eps,w,alpha,D,L=320):
    a,_=mod.tridiagonal_kernel(lam,eps,w,alpha,D,L)
    return a/a[0]


def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',metadata={'Creator':'render_theory.py'})
    fig.savefig(OUT/f'{name}.svg')
    plt.close(fig)


def memory():
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.55),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.84,wspace=.4)
    ax=axes[0];ax.grid(False)
    ax.add_patch(Polygon([[0,0],[0,1],[1,1]],facecolor=TEAL,alpha=.11,edgecolor='none'))
    ax.add_patch(Polygon([[0,0],[1,0],[1,1]],facecolor=RUST,alpha=.11,edgecolor='none'))
    ax.plot([0,1],[0,1],color=BLUE,lw=1.8)
    ax.text(.24,.79,'Positive history',ha='center',va='center',color=TEAL,fontsize=10.5,weight='normal')
    ax.text(.24,.65,r'$\kappa_j>0$',ha='center',color=TEAL,fontsize=10.5)
    ax.text(.73,.27,'Negative history',ha='center',va='center',color=RUST,fontsize=10.5,weight='normal')
    ax.text(.73,.12,r'$\kappa_j<0$',ha='center',color=RUST,fontsize=10.5)
    ax.text(.50,.52,r'$\alpha=\nu$: current only',ha='center',va='center',rotation=31,color=BLUE,
            fontsize=9,bbox={'facecolor':'white','edgecolor':'none','pad':1.1})
    ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel=r'Residual correlation $\alpha$',ylabel=r'State persistence $\nu$')
    ax.set_title('(a) Signs of optimal history',loc='left',pad=10)
    ax=axes[1];D=np.logspace(-3,3,181)
    for alpha,color,style in [(.4,TEAL,'-'),(.75,BLUE,':'),(.9,RUST,'--')]:
        values=np.array([np.abs(kernel(.2,.05,.5,alpha,d)).sum() for d in D])
        assert np.all(np.diff(values)<=1e-11)
        longer=np.array([np.abs(kernel(.2,.05,.5,alpha,d,640)).sum() for d in D[::30]])
        assert np.max(np.abs(longer-values[::30]))<1e-10
        if alpha==.75:assert np.max(abs(values-1))<1e-12
        assert values[0]<=1+abs(.75-alpha)/.25+1e-9 and values[-1]>=1-1e-12
        ax.plot(D,values,color=color,ls=style,lw=2,label=rf'$\alpha={alpha:g}$')
    ax.set_xscale('log');ax.set(xlim=(1e-3,1e3),ylim=(.96,2.5),xticks=[1e-3,1,1e3],yticks=[1,1.5,2,2.5],
                  xlabel=r'Observation quality $D$',ylabel=r'Absolute mass $H_{\rm abs}$')
    ax.set_title('(b) Total history decreases',loc='left',pad=10)
    ax.legend(loc='upper right',fontsize=9,handlelength=2.4,labelspacing=.3)
    for ax in axes:clean_spines(ax)
    save(fig,'memory_regimes')


def validation():
    data=json.loads((ROOT/'results/auroc/colored_cone_verification.json').read_text())['monte_carlo']
    assert data['protocol']['seeds']==[20260912,20260913,20260914] and data['protocol']['n_retained']==200000
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.84,wspace=.4)
    ax=axes[0];alphas=[.4,.75,.9];xx=np.asarray(alphas)
    names=['current_only','positive_ewma','signed_two_tap','unrestricted_lag32']
    labels=['Current only','Positive EWMA','Signed two-tap','Signed lags 0–32']
    styles=[':', '--','-.','-'];markers=['o','s','^','D'];offsets=[-.009,-.003,.003,.009]
    for i,(name,label,color,ls,marker) in enumerate(zip(names,labels,COLORS,styles,markers)):
        exact=[];mean=[];sd=[]
        for alpha in alphas:
            row=next(r for r in data['summary'] if r['alpha']==alpha and r['D']==.1)['methods'][name]
            runs=[r['empirical_snr'][name] for r in data['runs'] if r['alpha']==alpha and r['D']==.1]
            assert len(runs)==3 and abs(np.mean(runs)-row['empirical_mean'])<1e-14 and abs(np.std(runs,ddof=1)-row['empirical_sd_across_seeds'])<1e-14
            exact.append(row['exact']);mean.append(row['empirical_mean']);sd.append(row['empirical_sd_across_seeds'])
        ax.plot(xx,exact,color=color,ls=ls,lw=1.7,label=label)
        ax.errorbar(xx+offsets[i],mean,yerr=sd,fmt=marker,color=color,mfc='white',mew=.85,ms=3.4,
                    elinewidth=.8,capsize=1.5,zorder=4)
    ax.set(xlim=(.36,.94),ylim=(.355,.55),xticks=xx,xticklabels=['0.40','0.75','0.90'],yticks=[.4,.45,.5,.55],
           xlabel=r'Residual correlation $\alpha$',ylabel='Balanced SNR')
    ax.set_title(r'(a) Colored-noise validation ($D=0.1$)',loc='left',pad=10)
    ax.legend(loc='lower center',ncol=2,fontsize=8.4,columnspacing=.6,handlelength=1.8,handletextpad=.4,borderaxespad=.3)
    ax=axes[1];D=np.logspace(-3,3,181);mag=np.array([abs(kernel(.01,.89,.5,.9,d)[2]) for d in D])
    ax.plot(D,mag,color=PLUM,lw=2)
    source=json.loads((ROOT/'results/theory/kernel_structure_checks.json').read_text())['counterexample']
    for d,color,marker in [(.1,BLUE,'o'),(1.,RUST,'s')]:
        a=kernel(.01,.89,.5,.9,d);record=next(r for r in source if r['L']==160 and r['D']==d)
        assert np.max(abs(a[:5]-record['coefficients_0_to_4']))<1e-10
        v=abs(a[2]);ax.plot(d,v,marker,color=color,mfc='white',ms=5,mew=1.2,zorder=4)
        ax.annotate(f'{v:.3f}',xy=(d,v),xytext=(-26,9) if d==.1 else (9,-8),textcoords='offset points',fontsize=9,color=color)
    assert abs(kernel(.01,.89,.5,.9,1)[2])>abs(kernel(.01,.89,.5,.9,.1)[2])
    ax.set_xscale('log');ax.set(xlim=(1e-3,1e3),ylim=(0,.34),xticks=[1e-3,.1,1,1e3],yticks=[0,.1,.2,.3],
                  xlabel=r'Observation quality $D$',ylabel=r'Lag-two magnitude $|\kappa_2|$')
    ax.set_title('(b) A coefficient can grow',loc='left',pad=10)
    ax.text(.04,.93,r'$\nu=0.1,\ \alpha=0.9$',transform=ax.transAxes,fontsize=9,va='top')
    for ax in axes:clean_spines(ax)
    save(fig,'colored_validation')


def main():
    apply_style();plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'font.size':10,'axes.titlesize':10.1,'axes.titleweight':'normal','axes.labelsize':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'svg.fonttype':'none',
        'pdf.fonttype':42,'ps.fonttype':42,'grid.alpha':.6,'grid.linewidth':.5,'axes.labelpad':3})
    OUT.mkdir(parents=True,exist_ok=True);memory();validation()
    print('Saved native PDF/SVG memory_regimes and colored_validation; traceability assertions passed.')
if __name__=='__main__':main()
