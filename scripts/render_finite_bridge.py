#!/usr/bin/env python3
'Native-vector bridge between stationary simulation and finite-start threshold.'
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/memory-mpl')
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='2'
from pathlib import Path
import json
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from finite_colored import moments
from plot_style import apply_style,clean_spines
ROOT=Path(__file__).resolve().parents[1]
BLUE='#27658A';TEAL='#00887D';RUST='#C05C36';PLUM='#8B658E'


def critical(p0,t):
    g=moments(p0,.1,.1,.5,int(t))['g']
    value=float(np.max(g[1:]**(1/np.arange(1,t+1))))
    # Independent direct marginal-variance formula for every plotted point.
    p=.5+(p0-.5)*.8**np.arange(t+1);v=p*(1-p);j=np.arange(1,t+1)
    direct=float(np.max((.8**j*v[t-j]/v[t])**(1/j)))
    assert abs(value-direct)<1e-13 and 0<value<1
    return value


def draw_snr(ax):
    data=json.loads((ROOT/'results/auroc/colored_cone_verification.json').read_text())['monte_carlo']
    assert data['protocol']['seeds']==[20260912,20260913,20260914]
    alphas=np.array([.4,.75,.9])
    names=['current_only','positive_ewma','signed_two_tap','unrestricted_lag32']
    labels=['Current only','Positive EWMA','Signed two-tap','Signed lags 0–32']
    for name,label,color,ls,marker,offset in zip(names,labels,[BLUE,TEAL,RUST,PLUM],[':','--','-.','-'],['o','s','^','D'],[-.009,-.003,.003,.009]):
        exact=[];mean=[];sd=[]
        for alpha in alphas:
            row=next(r for r in data['summary'] if r['alpha']==alpha and r['D']==.1)['methods'][name]
            runs=[r['empirical_snr'][name] for r in data['runs'] if r['alpha']==alpha and r['D']==.1]
            assert len(runs)==3 and abs(np.mean(runs)-row['empirical_mean'])<1e-14
            assert abs(np.std(runs,ddof=1)-row['empirical_sd_across_seeds'])<1e-14
            source=next(r for r in data['exact'] if r['alpha']==alpha and r['D']==.1)['snr'][name]
            assert source==row['exact']
            exact.append(row['exact']);mean.append(row['empirical_mean']);sd.append(row['empirical_sd_across_seeds'])
        ax.plot(alphas,exact,color=color,ls=ls,lw=1.7,label=label)
        ax.errorbar(alphas+offset,mean,yerr=sd,fmt=marker,color=color,mfc='white',mew=.85,ms=3.4,elinewidth=.8,capsize=1.5,zorder=4)
    ax.set(xlim=(.36,.94),ylim=(.355,.55),xticks=alphas,xticklabels=['0.40','0.75','0.90'],yticks=[.4,.45,.5,.55],
           xlabel=r'Residual correlation $\alpha$',ylabel='Balanced SNR')
    ax.set_title(r'(a) Colored-noise validation ($D=0.1$)',loc='left',pad=10)
    ax.legend(loc='lower center',ncol=2,fontsize=8.4,columnspacing=.6,handlelength=1.8,handletextpad=.4,borderaxespad=.3)


def draw_boundary(ax):
    time=np.arange(1,13)
    for p0,color,style,marker in [(.01,TEAL,'-','o'),(.1,RUST,'--','s'),(.5,BLUE,':','^')]:
        y=np.array([critical(p0,int(t)) for t in time])
        if p0==.5:assert np.max(abs(y-.8))<1e-13
        if p0==.1:
            # Exact independent one-transition arithmetic, before float comparison.
            p=Fraction(1,10);nu=Fraction(4,5);p1=Fraction(1,10)+nu*p
            ratio=nu*p*(1-p)/(p1*(1-p1))
            assert ratio==Fraction(20,41) and abs(y[0]-float(ratio))<1e-13
            assert y[0]<.6<y[1]
        ax.plot(time,y,color=color,ls=style,marker=marker,ms=3.2,mfc='white',mew=.8,lw=1.8,label=rf'$p_0={p0:g}$')
    assert critical(.01,1)<.6 and critical(.01,2)<.6<critical(.01,3)
    ax.axhline(.6,color='#777B80',ls=(0,(1,2)),lw=1.2,zorder=0)
    ax.text(11.8,.62,r'$\alpha=0.6$',color='#666A70',ha='right',va='bottom',fontsize=9)
    ax.annotate(r'$20/41$',xy=(1,20/41),xytext=(2.0,.365),fontsize=9,color=RUST,
                arrowprops={'arrowstyle':'-','color':RUST,'lw':.8},ha='center')
    ax.text(.36,.14,r'Nonnegative: current only'+'\n'+r'if $\alpha\geq\alpha_{\rm crit}(t)$',transform=ax.transAxes,
            ha='center',va='center',fontsize=8.8,color='#50545A')
    ax.set(xlim=(.7,12.3),ylim=(0,.86),xticks=[1,3,6,9,12],yticks=[0,.2,.4,.6,.8],
           xlabel=r'Observation time $t$',ylabel=r'Boundary $\alpha_{\rm crit}(t)$')
    ax.set_title(r'(b) Finite-start boundary ($\nu=0.8$)',loc='left',pad=10)
    ax.legend(loc='center right',bbox_to_anchor=(1,.36),fontsize=9,handlelength=2.3,labelspacing=.3)


def main():
    apply_style();plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'font.size':10,'axes.titlesize':10.1,'axes.titleweight':'normal','axes.labelsize':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'svg.fonttype':'none',
        'pdf.fonttype':42,'ps.fonttype':42,'grid.alpha':.6,'grid.linewidth':.5,'axes.labelpad':3})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.84,wspace=.4)
    draw_snr(axes[0]);draw_boundary(axes[1])
    for ax in axes:clean_spines(ax)
    out=ROOT/'paper/figures';out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'finite_bridge_validation.pdf',metadata={'Creator':'render_finite_bridge.py'})
    fig.savefig(out/'finite_bridge_validation.svg');plt.close(fig)
    print('Saved finite_bridge_validation PDF/SVG; exact-point, stationary and source-data assertions passed.')
if __name__=='__main__':main()
