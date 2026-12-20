'Native vector concept graph and stationary theory; no empirical data added.'
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/markov-concept-mpl")
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch
from render_theory import kernel, TEAL, RUST, BLUE, INK
from plot_style import apply_style, clean_spines
ROOT=Path(__file__).resolve().parents[1]

def arrow(ax,a,b,color='#879099',lw=.9):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,color=color,lw=lw))

def main():
 apply_style();plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
 'font.size':9.3,'axes.titlesize':9.7,'axes.titleweight':'normal','axes.labelsize':9.4,
 'xtick.labelsize':9,'ytick.labelsize':9,'svg.fonttype':'none','pdf.fonttype':42,'grid.linewidth':.45})
 fig=plt.figure(figsize=(7.1,3.12))
 ax=fig.add_axes([.015,.675,.97,.30]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 ax.text(.005,.95,'(a) From step verification to current-state discrimination',fontsize=9.8,va='top',weight='normal')
 # Concrete reasoning steps, schematic rather than sampled evidence.
 for i in range(3):
  x=.012+i*.043;y=.34+i*.035
  ax.add_patch(FancyBboxPatch((x,y),.046,.31,boxstyle='round,pad=0.002,rounding_size=.012',fc='white',ec='#9AA6B0',lw=.7))
  for dy,frac in [(.23,.70),(.16,.58),(.09,.72)]:ax.plot([x+.008,x+.008+.03*frac],[y+dy,y+dy],color='#9AA6B0',lw=.6)
 ax.text(.076,.20,'Reasoning steps',ha='center',fontsize=9.2)
 arrow(ax,(.145,.5),(.188,.5))
 ax.add_patch(FancyBboxPatch((.191,.34),.125,.33,boxstyle='round,pad=0.004,rounding_size=.015',fc='#F1F5F8',ec=BLUE,lw=.8))
 ax.text(.253,.505,'Step verifier',ha='center',va='center',fontsize=9,color=BLUE)
 arrow(ax,(.322,.5),(.36,.5))
 xs=np.linspace(.381,.535,6);ys=np.array([.40,.59,.45,.63,.48,.58])
 ax.plot([.37,.544],[.325,.325],color='#CBD1D6',lw=.7)
 for x,y in zip(xs,ys):
  ax.plot([x,x],[.325,y],color=BLUE,lw=.9);ax.plot(x,y,'o',color=BLUE,ms=2.7)
 ax.text(.455,.735,r'$X_{t-j},\ldots,X_t$',ha='center',fontsize=9.4)
 ax.text(.455,.20,'Observed scores',ha='center',fontsize=9.2)
 arrow(ax,(.552,.5),(.601,.5))
 ax.add_patch(FancyBboxPatch((.605,.29),.202,.41,boxstyle='round,pad=0.004,rounding_size=.016',fc='#F3F7F5',ec=TEAL,lw=.9))
 ax.text(.706,.525,r'$h_t=\sum_{j\geq0}a_jX_{t-j}$',ha='center',va='center',fontsize=9.6)
 ax.text(.706,.13,'Causal signed memory',ha='center',fontsize=9.2,color=TEAL)
 arrow(ax,(.816,.5),(.871,.5))
 ax.plot([.89,.98],[.46,.46],color='#DCE3E8',lw=4,solid_capstyle='round')
 ax.plot(.946,.46,'o',ms=5.2,color=BLUE,mec='white',mew=.7)
 ax.text(.937,.735,r'$h_t$',ha='center',fontsize=10.2)
 ax.text(.937,.20,'Error score',ha='center',fontsize=9.2)
 # Actual stationary theory, retained from the previous main figure.
 ax=fig.add_axes([.087,.16,.368,.407]);ax.grid(False)
 ax.add_patch(Polygon([[0,0],[0,1],[1,1]],facecolor=TEAL,alpha=.11,edgecolor='none'))
 ax.add_patch(Polygon([[0,0],[1,0],[1,1]],facecolor=RUST,alpha=.11,edgecolor='none'))
 ax.plot([0,1],[0,1],color=BLUE,lw=1.65)
 ax.text(.23,.81,'Add history',ha='center',color=TEAL,fontsize=9.4)
 ax.text(.23,.66,r'$\kappa_j>0$',ha='center',color=TEAL,fontsize=10)
 ax.text(.73,.29,'Subtract history',ha='center',color=RUST,fontsize=9.4)
 ax.text(.73,.12,r'$\kappa_j<0$',ha='center',color=RUST,fontsize=10)
 ax.text(.50,.53,r'$\alpha=\nu$: current only',ha='center',rotation=26,fontsize=8.4,color=BLUE,bbox=dict(facecolor='white',edgecolor='none',pad=.7))
 ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],xlabel=r'Residual persistence $\alpha$',ylabel=r'State persistence $\nu$')
 ax.set_title('(b) Choose the sign of history',loc='left',pad=7);clean_spines(ax)
 ax=fig.add_axes([.608,.16,.37,.407]);D=np.logspace(-3,3,181)
 for alpha,color,style in [(.4,TEAL,'-'),(.75,BLUE,':'),(.9,RUST,'--')]:
  values=np.array([np.abs(kernel(.2,.05,.5,alpha,d)).sum() for d in D])
  assert np.all(np.diff(values)<=1e-11)
  ax.plot(D,values,color=color,ls=style,lw=1.8,label=rf'$\alpha={alpha:g}$')
 ax.set_xscale('log');ax.set(xlim=(1e-3,1e3),ylim=(.96,2.5),xticks=[1e-3,1,1e3],yticks=[1,1.5,2,2.5],xlabel=r'Observation quality $D$',ylabel=r'Absolute mass $H_{\rm abs}$')
 ax.set_title('(c) Set the amount of history',loc='left',pad=7)
 ax.legend(loc='upper right',fontsize=9,handlelength=2.1,labelspacing=.2);clean_spines(ax)
 out=ROOT/'paper/figures'
 for ext in ('pdf','svg'):fig.savefig(out/f'concept_overview.{ext}',metadata={'Creator':'render_concept_overview.py'} if ext=='pdf' else None)
 plt.close(fig)
 print('Saved native vector concept_overview PDF/SVG; exact mass monotonicity checked.')
if __name__=='__main__':main()
