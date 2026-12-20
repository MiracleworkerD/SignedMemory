#!/usr/bin/env python3
'Prespecified systematic white-noise kernel gap scan, independent dense checks.'
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[var]='2'
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from verify_general_weight_filters import direct_covariance, exponential_q, information_kernel
ROOT=Path(__file__).resolve().parents[1]
NUS=[.1,.5,.8,.95,.99]
PIS=[.001,.01,.1,.3,.5,.9,.99,.999]
WS=[0.,.1,.5,.9,1.]
DS=np.logspace(-3,3,25)
TOL=1e-13


def information(nu,pi,w,D,L=None):
    h=D/2; c=4*pi*(1-pi)*(1-nu*nu); beta=4*(1-nu)*(1-2*pi)*(w-pi)
    if L is None:L=max(1,int(np.ceil(np.log(TOL*(1-nu*nu)/(nu*nu))/(2*np.log(nu)))))
    b=1-nu*nu-h*c
    disc=np.sqrt(b*b+4*c*h)
    J=(2*h/(b+disc)) if b>=0 else ((-b+disc)/(2*c))
    lo=h;hi=h/(1-nu*nu)
    for j in range(L,0,-1):
        q=c+beta*nu**j
        assert q>0
        J=h+nu*nu*J/(1+q*J)
        lo=h+nu*nu*lo/(1+q*lo)
        hi=h+nu*nu*hi/(1+q*hi)
    return float(J),float(lo),float(hi),L


def make_case(nu,pi,w,D):
    lam=(1-nu)*pi;eps=(1-nu)*(1-pi)
    J,lo,hi,L=information(nu,pi,w,D)
    opt=minimize_scalar(lambda r:exponential_q(r,lam,eps,w,D),bounds=(0,nu),method='bounded',options={'xatol':1e-14})
    assert opt.success
    cand=[(float(opt.fun),float(opt.x)),(float(exponential_q(0,lam,eps,w,D)),0.),(float(exponential_q(nu,lam,eps,w,D)),nu)]
    Q,rho=min(cand);ratio=J*Q/D
    assert ratio>=1-1e-10
    return dict(nu=nu,pi1=pi,w=w,D=float(D),lambda_=lam,epsilon=eps,last_lag=L,J0=J,
                information_lower=lo,information_upper=hi,relative_bracket_width=(hi-lo)/J,
                analytic_relative_tail_error_bound=nu**(2*L)*nu*nu/(1-nu*nu),
                rho_exponential=rho,snr2_optimal=4*J,snr2_exponential=4*D/Q,
                snr2_ratio=ratio,snr_gain_percent=100*(np.sqrt(max(1,ratio))-1),
                exponential_snr2_shortfall_percent=100*(1-1/ratio))


def moderate(c):return c['nu']<=.95 and .1<=c['pi1']<=.9 and .1<=c['w']<=.9 and .01<=c['D']<=100


def summary(cases):
    v=np.array([c['snr_gain_percent'] for c in cases]);mx=max(cases,key=lambda c:c['snr_gain_percent'])
    return dict(n=len(cases),max_case=mx,gain_percent_quantiles=dict(zip(['min','25%','median','75%','90%','95%','99%','max'],np.quantile(v,[0,.25,.5,.75,.9,.95,.99,1]).tolist())),
                counts_snr_gain_exceeds={str(t):int((v>t).sum()) for t in [.01,.1,1,5,10]})


def verify(c):
    nu,pi,w,D=[c[k] for k in ('nu','pi1','w','D')];lam,eps=c['lambda_'],c['epsilon'];L=c['last_lag']
    conv=[]
    for last in sorted(set([80,256,512,L,2*L])):
        J,lo,hi,_=information(nu,pi,w,D,last)
        finite=information_kernel(lam,eps,w,D,last)[3][0]
        conv.append(dict(last_lag=last,stationary_tail_J0=J,finite_J0=float(finite),lower=lo,upper=hi))
    cov,target,_=direct_covariance(lam,eps,w,D,L)
    dense=solve(cov,target,assume_a='pos');Jdense=float(target@dense)
    exp=c['rho_exponential']**np.arange(L+1)
    exp_snr2=float(4*(target@exp)**2/(exp@cov@exp))
    # Independently search a dense grid around and beyond the scalar optimum.
    grid=np.linspace(0,nu,20001);q=exponential_q(grid,lam,eps,w,D)
    idx=int(np.argmin(q));qopt=4*D/c['snr2_exponential']
    err=abs(Jdense-c['J0'])/c['J0'];exp_err=abs(exp_snr2/c['snr2_exponential']-1)
    assert err<1e-10 and exp_err<1e-10
    assert qopt<=float(q[idx])*(1+1e-12)
    return dict(parameters={k:c[k] for k in ['nu','pi1','w','D']},convergence=conv,
                dense_last_lag=L,dense_J0=Jdense,dense_relative_information_error=err,
                dense_normal_equation_max_residual=float(np.max(np.abs(cov@dense-target))),
                dense_exponential_snr2=exp_snr2,dense_relative_exponential_snr2_error=exp_err,
                dense_rho_grid_size=len(grid),dense_rho_grid_min=float(grid[idx]),
                scalar_Q=qopt,dense_grid_min_Q=float(q[idx]))


def main():
    cases=[make_case(nu,pi,w,D) for nu in NUS for pi in PIS for w in WS for D in DS]
    overall=summary(cases);mod=summary([c for c in cases if moderate(c)])
    # Each nu maximum, moderate maximum, and an exactly geometric pi=.5 case.
    selected=[max([c for c in cases if c['nu']==nu],key=lambda c:c['snr_gain_percent']) for nu in NUS]
    selected+=[mod['max_case'],next(c for c in cases if c['nu']==.99 and c['pi1']==.5 and c['w']==.5 and c['D']==1)]
    checks=[verify(c) for c in selected]
    geometric=[c for c in cases if c['pi1']==.5 or c['w']==c['pi1']]
    assert max(abs(c['snr2_ratio']-1) for c in geometric)<1e-10
    out=dict(protocol=dict(cpu_threads_at_most=2,nu_grid=NUS,pi1_grid=PIS,w_grid=WS,D_grid=DS.tolist(),
              scope='Analytic white path-conditionally uncorrelated model only; not empirical detector performance.',
              normalization='SNR_opt^2=4 J0; SNR_exp^2=4 D/Q(rho); ratio=J0 Q(rho)/D.',
              moderate_definition='nu<=.95, pi1 in [.1,.9], w in [.1,.9], D in [.01,100]; grid subset, not a probability distribution.',
              tail='At lag L, J lies in [D/2,D/(2(1-nu^2))]. Backward updates are increasing and contract by at most nu^2. Stationary fixed-point terminal value also lies in this interval. Relative error <=nu^(2L)*nu^2/(1-nu^2). Bounds concern truncation, not floating-point roundoff.',
              scalar_search='Bounded scalar minimization over [0,nu] with explicit endpoint comparisons; dense grid independently checks selected maxima.',
              limitations='Finite deterministic parameter grid; maxima are attained grid values, not global suprema or uniform guarantees. No sampling uncertainty or p-values.'),
             overall=overall,moderate=mod,by_nu={str(n):summary([c for c in cases if c['nu']==n]) for n in NUS},
             by_weight={str(w):summary([c for c in cases if c['w']==w]) for w in WS},
             exact_geometric_max_ratio_error=max(abs(c['snr2_ratio']-1) for c in geometric),
             dense_checks=checks,cases=cases)
    path=ROOT/'results/auroc/kernel_gap_scan.json';path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'overall':overall,'moderate':mod,'max_dense_error':max(c['dense_relative_information_error'] for c in checks)},indent=2))

if __name__=='__main__':main()
