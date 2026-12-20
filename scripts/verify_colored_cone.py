#!/usr/bin/env python3
'Cone threshold verification and fixed AR-noise phase simulation; CPU only.'
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
import json
from pathlib import Path
import numpy as np
from scipy.linalg import toeplitz,solve
from scipy.optimize import minimize,minimize_scalar
from scipy.signal import lfilter
from verify_general_weight_filters import direct_covariance
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[20260912,20260913,20260914]


def covariance(lam,eps,w,D,alpha,L):
    white,g,_=direct_covariance(lam,eps,w,D,L)
    R=2/D;K=white-R*np.eye(L+1)
    return K+R*toeplitz(alpha**np.arange(L+1)),g,K


def snr2(a,N,g):return float(4*(a@g)**2/(a@N@a))


def cone_solve(N,g):
    R=N[0,0];A=N/R
    init=np.ones(len(g));init/=init@g
    opt=minimize(lambda a:float(a@A@a),init,jac=lambda a:2*A@a,
                 bounds=[(0,None)]*len(g),constraints={'type':'eq','fun':lambda a:float(a@g-1),'jac':lambda a:g},
                 method='SLSQP',options={'ftol':1e-12,'maxiter':2000})
    assert opt.success,opt.message
    assert abs(opt.x@g-1)<1e-9 and opt.x.min()>-1e-12
    slack=A@opt.x-float(opt.fun)*g
    violation=max(0.,-float(slack.min()));complement=float(np.max(np.abs(opt.x*slack)))
    assert violation<1e-5 and complement<1e-5
    return opt.x,dict(iterations=opt.nit,objective=float(opt.fun),mean_constraint_residual=abs(float(opt.x@g-1)),
                      normalized_kkt_dual_violation=violation,normalized_kkt_complementarity=complement)


def two_tap(lam,eps,w,D,alpha):
    nu=1-lam-eps;R=2/D;cw=4*(w*eps*(1-eps)+(1-w)*lam*(1-lam))
    b=R*(nu-alpha)/(cw+R*(1-alpha*nu))
    return b,4/R+4*(nu-alpha)**2/(cw+R*(1-alpha*alpha))


def analytic_checks():
    cases=[];maxb=maxgain=maxcancel=0.
    for lam,eps in ((.2,.05),(.1,.1),(.015,.003)):
      nu=1-lam-eps
      for w in (0.,.5,1.):
       for D in (.1,1.,10.):
        for alpha in (0.,.5*nu,nu,min(.999,(1+nu)/2)):
            N,g,_=covariance(lam,eps,w,D,alpha,32);a,qp=cone_solve(N,g)
            b,gain=two_tap(lam,eps,w,D,alpha);dense2=solve(N[:2,:2],g[:2],assume_a='pos');dense=solve(N,g,assume_a='pos')
            berr=abs(b-dense2[1]/dense2[0]);gerr=abs(gain-snr2(dense2,N[:2,:2],g[:2]))
            maxb=max(maxb,berr);maxgain=max(maxgain,gerr)
            pos=snr2(a,N,g);signed=snr2(dense,N,g);base=2*D
            if alpha>=nu:assert abs(pos/base-1)<1e-9
            else:assert pos>base*(1+1e-5)
            if alpha==nu:
                err=np.max(np.abs(dense/dense[0]-np.r_[1.,np.zeros(32)]));maxcancel=max(maxcancel,float(err));assert err<1e-10 and b==0
            else:assert np.sign(b)==np.sign(nu-alpha) and gain>base
            cases.append(dict(lambda_=lam,epsilon=eps,nu=nu,w=w,D=D,alpha=alpha,current_snr2=base,cone_snr2=pos,
                              signed_full_snr2=signed,two_tap_b=b,two_tap_snr2=gain,qp=qp,
                              cone_coefficients=a.tolist(),signed_coefficients_current_normalized=(dense/dense[0]).tolist()))
    assert maxb<1e-11 and maxgain<1e-10
    # Coefficient magnitude strictly decreases with D off cancellation, both signs.
    for alpha in (.4,.9):
        vals=[abs(two_tap(.2,.05,.5,D,alpha)[0]) for D in np.logspace(-4,4,41)]
        assert np.all(np.diff(vals)<0)
    return dict(cases=cases,max_two_tap_coefficient_abs_error=maxb,max_two_tap_snr2_abs_error=maxgain,
                max_cancellation_historical_coefficient=maxcancel,analytic_tests_passed=True)


def arbitrary_checks():
    rng=np.random.default_rng(2026091207);cases=[];maxidentity=0.
    nu=.75;L=12;g=nu**np.arange(L+1)
    for kind in ('dominates','equal','mixed','below'):
      for repeat in range(12):
        D=10**rng.uniform(-1,1);R=2/D
        _,_,K=covariance(.2,.05,float(rng.uniform()),D,0,L)
        c=g.copy()
        if kind=='dominates':c[1:]+= (1-c[1:])*rng.uniform(.05,.6,L)
        if kind=='below':c[1:]*=rng.uniform(-.5,.8,L)
        if kind=='mixed':
            c[1:]+=(1-c[1:])*rng.uniform(.05,.5,L);c[3]=g[3]-.2
        # A factor model gives an independent PSD covariance construction, diag T=1.
        T=np.outer(c,c)+np.diag(np.r_[0.,1-c[1:]**2]);N=K+R*T
        assert np.linalg.eigvalsh(N).min()>0
        a,qp=cone_solve(N,g);signed=solve(N,g,assume_a='pos')
        p=snr2(a,N,g);s=snr2(signed,N,g);base=4/R
        if kind in ('dominates','equal'):assert abs(p/base-1)<1e-9
        else:assert p>base*(1+1e-6)
        if kind=='equal':assert abs(s/base-1)<1e-10
        else:assert s>base*(1+1e-6)
        test=rng.uniform(size=L+1);test/=test@g;diff=test-np.r_[1.,np.zeros(L)]
        err=abs(test@N@test-R-(2*R*(test[1:]@(c[1:]-g[1:]))+diff@N@diff));maxidentity=max(maxidentity,float(err))
        cases.append(dict(kind=kind,D=D,residual_first_column=c.tolist(),mean_gap=g.tolist(),current_snr2=base,
                          cone_snr2=p,signed_snr2=s,qp=qp))
    assert maxidentity<1e-10
    return dict(cases=cases,max_normalized_quadratic_identity_abs_error=maxidentity,tests_passed=True)


def exp_q(rho,lam,eps,w,D,alpha):
    nu=1-lam-eps;a=w*eps*(1-eps)+(1-w)*lam*(1-lam);b=nu*(w*eps*(1-lam)+(1-w)*lam*(1-eps))
    return 2*(1-nu*rho)**2*(1+alpha*rho)/((1-rho*rho)*(1-alpha*rho))+4*D*rho*rho*(a-b*rho*rho)/((1-rho*rho)*(1-nu*rho*rho))


def exp_opt(lam,eps,w,D,alpha):
    nu=1-lam-eps
    if alpha>=nu:return 0.
    grid=np.linspace(0,nu,2001);q=exp_q(grid,lam,eps,w,D,alpha);idx=np.flatnonzero((q[1:-1]<q[:-2])&(q[1:-1]<q[2:]))+1
    candidates=[(float(q[0]),0.),(float(q[-1]),nu)]
    for j in idx:
        opt=minimize_scalar(lambda r:exp_q(r,lam,eps,w,D,alpha),bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':1e-14})
        assert opt.success;candidates.append((float(opt.fun),float(opt.x)))
    return min(candidates)[1]


def empirical_snr(score,z):
    x0=score[z==0];x1=score[z==1]
    return float((x1.mean()-x0.mean())/np.sqrt(.5*(x0.var()+x1.var())))


def monte_carlo():
    n=200000;burn=3000;length=n+burn;lam=.2;eps=.05;nu=.75;w=.5;records=[];exact=[]
    for seed in SEEDS:
      rng=np.random.default_rng(seed);u=rng.uniform(size=length);z=np.empty(length,dtype=np.int8);z[0]=int(u[0]<lam/(lam+eps))
      for t in range(1,length):z[t]=int(u[t]>eps) if z[t-1] else int(u[t]<lam)
      innovations=rng.standard_normal(length)
      for alpha in (.4,.75,.9):
       unitnoise=lfilter([np.sqrt(1-alpha*alpha)],[1,-alpha],innovations)
       for D in (.1,1.,10.):
        N,g,_=covariance(lam,eps,w,D,alpha,32);R=2/D;rho=exp_opt(lam,eps,w,D,alpha)
        b,s2=two_tap(lam,eps,w,D,alpha);full=solve(N,g,assume_a='pos');full/=full[0]
        obs=2*z-1+np.sqrt(R)*unitnoise
        filters={'current_only':([1.],[1.]),'positive_ewma':([1.],[1.,-rho]),
                 'signed_two_tap':([1.,b],[1.]),'unrestricted_lag32':(full,[1.])}
        theory={'current_only':np.sqrt(2*D),'positive_ewma':np.sqrt(4*D/exp_q(rho,lam,eps,w,D,alpha)),
                'signed_two_tap':np.sqrt(s2),'unrestricted_lag32':np.sqrt(snr2(full,N,g))}
        vals={name:empirical_snr(lfilter(num,den,obs)[burn:],z[burn:]) for name,(num,den) in filters.items()}
        if seed==SEEDS[0]:exact.append(dict(alpha=alpha,D=D,rho=rho,two_tap_b=b,full_coefficients=full.tolist(),snr={k:float(v) for k,v in theory.items()}))
        records.append(dict(seed=seed,alpha=alpha,D=D,n_retained=n,n_error=int(z[burn:].sum()),n_clean=int(n-z[burn:].sum()),
                            empirical_snr=vals,exact_snr={k:float(v) for k,v in theory.items()},
                            relative_deviation={k:float(vals[k]/theory[k]-1) for k in theory}))
    agg=[]
    for row in exact:
        rr=[r for r in records if r['alpha']==row['alpha'] and r['D']==row['D']]
        agg.append(dict(alpha=row['alpha'],D=row['D'],methods={name:dict(exact=row['snr'][name],
                        empirical_mean=float(np.mean([r['empirical_snr'][name] for r in rr])),
                        empirical_sd_across_seeds=float(np.std([r['empirical_snr'][name] for r in rr],ddof=1)),
                        empirical_min=float(min(r['empirical_snr'][name] for r in rr)),
                        empirical_max=float(max(r['empirical_snr'][name] for r in rr))) for name in row['snr']}))
    return dict(protocol=dict(lambda_=lam,epsilon=eps,w=w,seeds=SEEDS,n_retained=n,burn=burn,full_last_lag=32,
                noise='State-independent Gaussian AR(1), stationary variance R=2/D; innovation variance R*(1-alpha^2). Burn-in removes zero noise initialization.',
                common_random_numbers='Same state path and innovation stream within each seed across alpha and D; seeds independent.',
                estimand='Stationary balanced conditional SNR, empirical population-form within-class variances.',
                interpretation='Finite-run deviations are reported, not subjected to an arbitrary pass threshold. No real labels, learned parameters, AUROC or GPU.'),
                exact=exact,runs=records,summary=agg,
                max_absolute_relative_deviation=max(abs(v) for r in records for v in r['relative_deviation'].values()))


def main():
    out={'scope':'Numerical verification of colored cone theorem; finite checks do not prove infinite-dimensional claims.',
         'ar_checks':analytic_checks(),'arbitrary_covariance_checks':arbitrary_checks(),'monte_carlo':monte_carlo()}
    path=ROOT/'results/auroc/colored_cone_verification.json';path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'ar_cases':len(out['ar_checks']['cases']),'arbitrary_cases':len(out['arbitrary_covariance_checks']['cases']),
                      'mc_runs':len(out['monte_carlo']['runs']),'max_mc_relative_deviation':out['monte_carlo']['max_absolute_relative_deviation'],
                      'mc_summary':out['monte_carlo']['summary']},indent=2))
if __name__=='__main__':main()
