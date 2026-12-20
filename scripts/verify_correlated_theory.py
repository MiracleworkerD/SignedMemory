#!/usr/bin/env python3
'Checks the concise, certificate-free correlated-residual propositions.'
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.linalg import toeplitz
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]


def main():
    r,alpha,nu,aw,bw,d=sp.symbols("r alpha nu aw bw d",real=True)
    aa=2*(1-nu*r)**2*(1+alpha*r)/((1-r*r)*(1-alpha*r))
    bb=4*r*r*(aw-bw*r*r)/((1-r*r)*(1-nu*r*r))
    ff=(nu-alpha)*(1-alpha*r**3)-(1-alpha*nu)*r*(1-alpha*r)
    gg=r*(1-alpha*r)/(1-alpha*r**3)
    identities={
        "noise_sum":sp.factor(2*d/(1-r*r)*(1+2*alpha*r/(1-alpha*r))-2*d*(1+alpha*r)/((1-r*r)*(1-alpha*r))),
        "A_derivative_factorization":sp.factor(sp.diff(aa,r)+4*(1-nu*r)*ff/((1-r*r)**2*(1-alpha*r)**2)),
        "G_derivative":sp.factor(sp.diff(gg,r)-(1-2*alpha*r+2*alpha*r**3-alpha**2*r**4)/(1-alpha*r**3)**2),
        "G_derivative_lower_endpoint":sp.factor((1-2*r+2*r**3-r**4)-(1-r)**3*(1+r)),
        "A_alpha_equals_nu":sp.factor(aa.subs(alpha,nu)-2*(1-nu**2*r*r)/(1-r*r)),
        "stationary_single_crossing":sp.factor(-sp.diff(aa,r)/sp.diff(r*r/(1-r*r),r)-2*(1-nu*r)/(1-alpha*r)*((nu-alpha)/gg-(1-alpha*nu))),
    }
    assert all(v==0 for v in identities.values()),identities
    aprime=sp.lambdify((r,alpha,nu),sp.diff(aa,r),"numpy")
    bprime=sp.lambdify((r,nu,aw,bw),sp.diff(bb,r),"numpy")
    aval=sp.lambdify((r,alpha,nu),aa,"numpy")
    bval=sp.lambdify((r,nu,aw,bw),bb,"numpy")
    counter=sp.diff(aa,r,2).subs({nu:sp.Rational(999,1000),alpha:sp.Rational(1,2),r:sp.Rational(9,10)})
    assert counter<0
    rng=np.random.default_rng(2026091217)
    max_noise=0.
    indices=np.arange(500)
    for _ in range(40):
        rho=rng.uniform(0,.92)
        al=rng.uniform(0,.97)
        strength=10**rng.uniform(-2,2)
        weights=rho**indices
        summed=2*strength*(weights@toeplitz(al**indices)@weights)
        exact=2*strength*(1+al*rho)/((1-rho*rho)*(1-al*rho))
        max_noise=max(max_noise,abs(summed-exact)/exact)
    assert max_noise<1e-12
    boundary_cases=0
    ordering_cases=0
    max_weak,max_strong=0.,0.
    examples=[]
    for lam,eps in ((.2,.05),(.1,.1),(.015,.003)):
        n=1-lam-eps
        pi=lam/(lam+eps)
        for al in (0.,.25*n,.8*n,n,(1+n)/2):
            for weight in (0.,.5,1.,pi):
                a=weight*eps*(1-eps)+(1-weight)*lam*(1-lam)
                b=n*(weight*eps*(1-lam)+(1-weight)*lam*(1-eps))
                if al>=n:
                    grid=np.linspace(0,.999,1000)
                    for strength in (.001,.1,1.,100.):
                        values=aval(grid,al,n)+strength*bval(grid,n,a,b)
                        assert np.all(np.diff(values)>0)
                        assert np.argmin(values)==0
                        boundary_cases+=1
                else:
                    r0=brentq(lambda x:x*(1-al*x)/(1-al*x**3)-(n-al)/(1-al*n),0.,1.,xtol=1e-14)
                    assert 0<r0<=n+1e-12
                    ds=np.logspace(-8,8,33)
                    roots=[]
                    for strength in ds:
                        rr=brentq(lambda x:aprime(x,al,n)+strength*bprime(x,n,a,b),0.,r0,xtol=1e-15)
                        roots.append(rr)
                    assert np.all(np.diff(roots)<0)
                    # Numeric single crossing is diagnostic, not an all-weight uniqueness proof.
                    probe=np.linspace(0,r0,1001)
                    for strength in (.02,.2,2.,20.):
                        deriv=aprime(probe,al,n)+strength*bprime(probe,n,a,b)
                        assert np.count_nonzero(np.diff(np.signbit(deriv)))==1
                    max_weak=max(max_weak,abs(roots[0]-r0))
                    max_strong=max(max_strong,abs(ds[-1]*roots[-1]/((n-al)/(2*a))-1))
                    ordering_cases+=1
                    if weight==.5:
                        examples.append({"lambda":lam,"epsilon":eps,"alpha":al,"w":weight,"weak_limit":r0,
                                         "D_grid":ds.tolist(),"rho_stationary_points":roots})
    assert max_weak<1e-5 and max_strong<1e-4
    report={"proof_status":"analytic_derivations_with_numerical_checks",
        "machine_checked":False,"all_weight_uniqueness_claimed":False,
        "symbolic_identities":{k:str(v) for k,v in identities.items()},
        "nonconvexity_counterexample":{"nu":.999,"alpha":.5,"rho":.9,"A_second_derivative":float(counter),"exact_rational":str(counter)},
        "noise_covariance_matrix_checks":{"cases":40,"matrix_size":500,"max_relative_error":max_noise},
        "threshold_monotonicity_checks":boundary_cases,
        "positive_memory_ordering_checks":ordering_cases,
        "max_weak_limit_absolute_error_at_D_1e_minus_8":max_weak,
        "max_strong_rate_relative_error_at_D_1e8":max_strong,
        "examples":examples,"all_checks_passed":True,
        "scope":"Checks geometric independent residual process only; no inference that real residuals follow this law."}
    output=ROOT/"results"/"probes"/"correlated_theory_verification.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="examples"},indent=2))


if __name__=="__main__":
    main()
