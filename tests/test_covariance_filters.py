'Independent moment and finite-history verification of covariance filters.'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from numpy.testing import assert_allclose
from evaluate_auroc import causal_kernel,colored_rho,kernel_score,lag_design,cusum_score,weighted_position,position_pre
from evaluate_probes import stationary_rho,ewma,auc_position

def test_finite_kernel_independent_covariance_inverse():
    for lam,eps in [(.07,.3),(.2,.05),(.1,.1)]:
      for d in [.05,1.,12.]:
       for w in [0.,.5,1.,lam/(lam+eps)]:
        L=35; nu=1-lam-eps; pi=lam/(lam+eps); j=np.arange(L)
        p1=pi+(1-pi)*nu**j; p0=pi-pi*nu**j
        U=4*(w*p1*(1-p1)+(1-w)*p0*(1-p0))
        covariance=nu**np.abs(j[:,None]-j[None,:])*U[np.minimum(j[:,None],j[None,:])]+2/d*np.eye(L)
        independent=np.linalg.solve(covariance,nu**j); independent/=independent[0]
        assert_allclose(causal_kernel(lam,eps,d,w,L,finite=True),independent,rtol=1e-10,atol=1e-12)

def test_stationary_kernel_and_alpha_zero_identities():
    for lam,eps in [(.07,.3),(.2,.05),(.1,.1)]:
      for d in [.05,1.,12.]:
        pi=lam/(lam+eps); r=stationary_rho(lam,eps,d,pi)
        k=causal_kernel(lam,eps,d,pi,50)
        assert_allclose(k,r**np.arange(50),rtol=2e-6,atol=1e-8)
        for w in [.5,pi]: assert_allclose(colored_rho(lam,eps,d,w,0),stationary_rho(lam,eps,d,w),atol=2e-7)
        assert colored_rho(lam,eps,d,.5,1-lam-eps)==0

def test_zero_start_and_no_cross_problem_history():
    x=np.array([1.,3.,2.,5.,-4.]); seq=[np.array([0,2,4]),np.array([1,3])]
    assert_allclose(kernel_score(x,seq,.4**np.arange(5)),ewma(x,seq,.4))
    lag=lag_design(x,seq,3)
    assert_allclose(lag,[[1,0,0],[3,0,0],[2,1,0],[5,3,0],[-4,2,1]])
    assert_allclose(cusum_score(x,seq,1),[0,2,1,6,0])

def test_cluster_weighted_position_matches_explicit_resampling():
    y=np.array([0,1,1,0,0,1,1,0]); g=np.repeat(np.arange(4),2); step=np.tile([0,1],4); s=np.array([.1,.8,.7,.4,.5,.6,.2,.9])
    mult=np.array([2,1,3,1]); ids=np.repeat(np.arange(len(y)),mult[g])
    assert_allclose(weighted_position(position_pre(y,s,g,step),mult),auc_position(y[ids],s[ids],step[ids]))

def test_signed_two_tap_matches_colored_covariance_inverse():
    from evaluate_auroc import signed_two_tap_coefficient
    for lam,eps in [(.07,.3),(.2,.05)]:
      for d in [.1,2.,10.]:
       for alpha in [0.,.3,.9]:
        nu=1-lam-eps; w=.5; cw=4*(w*eps*(1-eps)+(1-w)*lam*(1-lam)); noise=2/d
        N=np.array([[noise,noise*alpha],[noise*alpha,cw+noise]])
        direction=np.linalg.solve(N,np.array([1.,nu])); expected=direction[1]/direction[0]
        assert_allclose(signed_two_tap_coefficient(lam,eps,d,w,alpha),expected,rtol=1e-12)

def test_full_colored_kernel_covariance_and_white_limit():
    from evaluate_auroc import colored_causal_kernel
    for lam,eps in [(.07,.3),(.2,.05),(.01,.89)]:
      nu=1-lam-eps; pi=lam/(lam+eps)
      for d in [.05,1.,12.]:
       for w in [0.,.5,1.,pi]:
        for alpha in [0.,nu,.9]:
         L=24; j=np.arange(L); p1=pi+(1-pi)*nu**j; p0=pi-pi*nu**j
         U=4*(w*p1*(1-p1)+(1-w)*p0*(1-p0)); U[0]=0
         dist=np.abs(j[:,None]-j[None,:]); N=nu**dist*U[np.minimum(j[:,None],j[None,:])]+2/d*alpha**dist
         a=np.linalg.solve(N,nu**j); a/=a[0]
         assert_allclose(colored_causal_kernel(lam,eps,d,w,alpha,L,finite=True),a,atol=2e-12,rtol=1e-9)
        assert_allclose(colored_causal_kernel(lam,eps,d,w,0,L),causal_kernel(lam,eps,d,w,L),atol=2e-12,rtol=1e-9)
        # Independent long finite covariance solve for the infinite prefix.
        alpha=.8; horizon=160; j=np.arange(horizon); p1=pi+(1-pi)*nu**j; p0=pi-pi*nu**j
        U=4*(w*p1*(1-p1)+(1-w)*p0*(1-p0)); U[0]=0
        dist=np.abs(j[:,None]-j[None,:]); N=nu**dist*U[np.minimum(j[:,None],j[None,:])]+2/d*alpha**dist
        a=np.linalg.solve(N,nu**j); a/=a[0]
        assert_allclose(colored_causal_kernel(lam,eps,d,w,alpha,24),a[:24],atol=2e-12,rtol=1e-8)

def test_colored_stationary_matches_arma_identity():
    from evaluate_auroc import colored_causal_kernel
    for lam,eps,d,alpha in [(.07,.3,.2,.8),(.2,.05,3.,.2),(.1,.1,.4,.8)]:
        nu=1-lam-eps; pi=lam/(lam+eps); c=4*pi*(1-pi)*(1-nu*nu); s=2*(1-alpha*alpha)/d
        A=(1+nu*nu)*s/c+1+alpha*alpha; B=nu*s/c+alpha
        tau=2*B/(A+np.sqrt(A*A-4*B*B))
        expected=np.r_[1.,(tau-alpha)*tau**np.arange(29)]
        kernel=colored_causal_kernel(lam,eps,d,pi,alpha,30)
        assert_allclose(kernel,expected,atol=2e-12,rtol=1e-9)
        raw=np.random.default_rng(123).normal(size=30); state=0.; previous=0.; arma=[]
        for value in raw:
            state=tau*state+value-alpha*previous; arma.append(state); previous=value
        assert_allclose(kernel_score(raw,[np.arange(30)],kernel),arma,atol=2e-12)


if __name__ == "__main__":
    checks = [(name, check) for name, check in globals().copy().items()
              if name.startswith("test_") and callable(check)]
    for name, check in checks:
        check()
        print(f"{name}: PASS")
    print(f"{len(checks)} covariance filter checks passed")
