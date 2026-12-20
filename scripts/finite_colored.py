'Independent finite-start colored Fisher reference. No empirical-data inputs.'
import itertools
import numpy as np


def moments(p0, lam, eps, w, t):
    assert 0 < p0 < 1 and lam > 0 and eps > 0 and lam + eps < 1
    assert 0 <= w <= 1 and isinstance(t, int) and t >= 0
    nu = 1-lam-eps
    pi = lam/(lam+eps)
    p = pi+(p0-pi)*nu**np.arange(t+1)
    v = p*(1-p)
    g = nu**np.arange(t+1)*v[::-1]/v[t]
    b, q, U = np.zeros(t+1), np.zeros(t+1), np.zeros(t+1)
    for j in range(1,t+1):
        k = t-j
        b[j] = nu*v[k]/v[k+1]
        a0 = p[k]*eps/(1-p[k+1])
        a1 = p[k]*(1-eps)/p[k+1]
        r = p[k+1]+(w-p[t])*g[j-1]
        q[j] = 4*((1-r)*a0*(1-a0)+r*a1*(1-a1))
        U[j] = b[j]**2*U[j-1]+q[j]
    inds = np.arange(t+1)
    small = np.minimum.outer(inds,inds)
    large = np.maximum.outer(inds,inds)
    K = g[large]/g[small]*U[small]
    return dict(p=p,g=g,b=b,q=q,U=U,K=K)


def fisher_linear(p0, lam, eps, w, t, alpha, D):
    """O(t) construction (does not allocate dense covariance)."""
    assert 0 <= alpha < 1 and D > 0 and t >= 0
    nu = 1-lam-eps
    assert 0 < p0 < 1 and lam > 0 and eps > 0 and nu > 0 and 0 <= w <= 1
    R, s = 2/D, 2*(1-alpha**2)/D
    if t == 0:
        return np.array([1/R])
    pi = lam/(lam+eps)
    p = pi+(p0-pi)*nu**np.arange(t+1)
    v = p*(1-p)
    g = nu**np.arange(t+1)*v[::-1]/v[t]
    b, q = np.zeros(t+1), np.zeros(t+1)
    for j in range(1,t+1):
        k=t-j
        b[j]=nu*v[k]/v[k+1]
        a0=p[k]*eps/(1-p[k+1])
        a1=p[k]*(1-eps)/p[k+1]
        r=p[k+1]+(w-p[t])*g[j-1]
        q[j]=4*((1-r)*a0*(1-a0)+r*a1*(1-a1))
    tau = np.empty(t)
    tau[-1]=(b[t]/q[t]+alpha/s)/(1/q[t]+1/s)
    for j in range(t-1,0,-1):
        B=b[j]/q[j]+alpha/s
        A=1/q[j]+b[j+1]**2/q[j+1]+(1+alpha**2)/s
        Bnext=b[j+1]/q[j+1]+alpha/s
        tau[j-1]=B/(A-Bnext*tau[j])
    x=np.r_[1.,np.cumprod(tau)]
    a=np.empty(t+1)
    a[0]=(1-alpha*x[1])/s
    a[1:t]=((1+alpha**2)*x[1:t]-alpha*x[:t-1]-alpha*x[2:])/s
    a[t]=(x[t]-alpha*x[t-1])/s
    return a


def exhaustive_moments(p0, lam, eps, w, t):
    """Enumerate all binary paths and condition directly on the final state."""
    P=np.array([[1-lam,lam],[eps,1-eps]])
    masses=np.zeros(2)
    first=np.zeros((2,t+1))
    second=np.zeros((2,t+1,t+1))
    for path in itertools.product((0,1),repeat=t+1):
        prob=p0 if path[0] else 1-p0
        for i in range(t):
            prob*=P[path[i],path[i+1]]
        c=path[-1]
        S=2*np.array(path[::-1])-1
        masses[c]+=prob
        first[c]+=prob*S
        second[c]+=prob*np.outer(S,S)
    first/=masses[:,None]
    second/=masses[:,None,None]
    covariance=second-np.einsum('ci,cj->cij',first,first)
    return (first[1]-first[0])/2,(1-w)*covariance[0]+w*covariance[1]



def exhaustive_cone_optimum(N, g):
    """Independent face enumeration for tiny nonnegative QPs, g @ a = 1."""
    n=len(g)
    best_value=np.inf
    best=None
    for mask in range(1,1<<n):
        ids=[j for j in range(n) if mask & (1<<j)]
        z=np.linalg.solve(N[np.ix_(ids,ids)],g[ids])
        z/=g[ids]@z
        if np.min(z)<-1e-11:
            continue
        candidate=np.zeros(n)
        candidate[ids]=z
        value=candidate@N@candidate
        if value < best_value:
            best_value,best=value,candidate
    return best,best_value


def run_checks():
    rng=np.random.default_rng(827614)
    cases=0
    max_moment_error=max_solver_error=0.
    for t in range(6):
        for i in range(120):
            lam,eps=rng.dirichlet([1.,1.,1.])[:2]
            p0=rng.uniform(.001,.999)
            w=[0.,1.,.5,rng.random()][i%4]
            alpha=[0.,.95,rng.random()][i%3]
            D=10**rng.uniform(-2,2)
            m=moments(p0,lam,eps,w,t)
            eg,eK=exhaustive_moments(p0,lam,eps,w,t)
            error=max(np.max(abs(eg-m['g'])),np.max(abs(eK-m['K'])))
            max_moment_error=max(max_moment_error,error)
            assert error < 2e-12
            T=alpha**np.abs(np.subtract.outer(np.arange(t+1),np.arange(t+1)))
            N=eK+2/D*T
            direct=np.linalg.solve(N,eg)
            linear=fisher_linear(p0,lam,eps,w,t,alpha,D)
            err=np.max(abs(linear-direct))/(1+np.max(abs(direct)))
            max_solver_error=max(max_solver_error,err)
            assert err < 2e-10
            assert linear[0]>0
            if i < 30:
                cone, value=exhaustive_cone_optimum(N,eg)
                criterion=np.all(alpha**np.arange(1,t+1)>=eg[1:])
                current=np.max(abs(cone-np.eye(t+1)[0]))<1e-9
                assert current == criterion
            cases+=1
    print(dict(cases=cases, exhaustive_path_horizons='0..5', max_moment_error=max_moment_error,
               max_relative_solver_error=max_solver_error))

if __name__=='__main__':
    run_checks()
