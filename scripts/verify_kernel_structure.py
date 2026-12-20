'Independent finite covariance checks for the colored-kernel structure note.'
import json
from fractions import Fraction
import numpy as np


def covariance(lam, eps, w, alpha, D, L):
    nu = 1-lam-eps
    p = lam/(lam+eps)
    j = np.arange(L+1)
    p1 = p+(1-p)*nu**j
    p0 = p-p*nu**j
    U = 4*(w*p1*(1-p1)+(1-w)*p0*(1-p0))
    U[0] = 0
    dist = np.abs(j[:, None]-j)
    mn = np.minimum(j[:, None], j)
    K = nu**dist*U[mn]
    N = K+(2/D)*alpha**dist
    return N, nu**j


def tridiagonal_kernel(lam, eps, w, alpha, D, L):
    nu = 1-lam-eps
    p = lam/(lam+eps)
    c = 4*p*(1-p)*(1-nu**2)
    beta = 4*(eps-lam)*(w-p)
    q = c+beta*nu**np.arange(1, L+1)
    s = 2*(1-alpha**2)/D
    tau = np.zeros(L)
    tau[-1] = (nu*s/q[-1]+alpha)/(s/q[-1]+1)
    for k in range(L-2, -1, -1):
        tau[k] = (nu*s/q[k]+alpha)/(s/q[k]+nu**2*s/q[k+1]+1+alpha**2-(nu*s/q[k+1]+alpha)*tau[k+1])
    x = np.r_[1., np.cumprod(tau)]
    a = np.zeros(L+1)
    a[0] = (1-alpha*x[1])/s
    a[1:-1] = ((1+alpha**2)*x[1:-1]-alpha*x[:-2]-alpha*x[2:])/s
    a[-1] = (x[-1]-alpha*x[-2])/s
    return a, tau


def main():
    rng = np.random.default_rng(20260912)
    max_coefficient_error = 0.
    max_normal_equation_error = 0.
    max_sum_identity_error = 0.
    sign_failures = 0
    total_monotonicity_failures = 0
    ratio_monotonicity_failures = 0
    magnitude_increases = 0
    cases = 0
    for _ in range(200):
        nu = rng.uniform(.03, .985)
        p = rng.uniform(.001, .999)
        lam, eps = p*(1-nu), (1-p)*(1-nu)
        w = rng.choice([0., .5, 1., rng.uniform()])
        alpha = rng.choice([0., nu, rng.uniform(.005, .995)])
        L = int(rng.choice([1, 2, 8, 50]))
        previous = None
        previous_tau = None
        for D in np.geomspace(.001, 1e4, 10):
            N, g = covariance(lam, eps, w, alpha, D, L)
            dense = np.linalg.solve(N, g)
            a, tau = tridiagonal_kernel(lam, eps, w, alpha, D, L)
            max_coefficient_error = max(max_coefficient_error, float(np.max(np.abs(a/a[0]-dense/dense[0]))))
            max_normal_equation_error = max(max_normal_equation_error, float(np.max(np.abs(N@a-g))))
            a /= a[0]
            sign = np.sign(nu-alpha)
            if np.min(sign*a[1:]) < -1e-9:
                sign_failures += 1
            x = np.r_[1., np.cumprod(tau)]
            signed_sum = (1-alpha)*(1+(1-alpha)*np.sum(x[1:-1])+x[-1])/(1-alpha*x[1])
            max_sum_identity_error = max(max_sum_identity_error, abs(float(a.sum()-signed_sum)))
            if previous is not None:
                if np.abs(a).sum() > np.abs(previous).sum()+1e-8:
                    total_monotonicity_failures += 1
                # As D increases, tau decreases when nu>alpha and increases otherwise.
                if np.max(sign*(tau-previous_tau)) > 1e-9:
                    ratio_monotonicity_failures += 1
                if np.max(np.abs(a[1:])-np.abs(previous[1:])) > 1e-7:
                    magnitude_increases += 1
            previous, previous_tau = a, tau
            cases += 1
    counterexample = []
    for L in [20, 80, 160]:
        for D in [.1, 1.]:
            N, g = covariance(.01, .89, .5, .9, D, L)
            a = np.linalg.solve(N, g)
            a /= a[0]
            counterexample.append({'L': L, 'D': D, 'coefficients_0_to_4': a[:5].tolist(), 'absolute_history': float(np.abs(a).sum())})
    f = Fraction
    nv, av, pv, wv = f(1,10), f(9,10), f(1,90), f(1,2)
    dv = nv-av
    uv = [f(0)]
    for j in range(1,4):
        p1 = pv+(1-pv)*nv**j
        p0 = pv-pv*nv**j
        uv.append(4*(wv*p1*(1-p1)+(1-wv)*p0*(1-p0)))
    eta = [f(0)]+[-dv*(1-av*nv)*nv**(j-1)*(sum(uv[1:j])+uv[j]/(1-nv*nv)) for j in range(1,4)]
    kappa2_derivative = ((1+av*av)*eta[2]-av*eta[1]-av*eta[3]+dv*nv*av*eta[1])/(1-av*nv)/(2*(1-av*av))
    print(json.dumps(dict(cases=cases, max_coefficient_error=max_coefficient_error,
        max_normal_equation_error=max_normal_equation_error,
        max_sum_identity_error=max_sum_identity_error,
        sign_failures=sign_failures,
        total_monotonicity_failures=total_monotonicity_failures,
        auxiliary_ratio_monotonicity_failures=ratio_monotonicity_failures,
        componentwise_magnitude_increases=magnitude_increases,
        counterexample=counterexample, exact_infinite_kappa2_derivative_at_zero=str(kappa2_derivative)), indent=2))


if __name__ == '__main__':
    main()
