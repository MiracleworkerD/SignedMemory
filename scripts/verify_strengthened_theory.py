#!/usr/bin/env python3
'CPU-only independent checks of theory/strengthened_results.md.'
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import scipy.optimize as opt
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def q(r, lam, eps, d, w):
    nu = 1 - lam - eps
    a = w * eps * (1 - eps) + (1 - w) * lam * (1 - lam)
    b = nu * (w * eps * (1 - lam) + (1 - w) * lam * (1 - eps))
    return (2 * (1 - nu * r) ** 2 / (1 - r * r)
            + d * 4 * r * r * (a - b * r * r)
            / ((1 - r * r) * (1 - nu * r * r)))


def closed(lam, eps, d):
    nu = 1 - lam - eps
    pi = lam / (lam + eps)
    c = 4 * pi * (1 - pi) * (1 - nu * nu)
    cc = 1 + nu * nu + d * c / 2
    return 2 * nu / (cc + np.sqrt(cc * cc - 4 * nu * nu))


def recurse(lam, eps, p0, means, variances, rho, length):
    transition = np.array([[1 - lam, lam], [eps, 1 - eps]])
    mass = np.array([1 - p0, p0])
    first = np.zeros(2)
    second = np.zeros(2)
    for _ in range(length):
        mass = mass @ transition
        f = first @ transition
        g = second @ transition
        first = rho * f + means * mass
        second = rho * rho * g + 2 * rho * means * f + (means**2 + variances) * mass
    cm = first / mass
    cv = second / mass - cm**2
    return mass, cm, cv


def enumerate_paths(lam, eps, p0, means, variances, rho, length):
    transition = np.array([[1 - lam, lam], [eps, 1 - eps]])
    mass, first, second = np.zeros((3, 2))
    states, probs = [], []
    weights = rho ** np.arange(length - 1, -1, -1)
    for path in itertools.product((0, 1), repeat=length + 1):
        prob = (p0 if path[0] else 1 - p0)
        for t in range(1, length + 1):
            prob *= transition[path[t - 1], path[t]]
        observed = np.array(path[1:])
        hm = weights @ means[observed]
        hv = weights**2 @ variances[observed]
        mass[path[-1]] += prob
        first[path[-1]] += prob * hm
        second[path[-1]] += prob * (hm * hm + hv)
        states.append(observed)
        probs.append(prob)
    cm = first / mass
    return mass, cm, second / mass - cm**2, np.array(states), np.array(probs)


def finite_linear(lam, eps, p0, delta, noise, length):
    nu = 1 - lam - eps
    p = p0
    error = p0 * (1 - p0)
    coeff = np.zeros(length)
    innovation_checks = []
    for t in range(length):
        pn = lam + nu * p
        process = pn * (1 - pn) - nu**2 * p * (1 - p)
        innovation_checks.append(abs(process - ((1 - p) * lam * (1 - lam) + p * eps * (1 - eps))))
        pred = nu**2 * error + process
        gain = delta * pred / (delta**2 * pred + noise)
        coeff *= nu * (1 - delta * gain)
        coeff[t] = gain
        error = (1 - delta * gain) * pred
        p = pn
    return coeff, error, max(innovation_checks)


def main():
    report = {"proof_status": "analytic_derivation_with_numerical_checks",
              "machine_checked": False, "random_seed": 20260912}
    # Symbolic checks exercise the general, rather than stationary-only, formula.
    l, e, w, r, d = sp.symbols("l e w r d", positive=True)
    nu = 1 - l - e
    a = w * e * (1 - e) + (1 - w) * l * (1 - l)
    b = nu * (w * e * (1 - l) + (1 - w) * l * (1 - e))
    aa = 2 * (1 - nu * r)**2 / (1 - r*r)
    bb = 4*r*r*(a-b*r*r)/((1-r*r)*(1-nu*r*r))
    pi = l / (l + e)
    c = 4*pi*(1-pi)*(1-nu*nu)
    identities = {
        "a_minus_b": sp.factor(a-b-l*e*(1+nu)),
        "stationary_B": sp.factor(bb.subs(w, pi)-c*r*r/(1-r*r)),
        "A_second_derivative": sp.factor(sp.diff(aa,r,2)-4*((1-nu)**2*(1+3*r*r)+2*nu*(1-r)**3)/(1-r*r)**3),
        "closed_first_order": sp.factor(sp.diff((2*(1-nu*r)**2+d*c*r*r)/(1-r*r),r)
                                       +4*(nu*r*r-(1+nu*nu+d*c/2)*r+nu)/(1-r*r)**2),
    }
    assert all(value == 0 for value in identities.values()), identities
    report["symbolic_identities"] = {key: str(value) for key, value in identities.items()}
    rng = np.random.default_rng(report["random_seed"])
    max_opt, max_normal = 0.0, 0.0
    for _ in range(300):
        total = rng.uniform(.02, .95)
        lam = total * rng.uniform(.02, .98)
        eps = total - lam
        strength = 10**rng.uniform(-3, 3)
        n = 1-total
        stationary = lam / total
        rr = closed(lam, eps, strength)
        fit = opt.minimize_scalar(lambda x:q(x,lam,eps,strength,stationary),bounds=(0,n),method="bounded",options={"xatol":1e-13})
        max_opt = max(max_opt, abs(fit.x-rr))
        assert 0 < rr < n
        # Independent finite numerical sum of infinite Wiener-Hopf equations.
        variance = 4*stationary*(1-stationary)
        noise = 2/strength
        count = max(100, int(np.ceil(np.log(1e-15) / np.log(rr))))
        ks = np.arange(count)
        coeff = (1-rr/n)*rr**ks
        for j in (0,1,2,5,11):
            computed = variance * (coeff @ n**np.abs(j-ks)) + noise*coeff[j]
            target = variance*n**j
            max_normal = max(max_normal, abs(computed-target))
    assert max_opt < 1e-6
    assert max_normal < 1e-10
    report["stationary_closed_form"] = {"parameter_sets":300,"max_optimizer_abs_difference":max_opt,
                                        "max_wiener_hopf_residual":max_normal}
    max_moment, max_signal, max_coeff, max_mse, max_q = (0.,)*5
    finite_count = 0
    for lam,eps in ((.2,.05),(.07,.41),(.01,.02)):
        n=1-lam-eps
        stationary=lam/(lam+eps)
        for p0 in (0.,1.,.37,stationary):
            for length in (1,2,4,7):
                for rho in (0.,.3,.8):
                    means=np.array([-1.7,2.3])
                    variances=np.array([.7,1.9])
                    rec=recurse(lam,eps,p0,means,variances,rho,length)
                    direct=enumerate_paths(lam,eps,p0,means,variances,rho,length)
                    for x,y in zip(rec,direct[:3]):
                        max_moment=max(max_moment,float(np.max(np.abs(x-y))))
                    states,probs=direct[3:]
                    pm=probs@states
                    centered=states-pm
                    cov=(centered.T*probs)@centered
                    delta,noise=2.4,.8
                    obs_cov=delta**2*cov+noise*np.eye(length)
                    cross=delta*cov[:,-1]
                    best=np.linalg.solve(obs_cov,cross)
                    error=cov[-1,-1]-cross@best
                    coeff,mse,qerr=finite_linear(lam,eps,p0,delta,noise,length)
                    max_coeff=max(max_coeff,float(np.max(np.abs(coeff-best))))
                    max_mse=max(max_mse,abs(mse-error))
                    max_q=max(max_q,qerr)
                    finite_count+=1
                    if p0==stationary:
                        strength=1.7
                        moments=recurse(lam,eps,p0,np.array([-strength,strength]),np.full(2,2*strength),rho,length)
                        exact=2*strength*sum((rho*n)**k for k in range(length))
                        max_signal=max(max_signal,abs(moments[1][1]-moments[1][0]-exact))
    assert max_moment < 1e-10
    assert max_signal < 1e-10
    assert max_coeff < 1e-11 and max_mse < 1e-11 and max_q < 1e-12
    report["finite_path_enumeration"]={"parameter_cases":finite_count,"max_conditional_moment_error":max_moment,
        "max_stationary_signal_error":max_signal,"max_finite_lmmse_coefficient_error":max_coeff,
        "max_finite_lmmse_error_variance_error":max_mse,"max_process_noise_identity_error":max_q}
    # Genuine finite-time selection/regret and deterministic perturbation checks.
    bound_ratios=[]
    regret_ratios=[]
    bprime=sp.lambdify((r,l,e,w),sp.diff(bb,r),"numpy")
    for _ in range(80):
        total=rng.uniform(.15,.7)
        lam=total*rng.uniform(.2,.8)
        eps=total-lam
        n=1-total
        stationary=lam/total
        strength=10**rng.uniform(-1,1)
        weight=rng.uniform()
        length=int(rng.integers(1,20))
        cap=n
        boundbase=np.sqrt(strength**2+2*strength)/((1-cap)*np.sqrt(min(stationary,1-stationary)))
        bound=(2*boundbase**2/strength+2*boundbase**3/strength**2)*cap**length
        for rho in np.linspace(0,cap,31):
            _,means,var=recurse(lam,eps,stationary,np.array([-strength,strength]),np.full(2,2*strength),rho,length)
            qt=4*strength*(weight*var[1]+(1-weight)*var[0])/(means[1]-means[0])**2
            bound_ratios.append(abs(qt-q(rho,lam,eps,strength,weight))/bound)
        dhat=strength*rng.uniform(.8,1.2)
        what=np.clip(weight+rng.uniform(-.1,.1),0,1)
        rtrue=opt.minimize_scalar(lambda x:q(x,lam,eps,strength,weight),bounds=(0,cap),method="bounded").x
        rhat=opt.minimize_scalar(lambda x:q(x,lam,eps,dhat,what),bounds=(0,cap),method="bounded").x
        # B'_w is increasing by positive Taylor coefficients, so supremum is at cap.
        # Difference in B'_1-B'_0 also has a fixed-sign positive-coefficient factor:
        # B1-B0=4(e(1-e)-l(1-l))*r^2/(1-nu*r^2).
        eta=abs(dhat-strength)*abs(bprime(cap,lam,eps,what))+strength*abs(what-weight)*abs(bprime(cap,lam,eps,1)-bprime(cap,lam,eps,0))
        m=4*(1-n)**2
        actual=max(0,q(rhat,lam,eps,strength,weight)-q(rtrue,lam,eps,strength,weight))
        regret_ratios.append(actual/(eta**2/(2*m)))
    assert max(bound_ratios) < 1+1e-10
    assert max(regret_ratios) < 1+1e-8
    report["stability_checks"]={"parameter_sets":80,"max_finite_error_to_bound_ratio":max(bound_ratios),
                                "max_perturbation_regret_to_bound_ratio":max(regret_ratios)}
    report["all_checks_passed"]=True
    output=ROOT/"results"/"theory_verification.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
