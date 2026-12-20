#!/usr/bin/env python3
'Full CPU model validation, reproducible and independent of real-data labels.'
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]


def exact_moments(rhos, lam, eps, d):
    n = 1 - lam - eps
    pi = lam / (lam + eps)
    mean_s = 2*pi-1
    means, variances = [], []
    for state in (0,1):
        means.append(d*(mean_s/(1-rhos)+(2*state-1-mean_s)/(1-rhos*n)))
        rate = eps if state else lam
        a = rate*(1-rate)
        b = n*(eps*(1-lam) if state else lam*(1-eps))
        bfunc=4*rhos**2*(a-b*rhos**2)/((1-rhos**2)*(1-n*rhos**2))
        variances.append(2*d/(1-rhos**2)+d*d*bfunc/(1-rhos*n)**2)
    return np.array(means),np.array(variances)


def snr_exact(rho, lam, eps, d, w=.5):
    means, variances=exact_moments(np.asarray(rho),lam,eps,d)
    return (means[1]-means[0])/np.sqrt(w*variances[1]+(1-w)*variances[0])


def simulate_states(rng, size, lam, eps, first):
    states=np.empty(size,dtype=np.int8)
    states[0]=rng.random()<first
    # Geometric residence-time generation, including the first residence.
    pos=0
    state=int(states[0])
    while pos<size:
        stop=min(size,pos+int(rng.geometric(eps if state else lam)))
        states[pos:stop]=state
        pos=stop
        state=1-state
    return states


def stationary_experiment():
    records=[]
    rhos=np.linspace(0,.95,96)
    n_effective,burn=200000,3000
    for chain_index,(lam,eps) in enumerate(((.2,.05),(.1,.1))):
        pi=lam/(lam+eps)
        for d_index,d in enumerate((.02,.1,.5,2.,10.,50.)):
            exact_mean,exact_var=exact_moments(rhos,lam,eps,d)
            exact_snr=snr_exact(rhos,lam,eps,d)
            optimal=minimize_scalar(lambda x:-snr_exact(x,lam,eps,d),bounds=(0,1-lam-eps),method="bounded",options={"xatol":1e-13}).x
            for noise_index,noise in enumerate(("gaussian","uniform")):
                estimates=[]
                means=[]
                variances=[]
                errors=[]
                seeds=[]
                best=[]
                for repeat in range(3):
                    seed=202609120+chain_index*1000+d_index*100+noise_index*10+repeat
                    seeds.append(seed)
                    rng=np.random.default_rng(seed)
                    z=simulate_states(rng,n_effective+burn,lam,eps,pi)
                    eta=rng.normal(size=len(z)) if noise=="gaussian" else rng.uniform(-np.sqrt(3),np.sqrt(3),size=len(z))
                    x=d*(2*z-1)+np.sqrt(2*d)*eta
                    labels=z[burn:]
                    masks=[labels==i for i in (0,1)]
                    cm=np.zeros((2,len(rhos)))
                    cv=cm.copy()
                    for j,rho in enumerate(rhos):
                        h=lfilter([1.],[1.,-rho],x)[burn:]
                        for i in (0,1):
                            selected=h[masks[i]]
                            cm[i,j]=selected.mean()
                            cv[i,j]=selected.var(ddof=0)
                    snr=(cm[1]-cm[0])/np.sqrt((cv[1]+cv[0])/2)
                    estimates.append(snr)
                    means.append(cm)
                    variances.append(cv)
                    best.append(float(rhos[np.argmax(snr)]))
                    errors.append({"mean_max_absolute":float(np.max(np.abs(cm-exact_mean))),
                                   "mean_max_standard_deviation_units":float(np.max(np.abs(cm-exact_mean)/np.sqrt(exact_var))),
                                   "variance_max_relative":float(np.max(np.abs(cv-exact_var)/exact_var)),
                                   "variance_rms_relative":float(np.sqrt(np.mean(((cv-exact_var)/exact_var)**2))),
                                   "snr_curve_rms_error":float(np.sqrt(np.mean((snr-exact_snr)**2)))})
                estimates=np.array(estimates)
                records.append({"lambda":lam,"epsilon":eps,"D":d,"noise":noise,"seeds":seeds,
                    "n_effective":n_effective,"burn_in":burn,"w":.5,"rhos":rhos.tolist(),
                    "exact_snr":exact_snr.tolist(),"empirical_snr_mean":estimates.mean(axis=0).tolist(),
                    "empirical_snr_std":estimates.std(axis=0,ddof=1).tolist(),
                    "rho_star_exact":float(optimal),"rho_star_empirical_by_seed":best,
                    "conditional_mean_exact":exact_mean.tolist(),"conditional_variance_exact":exact_var.tolist(),
                    "conditional_mean_empirical_mean":np.mean(means,axis=0).tolist(),
                    "conditional_variance_empirical_mean":np.mean(variances,axis=0).tolist(),
                    "conditional_moment_errors_by_seed":errors})
                print(f"stationary lambda={lam} eps={eps} D={d} noise={noise}: rho*={optimal:.4f}, empirical={best}",flush=True)
    return records


def finite_experiment():
    lam,eps,p_first,d=.12,.002,.1,.2
    noise=1/(2*d)
    ntraj,length,seed=10000,40,2026091201
    rng=np.random.default_rng(seed)
    nu=1-lam-eps
    pi=lam/(lam+eps)
    q=pi*(1-pi)*(1-nu*nu)
    cc=1+nu*nu+q/noise
    rho=2*nu/(cc+np.sqrt(cc*cc-4*nu*nu))
    gain=1-rho/nu
    z=np.empty((ntraj,length),dtype=float)
    z[:,0]=rng.random(ntraj)<p_first
    for t in range(1,length):
        z[:,t]=rng.random(ntraj)<(lam+nu*z[:,t-1])
    y=z+rng.normal(scale=np.sqrt(noise),size=z.shape)
    values={name:np.empty_like(z) for name in ("finite_lmmse","gaussian_hmm","stationary_wiener","memoryless_linear","fixed_gain_matched_start")}
    prob=p_first
    covariance=prob*(1-prob)
    prior_linear=np.full(ntraj,prob)
    prior_hmm=np.full(ntraj,prob)
    stationary=np.full(ntraj,pi)
    prior_fixed=np.full(ntraj,prob)
    probabilities=[]
    gains=[]
    theory_mse=[]
    for t in range(length):
        if t:
            next_prob=lam+nu*prob
            qt=next_prob*(1-next_prob)-nu**2*prob*(1-prob)
            covariance=nu*nu*covariance+qt
            prob=next_prob
            prior_linear=lam+nu*values["finite_lmmse"][:,t-1]
            prior_hmm=lam+nu*values["gaussian_hmm"][:,t-1]
            prior_fixed=lam+nu*values["fixed_gain_matched_start"][:,t-1]
        kt=covariance/(covariance+noise)
        values["finite_lmmse"][:,t]=prior_linear+kt*(y[:,t]-prior_linear)
        covariance=(1-kt)*covariance
        values["gaussian_hmm"][:,t]=expit(logit(prior_hmm)+(y[:,t]-.5)/noise)
        stationary=pi+rho*(stationary-pi)+gain*(y[:,t]-pi)
        values["stationary_wiener"][:,t]=stationary
        pointgain=prob*(1-prob)/(prob*(1-prob)+noise)
        values["memoryless_linear"][:,t]=prob+pointgain*(y[:,t]-prob)
        values["fixed_gain_matched_start"][:,t]=prior_fixed+gain*(y[:,t]-prior_fixed)
        probabilities.append(prob)
        gains.append(kt)
        theory_mse.append(covariance)
    methods={}
    losses={name:(prediction-z)**2 for name,prediction in values.items()}
    for name,loss in losses.items():
        paired=loss-losses["finite_lmmse"]
        methods[name]={"mse":loss.mean(axis=0).tolist(),"se":(loss.std(axis=0,ddof=1)/np.sqrt(ntraj)).tolist(),
                       "mean_over_positions_mse":float(loss.mean()),
                       "mean_over_positions_se":float(loss.mean(axis=1).std(ddof=1)/np.sqrt(ntraj)),
                       "paired_excess_vs_finite_lmmse":paired.mean(axis=0).tolist(),
                       "paired_excess_se":(paired.std(axis=0,ddof=1)/np.sqrt(ntraj)).tolist()}
    return {"lambda":lam,"epsilon":eps,"p_first":p_first,"D":d,"R":noise,
        "n_trajectories":ntraj,"T":length,"seed":seed,"positions":list(range(1,length+1)),
        "p_by_position":probabilities,"finite_lmmse_gains":gains,"finite_lmmse_theory_mse":theory_mse,
        "stationary_rho":float(rho),"stationary_gain":float(gain),"methods":methods,
        "baseline_definitions":{
            "finite_lmmse":"Exact finite-start affine-linear projection, known p_first and model parameters; not clipped.",
            "gaussian_hmm":"Exact nonlinear Gaussian-emission Bayesian filter, known p_first and model parameters.",
            "stationary_wiener":"Optimal stationary affine filter pi+K sum rho^k(Y-pi), initialized at stationary mean pi.",
            "memoryless_linear":"Optimal per-position affine estimator from current Y only, using true finite-start p_t; not clipped.",
            "fixed_gain_matched_start":"Additional initialization-control baseline: same steady gain as Wiener, but true first-step prior p_first and Markov prediction."}}


def main():
    start=time.monotonic()
    stationary=stationary_experiment()
    finite=finite_experiment()
    result={"metadata":{"purpose":"Full model validation; no real-data reuse or parameter search",
        "script":"scripts/simulate_memory_law.py","numpy_version":np.__version__,
        "cpu_threads":1,"stationary_replicates":3,"total_stationary_effective_steps":14400000,
        "elapsed_seconds":time.monotonic()-start,"noise_definitions":{"gaussian":"N(0,1)","uniform":"Uniform[-sqrt(3),sqrt(3)]"},
        "stationary_observation":"X=D*(2z-1)+sqrt(2D)*unit_variance_noise",
        "finite_observation":"Y=z+N(0,1/(2D))",
        "uncertainty":"stationary std is across 3 independent chain/noise replicates; finite SE is over 10000 independent trajectories"},
        "stationary":stationary,"finite_start":finite}
    output=ROOT/"results"/"probes"/"synthetic.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(f"saved {output}; seconds={result['metadata']['elapsed_seconds']:.1f}",flush=True)
    for name,value in finite["methods"].items():
        print(name,value["mean_over_positions_mse"],value["mean_over_positions_se"],flush=True)


if __name__=="__main__":
    main()
