#!/usr/bin/env python3
'Exact-algebra and independent dense-solve checks of all-causal memory.'
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]


def information_kernel(lam, eps, weight, strength, last_lag):
    nu = 1-lam-eps
    pi = lam/(lam+eps)
    c = 4*pi*(1-pi)*(1-nu*nu)
    indices = np.arange(last_lag+1)
    innovations = c+4*(eps-lam)*(weight-pi)*nu**indices
    info = np.empty(last_lag+1)
    info[-1] = strength/2
    for j in range(last_lag-1, -1, -1):
        info[j] = strength/2+nu*nu*info[j+1]/(1+innovations[j+1]*info[j+1])
    ratios = nu/(1+innovations[1:]*info[1:])
    kappa = np.r_[1., np.cumprod(ratios)]
    return kappa*strength/2, kappa, ratios, info, innovations


def direct_covariance(lam, eps, weight, strength, last_lag):
    """Construct within-class covariance from conditional Bernoulli laws."""
    nu = 1-lam-eps
    pi = lam/(lam+eps)
    lag = np.arange(last_lag+1)
    p01 = pi-pi*nu**lag
    p11 = pi+(1-pi)*nu**lag
    variances = 4*(weight*p11*(1-p11)+(1-weight)*p01*(1-p01))
    state_covariance = nu**np.abs(lag[:,None]-lag[None,:])*variances[np.minimum(lag[:,None],lag[None,:])]
    covariance = state_covariance+2/strength*np.eye(last_lag+1)
    return covariance, nu**lag, variances


def exponential_q(rho, lam, eps, weight, strength):
    nu = 1-lam-eps
    a = weight*eps*(1-eps)+(1-weight)*lam*(1-lam)
    b = nu*(weight*eps*(1-lam)+(1-weight)*lam*(1-eps))
    return (2*(1-nu*rho)**2/(1-rho*rho)
            +strength*4*rho*rho*(a-b*rho*rho)/((1-rho*rho)*(1-nu*rho*rho)))


def symbolic_checks():
    lam, eps, weight, x = sp.symbols("lam eps weight x", real=True)
    nu = 1-lam-eps
    pi = lam/(lam+eps)
    v = 4*pi*(1-pi)
    m = 2*pi-1
    p01 = pi-pi*x
    p11 = pi+(1-pi)*x
    vv = 4*(weight*p11*(1-p11)+(1-weight)*p01*(1-p01))
    formula = v*(1-x*x)-4*m*(weight-pi)*(x-x*x)
    innovation = v*(1-nu*nu)+4*(eps-lam)*(weight-pi)*x
    aw = weight*eps*(1-eps)+(1-weight)*lam*(1-lam)
    checks = {
        "weighted_conditional_variance": sp.factor(vv-formula),
        "innovation_profile": sp.factor(vv-nu*nu*vv.subs(x,x/nu)-innovation),
        "first_innovation_equals_c_w": sp.factor(innovation.subs(x,nu)-4*aw),
        "stationary_innovation": sp.factor(innovation.subs(weight,pi)-v*(1-nu*nu)),
    }
    assert all(value == 0 for value in checks.values()), checks
    return {key:str(value) for key,value in checks.items()}


def main():
    max_coefficient = max_residual = max_information = max_innovation = 0.
    records = []
    dense_lag, long_lag, shown = 80, 512, 20
    for lam,eps in ((.2,.05),(.1,.1)):
        nu = 1-lam-eps
        pi = lam/(lam+eps)
        c = 4*pi*(1-pi)*(1-nu*nu)
        for strength in (.2,2.,20.):
            for name,weight in (("class_0",0.),("balanced",.5),("stationary",pi),("class_1",1.)):
                covariance, target, variances = direct_covariance(lam,eps,weight,strength,dense_lag)
                dense = np.linalg.solve(covariance,target)
                a,_,_,info,innovations = information_kernel(lam,eps,weight,strength,dense_lag)
                coefficient_error = float(np.max(np.abs(a-dense)))
                residual = float(np.max(np.abs(covariance@a-target)))
                information_error = float(abs(info[0]-target@dense))
                innovation_error = float(np.max(np.abs(innovations[1:]-(variances[1:]-nu*nu*variances[:-1]))))
                max_coefficient = max(max_coefficient,coefficient_error)
                max_residual = max(max_residual,residual)
                max_information = max(max_information,information_error)
                max_innovation = max(max_innovation,innovation_error)
                _,kappa,ratios,info,innovations = information_kernel(lam,eps,weight,strength,long_lag)
                optimized = minimize_scalar(lambda r:exponential_q(r,lam,eps,weight,strength),
                                            bounds=(0,nu),method="bounded",options={"xatol":1e-13})
                assert optimized.success
                rho = float(optimized.x)
                snr = float(2*np.sqrt(info[0]))
                geometric_snr = float(np.sqrt(4*strength/optimized.fun))
                gain_percent = 100*(snr/geometric_snr-1)
                assert gain_percent > -1e-9
                if abs(gain_percent)<1e-10:
                    gain_percent = 0.
                cc = 1+nu*nu+strength*c/2
                tail = 2*nu/(cc+np.sqrt(cc*cc-4*nu*nu))
                records.append({"lambda":lam,"epsilon":eps,"D":strength,"w":weight,"weight_name":name,
                    "R":2/strength,"nu":nu,"pi1":pi,"coefficient_lags":list(range(shown)),
                    "ratio_lags":list(range(1,shown+1)),"kappa":kappa[:shown].tolist(),
                    "adjacent_ratios":ratios[:shown].tolist(),"q_by_ratio_lag":innovations[1:shown+1].tolist(),
                    "J_by_coefficient_lag":info[:shown].tolist(),"J0":float(info[0]),
                    "effective_history":float(kappa.sum()),"snr_optimal":snr,
                    "best_exponential_rho":rho,"snr_best_exponential":geometric_snr,
                    "snr_relative_gain_percent":gain_percent,"stationary_wiener_tail_ratio":float(tail),
                    "best_exponential_kappa":(rho**np.arange(shown)).tolist(),
                    "dense_coefficient_max_error":coefficient_error,"dense_normal_equation_max_residual":residual})
    assert max_coefficient<1e-12 and max_residual<1e-12 and max_information<1e-12 and max_innovation<1e-12
    ordering=[]
    strengths=np.logspace(-7,7,15)
    for weight in (0.,.5,.8,1.):
        all_ratios=[]
        histories=[]
        for strength in strengths:
            _,kappa,ratios,_,_=information_kernel(.2,.05,weight,float(strength),300)
            all_ratios.append(ratios)
            histories.append(kappa.sum())
        all_ratios=np.array(all_ratios)
        assert np.all(np.diff(all_ratios,axis=0)<0)
        assert np.all(np.diff(histories)<0)
        ordering.append({"lambda":.2,"epsilon":.05,"w":weight,"D_grid":strengths.tolist(),
                         "last_lag":300,"all_adjacent_ratios_strictly_decrease":True,
                         "effective_histories":list(map(float,histories)),
                         "first_ratios":all_ratios[:,0].tolist(),
                         "weak_first_ratio":float(all_ratios[0,0]),"strong_first_ratio":float(all_ratios[-1,0])})
    result={"proof_status":"analytic_with_numerical_checks", "machine_checked":False,
        "metadata":{"script":"scripts/verify_general_weight_filters.py","cpu_threads":1,
                    "numpy_version":np.__version__,"dense_last_lag":dense_lag,"plot_last_lag":long_lag,
                    "plot_current_coefficient_normalization":1,"grid_fixed_before_execution":True,
                    "gain_zero_tolerance_percent":1e-10,
                    "scope":"White path-conditionally uncorrelated residual model; no real-data experiments."},
        "symbolic_identities":symbolic_checks(),
        "verification":{"cases":len(records),"max_coefficient_abs_error":max_coefficient,
                        "max_normal_equation_abs_residual":max_residual,"max_information_abs_error":max_information,
                        "max_innovation_abs_error":max_innovation,"ordering_parameter_sets":len(ordering),
                        "ordering_signal_levels":len(strengths),"ordering_ratios_per_signal":300,"all_checks_passed":True},
        "cases":records,"quality_ordering":ordering}
    output=ROOT/"results"/"probes"/"general_weight_verification.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["verification"],indent=2))
    print(f"Saved {output}")


if __name__=="__main__":
    main()
