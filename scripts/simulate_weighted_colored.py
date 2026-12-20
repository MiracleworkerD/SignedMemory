'Pre-specified sensitivity validation of class weights and residual persistence.'
from simulate_memory_law import exact_moments, simulate_states, ROOT
import json
import time
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize_scalar

def main():
    start=time.time(); records=[]
    lam,eps=.2,.05; nu=1-lam-eps; pi=lam/(lam+eps)
    rhos=np.linspace(0,.95,96); n,burn=200000,3000
    for ai,alpha in enumerate([0.,.4,.75,.9]):
        for di,d in enumerate([.02,.1,.5,2.,10.,50.]):
            means,variances=exact_moments(rhos,lam,eps,d)
            extra=2*d/(1-rhos**2)*2*alpha*rhos/(1-alpha*rhos)
            variances+=extra
            empirical=[]; seeds=[]; moment_errors=[]
            for rep in range(3):
                seed=202609130+ai*1000+di*10+rep; seeds.append(seed)
                rng=np.random.default_rng(seed); z=simulate_states(rng,n+burn,lam,eps,pi)
                innovations=rng.normal(size=n+burn)*np.sqrt(1-alpha*alpha)
                # Exact stationary initial residual, followed by the AR(1) recursion.
                innovations[0]=rng.normal()
                eta=lfilter([1.],[1.,-alpha],innovations)
                x=d*(2*z-1)+np.sqrt(2*d)*eta
                masks=[z[burn:]==i for i in [0,1]]
                cm=np.zeros_like(means); cv=np.zeros_like(variances)
                for j,r in enumerate(rhos):
                    h=lfilter([1.],[1.,-r],x)[burn:]
                    for i in [0,1]:
                        a=h[masks[i]]; cm[i,j]=a.mean(); cv[i,j]=a.var()
                empirical.append((cm,cv)); moment_errors.append(float(np.sqrt(np.mean(((cv-variances)/variances)**2))))
            for w in [0.,.5,pi,1.]:
                exact=(means[1]-means[0])/np.sqrt(w*variances[1]+(1-w)*variances[0])
                emp=np.array([(m[1]-m[0])/np.sqrt(w*v[1]+(1-w)*v[0]) for m,v in empirical])
                a=w*eps*(1-eps)+(1-w)*lam*(1-lam)
                b=nu*(w*eps*(1-lam)+(1-w)*lam*(1-eps))
                def q(r):
                    return 2*(1-r*nu)**2*(1+alpha*r)/((1-r*r)*(1-alpha*r))+d*4*r*r*(a-b*r*r)/((1-r*r)*(1-nu*r*r))
                # A dense global grid localizes every candidate; no assumption of general-weight convexity.
                grid=np.linspace(0,nu,10001); vals=q(grid); k=int(np.argmin(vals))
                candidates=[(0.,q(0.)),(nu,q(nu))]
                if 0<k<len(grid)-1:
                    fit=minimize_scalar(q,bounds=(grid[k-1],grid[k+1]),method='bounded',options={'xatol':1e-13})
                    candidates.append((float(fit.x),float(fit.fun)))
                optimum=min(candidates,key=lambda a:a[1])[0]
                records.append(dict(alpha=alpha,lambda_=lam,epsilon=eps,D=d,w=w,seeds=seeds,rhos=rhos.tolist(),exact_snr=exact.tolist(),empirical_snr_mean=emp.mean(0).tolist(),empirical_snr_std=emp.std(0,ddof=1).tolist(),rho_star_exact=optimum,rho_star_empirical_by_seed=rhos[emp.argmax(1)].tolist(),variance_rms_relative_by_seed=moment_errors))
            print(f'alpha={alpha}, D={d} complete',flush=True)
    dest=ROOT/'results/probes/weighted_colored_synthetic.json'
    dest.write_text(json.dumps({'metadata':{'lambda':lam,'epsilon':eps,'n_effective':n,'burn_in':burn,'replicates':3,'total_effective_steps':4*6*3*n,'noise':'stationary Gaussian AR(1), unit marginal variance before sqrt(2D) scaling','design':'Fixed simulation design; no real-data fitting or selection','seconds':time.time()-start},'records':records},indent=2)+'\n')
if __name__=='__main__': main()
