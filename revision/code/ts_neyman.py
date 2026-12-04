"""Algorithm 1 of Morikawa, Pervin & Kim (2026), arXiv:2606.08418.

Binary finite-population implementation. All acquired outcomes contribute to
ordinary weighted stratum means. This adaptive estimator is assessed by its
unconditional bias and MSE; no fixed-allocation variance formula is assigned.
"""
from __future__ import annotations
import argparse,csv,json,time,itertools
from pathlib import Path
import numpy as np
from numba import njit,prange,set_num_threads,get_num_threads
from scipy.stats import f as f_distribution,hypergeom,norm
RESEARCH=Path(__file__).resolve().parents[2]
OUTPUT=RESEARCH/'revision'/'results'/'ts_neyman'
M0=2; NU0=2.; S0SQ=.25

@njit(cache=True,parallel=True)
def simulate(populations,events,budget,seeds,m0=M0,nu0=NU0,s0sq=S0SQ):
    """Sequential unseen-label urn draws, equivalent to uniform unseen indices."""
    reps=len(seeds);out=np.empty(reps);allocation=np.empty((reps,2),np.int64)
    successes=np.empty((reps,2),np.int64);size=populations[0]+populations[1]
    for rep in prange(reps):
        np.random.seed(seeds[rep])
        n=np.zeros(2,np.int64);k=np.zeros(2,np.int64)
        for h in range(2):
            for j in range(min(m0,populations[h])):
                if np.random.random()<(events[h]-k[h])/(populations[h]-n[h]):k[h]+=1
                n[h]+=1
        for t in range(n[0]+n[1],budget):
            if n[0]==populations[0]:chosen=1
            elif n[1]==populations[1]:chosen=0
            else:
                # (n-1)*unbiased sample variance = k*(n-k)/n for binary data.
                a0=nu0*s0sq+k[0]*(n[0]-k[0])/n[0]
                a1=nu0*s0sq+k[1]*(n[1]-k[1])/n[1]
                v0=a0/np.random.chisquare(nu0+n[0]-1)
                v1=a1/np.random.chisquare(nu0+n[1]-1)
                gain0=populations[0]**2*v0/(n[0]*(n[0]+1))
                gain1=populations[1]**2*v1/(n[1]*(n[1]+1))
                if gain0>gain1:chosen=0
                elif gain1>gain0:chosen=1
                else:chosen=0 if np.random.random()<.5 else 1
            if np.random.random()<(events[chosen]-k[chosen])/(populations[chosen]-n[chosen]):k[chosen]+=1
            n[chosen]+=1
        out[rep]=(populations[0]*k[0]/n[0]+populations[1]*k[1]/n[1])/size
        allocation[rep,:]=n;successes[rep,:]=k
    return out,allocation,successes


def exact_small(populations,events,budget,m0=M0,nu0=NU0,s0sq=S0SQ):
    """Enumerate binary paths, integrating posterior choices with exact F CDFs."""
    ns=[min(m0,int(x)) for x in populations];states={}
    for k0 in range(ns[0]+1):
        for k1 in range(ns[1]+1):
            prob=hypergeom.pmf(k0,populations[0],events[0],ns[0])*hypergeom.pmf(k1,populations[1],events[1],ns[1])
            if prob>0:states[(ns[0],k0,ns[1],k1)]=float(prob)
    for t in range(sum(ns),budget):
        nxt={}
        for (n0,k0,n1,k1),prob in states.items():
            n=[n0,n1];k=[k0,k1]
            if n0==populations[0]:p0=0.
            elif n1==populations[1]:p0=1.
            else:
                c=[populations[h]**2*(nu0*s0sq+k[h]*(n[h]-k[h])/n[h])/(n[h]*(n[h]+1)) for h in range(2)]
                df=[nu0+n[h]-1 for h in range(2)]
                p0=float(f_distribution.cdf(c[0]/c[1]*df[1]/df[0],df[0],df[1]))
            for h,ph in [(0,p0),(1,1-p0)]:
                if ph==0:continue
                py=(events[h]-k[h])/(populations[h]-n[h])
                for y,yp in [(0,1-py),(1,py)]:
                    if yp==0:continue
                    nn=n.copy();kk=k.copy();nn[h]+=1;kk[h]+=y
                    st=(nn[0],kk[0],nn[1],kk[1]);nxt[st]=nxt.get(st,0)+prob*ph*yp
        states=nxt
    N=sum(populations);p=sum(events)/N
    values=np.array([(populations[0]*k0/n0+populations[1]*k1/n1)/N for n0,k0,n1,k1 in states]);weights=np.array(list(states.values()));err=values-p
    return {'mass':float(weights.sum()),'mean':float(weights@values),'bias':float(weights@err),'mse':float(weights@(err**2)),'second_error_variance':float(weights@(err**4)-(weights@(err**2))**2),'states':len(states)}


def checks(threads):
    seed=np.random.SeedSequence(726051).generate_state(20000)
    cases=[]
    for pop,event,b in [(np.array([8,12]),np.array([2,7]),8),(np.array([9,7]),np.array([0,3]),10)]:
        exact=exact_small(pop,event,b);est,n,k=simulate(pop,event,b,seed)
        errors=est-event.sum()/pop.sum();squared=errors**2
        se_mean=np.std(errors,ddof=1)/np.sqrt(len(seed));se_mse=np.sqrt(exact['second_error_variance']/len(seed))
        assert abs(exact['mass']-1)<1e-12
        assert abs(float(est.mean())-exact['mean'])<6*se_mean+1e-12
        assert abs(float(squared.mean())-exact['mse'])<6*se_mse+1e-12
        assert np.all(n.sum(1)==b) and np.all(n<=pop)
        assert np.all(k<=event) and np.all(n-k<=pop-event)
        cases.append({'populations':pop.tolist(),'events':event.tolist(),'budget':b,'exact':exact,'replicates':len(seed),'mc_bias':float(errors.mean()),'mc_mse':float(squared.mean()),'mean_check_z':float((est.mean()-exact['mean'])/se_mean),'mse_check_z':float((squared.mean()-exact['mse'])/se_mse)})
    pop=np.array([7,9]);ev=np.array([2,5]);smallseeds=seed[:100]
    est,n,k=simulate(pop,ev,16,smallseeds);assert np.all(est==7/16) and np.all(n==pop) and np.all(k==ev)
    for ev in [np.array([0,0]),pop.copy()]:
        est,n,k=simulate(pop,ev,8,smallseeds);assert np.all(est==ev.sum()/pop.sum())
    set_num_threads(1);one=simulate(pop,np.array([2,5]),10,smallseeds)
    set_num_threads(threads);many=simulate(pop,np.array([2,5]),10,smallseeds)
    assert all(np.array_equal(a,b) for a,b in zip(one,many))
    # Known-variance marginal-gain allocation agrees with exhaustive integer minima.
    for pops,variances,total in [([8,11],[.1,.2],10),([12,7],[.24,.02],12),([5,9],[0.,.17],9)]:
        n=np.array([1,1]);w=np.array(pops,dtype=float)**2*np.array(variances)
        for _ in range(total-2):
            gain=w/(n*(n+1));gain[n==pops]=-np.inf;n[np.argmax(gain)]+=1
        objective=lambda n0:w[0]/n0+w[1]/(total-n0)
        vals=[objective(j) for j in range(max(1,total-pops[1]),min(pops[0],total-1)+1)]
        assert abs(objective(n[0])-min(vals))<1e-10
    report={'algorithm':'Morikawa et al. 2026 Algorithm 1','parameters':{'m0':M0,'nu0':NU0,'s0sq':S0SQ},'small_population_checks':cases,'full_census_exact':True,'constant_population_exact':True,'thread_count_reproducible':True,'known_variance_greedy_matches_exhaustive':True,'seed':726051}
    dest=RESEARCH/'revision'/'checks'/'ts_neyman.json';dest.write_text(json.dumps(report,indent=2));return report


def run(reps,threads):
    OUTPUT.mkdir(parents=True,exist_ok=True);ledger=json.loads((RESEARCH/'data/cost_model.json').read_text());rows=[];records=[];all_est=[];all_alloc=[];all_seeds=[]
    for mid,model in enumerate(['pde2d','oscillator','epidemic']):
        data=np.load(RESEARCH/'data'/f'{model}.npz');N=len(data['high'])
        for qid,quality in enumerate(['accurate','coarse']):
            for tail in [.1,.03,.01,.003]:
                threshold=float(np.quantile(data['design_high'],1-tail,method='linear'));y=data['high']>threshold;z=data[quality]>threshold
                pop=np.array([np.sum(~z),np.sum(z)],dtype=np.int64);ev=np.array([np.sum(y&~z),np.sum(y&z)],dtype=np.int64);p=float(y.mean())
                screen=int(np.ceil(N*ledger[model][quality]/ledger[model]['high']))
                for fraction in [.25,.5]:
                    B=int(round(N*fraction));calls=B-screen;assert calls>=sum(np.minimum(pop,M0)) and calls<=N
                    seeds=np.random.SeedSequence([2026120419,mid,qid,int(round(tail*1e6)),int(fraction*100)]).generate_state(reps)
                    start=time.perf_counter();est,alloc,k=simulate(pop,ev,calls,seeds);elapsed=time.perf_counter()-start
                    err=est-p;sq=err**2;direct=p*(1-p)*(N-B)/(B*(N-1));ratio=sq/direct;se=float(np.std(ratio,ddof=1)/np.sqrt(reps));z975=float(norm.ppf(.975));mean=float(ratio.mean());bias_se=float(np.std(err,ddof=1)/np.sqrt(reps))
                    tag=f'{model}_{quality}_p{tail:g}_b{fraction:g}';np.savez_compressed(OUTPUT/(tag+'.npz'),estimates=est,allocation=alloc,successes=k,seeds=seeds,populations=pop,events=ev,budget=B,screen_cost=screen,reference_calls=calls,threshold=threshold,event_probability=p,direct_variance=direct)
                    row={'configuration':tag,'model':model,'surrogate':quality,'tail_design':tail,'budget_fraction':fraction,'population_size':N,'event_count':int(y.sum()),'event_probability':p,'threshold':threshold,'negative_size':int(pop[0]),'positive_size':int(pop[1]),'negative_events':int(ev[0]),'positive_events':int(ev[1]),'budget':B,'screen_cost':screen,'reference_calls':calls,'replicates':reps,'m0':M0,'nu0':NU0,'s0sq':S0SQ,'bias':float(err.mean()),'bias_se':bias_se,'bias_ci_lower':float(err.mean()-z975*bias_se),'bias_ci_upper':float(err.mean()+z975*bias_se),'mse':float(sq.mean()),'mse_ratio':mean,'mse_ratio_se':se,'mse_ratio_ci_lower':max(0.,mean-z975*se),'mse_ratio_ci_upper':mean+z975*se,'direct_variance':direct,'mean_negative_samples':float(alloc[:,0].mean()),'mean_positive_samples':float(alloc[:,1].mean()),'simulation_wall_seconds':elapsed,'threads':threads,'certificate':'none'}
                    row['all_observed_errors_zero']=bool(np.all(sq==0))
                    row['zero_error_mse_ratio_upper95']=float((1-.05**(1/reps))*max(p,1-p)**2/direct) if np.all(sq==0) else np.nan
                    if np.all(sq==0):row['mse_ratio_ci_upper']=np.nan
                    rows.append(row);all_est.append(est);all_alloc.append(alloc);all_seeds.append(seeds);records.append({'configuration':tag,'row':len(rows)-1})
                    with (OUTPUT/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
                    print(f'{len(rows):02d}/48 {tag}: MSE ratio {mean:.5f} ± {1.96*se:.5f}; bias {err.mean():.3g}; {elapsed:.1f}s',flush=True)
    np.save(OUTPUT/'estimates.npy',np.stack(all_est));np.savez_compressed(OUTPUT/'replicates.npz',estimates=np.stack(all_est),allocations=np.stack(all_alloc),seeds=np.stack(all_seeds));(OUTPUT/'configuration_order.json').write_text(json.dumps(records,indent=2))
    (OUTPUT/'run.json').write_text(json.dumps({'configurations':len(rows),'replicates_each':reps,'threads':threads,'parameters':{'m0':M0,'nu0':NU0,'s0sq':S0SQ},'source':'https://arxiv.org/html/2606.08418v1#alg1','uncertainty':'Across independent replicate clusters, normal Monte Carlo confidence intervals from sample variance of squared errors. One final estimate per cluster. These intervals concern estimated MSE, not finite-sample coverage of the population mean.','estimator':'Ordinary weighted adaptive stratum means, as Algorithm 1 study; no conditional-variance certificate.','cost':'Every distinct reference label charged once; full-population cheap screen charged using frozen cost_model.json; no certified runtime gain claimed.'},indent=2))
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--replicates',type=int,default=1000);ap.add_argument('--threads',type=int,default=8);ap.add_argument('--checks-only',action='store_true');args=ap.parse_args();set_num_threads(args.threads)
    report=checks(args.threads);print('All TS-Neyman checks passed',flush=True)
    if not args.checks_only:run(args.replicates,args.threads)
