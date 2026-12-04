"""Replay independent audits and production samples on fixed scientific ensembles."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ.setdefault(key,'1')
from pathlib import Path
import argparse,json,time,hashlib,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta
from certificate import audit_rectangle,optimize_allocation,ratio_upper_exact
ROOT=Path(__file__).resolve().parents[1]
METHODS=['Minimax certificate','Upper-variance Neyman','Smoothed plug-in','Proportional','Oracle']


def neyman(weights,variances,total,sizes):
    w=np.asarray(weights);N=np.asarray(sizes);v=np.asarray(variances)
    a=w*np.sqrt(v*np.divide(N,N-1,out=np.ones(2),where=N>1)); target=total*a[0]/a.sum() if a.sum()>0 else total*w[0]
    lower=max(1,total-int(N[1]));upper=min(int(N[0]),total-1)
    k=int(np.clip(np.floor(target),lower,upper))
    def obj(j):return float(np.sum(w*w*v*np.divide(N-np.array([j,total-j]),np.array([j,total-j])*(N-1),out=np.zeros(2),where=N>1)))
    k=min({k,min(upper,k+1)},key=obj);return np.array([k,total-k])

def variance(w,theta,n,sizes):
    n=np.asarray(n);sizes=np.asarray(sizes)
    return np.sum(np.asarray(w)**2*np.asarray(theta)*(1-np.asarray(theta))*np.divide(sizes-n,n*(sizes-1),out=np.zeros_like(n,dtype=float),where=sizes>1),axis=-1)

def job(spec):
    model,quality,tail,fraction,m,reps,production_reps=spec
    metadata=json.loads((ROOT/'data'/'metadata.json').read_text())
    if model=='pde2d':metadata[model]=json.loads((ROOT/'data'/'pde2d_metadata.json').read_text())['pde2d']
    meta=metadata[model];d=np.load(ROOT/'data'/f'{model}.npz');N=len(d['high'])
    threshold=float(np.quantile(d['design_high'],1-tail,method='linear'))
    y=d['high']>threshold;b=d[quality]>threshold; sizes=np.array([np.sum(~b),np.sum(b)],int)
    if min(sizes)<2:return {'skip':list(spec),'reason':'stratum too small'}
    events=np.array([y[~b].sum(),y[b].sum()],int);theta=events/sizes;w=sizes/N;p=float(y.mean());B=int(round(N*fraction))
    ledger=json.loads((ROOT/'data'/'cost_model.json').read_text())[model]; cH=ledger['high']; cL=ledger[quality];cheap=int(np.ceil(N*cL/cH))
    total=B-cheap-m
    if total<2:return {'skip':list(spec),'reason':'screen and audit exhaust budget','cheap':cheap}
    m0=int(round(.9*m));counts=np.array([m0,m-m0]);
    seed=np.random.SeedSequence([927135,{'pde2d':0,'oscillator':1,'epidemic':2}[model],int(quality=='coarse'),int(round(tail*1e6)),int(fraction*100),m])
    rng=np.random.default_rng(seed);audit=rng.binomial(counts,theta,size=(reps,2));unique,inverse=np.unique(audit,axis=0,return_inverse=True)
    allocations=np.zeros((len(unique),len(METHODS),2),int);bounds=np.full((len(unique),len(METHODS)),np.nan);predicted=np.full_like(bounds,np.nan);times=[];exactchecks=[]
    # Fixed overhead reserve in seconds, additional to simulator work; this is
    # a measured-cost scenario, not a deterministic operating-system guarantee.
    overhead=.1;Bwall=B+int(np.ceil(overhead/cH));wallbounds=np.full(len(unique),np.inf)
    basevar=p*(1-p)/B*(N-B)/(N-1)
    for j,success in enumerate(unique):
        start=time.perf_counter();box=audit_rectangle(success,counts)
        opt=optimize_allocation(w,box,total,B,stratum_sizes=sizes)
        allocations[j,0]=[opt['n0'],opt['n1']];bounds[j,0]=opt['ratio_upper'];exactchecks.append(opt['exact_checks'])
        if Bwall<N:wallbounds[j]=ratio_upper_exact(w,box,allocations[j,0],Bwall,stratum_sizes=sizes)['upper']
        times.append(time.perf_counter()-start)
        vmax=np.maximum(box[:,0]*(1-box[:,0]),box[:,1]*(1-box[:,1]));vmax[(box[:,0]<=.5)&(box[:,1]>=.5)]=.25
        allocations[j,1]=neyman(w,vmax,total,sizes)
        est=(success+.5)/(counts+1);allocations[j,2]=neyman(w,est*(1-est),total,sizes)
        for k in [1,2]:bounds[j,k]=ratio_upper_exact(w,box,allocations[j,k],B,stratum_sizes=sizes)['upper']
        ep=float(w@est);predicted[j,2]=float(variance(w,est,allocations[j,2],sizes)/(ep*(1-ep)/B*(N-B)/(N-1)))
        # Unaudited designs use the production budget without audit costs.
        unaudited=B-cheap
        prop0=int(np.clip(round(unaudited*w[0]),max(1,unaudited-sizes[1]),min(sizes[0],unaudited-1)))
        allocations[j,3]=[prop0,unaudited-prop0]
        allocations[j,4]=neyman(w,theta*(1-theta),unaudited,sizes)
    alloc=allocations[inverse];bound=bounds[inverse];pred=predicted[inverse];rtrue=variance(w,theta,alloc,sizes)/basevar
    # Sampling independent production sets without replacement is equivalent to
    # drawing hypergeometric success counts in each fixed stratum.
    errors=np.empty((reps,len(METHODS),production_reps))
    for k in range(len(METHODS)):
        n=alloc[:,k,:]
        sampled=rng.hypergeometric(events[None,:,None],(sizes-events)[None,:,None],n[:,:,None],size=(reps,2,production_reps))
        estimates=np.sum(w[None,:,None]*sampled/n[:,:,None],axis=1);errors[:,k,:]=estimates-p
    empirical_mse=np.mean(errors**2,axis=(0,2))/basevar
    tag=f'{model}_{quality}_p{tail:g}_b{fraction:g}_m{m}'
    np.savez_compressed(ROOT/'results'/'raw'/f'{tag}.npz',audit=audit,allocation=alloc,upper_ratio=bound,true_ratio=rtrue,predicted_ratio=pred,production_errors=errors,wall_upper_ratio=wallbounds[inverse],unique_seconds=np.array(times),unique_audit=unique)
    rows=[]
    for k,name in enumerate(METHODS):
        approved=bound[:,k]<=1.;harmful=rtrue[:,k]>1+1e-10;plugin_approved=pred[:,k]<=1
        rows.append({'model':model,'surrogate':quality,'tail_design':tail,'threshold':threshold,'population_size':N,'event_count':int(y.sum()),'event_probability':p,'surrogate_probability':float(b.mean()),'false_negative_count':int(np.sum(y&~b)),'false_positive_count':int(np.sum(~y&b)),'theta0':theta[0],'theta1':theta[1],'budget':B,'budget_fraction':fraction,'audit_budget':m,'audit_negative':int(counts[0]),'audit_positive':int(counts[1]),'screen_cost':cheap,'production_budget':total if k<3 else B-cheap,'method':name,'replicates':reps,'production_reps':production_reps,'approval_count':int(approved.sum()),'approval_rate':float(approved.mean()),'false_approval_count':int(np.sum(approved&harmful)),'harmful_count':int(harmful.sum()),'harmful_rate':float(harmful.mean()),'mean_true_ratio':float(rtrue[:,k].mean()),'median_true_ratio':float(np.median(rtrue[:,k])),'p95_true_ratio':float(np.quantile(rtrue[:,k],.95)),'empirical_mse_ratio':float(empirical_mse[k]),'mean_bias':float(np.mean(errors[:,k,:])),'mean_upper_ratio':float(np.nanmean(bound[:,k])) if k<3 else np.nan,'approved_mean_true_ratio':float(np.mean(rtrue[approved,k])) if approved.any() else np.nan,'plugin_approval_count':int(plugin_approved.sum()),'plugin_false_approval_count':int(np.sum(plugin_approved&harmful)),'overhead_reserve_seconds':overhead,'wall_comparator_budget':Bwall,'wall_approval_count':int(np.sum((wallbounds[inverse]<=1)&(np.array(times)[inverse]<=overhead))) if k==0 else 0,'median_allocator_seconds':float(np.median(times)),'max_allocator_seconds':float(max(times)),'unique_audits':len(unique),'exact_checks_max':max(exactchecks),'surrogate_relative_bias':float((b.mean()-p)/p),'surrogate_mse_ratio':float((b.mean()-p)**2/basevar),'reference_per_case_seconds':cH,'cheap_per_case_seconds':cL})
    return {'rows':rows,'tag':tag}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--replicates',type=int,default=1000);ap.add_argument('--production-reps',type=int,default=10);ap.add_argument('--models',nargs='+',default=['pde2d','oscillator','epidemic']);ap.add_argument('--output',default='summary.csv');args=ap.parse_args()
    (ROOT/'results'/'raw').mkdir(parents=True,exist_ok=True)
    specs=[(model,q,t,b,m,args.replicates,args.production_reps) for model in args.models for q in ['accurate','coarse'] for t in [.1,.03,.01,.003] for b in [.25,.5] for m in [128,512,2048]]
    start=time.perf_counter();rows=[];skipped=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,res in enumerate(pool.map(job,specs)):
            if 'rows'in res:rows.extend(res['rows'])
            else:skipped.append(res)
            print(f'{i+1}/{len(specs)} {res.get("tag",res.get("reason"))}',flush=True)
    if rows:
        with (ROOT/'results'/args.output).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    (ROOT/'results'/(args.output.replace('.csv','_run.json'))).write_text(json.dumps({'arguments':vars(args),'elapsed_seconds':time.perf_counter()-start,'configurations':len(specs),'skipped':skipped,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    print('elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
