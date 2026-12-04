"""Paired finite-population policy experiments with all paths retained."""
from __future__ import annotations
import argparse,csv,json,os,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from audit_policy import run_policy,neyman_remaining,clear_cache,_quota
from sequential_certificate import conditional_variance,production_estimate,audit_region
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
import certificate as old
POLICIES=[('adaptive','adaptive',512),('proportional','proportional',512),('uniform','adaptive_uniform',512),('adaptive_plugin','adaptive_plugin',512),('fixed128','fixed_certified',128),('fixed512','fixed_certified',512),('fixed2048','fixed_certified',2048),('plugin512','fixed_plugin',512),('fixed_hg512','fixed_certified_hg',512),('discard512','fixed_certified',512)]

def conditions(large=False):
    ledger=json.loads((ROOT/'data/cost_model.json').read_text());out=[]
    for model in (['pde2d_large'] if large else ['pde2d','oscillator','epidemic']):
        path=ROOT/'revision/data/pde2d_large.npz' if large else ROOT/'data'/f'{model}.npz'
        d=np.load(path);N=len(d['high']);cost=ledger['pde2d' if large else model]
        for quality in ['accurate','coarse']:
            for tail in ([.1,.03,.01,.003,.001,.0003] if large else [.1,.03,.01,.003]):
                threshold=float(np.quantile(d['design_high'],1-tail,method='linear'));y=d['high']>threshold;z=d[quality]>threshold
                sizes=[int((~z).sum()),int(z.sum())];events=[int((y&~z).sum()),int((y&z).sum())]
                for bf in [.25,.5]:
                    out.append(dict(model=model,quality=quality,tail=tail,threshold=threshold,N=N,sizes=sizes,events=events,B=int(N*bf),budget_fraction=bf,screen=int(np.ceil(N*cost[quality]/cost['high']))))
    return out

def one_job(args):
    cfg,reps,outpath,index,fresh=args;start=time.perf_counter();sizes=np.array(cfg['sizes']);events=np.array(cfg['events']);N=int(sizes.sum());p=events.sum()/N;B=cfg['B'];screen=cfg['screen'];direct=p*(1-p)/B*(N-B)/(N-1)
    policies=list(POLICIES)+[(f'{name}_half',policy,aud) for name,policy,aud in POLICIES[:4]]
    policies += [('proportional_uniform','proportional_uniform',512),('proportional_plugin','proportional_plugin',512),('proportional_uniform_half','proportional_uniform',512),('proportional_plugin_half','proportional_plugin',512)]
    arrays={name:dict(audit=np.zeros((reps,2),int),success=np.zeros((reps,2),int),allocation=np.zeros((reps,2),int),upper=np.zeros(reps),ratio=np.zeros(reps),coverage=np.zeros(reps,bool),stages=np.zeros(reps,int),error=np.zeros((reps,10))) for name,_,_ in policies}
    slug=f"{cfg['model']}_{cfg['quality']}_{cfg['tail']}_{cfg['budget_fraction']}"
    previous=Path(outpath)/(slug+'.npz');complete=set()
    if previous.exists() and not fresh:
        saved=np.load(previous)
        for name in arrays:
            if name+'__ratio' in saved and len(saved[name+'__ratio'])==reps:
                for key in arrays[name]:arrays[name][key]=saved[name+'__'+key]
                complete.add(name)
    for rep in range(reps):
        rng=np.random.default_rng(np.random.SeedSequence([2026120327,index,rep]))
        positions=[np.sort(rng.choice(sizes[h],size=events[h],replace=False)) for h in (0,1)]
        for j,(name,policy,aud) in enumerate(policies):
            if name in complete:continue
            cursor=np.zeros(2,int)
            def observe(h,c):
                lo=cursor[h];cursor[h]+=c
                return int(np.searchsorted(positions[h],cursor[h])-np.searchsorted(positions[h],lo))
            target=.5 if name.endswith('_half') else 1.
            if name=='discard512':
                m=_quota(aud,sizes);k=np.array([observe(h,int(m[h])) for h in (0,1)])
                reg=audit_region(sizes,k,m);bounds=np.array(reg['total_bounds']);box=bounds/sizes[:,None]
                result=old.optimize_allocation(sizes/N,box,B-screen-int(m.sum()),B,stratum_sizes=sizes)
                n=np.array([result['n0'],result['n1']]);U=result['ratio_upper'];stages=1
                rate=events/sizes
                var=float(np.sum((sizes/N)**2*rate*(1-rate)*(sizes-n)/(n*(sizes-1))))
                yrng=np.random.default_rng(np.random.SeedSequence([2026120328,index,rep,j]))
                ys=np.stack([yrng.hypergeometric(events[h],sizes[h]-events[h],n[h],size=10) for h in (0,1)],axis=1)
                estimates=(ys/n*(sizes/N)).sum(1)
            else:
                result=run_policy(sizes,B,screen,observe,policy=policy,target=target,fixed_audit=aud)
                m=np.array(result['audit_counts']);k=np.array(result['audit_successes']);n=np.array(result['allocation']);U=result['upper_ratio'];bounds=np.array(result['total_bounds']);stages=len(result['stages'])
                var=conditional_variance(sizes,events,k,m,n)
                yrng=np.random.default_rng(np.random.SeedSequence([2026120328,index,rep,j]))
                L=sizes-m;remaining=events-k
                ys=np.stack([yrng.hypergeometric(remaining[h],L[h]-remaining[h],n[h],size=10) if n[h] else np.zeros(10,int) for h in (0,1)],axis=1)
                estimates=(k.sum()+np.sum(np.divide(L*ys,n,out=np.zeros_like(ys,dtype=float),where=n>0),axis=1))/N
            a=arrays[name];a['audit'][rep]=m;a['success'][rep]=k;a['allocation'][rep]=n;a['upper'][rep]=U;a['ratio'][rep]=var/direct;a['coverage'][rep]=np.all((events>=bounds[:,0])&(events<=bounds[:,1]));a['stages'][rep]=stages;a['error'][rep]=estimates-p
        if rep%100==0:pass
    output=Path(outpath);output.mkdir(parents=True,exist_ok=True);rows=[]
    slug=f"{cfg['model']}_{cfg['quality']}_{cfg['tail']}_{cfg['budget_fraction']}"
    for name,_,_ in policies:
        a=arrays[name];target=.5 if name.endswith('_half') else 1.;rat=a['ratio'];U=a['upper'];approve=U<=target
        row=dict(cfg,method=name,reps=reps,target=target,p=p,direct_variance=direct,approval_rate=float(approve.mean()),false_approval=int(np.sum(approve&(rat>target+1e-9))),harmful=int(np.sum(rat>1+1e-9)),coverage_failures=int(np.sum(~a['coverage'])),bound_failures=int(np.sum(rat>U+1e-9)),mean_ratio=float(rat.mean()),ratio_se=float(rat.std(ddof=1)/np.sqrt(reps)),mean_audit=float(a['audit'].sum(1).mean()),median_audit=float(np.median(a['audit'].sum(1))),mean_stages=float(a['stages'].mean()),empirical_mse_ratio=float(np.mean(a['error']**2)/direct),bias=float(a['error'].mean()),bias_mcse=float(np.sqrt(np.mean(rat)*direct/(reps*10))))
        rows.append(row)
    # Fixed no-audit proportional estimator and direct SRS have analytic MSE.
    for name,n in [('unaudited_proportional',_quota(B-screen,sizes,negative_fraction=sizes[0]/N))]:
        n[0]=int(np.clip(n[0],max(1,B-screen-sizes[1]),min(sizes[0],B-screen-1)));n[1]=B-screen-n[0]
        var=conditional_variance(sizes,events,[0,0],[0,0],n)
        rows.append(dict(cfg,method=name,reps=0,target=1.,p=p,direct_variance=direct,approval_rate=np.nan,false_approval=0,harmful=int(var>direct),coverage_failures=0,bound_failures=0,mean_ratio=var/direct,ratio_se=0.,mean_audit=0.,median_audit=0.,mean_stages=0.,empirical_mse_ratio=var/direct,bias=0.,bias_mcse=0.))
    np.savez_compressed(output/(slug+'.npz'),**{f'{name}__{key}':v for name,a in arrays.items() for key,v in a.items()},config=json.dumps(cfg))
    (output/(slug+'.json')).write_text(json.dumps(rows,indent=2));clear_cache()
    return rows,time.perf_counter()-start,slug

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=1000);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--large',action='store_true');ap.add_argument('--limit',type=int);ap.add_argument('--resume',action='store_true');ap.add_argument('--fresh',action='store_true');args=ap.parse_args()
    conf=conditions(args.large);conf=conf[:args.limit] if args.limit else conf
    out=ROOT/'revision/results'/('sequential_large' if args.large else 'sequential');out.mkdir(parents=True,exist_ok=True)
    rows=[];jobs=[]
    for i,cfg in enumerate(conf):
        slug=f"{cfg['model']}_{cfg['quality']}_{cfg['tail']}_{cfg['budget_fraction']}";path=out/(slug+'.json')
        if args.resume and path.exists():rows.extend(json.loads(path.read_text()))
        else:jobs.append((cfg,args.reps,str(out),i+(1000 if args.large else 0),args.fresh))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures=[ex.submit(one_job,j) for j in jobs]
        for f in as_completed(futures):
            result,seconds,slug=f.result();rows.extend(result);print(slug,'completed in',round(seconds,1),'s',flush=True)
    rows.sort(key=lambda r:(r['model'],r['quality'],r['tail'],r['budget_fraction'],r['method']))
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Completed',len(conf),'conditions and',len(rows),'method rows.',flush=True)
if __name__=='__main__':main()
