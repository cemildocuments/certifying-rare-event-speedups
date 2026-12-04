"""Independently reconstruct finite-ensemble sampling and validate saved results."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.stats import beta
from run_study import neyman

ROOT=Path(__file__).resolve().parents[1]
METHODS=['Minimax certificate','Upper-variance Neyman','Smoothed plug-in','Proportional','Oracle']


def independent_variance(weights,theta,allocation,sizes):
    factor=np.divide(sizes/np.asarray(allocation)-1,sizes-1,
                     out=np.zeros_like(allocation,dtype=float),where=sizes>1)
    return np.sum(np.asarray(weights)**2*theta*(1-theta)*factor,axis=-1)


def main():
    with (ROOT/'results/summary.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    primary=[r for r in rows if r['method']=='Minimax certificate']
    assert len(primary)==144 and len(rows)==720
    total=box_misses=ratio_failures=covered_failures=false_approvals=approvals=same_alloc=0
    summaries={(r['model'],r['surrogate'],float(r['tail_design']),float(r['budget_fraction']),int(r['audit_budget']),r['method']):r for r in rows}
    for row in primary:
        model=row['model'];quality=row['surrogate'];tail=float(row['tail_design']);fraction=float(row['budget_fraction']);m=int(row['audit_budget'])
        with np.load(ROOT/'data'/f'{model}.npz') as data:
            threshold=np.quantile(data['design_high'],1-tail,method='linear')
            labels=data['high']>threshold; proxy=data[quality]>threshold
        sizes=np.array([sum(~proxy),sum(proxy)]); events=np.array([sum(labels[~proxy]),sum(labels[proxy])])
        theta=events/sizes;weights=sizes/sizes.sum();p=labels.mean();budget=int(row['budget'])
        base=p*(1-p)*(len(labels)-budget)/(budget*(len(labels)-1))
        assert int(row['event_count'])==int(labels.sum())
        path=ROOT/'results/raw'/f'{model}_{quality}_p{tail:g}_b{fraction:g}_m{m}.npz'
        raw=np.load(path);alloc=raw['allocation'];audits=raw['audit'];counts=np.array([int(row['audit_negative']),int(row['audit_positive'])])
        assert np.all(alloc>=1) and np.all(alloc<=sizes)
        ratios=independent_variance(weights,theta,alloc,sizes)/base
        np.testing.assert_allclose(ratios,raw['true_ratio'],rtol=2e-12,atol=1e-14)
        seed=[927135,{'pde2d':0,'oscillator':1,'epidemic':2}[model],int(quality=='coarse'),int(round(tail*1e6)),int(fraction*100),m]
        rng=np.random.default_rng(np.random.SeedSequence(seed))
        np.testing.assert_array_equal(rng.binomial(counts,theta,size=audits.shape),audits)
        for j,method in enumerate(METHODS):
            n=alloc[:,j,:]
            successes=rng.hypergeometric(events[None,:,None],(sizes-events)[None,:,None],n[:,:,None],size=(len(n),2,raw['production_errors'].shape[-1]))
            errors=np.sum(weights[None,:,None]*successes/n[:,:,None],axis=1)-p
            np.testing.assert_array_equal(errors,raw['production_errors'][:,j,:])
            record=summaries[(model,quality,tail,fraction,m,method)]
            np.testing.assert_allclose(float(record['mean_true_ratio']),ratios[:,j].mean(),rtol=2e-12,atol=1e-14)
            assert int(record['approval_count'])==int(np.sum(raw['upper_ratio'][:,j]<=1))
        # Independent, vectorized binomial confidence rectangle construction.
        lo=beta.ppf(.05/4,audits,counts-audits+1);hi=beta.ppf(1-.05/4,audits+1,counts-audits)
        lo[audits==0]=0;hi[audits==counts]=1
        lo=np.maximum(0,np.nextafter(lo-1e-12,-np.inf));hi=np.minimum(1,np.nextafter(hi+1e-12,np.inf))
        covered=np.all((theta>=lo)&(theta<=hi),axis=1)
        fail=ratios[:,0]>raw['upper_ratio'][:,0]+1e-9
        accepted=raw['upper_ratio'][:,0]<=1
        total+=len(audits);box_misses+=int(np.sum(~covered));ratio_failures+=int(fail.sum());covered_failures+=int(np.sum(fail&covered))
        approvals+=int(accepted.sum());false_approvals+=int(np.sum(accepted&(ratios[:,0]>1+1e-10)))
        same_alloc+=int(np.sum(np.all(alloc[:,0,:]==alloc[:,1,:],axis=1)))
    assert covered_failures==0
    # Brute-force small-instance comparison for classical finite-population allocation.
    rng=np.random.default_rng(1287)
    for i in range(1000):
        sizes=rng.integers(2,50,2);n=int(rng.integers(2,sizes.sum()+1));weights=sizes/sizes.sum();theta=rng.uniform(size=2);theta[rng.random(2)<.2]=0
        chosen=neyman(weights,theta*(1-theta),n,sizes)
        domain=np.arange(max(1,n-sizes[1]),min(sizes[0],n-1)+1)
        candidate=np.column_stack((domain,n-domain));best=independent_variance(weights,theta,candidate,sizes).min()
        assert independent_variance(weights,theta,chosen,sizes)<=best+1e-12
    out={'configurations':len(primary),'audit_replays':total,'rectangle_misses':box_misses,
         'upper_bound_exceedances':ratio_failures,'upper_bound_exceedances_inside_rectangle':covered_failures,
         'simulator_work_approvals':approvals,'harmful_approvals':false_approvals,
         'minimax_upper_neyman_same_allocation':same_alloc,'neyman_exhaustive_cases':1000,
         'audit_and_production_seed_reconstruction':'exact array equality',
         'status':'passed'}
    (ROOT/'checks').mkdir(exist_ok=True)
    (ROOT/'checks/sampling_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
