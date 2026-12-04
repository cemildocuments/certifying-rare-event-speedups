"""Complete stopping policies for certified finite-ensemble simulation.

The callback observe(h,count) acquires count NEW uniformly ordered unseen
records from stratum h and returns their number of reference events. Policies
never receive the unknown population event counts. All production samples are
acquired after this function returns.
"""
from __future__ import annotations
from functools import lru_cache
import time
import numpy as np
from sequential_certificate import audit_region,audit_region_fixed,optimize_allocation,ratio_upper_exact,ratio_max_float


def neyman_remaining(sizes,k,m,T,variance=None):
    sizes=np.asarray(sizes,int);k=np.asarray(k,int);m=np.asarray(m,int);L=sizes-m;M=sizes.sum()
    means=(k+.5)/(m+1)
    v=means*(1-means) if variance is None else np.asarray(variance,float)
    weights=(L/M)*np.sqrt(v*np.divide(L,L-1,out=np.zeros(2),where=L>1))
    lo=max(int(L[0]>0),int(T-L[1]));hi=min(int(L[0]),int(T-(L[1]>0)))
    if lo>hi:raise ValueError('Infeasible remaining production budget')
    x=float(T*weights[0]/weights.sum()) if weights.sum()>0 else float(T*L[0]/max(1,L.sum()))
    j=int(np.clip(np.floor(x),lo,hi))
    def objective(a):
        n=np.array([a,T-a]);return np.sum((L/M)**2*v*np.divide(L-n,n*(L-1),out=np.zeros(2),where=L>1))
    j=min({j,min(hi,j+1)},key=objective)
    return np.array([j,T-j],int)


@lru_cache(maxsize=100000)
def _decision(sizes,k,m,B,screen,kind,confidence,exact):
    sizes=np.array(sizes);k=np.array(k);m=np.array(m);T=B-screen-int(m.sum())
    if confidence=='fixed':region=audit_region_fixed(sizes,k,m,exact=exact)
    else:region=audit_region(sizes,k,m,mode=confidence,exact=exact)
    bounds=region['total_bounds']
    if kind=='minimax':
        info=optimize_allocation(sizes,k,m,T,B,total_bounds=bounds,exact=exact)
        alloc=[info['n0'],info['n1']];upper=info['ratio_upper']
    else:
        vmax=None
        if kind=='upper':
            intervals=np.array(region['remaining_bounds']);vmax=np.max(intervals*(1-intervals),axis=1)
            vmax[(intervals[:,0]<=.5)&(intervals[:,1]>=.5)]=.25
        alloc=neyman_remaining(sizes,k,m,T,vmax).tolist()
        upper=ratio_upper_exact(sizes,k,m,alloc,B,bounds)['upper'] if exact else ratio_max_float(sizes,k,m,alloc,B,bounds)[0]
    return {'allocation':alloc,'upper_ratio':upper,'total_bounds':bounds}


def clear_cache():_decision.cache_clear()


def _quota(total,sizes,negative_fraction=.9):
    sizes=np.asarray(sizes,int);t0=int(round(total*negative_fraction));t0=int(np.clip(t0,max(0,total-sizes[1]),min(sizes[0],total)))
    return np.array([t0,total-t0])


def run_policy(sizes,B,screen_cost,observe,policy='adaptive',target=1.,fixed_audit=512,max_audit=None,exact=True):
    """Return a frozen production allocation, audit counts, and valid certificate.

    'adaptive' chooses the next audit stratum from current certificate sensitivity.
    'proportional' uses the prespecified 90/10 audit schedule. Suffix '_uniform'
    uses an uninformative mixture, and '_plugin' uses smoothed Neyman production.
    Fixed policies take fixed_audit draws then choose production. Fixed '_hg'
    uses a central hypergeometric interval rather than an anytime sequence.
    All policies return an estimator design even if certification abstains.
    """
    sizes=np.asarray(sizes,int);B=int(B);screen_cost=int(screen_cost)
    if np.any(sizes<1) or B>=sizes.sum():raise ValueError('Two nonempty strata and B<M required')
    available=B-screen_cost
    if available<4:raise ValueError('Insufficient budget after screening')
    cap=min(4096,available//2) if max_audit is None else min(int(max_audit),available-2)
    cap=min(cap,int(sizes.sum()-2));k=np.zeros(2,int);m=np.zeros(2,int);stages=[]
    confidence='uniform' if 'uniform' in policy else ('fixed' if '_hg' in policy else 'spike')
    kind='plugin' if 'plugin' in policy else ('upper' if 'upper' in policy else 'minimax')
    fixed=policy.startswith('fixed')
    if confidence=='fixed' and not fixed:raise ValueError('Fixed-time intervals cannot be repeatedly inspected')
    def acquire(h,count):
        if count:
            got=int(observe(int(h),int(count)))
            if not 0<=got<=count:raise ValueError('Invalid oracle event count')
            k[h]+=got;m[h]+=count
    if fixed:
        desired=_quota(min(int(fixed_audit),available-2,int(sizes.sum()-2)),sizes)
        for h in (0,1):acquire(h,int(desired[h]))
    else:
        for h in (0,1):acquire(h,min(8,int(sizes[h]),cap-int(m.sum())))
    while True:
        start=time.perf_counter()
        info=_decision(tuple(sizes),tuple(k),tuple(m),B,screen_cost,kind,confidence,exact)
        upper=float(info['upper_ratio']);alloc=info['allocation'];bounds=info['total_bounds']
        stages.append({'m':m.tolist(),'k':k.tolist(),'upper':upper,'allocation':list(alloc),'check_seconds':time.perf_counter()-start})
        if upper<=target:reason='certified';break
        if fixed or m.sum()>=cap:reason='audit_limit';break
        next_total=min(cap,max(int(m.sum())+16,2*int(m.sum())))
        batch=next_total-int(m.sum())
        if policy.startswith('proportional'):
            desired=_quota(next_total,sizes)
            # Respect already observed counts while keeping the checkpoint exact.
            lower=max(int(m[0]),next_total-int(sizes[1]))
            upper=min(int(sizes[0]),next_total-int(m[1]))
            t0=int(np.clip(desired[0],lower,upper));desired=np.array([t0,next_total-t0])
            for h in (0,1):acquire(h,int(desired[h]-m[h]))
        else:
            gains=[]
            for h in (0,1):
                L=sizes[h]-m[h]
                if L<=0:gains.append(-np.inf);continue
                point=int(np.clip(round(k[h]+L*(k[h]+.5)/(m[h]+1)),bounds[h][0],bounds[h][1]))
                collapsed=[list(v) for v in bounds];collapsed[h]=[point,point]
                projected=ratio_max_float(sizes,k,m,alloc,B,collapsed)[0]
                shrink=1-np.sqrt((m[h]+1)/(m[h]+min(batch,L)+1))
                gains.append(max(0.,upper-projected)*shrink)
            first=int(np.argmax(gains))
            count=min(batch,int(sizes[first]-m[first]));acquire(first,count);batch-=count
            if batch:acquire(1-first,min(batch,int(sizes[1-first]-m[1-first])))
    return {'allocation':list(alloc),'audit_counts':m.tolist(),'audit_successes':k.tolist(),
            'upper_ratio':upper,'approved':bool(upper<=target),'reason':reason,'stages':stages,
            'target':float(target),'policy':policy,'screen_cost':screen_cost,'budget':B,
            'confidence_mode':confidence,'total_bounds':bounds}
