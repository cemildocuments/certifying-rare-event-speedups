"""Anytime finite-population certificates with audit-label reuse.

Confidence sequences use a frozen spike-and-uniform-slab mixture over the
unknown finite-population success count, with a uniform-only baseline. Their integer endpoints and the final variance bound are checked
with exact integer/rational arithmetic. Audit acquisition may be predictable and
stopping adaptive. Production samples remaining records without replacement.
"""
from __future__ import annotations
from functools import lru_cache
from fractions import Fraction
import math
import numpy as np
from scipy.stats import hypergeom


def _int(x,name):
    y=int(x)
    if y!=x:raise ValueError(name+' must be integer')
    return y


@lru_cache(maxsize=4096)
def _binom(n,k):
    return math.comb(n,k)


def confidence_sequence(total_size, audit_successes, audit_draws, alpha=.025, exact=True, mode="spike", spike_at=0):
    """Integer CS for total successes from without-replacement audit prefix.

    The spike prior puts half its mass at spike_at (0 or M), the remainder
    uniformly over K=0,...,M. The uniform mode omits the spike. Return inclusive
    endpoints of {K:E_m(K)<=1/alpha}. Alpha uses its exact printed decimal value.
    Setting exact=False uses floating-point likelihood inversion only.
    """
    M=_int(total_size,'total_size');k=_int(audit_successes,'audit_successes');m=_int(audit_draws,'audit_draws')
    if M<0 or not 0<=m<=M or not 0<=k<=m or not 0<alpha<1:raise ValueError('Invalid audit or confidence level')
    if mode not in ('spike','uniform'):raise ValueError('mode must be spike or uniform')
    if spike_at not in (0,M):raise ValueError('spike_at must be 0 or population size')
    if m==0:return (0,M)
    if m==M:return (k,k)
    low,high=k,M-m+k
    mode_K=min(high,max(low,(k*(M+1))//m))
    matches=int((spike_at==0 and k==0) or (spike_at==M and k==m))
    mixture_mass=Fraction(1,m+1) if mode=='uniform' else Fraction(matches,2)+Fraction(1,2*(m+1))
    cutoff=math.log(alpha)+math.log(float(mixture_mass))
    def approx(K):return float(hypergeom.logpmf(k,M,K,m))>=cutoff
    left,right=low,mode_K
    while left<right:
        mid=(left+right)//2
        if approx(mid):right=mid
        else:left=mid+1
    lo=left
    left,right=mode_K,high
    while left<right:
        mid=(left+right+1)//2
        if approx(mid):left=mid
        else:right=mid-1
    hi=left
    if exact:
        a=Fraction(str(alpha));den=_binom(M,m)
        def accepts(K):
            if not low<=K<=high:return False
            return a.denominator*mixture_mass.denominator*_binom(K,k)*_binom(M-K,m-k)>=a.numerator*mixture_mass.numerator*den
        # Log-concavity makes exact endpoint checks sufficient for all integers.
        while lo>low and accepts(lo-1):lo-=1
        while not accepts(lo):lo+=1
        while hi<high and accepts(hi+1):hi+=1
        while not accepts(hi):hi-=1
        if lo>hi:raise ArithmeticError('Empty mixture confidence sequence')
    return (lo,hi)


def audit_region(stratum_sizes,audit_successes,audit_draws,delta=.05,exact=True,mode="spike"):
    sizes=np.asarray(stratum_sizes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int)
    if sizes.shape!=(2,) or k.shape!=(2,) or m.shape!=(2,):raise ValueError('Two strata required')
    bounds=[confidence_sequence(int(sizes[h]),int(k[h]),int(m[h]),delta/2,exact,mode=mode,spike_at=0 if h==0 else int(sizes[h])) for h in (0,1)]
    remaining=sizes-m
    intervals=[((bounds[h][0]-k[h])/remaining[h],(bounds[h][1]-k[h])/remaining[h]) if remaining[h]>0 else (0.,0.) for h in (0,1)]
    return {'total_bounds':bounds,'remaining_bounds':intervals,'remaining_sizes':remaining.tolist()}


def _setup(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds):
    sizes=np.asarray(stratum_sizes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int);n=np.asarray(allocation,dtype=int)
    if any(x.shape!=(2,) for x in (sizes,k,m,n)):raise ValueError('Two strata required')
    B=_int(total_budget,'total_budget');M=int(sizes.sum());L=sizes-m
    if np.any(sizes<1) or np.any(m<0) or np.any(m>sizes) or np.any(k<0) or np.any(k>m):raise ValueError('Invalid audit')
    if np.any(n<0) or np.any(n>L) or np.any((L>0)&(n<1)) or B<sum(m)+sum(n):raise ValueError('Invalid production allocation or cost')
    bounds=np.asarray(total_bounds,dtype=int)
    if bounds.shape!=(2,2) or np.any(bounds[:,0]>bounds[:,1]) or np.any(bounds[:,0]<k) or np.any(bounds[:,1]>k+L):raise ValueError('Invalid total-success bounds')
    box=np.array([((bounds[h,0]-k[h])/L[h],(bounds[h,1]-k[h])/L[h]) if L[h] else (0.,0.) for h in (0,1)])
    w=L/M;s=float(k.sum()/M)
    if B>=M:return sizes,k,m,n,B,M,L,bounds,box,w,s,None
    fpc=(M-B)/(M-1)
    factors=np.divide(L-n,n*(L-1),out=np.zeros(2),where=L>1)
    a=(B/fpc)*w*w*factors
    return sizes,k,m,n,B,M,L,bounds,box,w,s,a


def _roots(a,b,c):
    scale=max(abs(a),abs(b),abs(c))
    if scale==0:return []
    a,b,c=a/scale,b/scale,c/scale
    if abs(a)<1e-15:return [] if abs(b)<1e-15 else [-c/b]
    disc=b*b-4*a*c
    if disc<0:
        if disc>-1e-14:disc=0.
        else:return []
    q=-.5*(b+math.copysign(math.sqrt(disc),b))
    return [-b/(2*a)] if q==0 else [q/a,c/q]


def ratio_max_float(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds):
    """Analytic fractional quadratic supremum, including interior candidates."""
    sizes,k,m,n,B,M,L,bounds,box,w,s,a=_setup(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds)
    if a is None:return math.inf,None
    best=-math.inf;witness=None
    def consider(x,limit=None):
        nonlocal best,witness
        p=float(s+w@x);den=p*(1-p)
        if den>0:value=float(np.sum(a*x*(1-x))/den)
        elif limit is not None:value=limit
        else:return
        if value>best:best=value;witness=tuple(float(v) for v in x)
    for i in (0,1):
        j=1-i
        for fixed in box[j]:
            lo,hi=box[i];base=s+w[j]*fixed
            aa=-a[i];bb=a[i];cc=a[j]*fixed*(1-fixed)
            dd=-w[i]*w[i];ee=w[i]*(1-2*base);ff=base*(1-base)
            candidates=[lo,hi]+[z for z in _roots(aa*ee-bb*dd,2*(aa*ff-cc*dd),bb*ff-cc*ee) if lo<z<hi]
            for z in candidates:
                x=np.zeros(2);x[i]=z;x[j]=fixed;p=float(s+w@x)
                limit=a[i]/w[i] if w[i]>0 and hi>lo and (abs(p)<1e-15 or abs(p-1)<1e-15) else None
                consider(x,limit)
    # For fixed p, the unconstrained maximum numerator is
    # sum(a)/4 - (p-s-sum(w)/2)^2/H, H=sum(w^2/a).
    # Its stationary ratio roots supply all nonsingular interior extrema.
    if np.all(a>0):
        H=float(np.sum(w*w/a));center=s+float(w.sum())/2
        if H>0:
            aa=-1/H;bb=2*center/H;cc=float(a.sum())/4-center*center/H
            for p in _roots(aa+bb,2*cc,-cc):
                if not 0<p<1:continue
                x=.5+(p-center)*w/(a*H)
                if np.all(x>=box[:,0]-1e-12) and np.all(x<=box[:,1]+1e-12):consider(np.clip(x,box[:,0],box[:,1]))
    return (max(0.,best),witness) if math.isfinite(best) else (math.inf,None)


def quadratic_max_exact(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds,ratio):
    """Exact rational maximum of numerator - ratio*denominator on CS box."""
    sizes,k,m,n,B,M,L,bounds,box,w,s,a=_setup(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds)
    if a is None:raise ValueError('Crude comparator can census the full ensemble')
    wf=[Fraction(int(v),M) for v in L];sf=Fraction(int(k.sum()),M);F=Fraction(M-B,M-1)
    af=[Fraction(B)*wf[h]**2*Fraction(int(L[h]-n[h]),int(n[h]*(L[h]-1))) if L[h]>1 else Fraction(0) for h in (0,1)]
    lo=[Fraction(int(bounds[h,0]-k[h]),int(L[h])) if L[h] else Fraction(0) for h in (0,1)]
    hi=[Fraction(int(bounds[h,1]-k[h]),int(L[h])) if L[h] else Fraction(0) for h in (0,1)]
    af=[v/F for v in af]
    r=ratio if isinstance(ratio,Fraction) else Fraction.from_float(float(ratio))
    Q00=r*wf[0]**2-af[0];Q11=r*wf[1]**2-af[1];Q01=r*wf[0]*wf[1]
    ll=[af[h]-r*(1-2*sf)*wf[h] for h in (0,1)];constant=-r*sf*(1-sf)
    def value(x,y):return Q00*x*x+2*Q01*x*y+Q11*y*y+ll[0]*x+ll[1]*y+constant
    points=[(x,y) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]
    if Q00:
        for y in (lo[1],hi[1]):
            x=-(2*Q01*y+ll[0])/(2*Q00)
            if lo[0]<=x<=hi[0]:points.append((x,y))
    if Q11:
        for x in (lo[0],hi[0]):
            y=-(2*Q01*x+ll[1])/(2*Q11)
            if lo[1]<=y<=hi[1]:points.append((x,y))
    det=4*(Q00*Q11-Q01*Q01)
    if det:
        x=(-2*Q11*ll[0]+2*Q01*ll[1])/det;y=(-2*Q00*ll[1]+2*Q01*ll[0])/det
        if lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]:points.append((x,y))
    vals=[value(*p) for p in points];idx=max(range(len(vals)),key=vals.__getitem__)
    return vals[idx],points[idx]


def ratio_upper_exact(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds,tolerance=1e-10):
    value,witness=ratio_max_float(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds)
    if not math.isfinite(value):return {'upper':math.inf,'float_estimate':value,'exact_checks':0,'witness':witness}
    upper=float(np.nextafter(value+max(tolerance/4,abs(value)*1e-11,1e-12),np.inf));checks=1
    def check(r):return quadratic_max_exact(stratum_sizes,audit_successes,audit_draws,allocation,total_budget,total_bounds,r)[0]
    if check(upper)<=0:return {'upper':upper,'float_estimate':value,'exact_checks':checks,'witness':witness}
    upper=max(1.,upper)
    while check(upper)>0:
        upper*=2;checks+=1
        if checks>100:raise ArithmeticError('Cannot bracket ratio')
    left=Fraction(0);right=Fraction.from_float(upper);tol=Fraction.from_float(tolerance)
    while right-left>tol:
        mid=(left+right)/2;checks+=1
        if check(mid)<=0:right=mid
        else:left=mid
    return {'upper':float(np.nextafter(float(right),np.inf)),'float_estimate':value,'exact_checks':checks,'witness':witness}


def optimize_allocation(stratum_sizes,audit_successes,audit_draws,production_budget,total_budget,delta=.05,total_bounds=None,exact=True,tolerance=1e-10,mode="spike"):
    """Choose remaining-population production counts; certify selected bound.

    Both audit counts must be available before this call. The allocation search
    uses floats; exact=True verifies CS integer endpoints and the final bound.
    ``total_budget`` is the full integer budget paid by the crude comparator.
    """
    sizes=np.asarray(stratum_sizes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int);L=sizes-m
    T=_int(production_budget,'production_budget')
    if total_bounds is None:total_bounds=audit_region(sizes,k,m,delta,exact,mode)['total_bounds']
    minimum=(L>0).astype(int);lower=max(int(minimum[0]),T-int(L[1]));upper=min(int(L[0]),T-int(minimum[1]))
    if lower>upper:raise ValueError('Insufficient or excessive production budget')
    cache={}
    def objective(j):
        if j not in cache:cache[j]=ratio_max_float(sizes,k,m,(j,T-j),total_budget,total_bounds)[0]
        return cache[j]
    left,right=lower,upper
    while left<right:
        mid=(left+right)//2
        if objective(mid+1)<objective(mid):left=mid+1
        else:right=mid
    n0=min(range(max(lower,left-2),min(upper,left+2)+1),key=objective);n1=T-n0
    out={'n0':n0,'n1':n1,'ratio_float':objective(n0),'ratio_upper':objective(n0),'total_bounds':np.asarray(total_bounds,dtype=int).tolist(),'evaluations':len(cache)}
    if exact:
        checked=ratio_upper_exact(sizes,k,m,(n0,n1),total_budget,total_bounds,tolerance)
        out.update({'ratio_upper':checked['upper'],'exact_checks':checked['exact_checks'],'witness':checked['witness']})
    return out


def conditional_variance(stratum_sizes,total_successes,audit_successes,audit_draws,allocation):
    """True conditional production variance, for benchmark assessment only."""
    sizes=np.asarray(stratum_sizes,dtype=int);K=np.asarray(total_successes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int);n=np.asarray(allocation,dtype=int)
    L=sizes-m;M=sizes.sum();theta=np.divide(K-k,L,out=np.zeros(2),where=L>0)
    return float(np.sum((L/M)**2*theta*(1-theta)*np.divide(L-n,n*(L-1),out=np.zeros(2),where=L>1)))


def production_estimate(stratum_sizes,audit_successes,audit_draws,production_successes,allocation):
    sizes=np.asarray(stratum_sizes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int);n=np.asarray(allocation,dtype=int);y=np.asarray(production_successes,dtype=int)
    L=sizes-m
    return float((k.sum()+np.sum(np.divide(L*y,n,out=np.zeros(2),where=n>0)))/sizes.sum())


def fixed_interval(total_size,audit_successes,audit_draws,alpha=.025,exact=False):
    """Central fixed-time hypergeometric interval for total success count.

    This is NOT time-uniform. Default inversion uses scipy CDF/SF. exact=True
    checks boundary tails with integer combinatorial sums (more expensive).
    """
    M=_int(total_size,'total_size');k=_int(audit_successes,'audit_successes');m=_int(audit_draws,'audit_draws')
    if M<0 or not 0<=m<=M or not 0<=k<=m or not 0<alpha<1:raise ValueError('Invalid audit')
    if m==0:return (0,M)
    if m==M:return (k,k)
    low,high=k,M-m+k;tail=alpha/2
    left,right=low,high
    while left<right:
        mid=(left+right)//2
        if hypergeom.sf(k-1,M,mid,m)>=tail:right=mid
        else:left=mid+1
    lo=left;left,right=low,high
    while left<right:
        mid=(left+right+1)//2
        if hypergeom.cdf(k,M,mid,m)>=tail:left=mid
        else:right=mid-1
    hi=left
    if exact:
        a=Fraction(str(alpha))/2;den=_binom(M,m)
        def accepts(K,upper):
            if not low<=K<=high:return False
            jlow=max(0,m-(M-K));jhigh=min(m,K)
            if upper:jlow=max(jlow,k)
            else:jhigh=min(jhigh,k)
            num=sum(_binom(K,j)*_binom(M-K,m-j) for j in range(jlow,jhigh+1))
            return a.denominator*num>=a.numerator*den
        while lo>low and accepts(lo-1,True):lo-=1
        while not accepts(lo,True):lo+=1
        while hi<high and accepts(hi+1,False):hi+=1
        while not accepts(hi,False):hi-=1
    return (lo,hi)


def audit_region_fixed(stratum_sizes,audit_successes,audit_draws,delta=.05,exact=False):
    sizes=np.asarray(stratum_sizes,dtype=int);k=np.asarray(audit_successes,dtype=int);m=np.asarray(audit_draws,dtype=int)
    bounds=[fixed_interval(int(sizes[h]),int(k[h]),int(m[h]),delta/2,exact) for h in (0,1)]
    remaining=sizes-m
    intervals=[((bounds[h][0]-k[h])/remaining[h],(bounds[h][1]-k[h])/remaining[h]) if remaining[h]>0 else (0.,0.) for h in (0,1)]
    return {'total_bounds':bounds,'remaining_bounds':intervals,'remaining_sizes':remaining.tolist()}
