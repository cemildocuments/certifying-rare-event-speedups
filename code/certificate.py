"""Two-stratum variance-ratio certification.

Float optimization is followed, when requested, by an exact rational check of
quadratic nonpositivity on the supplied rectangle. Statistical confidence of the
rectangle is separate from this numerical certificate.
"""
from __future__ import annotations
from fractions import Fraction
import math
import numpy as np
from scipy.stats import beta


def audit_rectangle(successes, counts, alpha=0.05, padding=1e-12):
    """Bonferroni Clopper--Pearson rectangle (two strata, two tails).

    scipy beta inversion is floating point, expanded outwards by padding. This
    function does not claim verified special-function arithmetic.
    """
    out=[]
    for k,m in zip(successes, counts):
        k,m=int(k),int(m)
        if not (m>0 and 0<=k<=m):
            raise ValueError('Each count must be positive with 0 <= successes <= count.')
        lo=0.0 if k==0 else float(beta.ppf(alpha/4, k, m-k+1))
        hi=1.0 if k==m else float(beta.ppf(1-alpha/4, k+1, m-k))
        out.append((max(0.,np.nextafter(lo-padding,-np.inf)),min(1.,np.nextafter(hi+padding,np.inf))))
    return np.asarray(out)


def _validate(weights, intervals, allocation, total_cost):
    w=np.asarray(weights,dtype=float); box=np.asarray(intervals,dtype=float)
    n=np.asarray(allocation,dtype=float); B=float(total_cost)
    if w.shape!=(2,) or box.shape!=(2,2) or n.shape!=(2,):
        raise ValueError('Two weights, a (2,2) rectangle, and two allocations required.')
    if np.any(w<=0) or not np.isclose(w.sum(),1.,rtol=0,atol=1e-12):
        raise ValueError('Positive weights must sum to one.')
    if np.any(box<0) or np.any(box>1) or np.any(box[:,0]>box[:,1]):
        raise ValueError('Rectangle endpoints must be ordered in [0,1].')
    if np.any(n<=0) or B<=0 or not np.isfinite(B):
        raise ValueError('Positive allocations and total cost required.')
    return w,box,n,B


def _roots(a,b,c):
    # Stable quadratic roots. Scale invariance avoids declaring small absolute
    # coefficients zero when all coefficients are small.
    scale=max(abs(a),abs(b),abs(c))
    if scale==0: return []
    a,b,c=a/scale,b/scale,c/scale
    if abs(a)<1e-15:
        return [] if abs(b)<1e-15 else [-c/b]
    disc=b*b-4*a*c
    if disc<0:
        if disc>-1e-14: disc=0.
        else: return []
    root=math.sqrt(disc)
    q=-.5*(b+math.copysign(root,b))
    if q==0: return [-b/(2*a)]
    return [q/a,c/q]


def ratio_max_float(weights, intervals, allocation, total_cost, stratum_sizes=None):
    """Fast analytic supremum and witness on a two-dimensional rectangle.

    Returns (maximum, (theta0, theta1)). A witness at the all-zero/all-one
    corner may represent a directional limit rather than an attained ratio.
    """
    w,box,n,B=_validate(weights,intervals,allocation,total_cost)
    if stratum_sizes is None:
        coefficients=B*w*w/n
    else:
        sizes=np.asarray(stratum_sizes,dtype=float)
        if sizes.shape!=(2,) or np.any(sizes<1) or np.any(sizes!=np.floor(sizes)) or np.any(n>sizes):
            raise ValueError('Positive integer stratum sizes with allocation <= size required.')
        if not np.allclose(w,sizes/sizes.sum(),rtol=0,atol=1e-12):
            raise ValueError('Stratum weights must match finite population sizes.')
        if B>=sizes.sum(): return math.inf,None
        if B!=int(B): raise ValueError('Finite-population crude budget must be an integer.')
        w=sizes/sizes.sum()
        fpc=(sizes.sum()-B)/(sizes.sum()-1)
        factors=np.divide(sizes-n,n*(sizes-1),out=np.zeros(2),where=sizes>1)
        coefficients=(B/fpc)*w*w*factors
    best=-math.inf; point=None
    def consider(x,limit=None):
        nonlocal best,point
        p=float(w@x); den=p*(1-p)
        if den>0:
            value=float(np.sum(coefficients*x*(1-x))/den)
        elif limit is not None:
            value=float(limit)
        else: return
        if value>best:
            best=value; point=tuple(float(z) for z in x)
    for i in (0,1):
        j=1-i
        for fixed in box[j]:
            lo,hi=box[i]
            a=-coefficients[i]; b=coefficients[i]
            c=coefficients[j]*fixed*(1-fixed)
            d=-w[i]**2; e=w[i]*(1-2*w[j]*fixed)
            f=w[j]*fixed*(1-w[j]*fixed)
            candidates=[lo,hi]
            candidates.extend(x for x in _roots(a*e-b*d,2*(a*f-c*d),b*f-c*e) if lo<x<hi)
            for z in candidates:
                x=np.zeros(2); x[i]=z; x[j]=fixed
                limit=None
                if hi>lo and (np.all(x==0) or np.all(x==1)):
                    limit=coefficients[i]/w[i]
                consider(x,limit)
    if not math.isfinite(best):
        return math.inf,None
    return max(0.,best),point


def _F(x):
    """Exact binary value of an input float; no decimal reinterpretation."""
    return Fraction.from_float(float(x))


def quadratic_max_exact(weights, intervals, allocation, total_cost, ratio, stratum_sizes=None):
    """Exact max of B*V - ratio*p*(1-p), using rational arithmetic.

    Endpoints and costs use exact binary floating-point values. With replacement,
    w0 uses its exact binary value and w1=1-w0 exactly. Without replacement,
    weights are the exact ratios of the supplied integer stratum sizes.
    """
    w=[_F(weights[0]),1-_F(weights[0])]; n=[_F(x) for x in allocation]
    lo=[_F(x[0]) for x in intervals]; hi=[_F(x[1]) for x in intervals]
    B=_F(total_cost); r=ratio if isinstance(ratio,Fraction) else _F(ratio)
    if stratum_sizes is None:
        a=[B*w[i]*w[i]/n[i] for i in (0,1)]
    else:
        sizes=[Fraction(int(x)) for x in stratum_sizes]; population=sum(sizes)
        if B>=population: raise ValueError('Crude comparator can census population; ratio undefined.')
        w=[x/population for x in sizes]
        fpc=(population-B)/(population-1)
        a=[B/fpc*w[i]*w[i]*(sizes[i]-n[i])/(n[i]*(sizes[i]-1)) if sizes[i]>1 else Fraction(0) for i in (0,1)]
    Q00=r*w[0]*w[0]-a[0]; Q11=r*w[1]*w[1]-a[1]
    Q01=r*w[0]*w[1]
    L=[a[i]-r*w[i] for i in (0,1)]
    def value(x,y):
        return Q00*x*x+2*Q01*x*y+Q11*y*y+L[0]*x+L[1]*y
    points=[(x,y) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]
    if Q00:
        for y in (lo[1],hi[1]):
            x=-(2*Q01*y+L[0])/(2*Q00)
            if lo[0]<=x<=hi[0]: points.append((x,y))
    if Q11:
        for x in (lo[0],hi[0]):
            y=-(2*Q01*x+L[1])/(2*Q11)
            if lo[1]<=y<=hi[1]: points.append((x,y))
    determinant=4*(Q00*Q11-Q01*Q01)
    if determinant:
        x=(-2*Q11*L[0]+2*Q01*L[1])/determinant
        y=(-2*Q00*L[1]+2*Q01*L[0])/determinant
        if lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]: points.append((x,y))
    values=[value(*p) for p in points]
    index=max(range(len(values)),key=values.__getitem__)
    return values[index],points[index]


def ratio_upper_exact(weights, intervals, allocation, total_cost, tolerance=1e-10, stratum_sizes=None):
    """Machine-certified upper ratio conditional on supplied endpoints.

    The candidate from analytic float maximization is padded, then verified with
    exact rational arithmetic. If necessary, exact bisection provides fallback.
    """
    value,witness=ratio_max_float(weights,intervals,allocation,total_cost,stratum_sizes=stratum_sizes)
    if not math.isfinite(value):
        return {'upper':math.inf,'float_estimate':value,'witness':witness,'exact_checks':0}
    pad=max(tolerance/4,abs(value)*1e-11,1e-12)
    upper=float(np.nextafter(value+pad,np.inf)); checks=1
    residual,_=quadratic_max_exact(weights,intervals,allocation,total_cost,upper,stratum_sizes=stratum_sizes)
    if residual<=0:
        return {'upper':upper,'float_estimate':value,'witness':witness,'exact_checks':checks}
    # Safe upper from weighted total variance. Double if floating weight sum
    # differs infinitesimally from one, until exact verification succeeds.
    bound=2*float(total_cost)*max(float(w)/float(n) for w,n in zip(weights,allocation))
    if stratum_sizes is not None:
        population=sum(stratum_sizes)
        bound/=(population-float(total_cost))/(population-1)
    upper=max(upper,bound)
    residual,_=quadratic_max_exact(weights,intervals,allocation,total_cost,upper,stratum_sizes=stratum_sizes); checks+=1
    while residual>0:
        upper*=2
        residual,_=quadratic_max_exact(weights,intervals,allocation,total_cost,upper,stratum_sizes=stratum_sizes); checks+=1
        if checks>100: raise ArithmeticError('Could not bracket finite variance ratio.')
    left=Fraction(0); right=_F(upper); tol=_F(tolerance)
    while right-left>tol:
        middle=(left+right)/2
        residual,_=quadratic_max_exact(weights,intervals,allocation,total_cost,middle,stratum_sizes=stratum_sizes); checks+=1
        if residual<=0: right=middle
        else: left=middle
    upper=float(np.nextafter(float(right),np.inf))
    return {'upper':upper,'float_estimate':value,'witness':witness,'exact_checks':checks}


def optimize_allocation(weights, intervals, production_budget, total_cost, exact=True, tolerance=1e-10, stratum_sizes=None):
    """Integer minimax allocation via convex binary search.

    Search uses analytic floating-point objective; the final upper bound, if
    exact=True, is checked rationally. Its validity does not require an optimal
    allocation. An unqualified machine-exact allocation-optimality claim is not
    made by this function.
    """
    N=int(production_budget)
    if N<2 or N!=production_budget: raise ValueError('Production budget must be an integer >=2.')
    cache={}
    def objective(k):
        if k not in cache: cache[k]=ratio_max_float(weights,intervals,(k,N-k),total_cost,stratum_sizes=stratum_sizes)[0]
        return cache[k]
    lower,upper=1,N-1
    if stratum_sizes is not None:
        lower=max(1,N-int(stratum_sizes[1])); upper=min(int(stratum_sizes[0]),N-1)
        if lower>upper: raise ValueError('Production budget exceeds finite population.')
    left,right=lower,upper
    while left<right:
        middle=(left+right)//2
        if objective(middle+1)<objective(middle): left=middle+1
        else: right=middle
    candidates=range(max(lower,left-2),min(upper,left+2)+1)
    n0=min(candidates,key=objective); n1=N-n0
    out={'n0':n0,'n1':n1,'ratio_float':objective(n0),'evaluations':len(cache)}
    if exact:
        checked=ratio_upper_exact(weights,intervals,(n0,n1),total_cost,tolerance,stratum_sizes=stratum_sizes)
        out.update({'ratio_upper':checked['upper'],'exact_checks':checked['exact_checks'], 'witness':checked['witness']})
    else: out['ratio_upper']=out['ratio_float']
    return out


def rarity_audit_lower_bound(proxy_mass, total_cost, production_budget, target_ratio=1., alpha=.05, stratum_sizes=None):
    """Necessary negative-stratum audit size for a perfect proxy, zero misses.

    Uses the rectangle point theta0=u0,theta1=1 and n0<=N-1. This is a
    necessary condition for strict R<target_ratio, not a sufficient audit size.
    """
    pi=float(proxy_mass); B=float(total_cost); N=int(production_budget); r=float(target_ratio)
    if not (0<pi<1 and N>=2 and r>0): raise ValueError('Invalid masses/budget/target.')
    if stratum_sizes is None:
        A=B/(N-1)
    else:
        M0,M1=(int(x) for x in stratum_sizes); population=M0+M1
        if M0<1 or M1<1 or B>=population: raise ValueError('Invalid finite population comparator.')
        if not math.isclose(pi,M1/population,abs_tol=1e-12,rel_tol=0):
            raise ValueError('Proxy mass must match stratum sizes.')
        nmax=min(M0,N-1)
        if nmax==M0: return 0
        fpc=(population-B)/(population-1)
        A=(B/fpc)*(M0-nmax)/(nmax*(M0-1))
    denominator=(1-pi)*(A-r)
    if denominator<=0: return 0
    threshold=r*pi/denominator
    if threshold>=1: return 0
    # Need 1 - (alpha/4)^(1/m0) < threshold, hence m0 > quotient.
    return math.floor(math.log(alpha/4)/math.log1p(-threshold))+1
