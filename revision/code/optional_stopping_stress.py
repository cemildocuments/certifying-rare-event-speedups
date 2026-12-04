"""Exhaustive-state optional-stopping stress for finite-population certificates.

The positive stratum is fully audited and contains only events. At every
negative-audit prefix, stop on the first variance certificate. Recursion over
hypergeometric transitions evaluates all possible count paths without Monte
Carlo sampling. Fixed-time intervals are deliberately reused at every look.
"""
from __future__ import annotations
import argparse,csv,json,math,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import hypergeom
from sequential_certificate import confidence_sequence,fixed_interval,ratio_max_float

ALPHA=.05
METHODS=('spike','uniform','fixed')


def approval_mask(N0,N1,B,screen,m,ks,method):
    M=N0+N1;L=N0-m;n=B-N1-screen-m
    if n<1 or n>L:return np.zeros(len(ks),dtype=bool)
    w=L/M;s=(N1+ks)/M;F=(M-B)/(M-1);a=B/F*w*w*(L-n)/(n*(L-1)) if L>1 else 0.
    qa=w*w-a;qb=a-w*(1-2*s);qc=-s*(1-s)
    if qa>=0:return np.ones(len(ks),dtype=bool)
    peakx=-qb/(2*qa);peak=qa*peakx**2+qb*peakx+qc
    no_unsafe=(peak<=0)|(peakx<=0)|(peakx>=1)
    disc=np.maximum(0.,qb*qb-4*qa*qc);root1=(-qb+np.sqrt(disc))/(2*qa);root2=(-qb-np.sqrt(disc))/(2*qa)
    # Conservative integer rounding excludes a boundary-near integer from the
    # safe side; this can abstain unnecessarily but cannot cause approval.
    left_check=np.floor(ks+L*root1-1e-9).astype(int)+1
    right_check=np.ceil(ks+L*root2+1e-9).astype(int)-1
    feasible_low=ks;feasible_high=N0-m+ks
    if method=='fixed':
        left=hypergeom.cdf(ks,N0,left_check,m)<ALPHA/2-1e-14
        right=hypergeom.sf(ks-1,N0,right_check,m)<ALPHA/2-1e-14
    else:
        mixture=np.full(len(ks),1/(m+1)) if method=='uniform' else .5*(ks==0)+.5/(m+1)
        cutoff=np.log(ALPHA*mixture)
        modeK=np.minimum(feasible_high,np.maximum(feasible_low,(ks*(N0+1))//m))
        left=(modeK<left_check)&(hypergeom.logpmf(ks,N0,left_check,m)<cutoff-1e-12)
        right=(modeK>right_check)&(hypergeom.logpmf(ks,N0,right_check,m)<cutoff-1e-12)
    left=np.where(left_check>feasible_high,True,np.where(left_check<feasible_low,False,left))
    right=np.where(right_check<feasible_low,True,np.where(right_check>feasible_high,False,right))
    return no_unsafe|left|right


def validate_fast_rule():
    rng=np.random.default_rng(60193);cases=0
    for N0,N1,B,screen in [(1000,10,252,25),(4000,40,1010,202)]:
        mmax=B-N1-screen-1
        for _ in range(80):
            m=int(rng.integers(1,mmax+1));k=int(rng.integers(0,min(m,300)+1));n=B-N1-screen-m
            for method in METHODS:
                bounds=fixed_interval(N0,k,m,ALPHA,exact=True) if method=='fixed' else confidence_sequence(N0,k,m,ALPHA,mode=method)
                maximum,_=ratio_max_float((N0,N1),(k,N1),(m,N1),(n,0),B,(bounds,(N1,N1)))
                fast=bool(approval_mask(N0,N1,B,screen,m,np.array([k]),method)[0])
                if abs(maximum-1)>1e-8:assert fast==(maximum<=1),(N0,m,k,method,fast,maximum,bounds)
                cases+=1
    return cases


def one_configuration(spec):
    N0,budget_fraction,screen_fraction=spec;N1=N0//100;M=N0+N1;B=int(M*budget_fraction);screen=int(math.ceil(B*screen_fraction))
    initial_n=B-N1-screen;F=(M-B)/(M-1);A=B/F*(N0-initial_n)/(initial_n*(N0-1))
    critical=N1/(A-1) if A>1 else N0/2
    K_values=np.unique(np.clip(np.rint(critical*np.array([.25,.4,.55,.7,.85,1.,1.15,1.3,1.5,1.75,2.,2.5,3.])),1,N0-1).astype(int))
    Kmax=int(K_values.max());mmax=min(N0-1,initial_n-1)
    alive={method:np.zeros((len(K_values),Kmax+1)) for method in METHODS}
    covered={method:np.zeros_like(alive[method]) for method in METHODS}
    for method in METHODS:alive[method][:,0]=1.;covered[method][:,0]=1.
    approved={method:np.zeros(len(K_values)) for method in METHODS};false={method:np.zeros(len(K_values)) for method in METHODS}
    excluded={method:np.zeros(len(K_values)) for method in METHODS};audit_work={method:np.zeros(len(K_values)) for method in METHODS}
    ksfull=np.arange(Kmax+1);ptrue=(N1+K_values)/M
    for m in range(1,mmax+1):
        length=min(m,Kmax)+1;oldlen=min(m-1,Kmax)+1;ks=np.arange(length)
        success=np.clip((K_values[:,None]-ksfull[None,:oldlen])/(N0-m+1),0,1)
        def advance(prior):
            out=np.zeros_like(prior);out[:,:oldlen]+=prior[:,:oldlen]*(1-success)
            usable=min(oldlen,Kmax)
            out[:,1:usable+1]+=prior[:,:usable]*success[:,:usable]
            return out
        logpmf=hypergeom.logpmf(ks[None,:],N0,K_values[:,None],m)
        fixed_excluded=(hypergeom.sf(ks[None,:]-1,N0,K_values[:,None],m)<ALPHA/2-1e-14)|(hypergeom.cdf(ks[None,:],N0,K_values[:,None],m)<ALPHA/2-1e-14)
        L=N0-m;n=initial_n-m;theta=(K_values[:,None]-ks[None,:])/L
        a=B/F*(L/M)**2*(L-n)/(n*(L-1)) if L>1 else 0.
        ratios=a*theta*(1-theta)/(ptrue[:,None]*(1-ptrue[:,None]))
        for method in METHODS:
            alive[method]=advance(alive[method]);covered[method]=advance(covered[method])
            accept=approval_mask(N0,N1,B,screen,m,ks,method)
            mass=alive[method][:,:length]*accept[None,:]
            approved[method]+=mass.sum(axis=1);false[method]+=(mass*(ratios>1+1e-10)).sum(axis=1);audit_work[method]+=m*mass.sum(axis=1)
            alive[method][:,:length]*=(~accept)[None,:]
            mixture=np.full(length,1/(m+1)) if method=='uniform' else .5*(ks==0)+.5/(m+1)
            noncover=fixed_excluded if method=='fixed' else logpmf<np.log(ALPHA*mixture)[None,:]-1e-12
            excluded[method]+=(covered[method][:,:length]*noncover).sum(axis=1)
            covered[method][:,:length]*=~noncover
    rows=[]
    for method in METHODS:
        remain=alive[method].sum(axis=1);audit_work[method]+=mmax*remain
        assert np.max(np.abs(approved[method]+remain-1))<1e-10
        for j,K in enumerate(K_values):
            rows.append({'negative_size':N0,'positive_size':N1,'negative_total_events':int(K),'negative_event_rate':K/N0,
                         'total_probability':ptrue[j],'budget':B,'budget_fraction':budget_fraction,'screen_cost':screen,'screen_fraction':screen_fraction,
                         'max_negative_audit':mmax,'method':method,'approval_probability':approved[method][j],
                         'false_approval_probability':false[method][j],'abstention_probability':remain[j],
                         'mean_negative_audit':audit_work[method][j],'anytime_noncoverage':excluded[method][j],
                         'initial_harmful_count_boundary':critical})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'checks'/'optional_stopping');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter();verified=validate_fast_rule();print('validated fast rules',verified,flush=True)
    specs=[(N0,b,s) for N0 in (1000,4000) for b in (.25,.5) for s in (.05,.2)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for spec,out in zip(specs,pool.map(one_configuration,specs)):
            rows.extend(out);print('completed',spec,flush=True)
    with (args.output/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={'alpha':ALPHA,'rows':len(rows),'configurations':len(specs),'fast_rule_checks':verified,'elapsed_seconds':time.perf_counter()-start,
             'maxima':{method:{metric:max(r[metric] for r in rows if r['method']==method) for metric in ('false_approval_probability','anytime_noncoverage')} for method in METHODS},
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'computation':'Dynamic programming over every feasible without-replacement audit count path; probability arithmetic is floating point. Fixed-time intervals deliberately reused at every prefix; negative stratum alone receives alpha=.05 because positive stratum is fully audited.'}
    for method in ('spike','uniform'):assert summary['maxima'][method]['false_approval_probability']<=ALPHA+1e-10
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
