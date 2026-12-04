"""Zero-error scaling and frozen-prior misspecification checks."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.stats import hypergeom
from sequential_certificate import optimize_allocation,conditional_variance


def zero_prefix_probability(M,K,m):
    """Exact without-replacement no-event transcript probability."""
    if m>M-K:return Fraction(0)
    if m<=K:return Fraction(math.comb(M-K,m),math.comb(M,m))
    return Fraction(math.comb(M-m,K),math.comb(M,K))


def information_audit_minimum(M,K,delta=.05,beta=.1):
    """Minimum fixed negative audit satisfying (1-beta)*P(no event)<=delta.

    K is fixed. This does not by itself ensure that a production candidate is
    harmful or that its entire speedup certificate can be approved.
    """
    if K<=0:return None
    target=Fraction(str(delta))/(1-Fraction(str(beta)))
    if target>=1:return 0
    left,right=0,M-K+1;logtarget=math.log(float(target))
    while left<right:
        mid=(left+right)//2
        if hypergeom.logpmf(0,M,K,mid)<=logtarget:right=mid
        else:left=mid+1
    m=left
    while m>0 and zero_prefix_probability(M,K,m-1)<=target:m-=1
    while zero_prefix_probability(M,K,m)>target:m+=1
    return m


def zero_error_hidden_ratio(M0,M1,m0,n0,B,K):
    """Exact retained-audit variance ratio for null transcript and hidden K.

    Positive stratum is truly all events; audited positive count cancels from
    this variance expression, although its cost affects the chosen n0.
    """
    M=M0+M1;L=M0-m0;F=Fraction(M-B,M-1)
    if not 0<=K<=L or L<=1 or not 0<n0<=L:raise ValueError('Invalid alternative/allocation')
    if K==0:return Fraction(0)
    return Fraction(B)*Fraction(L-n0,n0*(L-1))/F * Fraction(K*(L-K),(K+M1)*(M0-K))


def first_harmful_count(M0,M1,m0,n0,B):
    M=M0+M1;L=M0-m0;F=(M-B)/(M-1)
    A=B/F*(L-n0)/(n0*(L-1)) if L>1 else 0.
    aa=1-A;bb=A*L-M0+M1;cc=-M0*M1
    if aa>=0:return None
    disc=bb*bb-4*aa*cc
    if disc<=0:return None
    roots=sorted(((-bb+math.sqrt(disc))/(2*aa),(-bb-math.sqrt(disc))/(2*aa)))
    if roots[1]<=0 or roots[0]>=L:return None
    candidate=max(1,int(math.floor(roots[0]))+1)
    # Exact correction of floating root rounding.
    while candidate>1 and zero_error_hidden_ratio(M0,M1,m0,n0,B,candidate-1)>1:candidate-=1
    while candidate<=L and zero_error_hidden_ratio(M0,M1,m0,n0,B,candidate)<=1:candidate+=1
    return candidate if candidate<=L else None


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replicates',type=int,default=250);ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'checks'/'sequential_cases');args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();rows=[]
    for pi in (.1,.03,.01,.003,.001,.0003,.0001):
        M=1000000;M1=int(round(M*pi));sizes=(M-M1,M1);B=200000;screen=20000;m1=min(64,M1)
        for m0 in (32,64,128,256,512,1024,2048,4096,8192):
            m=(m0,m1);k=(0,m1);T=B-screen-sum(m)
            for mode in ('spike','uniform'):
                out=optimize_allocation(sizes,k,m,T,B,mode=mode);n=(out['n0'],out['n1']);K=first_harmful_count(*sizes,m0,n[0],B)
                info_min=information_audit_minimum(sizes[0],K) if K is not None else None
                transcript=float(zero_prefix_probability(sizes[0],K,m0)) if K is not None else None
                rows.append({'proxy_mass':pi,'negative_size':sizes[0],'positive_size':sizes[1],'m0':m0,'m1':m1,'budget':B,'screen_cost':screen,'mode':mode,
                             'n0':n[0],'n1':n[1],'upper_ratio':out['ratio_upper'],'actual_ratio':0.,'approved':int(out['ratio_upper']<=1),
                             'first_harmful_hidden_count':K,'hidden_ratio':float(zero_error_hidden_ratio(*sizes,m0,n[0],B,K)) if K is not None else None,
                             'hidden_zero_transcript_probability':transcript,'information_audit_minimum_90pct_power':info_min})
        print('zero-error completed',pi,flush=True)
    write_csv(args.output/'zero_error_scaling.csv',rows)
    rng=np.random.default_rng(728183);raw=[];summaries=[]
    scenarios=[('aligned',(90000,10000),(180,9000),20000,2000),('uninformative',(90000,10000),(9000,1000),20000,2000),
               ('inverted',(90000,10000),(18000,100),20000,2000),('small_positive_census',(9984,16),(10,8),4000,400)]
    for label,sizes,totals,B,screen in scenarios:
        sizes=np.array(sizes);totals=np.array(totals);M=sizes.sum();p=totals.sum()/M;VD=p*(1-p)/B*(M-B)/(M-1)
        for m0 in (32,128,512):
            m=np.array((m0,min(64,sizes[1])));T=B-screen-m.sum();audits=rng.hypergeometric(totals,sizes-totals,m,size=(args.replicates,2))
            for mode in ('spike','uniform'):
                cache={};local=[]
                for rep,k in enumerate(audits):
                    key=tuple(k)
                    if key not in cache:cache[key]=optimize_allocation(sizes,k,m,T,B,mode=mode)
                    out=cache[key];n=(out['n0'],out['n1']);R=conditional_variance(sizes,totals,k,m,n)/VD
                    bounds=np.array(out['total_bounds']);covered=bool(np.all(totals>=bounds[:,0]) and np.all(totals<=bounds[:,1]));approved=out['ratio_upper']<=1
                    record={'scenario':label,'m0':m0,'m1':int(m[1]),'mode':mode,'replicate':rep,'k0':int(k[0]),'k1':int(k[1]),'n0':n[0],'n1':n[1],
                            'upper_ratio':out['ratio_upper'],'actual_ratio':R,'approved':int(approved),'harmful_approval':int(approved and R>1+1e-10),'covered':int(covered)}
                    raw.append(record);local.append(record)
                summaries.append({'scenario':label,'m0':m0,'m1':int(m[1]),'mode':mode,'replicates':args.replicates,
                                  'mean_upper_ratio':float(np.mean([r['upper_ratio'] for r in local])),'mean_actual_ratio':float(np.mean([r['actual_ratio'] for r in local])),
                                  'approval_count':sum(r['approved'] for r in local),'harmful_approval_count':sum(r['harmful_approval'] for r in local),
                                  'noncoverage_count':sum(1-r['covered'] for r in local)})
        print('misspecification completed',label,flush=True)
    write_csv(args.output/'misspecification_raw.csv',raw);write_csv(args.output/'misspecification_summary.csv',summaries)
    summary={'zero_error_cases':len(rows),'misspecification_audits':len(raw),'harmful_approvals':sum(r['harmful_approval'] for r in raw),
             'seed':728183,'elapsed_seconds':time.perf_counter()-start,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'certificate_sha256':hashlib.sha256(Path(__file__).with_name('sequential_certificate.py').read_bytes()).hexdigest(),
             'first_tested_approval':{mode:{str(pi):next((r['m0'] for r in rows if r['proxy_mass']==pi and r['mode']==mode and r['approved']),None) for pi in (.1,.03,.01,.003,.001,.0003,.0001)} for mode in ('spike','uniform')}}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
