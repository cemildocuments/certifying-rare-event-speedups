"""Count-transcript lower bound and exact binomial-probability audit checks.

Enumerates audit outcomes; there is no Monte Carlo error in the reported
probabilities, apart from floating-point evaluation of binomial probabilities.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.stats import beta,binom
import scipy
from certificate import audit_rectangle,ratio_max_float,ratio_upper_exact,optimize_allocation

ALPHA=.05
PROXY_MASSES=(.1,.03,.01,.003,.001,.0003,.0001)
NEGATIVE_AUDITS=(32,64,128,256,512,1024,2048,4096,8192)
POSITIVE_AUDIT=64
POPULATION=1000000
TOTAL_BUDGET=200000
SCREEN_COST=20000


def actual_ratio(theta,weights,allocation,total_cost,stratum_sizes):
    theta=np.asarray(theta); w=np.asarray(weights); n=np.asarray(allocation); sizes=np.asarray(stratum_sizes)
    p=np.sum(theta*w,axis=-1)
    f=np.divide(sizes-n,n*(sizes-1),out=np.zeros_like(n,dtype=float),where=sizes>1)
    numerator=np.sum(w*w*f*theta*(1-theta),axis=-1)
    den=p*(1-p)/total_cost*(sizes.sum()-total_cost)/(sizes.sum()-1)
    return np.divide(numerator,den,out=np.full_like(np.asarray(numerator),np.nan,dtype=float),where=den>0)


def cp_arrays(m,alpha=ALPHA):
    k=np.arange(m+1)
    lo=beta.ppf(alpha/4,k,m-k+1); hi=beta.ppf(1-alpha/4,k+1,m-k)
    lo[0]=0.;hi[-1]=1.
    lo=np.maximum(0.,np.nextafter(lo-1e-12,-np.inf))
    hi=np.minimum(1.,np.nextafter(hi+1e-12,np.inf))
    return np.column_stack((lo,hi))


def _hidden_one(pi):
    M1=int(round(POPULATION*pi)); sizes=(POPULATION-M1,M1); weights=np.array(sizes)/POPULATION
    rows=[];bound_rows=[]
    for m0 in NEGATIVE_AUDITS:
        N=TOTAL_BUDGET-SCREEN_COST-m0-POSITIVE_AUDIT
        ideal_box=audit_rectangle((0,POSITIVE_AUDIT),(m0,POSITIVE_AUDIT),ALPHA)
        chosen=optimize_allocation(weights,ideal_box,N,TOTAL_BUDGET,stratum_sizes=sizes)
        allocation=(chosen['n0'],chosen['n1']); ci0=cp_arrays(m0); ci1=ideal_box[1]
        accepted=np.zeros(m0+1,dtype=bool)
        for k0 in range(m0+1):
            rectangle=(ci0[k0],ci1)
            val,_=ratio_max_float(weights,rectangle,allocation,TOTAL_BUDGET,stratum_sizes=sizes)
            if val<1+1e-10:
                accepted[k0]=ratio_upper_exact(weights,rectangle,allocation,TOTAL_BUDGET,stratum_sizes=sizes)['upper']<1
        F=(POPULATION-TOTAL_BUDGET)/(POPULATION-1)
        A=(TOTAL_BUDGET/F)*(sizes[0]-allocation[0])/(allocation[0]*(sizes[0]-1))
        critical=pi/((1-pi)*(A-1)) if A>1 else math.inf
        rates=[0.]+[factor*pi for factor in (.1,.3,1,3,10)]
        if critical<1: rates += [critical*.95,critical*1.05]
        rates=sorted(set(min(sizes[0],max(0,round(q*sizes[0])))/sizes[0] for q in rates if q<=1))
        for q in rates:
            probability=float(binom.pmf(np.arange(m0+1),m0,q)@accepted)
            ratio=float(actual_ratio((q,1.),weights,allocation,TOTAL_BUDGET,sizes))
            beta_miss=.1
            info_bound=(math.log((1-beta_miss)/ALPHA)/(-math.log1p(-q))) if 0<q<1 and ratio>=1 else math.nan
            rows.append({'proxy_mass':pi,'negative_audit':m0,'positive_audit':POSITIVE_AUDIT,
                         'population':POPULATION,'total_budget':TOTAL_BUDGET,'screen_cost':SCREEN_COST,
                         'production_budget':N,'n0':allocation[0],'n1':allocation[1],
                         'negative_event_rate':q,'positive_event_rate':1.,'true_variance_ratio':ratio,
                         'approval_probability':probability,
                         'false_approval_probability':probability if ratio>=1 else 0.,
                         'zero_transcript_probability':float((1-q)**m0),
                         'null_approval':int(accepted[0]),'accepted_count_outcomes':int(accepted.sum()),
                         'null_upper_ratio':chosen['ratio_upper'],'harmful_critical_rate':critical,
                         'information_audit_bound_90pct_power':info_bound})
        bound_rows.append({'proxy_mass':pi,'negative_audit':m0,'positive_audit':POSITIVE_AUDIT,
                           'n0':allocation[0],'n1':allocation[1],'A':A,'harmful_critical_rate':critical,
                           'null_upper_ratio':chosen['ratio_upper'],'null_approval':int(accepted[0])})
    return rows,bound_rows


def check_cp_coverage():
    rows=[]
    for m in (10,30,100):
        ci=cp_arrays(m)
        for theta in np.linspace(0,1,101):
            probabilities=binom.pmf(np.arange(m+1),m,theta)
            lower_miss=float(probabilities@(theta<ci[:,0]));upper_miss=float(probabilities@(theta>ci[:,1]))
            rows.append({'audit_size':m,'theta':float(theta),'lower_miss':lower_miss,'upper_miss':upper_miss,
                         'total_miss':lower_miss+upper_miss,'per_stratum_bound':ALPHA/2})
    assert max(r['total_miss'] for r in rows)<=ALPHA/2+1e-12
    assert max(r['lower_miss'] for r in rows)<=ALPHA/4+1e-12
    assert max(r['upper_miss'] for r in rows)<=ALPHA/4+1e-12
    return rows


def _enumerate_certificate(spec):
    pi,m=spec
    population=100000;M1=int(population*pi);sizes=np.array((population-M1,M1));weights=sizes/population
    B=2000;screen=200;N=B-screen-2*m
    intervals=cp_arrays(m)
    accepted=np.zeros((m+1,m+1),dtype=bool)
    n0=np.zeros((m+1,m+1),dtype=float)
    for k0 in range(m+1):
        for k1 in range(m+1):
            out=optimize_allocation(weights,(intervals[k0],intervals[k1]),N,B,stratum_sizes=sizes)
            accepted[k0,k1]=out['ratio_upper']<1
            n0[k0,k1]=out['n0']
    rows=[]
    for t0 in np.linspace(0,1,21):
        p0=binom.pmf(np.arange(m+1),m,t0)
        for t1 in np.linspace(0,1,21):
            p=weights@[t0,t1]
            if p==0 or p==1: continue
            probability=p0[:,None]*binom.pmf(np.arange(m+1),m,t1)[None,:]
            f0=(sizes[0]-n0)/(n0*(sizes[0]-1));n1=N-n0;f1=(sizes[1]-n1)/(n1*(sizes[1]-1))
            R=(weights[0]**2*f0*t0*(1-t0)+weights[1]**2*f1*t1*(1-t1))/(p*(1-p)/B*(population-B)/(population-1))
            false=float(np.sum(probability*accepted*(R>=1)))
            approval=float(np.sum(probability*accepted))
            rows.append({'proxy_mass':pi,'negative_audit':m,'positive_audit':m,'theta0':float(t0),'theta1':float(t1),
                         'false_approval_probability':false,'approval_probability':approval,
                         'count_outcomes':(m+1)**2,'population':population,'total_budget':B,'screen_cost':screen})
    assert max(r['false_approval_probability'] for r in rows)<=ALPHA+1e-12
    return rows


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'checks'/'hidden_failure')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();cp=check_cp_coverage();write_csv(args.output/'clopper_pearson_coverage.csv',cp)
    hidden=[];bounds=[];enum=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for pi,(rows,localbounds) in zip(PROXY_MASSES,pool.map(_hidden_one,PROXY_MASSES)):
            hidden.extend(rows);bounds.extend(localbounds);print('hidden failure enumeration complete',pi,flush=True)
        specs=[(pi,m) for pi in (.1,.01,.001) for m in (10,30)]
        for spec,rows in zip(specs,pool.map(_enumerate_certificate,specs)):
            enum.extend(rows);print('adaptive certificate enumeration complete',spec,flush=True)
    write_csv(args.output/'hidden_failure_results.csv',hidden);write_csv(args.output/'rarity_bound.csv',bounds)
    write_csv(args.output/'adaptive_false_approval.csv',enum)
    summary={'alpha':ALPHA,'hidden_cases':len(hidden),'adaptive_cases':len(enum),
             'max_cp_stratum_noncoverage':max(r['total_miss'] for r in cp),
             'max_hidden_false_approval':max(r['false_approval_probability'] for r in hidden),
             'max_adaptive_false_approval':max(r['false_approval_probability'] for r in enum),
             'hidden_ideal_approvals':sum(r['null_approval'] for r in bounds),'hidden_ideal_cases':len(bounds),
             'elapsed_seconds':time.perf_counter()-start,'workers':args.workers,'created_utc':datetime.now(timezone.utc).isoformat(),
             'numpy':np.__version__,'scipy':scipy.__version__,
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'certificate_sha256':hashlib.sha256((Path(__file__).parent/'certificate.py').read_bytes()).hexdigest(),
             'probability_computation':'Exact finite binomial outcome enumeration; PMFs and beta quantiles evaluated in floating point; certificate quadratic upper checked using rational arithmetic.'}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
