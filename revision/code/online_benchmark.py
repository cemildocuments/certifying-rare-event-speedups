"""Measure end-to-end rare-event estimation with on-demand diffusion solves.

The online controller receives freshly computed coarse-grid outputs and exact
answers only to requested high-grid queries. A full high-grid validation pass
runs after every timed repetition has completed. Within-run queries are cached
and audited; no high-grid value is shared between methods or repetitions.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[1]
try:
    import pde2d
except ImportError:
    sys.path.insert(0,str(ROOT.parent/'code'))
    import pde2d

DEFAULT_METHODS=('direct','unaudited_proportional','fixed_certified','fixed_certified_hg',
                 'fixed_plugin','adaptive','proportional','adaptive_plugin')
CONDITIONS=(('accurate',8,.03),('accurate',8,.003),
            ('coarse',4,.03),('coarse',4,.003))


def _json_value(obj):
    if isinstance(obj,dict):return {str(k):_json_value(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [_json_value(v) for v in obj]
    if isinstance(obj,np.ndarray):return _json_value(obj.tolist())
    if isinstance(obj,np.integer):return int(obj)
    if isinstance(obj,(float,np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.bool_):return bool(obj)
    return obj


def dump_json(path,obj):
    path.write_text(json.dumps(_json_value(obj),indent=2,allow_nan=False)+'\n')


def evaluate(rows,grid,pool,workers):
    """Dispatch small audit batches across all available workers."""
    if len(rows)==0:return np.empty(0,dtype=float)
    chunk=max(1,min(32,len(rows)//max(1,workers*4)))
    jobs=((row,grid) for row in rows)
    return np.fromiter(pool.map(pde2d.solve_one,jobs,chunksize=chunk),
                       dtype=float,count=len(rows))


class QueryOracle:
    """On-demand high-grid oracle with a fresh cache for one timed run."""
    def __init__(self,inputs,threshold,pool,workers):
        self.inputs=inputs;self.threshold=float(threshold)
        self.pool=pool;self.workers=workers;self.cache={}
        self.requests=0;self.cache_hits=0;self.seconds=0.;self.batches=[]

    def query(self,ids,role):
        ids=np.asarray(ids,dtype=int)
        if len(np.unique(ids))!=len(ids):raise AssertionError('Duplicate ids within a batch')
        if np.any(ids<0) or np.any(ids>=len(self.inputs)):raise ValueError('Invalid case id')
        begin=time.perf_counter();self.requests+=len(ids)
        missing=[int(i) for i in ids if int(i) not in self.cache]
        self.cache_hits+=len(ids)-len(missing)
        values=evaluate(self.inputs[missing],64,self.pool,self.workers)
        for case,value in zip(missing,values):self.cache[case]=float(value)
        out=np.array([self.cache[int(i)] for i in ids])
        elapsed=time.perf_counter()-begin;self.seconds+=elapsed
        self.batches.append({'role':role,'requested':len(ids),'new_solves':len(missing),
                             'elapsed_seconds':elapsed})
        return out>self.threshold


def proportional_allocation(sizes,budget):
    sizes=np.asarray(sizes,dtype=int)
    if np.any(sizes<0):raise ValueError('Negative stratum size')
    budget=min(int(budget),int(sizes.sum()))
    minimum=(sizes>0).astype(int)
    if budget<int(minimum.sum()):raise ValueError('Budget cannot sample each nonempty stratum')
    if sizes.sum()==0:return np.zeros(2,dtype=int)
    ideal=budget*sizes/sizes.sum()
    lo=max(int(minimum[0]),budget-int(sizes[1]))
    hi=min(int(sizes[0]),budget-int(minimum[1]))
    n0=int(np.clip(np.floor(ideal[0]+.5),lo,hi))
    return np.array([n0,budget-n0],dtype=int)


def run_one(inputs,threshold,grid,quality,tail,repeat,condition_index,method,
            budget,costs,pool,workers,seed,fixed_audit,max_audit,run_policy):
    """This function has no argument or closure containing reference labels."""
    N=len(inputs);audit_ids=[[],[]];production_ids=[[],[]]
    start=time.perf_counter()
    # Each run pays for its own confidence calculations; prior runs cannot supply cached decisions.
    if method not in ('direct','unaudited_proportional'):
        from audit_policy import clear_cache
        clear_cache()
        from sequential_certificate import _binom
        _binom.cache_clear()
    oracle=QueryOracle(inputs,threshold,pool,workers)
    screen_seconds=0.;policy_seconds=0.;screen_cost=0;audit_query_seconds=0.
    if method=='direct':
        ids=np.random.default_rng(np.random.SeedSequence([seed,repeat,condition_index,91])).permutation(N)[:budget]
        y=oracle.query(ids,'direct')
        estimate=float(np.mean(y));production_ids=[ids.tolist(),[]]
        result={'allocation':[len(ids),0],'audit_counts':[0,0],'audit_successes':[0,0],
                'upper_ratio':1.,'approved':True,'stages':[]}
        sizes=np.array([N,0],dtype=int);production_successes=np.array([int(y.sum()),0])
        production_seconds=oracle.seconds
    else:
        t=time.perf_counter()
        proxy=evaluate(inputs,grid,pool,workers)
        strata=proxy>threshold
        ids_by_stratum=[np.flatnonzero(~strata),np.flatnonzero(strata)]
        sizes=np.array([len(v) for v in ids_by_stratum],dtype=int)
        if np.any(sizes==0):raise ValueError('Both proxy strata must be nonempty')
        screen_cost=int(math.ceil(N*costs[quality]/costs['high']))
        if screen_cost+2>budget:raise ValueError('Screening exceeds the production budget')
        # The same random permutations are paired across methods in each block.
        for h in (0,1):
            rng=np.random.default_rng(np.random.SeedSequence([seed,repeat,condition_index,51,h]))
            ids_by_stratum[h]=rng.permutation(ids_by_stratum[h])
        screen_seconds=time.perf_counter()-t
        cursor=np.zeros(2,dtype=int);observed_successes=np.zeros(2,dtype=int)
        def observe(h,count):
            h=int(h);count=int(count)
            if h not in (0,1) or count<0 or cursor[h]+count>sizes[h]:
                raise ValueError('Invalid audit request')
            take=ids_by_stratum[h][cursor[h]:cursor[h]+count]
            y=oracle.query(take,f'audit_{h}')
            cursor[h]+=count;observed_successes[h]+=int(y.sum())
            audit_ids[h].extend(take.tolist())
            return int(y.sum())
        t=time.perf_counter()
        if method=='unaudited_proportional':
            result={'allocation':proportional_allocation(sizes,budget-screen_cost).tolist(),
                    'audit_counts':[0,0],'audit_successes':[0,0],'upper_ratio':None,
                    'approved':False,'stages':[]}
        else:
            result=run_policy(sizes.tolist(),int(budget),int(screen_cost),observe,
                              policy=method,target=1.,fixed_audit=int(fixed_audit),
                              max_audit=max_audit,exact=True)
        policy_seconds=time.perf_counter()-t
        m=np.asarray(result['audit_counts'],dtype=int)
        k=np.asarray(result['audit_successes'],dtype=int)
        n=np.asarray(result['allocation'],dtype=int);remaining=sizes-m
        if not np.array_equal(m,cursor) or not np.array_equal(k,observed_successes):
            raise AssertionError('Policy and oracle audit ledgers disagree')
        if np.any(n<0) or np.any(n>remaining) or np.any((remaining>0)&(n<1)):
            raise AssertionError('Invalid production allocation')
        if screen_cost+int(m.sum())+int(n.sum())>budget:
            raise AssertionError('Policy overspent the work budget')
        for h in (0,1):
            production_ids[h]=ids_by_stratum[h][cursor[h]:cursor[h]+n[h]].tolist()
        ids=np.array(production_ids[0]+production_ids[1],dtype=int)
        audit_query_seconds=oracle.seconds
        t=time.perf_counter();y=oracle.query(ids,'production');production_seconds=time.perf_counter()-t
        production_successes=np.array([int(y[:n[0]].sum()),int(y[n[0]:].sum())])
        estimate=float(k.sum())
        for h in (0,1):
            if remaining[h]:estimate+=remaining[h]*production_successes[h]/n[h]
        estimate/=N
    elapsed=time.perf_counter()-start
    m=np.asarray(result['audit_counts'],dtype=int);n=np.asarray(result['allocation'],dtype=int)
    if oracle.cache_hits:raise AssertionError('An exact label was queried twice in one run')
    if oracle.requests!=sum(m)+sum(n):raise AssertionError('High-grid cost ledger differs from actual requests')
    selected=audit_ids[0]+audit_ids[1]+production_ids[0]+production_ids[1]
    if len(set(selected))!=len(selected):raise AssertionError('Audit and production are not disjoint')
    record={'condition':condition_index,'quality':quality,'grid':grid,'nominal_tail':tail,
            'threshold':threshold,'repeat':repeat,'method':method,'N':N,'budget':budget,
            'sizes':sizes.tolist(),'screen_cost':screen_cost,
            'audit_counts':m.tolist(),'audit_successes':result['audit_successes'],
            'allocation':n.tolist(),'production_successes':production_successes.tolist(),
            'estimate':estimate,'approved':bool(result['approved']),
            'upper_ratio':result['upper_ratio'],'stages':result.get('stages',[]),
            'elapsed_seconds':elapsed,'screen_seconds':screen_seconds,
            'policy_seconds':policy_seconds,'production_seconds':production_seconds,
            'high_query_seconds':oracle.seconds,'audit_query_seconds':audit_query_seconds,
            'policy_overhead_seconds':max(0.,policy_seconds-audit_query_seconds),
            'high_requested':oracle.requests,'high_unique':len(oracle.cache),
            'cache_hits':oracle.cache_hits,'charged_work':screen_cost+oracle.requests,
            'batches':oracle.batches}
    cache_ids=np.array(sorted(oracle.cache),dtype=int)
    evidence={'audit_0':np.asarray(audit_ids[0],dtype=int),'audit_1':np.asarray(audit_ids[1],dtype=int),
              'production_0':np.asarray(production_ids[0],dtype=int),
              'production_1':np.asarray(production_ids[1],dtype=int),
              'queried_ids':cache_ids,'queried_values':np.array([oracle.cache[int(i)] for i in cache_ids])}
    return _json_value(record),evidence


def conditional_variance(sizes,totals,m,k,n,N):
    sizes=np.asarray(sizes,dtype=int);totals=np.asarray(totals,dtype=int)
    m=np.asarray(m,dtype=int);k=np.asarray(k,dtype=int);n=np.asarray(n,dtype=int)
    remaining=sizes-m;variance=0.
    for h in (0,1):
        L=int(remaining[h])
        if L<=1 or n[h]==L:continue
        theta=(totals[h]-k[h])/L
        variance+=(L/N)**2*theta*(1-theta)*(L-n[h])/(n[h]*(L-1))
    return float(variance)


def summarize(records,path):
    rows=[]
    for ci in range(len(CONDITIONS)):
        subset=[r for r in records if r['condition']==ci]
        methods=sorted({r['method'] for r in subset})
        direct={r['repeat']:r for r in subset if r['method']=='direct'}
        for method in methods:
            group=[r for r in subset if r['method']==method];first=group[0]
            get=lambda key:np.array([r[key] for r in group],dtype=float)
            timed_ratios=[r['conditional_variance']*r['elapsed_seconds']/
                          (direct[r['repeat']]['conditional_variance']*direct[r['repeat']]['elapsed_seconds'])
                          for r in group if r['repeat'] in direct]
            matched_direct=[direct[r['repeat']] for r in group if r['repeat'] in direct]
            overall_efficiency=(float(np.mean(get('conditional_variance')))*float(np.mean(get('elapsed_seconds')))/(first['direct_variance']*float(np.mean([r['elapsed_seconds'] for r in matched_direct])))) if matched_direct else None
            row={'quality':first['quality'],'nominal_tail':first['nominal_tail'],'method':method,
                 'repetitions':len(group),'N':first['N'],'budget':first['budget'],
                 'event_count':first['event_count'],'event_probability':first['event_probability'],
                 'approval_fraction':float(np.mean(get('approved'))),
                 'mean_audit_count':float(np.mean([sum(r['audit_counts']) for r in group])),
                 'mean_production_count':float(np.mean([sum(r['allocation']) for r in group])),
                 'mean_high_solves':float(np.mean(get('high_unique'))),
                 'mean_elapsed_seconds':float(np.mean(get('elapsed_seconds'))),
                 'median_elapsed_seconds':float(np.median(get('elapsed_seconds'))),
                 'mean_amortized_elapsed_seconds':float(np.mean(get('amortized_elapsed_seconds'))),
                 'timing_regime':first['timing_regime'],
                 'mean_screen_seconds':float(np.mean(get('screen_seconds'))),
                 'mean_policy_overhead_seconds':float(np.mean(get('policy_overhead_seconds'))),
                 'mean_conditional_variance_ratio':float(np.mean(get('variance_ratio'))),
                 'mean_squared_error_ratio':float(np.mean(get('squared_error'))/first['direct_variance']),
                 'mean_bias':float(np.mean(get('error'))),
                 'variance_times_mean_runtime_ratio':overall_efficiency,
                 'mean_paired_variance_time_ratio':float(np.mean(timed_ratios)) if timed_ratios else None,
                 'max_cached_duplicates':int(max(get('cache_hits'))),
                 'harmful_approvals':sum(r['approved'] and r['variance_ratio']>1+1e-10 for r in group),
                 'bound_violations':sum(r['upper_ratio'] is not None and r['variance_ratio']>r['upper_ratio']+1e-10 for r in group)}
            rows.append(row)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--reps',type=int,default=20)
    parser.add_argument('--size',type=int,default=8192)
    parser.add_argument('--budget',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=20261204)
    parser.add_argument('--fixed-audit',type=int,default=512)
    parser.add_argument('--max-audit',type=int,default=None)
    parser.add_argument('--methods',nargs='+',choices=DEFAULT_METHODS,default=list(DEFAULT_METHODS))
    parser.add_argument('--skip-cold-sensitivity',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'online')
    parser.add_argument('--cost-model',type=Path,default=ROOT.parent/'data'/'cost_model.json')
    parser.add_argument('--design-metadata',type=Path,default=ROOT.parent/'data'/'pde2d_metadata.json')
    args=parser.parse_args()
    if not 1<args.budget<args.size or args.reps<1:raise ValueError('Invalid size, budget or repetitions')
    if len(args.methods)!=len(set(args.methods)):raise ValueError('Repeated method')
    from audit_policy import run_policy
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'queries').mkdir(exist_ok=True)
    if (args.output/'runs.jsonl').exists():raise FileExistsError('Choose a new output directory for each complete timing session')
    costs=json.loads(args.cost_model.read_text())['pde2d']
    design=json.loads(args.design_metadata.read_text())['pde2d']
    thresholds={str(t):float(design['thresholds'][str(t)]) for _,_,t in CONDITIONS}
    inputs=np.random.default_rng(args.seed).uniform(-1,1,(args.size,13))
    np.savez_compressed(args.output/'inputs.npz',inputs=inputs)
    source_paths=[Path(__file__),Path(pde2d.__file__),Path(__file__).with_name('audit_policy.py'),Path(__file__).with_name('sequential_certificate.py')]
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    records=[];cold_records=[];session_start=time.perf_counter();begin=datetime.now(timezone.utc).isoformat()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        t=time.perf_counter();warm=np.random.default_rng(np.random.SeedSequence([args.seed,999])).uniform(-1,1,(128,13))
        for grid in (64,8,4):evaluate(warm,grid,pool,args.workers)
        warm_seconds=time.perf_counter()-t
        for repeat in range(args.reps):
            condition_order=np.random.default_rng(np.random.SeedSequence([args.seed,repeat,112])).permutation(len(CONDITIONS))
            for ci in condition_order:
                quality,grid,tail=CONDITIONS[ci]
                order=np.random.default_rng(np.random.SeedSequence([args.seed,repeat,int(ci),113])).permutation(args.methods)
                for method in order:
                    record,evidence=run_one(inputs,thresholds[str(tail)],grid,quality,tail,repeat,int(ci),str(method),
                                            args.budget,costs,pool,args.workers,args.seed,args.fixed_audit,args.max_audit,run_policy)
                    record['timing_regime']='warm_pool'
                    record['startup_warmup_amortization_seconds']=warm_seconds/(args.reps*len(CONDITIONS)*len(args.methods))
                    record['amortized_elapsed_seconds']=record['elapsed_seconds']+record['startup_warmup_amortization_seconds']
                    record['method_order']=list(map(str,order));record['sequence']=len(records)
                    stem=f'r{repeat:02d}_c{ci}_{method}'
                    np.savez_compressed(args.output/'queries'/f'{stem}.npz',**evidence)
                    record['query_file']=f'queries/{stem}.npz';records.append(record)
                    with (args.output/'runs.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
                    print(f"{len(records)}/{args.reps*len(CONDITIONS)*len(args.methods)} {stem}: {record['elapsed_seconds']:.3f}s, high={record['high_unique']}, audit={sum(record['audit_counts'])}, approved={record['approved']}",flush=True)
        timed_runs_finished=time.perf_counter()
        # Cold-pool sensitivity uses fresh workers and includes creation/teardown.
        # The warmed pool is idle while these independent pools execute.
        if not args.skip_cold_sensitivity:
            for ci,(quality,grid,tail) in enumerate(CONDITIONS):
                order=np.random.default_rng(np.random.SeedSequence([args.seed,ci,114])).permutation(['direct','adaptive','proportional'])
                for method in order:
                    cold_begin=time.perf_counter()
                    with ProcessPoolExecutor(max_workers=args.workers) as cold_pool:
                        record,evidence=run_one(inputs,thresholds[str(tail)],grid,quality,tail,1000,ci,str(method),
                                                args.budget,costs,cold_pool,args.workers,args.seed,args.fixed_audit,args.max_audit,run_policy)
                    cold_elapsed=time.perf_counter()-cold_begin
                    record['timing_regime']='cold_pool'
                    record['pipeline_seconds']=record['elapsed_seconds']
                    record['elapsed_seconds']=cold_elapsed
                    record['pool_creation_teardown_outside_pipeline_seconds']=cold_elapsed-record['pipeline_seconds']
                    record['startup_warmup_amortization_seconds']=0.
                    record['amortized_elapsed_seconds']=cold_elapsed
                    record['method_order']=list(map(str,order))
                    stem=f'cold_c{ci}_{method}'
                    np.savez_compressed(args.output/'queries'/f'{stem}.npz',**evidence)
                    record['query_file']=f'queries/{stem}.npz';cold_records.append(record)
                    with (args.output/'cold_runs.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
                    print(f"cold {stem}: {cold_elapsed:.3f}s including pool creation and teardown",flush=True)
        # Full labels first enter memory after every warm and cold timed run is finished.
        t=time.perf_counter();high=evaluate(inputs,64,pool,args.workers)
        proxies={quality:evaluate(inputs,grid,pool,args.workers) for quality,grid in [('accurate',8),('coarse',4)]}
        validation_seconds=time.perf_counter()-t
    np.savez_compressed(args.output/'offline_validation.npz',high=high,**proxies)
    max_response_difference=0.
    for record in records+cold_records:
        threshold=record['threshold'];truth=high>threshold;p=float(np.mean(truth));N=len(truth)
        v_direct=p*(1-p)*(N-args.budget)/(args.budget*(N-1))
        if record['method']=='direct':variance=v_direct;totals=[int(truth.sum()),0]
        else:
            positive=proxies[record['quality']]>threshold
            totals=[int(truth[~positive].sum()),int(truth[positive].sum())]
            variance=conditional_variance(record['sizes'],totals,record['audit_counts'],record['audit_successes'],record['allocation'],N)
        with np.load(args.output/record['query_file']) as q:
            difference=float(np.max(np.abs(q['queried_values']-high[q['queried_ids']]))) if len(q['queried_ids']) else 0.
            max_response_difference=max(max_response_difference,difference)
            if difference!=0:raise AssertionError('Online response differs from independently recomputed offline response')
            for h in (0,1):
                if record['method']!='direct' and int(truth[q[f'audit_{h}']].sum())!=record['audit_successes'][h]:raise AssertionError('Audit successes mismatch')
                if int(truth[q[f'production_{h}']].sum())!=record['production_successes'][h]:raise AssertionError('Production successes mismatch')
        record.update({'stratum_event_counts':totals,'event_count':int(truth.sum()),'event_probability':p,
                       'direct_variance':v_direct,'conditional_variance':variance,'variance_ratio':variance/v_direct,
                       'error':record['estimate']-p,'squared_error':(record['estimate']-p)**2})
    dump_json(args.output/'validated_runs.json',records)
    summary=summarize(records,args.output/'summary.csv')
    if cold_records:
        dump_json(args.output/'validated_cold_runs.json',cold_records)
        summarize(cold_records,args.output/'cold_summary.csv')
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=source_hashes[p.name] for p in source_paths):
        raise RuntimeError('Experiment source files changed during the timing session')
    metadata={'started_utc':begin,'seed':args.seed,'size':args.size,'budget':args.budget,'repetitions':args.reps,
              'workers':args.workers,'blas_threads':1,'methods':args.methods,'fixed_audit':args.fixed_audit,
              'max_audit':args.max_audit,'thresholds':thresholds,'threshold_design_size':design['design_size'],
              'threshold_design_seed':design['seed'],'threshold_source_sha256':hashlib.sha256(args.design_metadata.read_bytes()).hexdigest(),
              'cost_model':costs,'cost_model_sha256':hashlib.sha256(args.cost_model.read_bytes()).hexdigest(),
              'primary_timing_label':'warm-pool complete pipeline',
              'pool_startup_and_warmup_seconds':warm_seconds,'pool_warmup_amortization_per_run_seconds':warm_seconds/(args.reps*len(CONDITIONS)*len(args.methods)),
              'cold_sensitivity_runs':len(cold_records),'cold_proportional_selection':'Added after the separate offline schedule comparison favored proportional acquisition, before any online timing was observed.','cold_sensitivity_protocol':'One direct, adaptive, and proportional run per condition with freshly created worker pools, including creation, lazy startup, solving, and teardown; no explicit warm-up.',
              'offline_validation_seconds':validation_seconds,
              'timed_runs_and_output_seconds':timed_runs_finished-session_start-warm_seconds,
              'total_session_seconds':time.perf_counter()-session_start,'queries_per_run_cache':True,
              'offline_labels_available_during_online_runs':False,'online_offline_max_response_difference':max_response_difference,
              'timing_protocol':'Warm-pool complete pipeline. Persistent warmed worker pool; randomized condition and method order within paired repetitions; each run includes screening, audit simulation, confidence-sequence evaluation, allocation, production simulation and estimation. Output writing, warm-up, and final offline validation are excluded and reported separately.',
              'statistical_target':'Conditional design variance for this finite ensemble; the exact observed audit sum is retained and remaining labels are sampled without replacement.',
              'runtime_comparison':'Fixed simulator-work budgets with frozen coarse/high cost ratios; wall times are measured outcomes, not equal-wall-time constraints.',
              'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'os':platform.system(),'architecture':platform.machine()},
              'sources':source_hashes}
    dump_json(args.output/'metadata.json',metadata)
    print(json.dumps({'runs':len(records),'summary':summary,'metadata':metadata},indent=2),flush=True)


if __name__=='__main__':main()
