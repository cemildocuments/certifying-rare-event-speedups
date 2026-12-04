"""Independently reconstruct saved online sampling ledgers and reported metrics."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results'/'online')
    parser.add_argument('--output',type=Path,default=ROOT/'checks'/'online_independent_audit.json')
    args=parser.parse_args();base=args.input
    metadata=json.loads((base/'metadata.json').read_text())
    records=json.loads((base/'validated_runs.json').read_text())
    cold=json.loads((base/'validated_cold_runs.json').read_text()) if (base/'validated_cold_runs.json').exists() else []
    with np.load(base/'inputs.npz') as saved:
        inputs=saved['inputs'];N=len(inputs)
    expected=np.random.default_rng(metadata['seed']).uniform(-1,1,(N,13))
    assert np.array_equal(inputs,expected),'Input seed reconstruction failed'
    with np.load(base/'offline_validation.npz') as saved:
        values={k:saved[k] for k in saved.files}
    max_estimate_error=max_variance_error=0.;queried=0;harmful=0;violations=0;approved=0
    for r in records+cold:
        threshold=r['threshold'];truth=values['high']>threshold
        p=float(truth.mean());B=int(r['budget']);seed=int(metadata['seed'])
        with np.load(base/r['query_file']) as q:
            arrays={k:q[k] for k in q.files}
        audit=[arrays[f'audit_{h}'] for h in (0,1)]
        production=[arrays[f'production_{h}'] for h in (0,1)]
        selected=np.concatenate(audit+production)
        assert len(selected)==len(set(selected.tolist())),'Duplicate high-grid request'
        assert set(arrays['queried_ids'])==set(selected),'Query cache differs from sample ledger'
        assert np.array_equal(arrays['queried_values'],values['high'][arrays['queried_ids']]),'Online response differs from validation'
        queried+=len(selected)
        if r['method']=='direct':
            ids=np.random.default_rng(np.random.SeedSequence([seed,r['repeat'],r['condition'],91])).permutation(N)[:B]
            assert np.array_equal(ids,production[0]),'Direct SRS seed reconstruction failed'
            assert not len(production[1]) and not any(len(v) for v in audit)
            estimate=float(truth[ids].mean());variance=p*(1-p)*(N-B)/(B*(N-1))
            charged=len(selected)
        else:
            proxy=values[r['quality']]>threshold
            strata=[np.flatnonzero(~proxy),np.flatnonzero(proxy)]
            estimate=0.;variance=0.
            for h in (0,1):
                size=len(strata[h]);m=len(audit[h]);n=len(production[h]);L=size-m
                rng=np.random.default_rng(np.random.SeedSequence([seed,r['repeat'],r['condition'],51,h]))
                ordering=rng.permutation(strata[h])
                assert np.array_equal(audit[h],ordering[:m]),'Audit is not the declared random prefix'
                assert np.array_equal(production[h],ordering[m:m+n]),'Production is not the remaining random suffix'
                successes=int(truth[audit[h]].sum());observed=int(truth[production[h]].sum())
                assert successes==r['audit_successes'][h] and observed==r['production_successes'][h]
                assert m==r['audit_counts'][h] and n==r['allocation'][h]
                estimate+=successes
                if L:
                    assert n>0
                    estimate+=L*observed/n
                    K=int(truth[strata[h]].sum())-successes
                    if L>1:
                        # Direct finite-population success-count expression.
                        variance+=K*(L-K)*(L-n)/(N*N*n*(L-1))
            estimate/=N
            costs=metadata['cost_model'];charged=len(selected)+math.ceil(N*costs[r['quality']]/costs['high'])
        assert charged==r['charged_work']==B,'Reference-equivalent budget mismatch'
        assert len(selected)==r['high_requested']==r['high_unique'] and r['cache_hits']==0
        max_estimate_error=max(max_estimate_error,abs(estimate-r['estimate']))
        max_variance_error=max(max_variance_error,abs(variance-r['conditional_variance']))
        assert np.isclose(estimate,r['estimate'],atol=1e-15,rtol=1e-13)
        assert np.isclose(variance,r['conditional_variance'],atol=1e-18,rtol=1e-12)
        ratio=variance/(p*(1-p)*(N-B)/(B*(N-1)))
        assert np.isclose(ratio,r['variance_ratio'],atol=1e-12,rtol=1e-12)
        if r['method'] not in ('direct','unaudited_proportional'):
            approved+=int(r['approved'])
            harmful+=int(r['approved'] and ratio>1+1e-10)
            violations+=int(r['upper_ratio'] is not None and ratio>r['upper_ratio']+1e-10)
    with (base/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    for row in summary:
        subset=[r for r in records if r['quality']==row['quality'] and r['nominal_tail']==float(row['nominal_tail']) and r['method']==row['method']]
        directs=[r for r in records if r['quality']==row['quality'] and r['nominal_tail']==float(row['nominal_tail']) and r['method']=='direct']
        meanv=np.mean([r['conditional_variance'] for r in subset]);meant=np.mean([r['elapsed_seconds'] for r in subset])
        directv=directs[0]['conditional_variance'];directt=np.mean([r['elapsed_seconds'] for r in directs])
        assert np.isclose(float(row['mean_conditional_variance_ratio']),meanv/directv,rtol=1e-12,atol=1e-14)
        assert np.isclose(float(row['variance_times_mean_runtime_ratio']),meanv*meant/(directv*directt),rtol=1e-12,atol=1e-14)
    report={'status':'pass','warm_runs':len(records),'cold_runs':len(cold),'reconstructed_high_queries':queried,
            'independently_seed_reconstructed':True,'duplicates':0,'budget_violations':0,
            'maximum_estimate_difference':max_estimate_error,'maximum_variance_difference':max_variance_error,
            'certified_approvals_including_cold':approved,'harmful_approvals_including_cold':harmful,
            'returned_bound_violations_including_cold':violations,'summary_rows_recomputed':len(summary),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
