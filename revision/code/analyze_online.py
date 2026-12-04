"""Paired-block bootstrap uncertainty for online variance-times-runtime efficiency.

Resample the 20 independent repetitions within each condition. The same sampled
block indices are used for every method and its paired direct-sampling timer.
The statistic is mean conditional variance times mean runtime, divided by the
corresponding direct-sampling product. These intervals describe replicate
uncertainty within a fixed ensemble, not uncertainty in a physical population.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results'/'online')
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--resamples',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=2026120341)
    args=parser.parse_args();output=args.output or args.input
    output.mkdir(parents=True,exist_ok=True)
    source=args.input/'validated_runs.json';records=json.loads(source.read_text())
    rng=np.random.default_rng(args.seed);rows=[];block_shapes={}
    for condition in sorted({r['condition'] for r in records}):
        group=[r for r in records if r['condition']==condition]
        repeats=sorted({r['repeat'] for r in group});n=len(repeats)
        methods=sorted({r['method'] for r in group})
        by={(r['repeat'],r['method']):r for r in group}
        assert len(by)==len(group)==n*len(methods),'Incomplete paired block'
        direct=[by[(repeat,'direct')] for repeat in repeats]
        vd=np.array([r['conditional_variance'] for r in direct]);td=np.array([r['elapsed_seconds'] for r in direct])
        assert np.all(vd==vd[0]),'Direct design variance should be fixed within a condition'
        indices=rng.integers(0,n,size=(args.resamples,n))
        denominator=vd[0]*np.mean(td[indices],axis=1)
        block_shapes[str(condition)]=[args.resamples,n]
        for method in methods:
            data=[by[(repeat,method)] for repeat in repeats]
            v=np.array([r['conditional_variance'] for r in data]);t=np.array([r['elapsed_seconds'] for r in data])
            bootv=np.mean(v[indices],axis=1)
            boot=bootv*np.mean(t[indices],axis=1)/denominator
            point=float(v.mean()*t.mean()/(vd[0]*td.mean()))
            lo,hi=np.quantile(boot,[.025,.975],method='linear')
            vlo,vhi=np.quantile(bootv/vd[0],[.025,.975],method='linear')
            first=data[0]
            if method=='direct':assert np.allclose(boot,1.,atol=1e-14,rtol=0)
            rows.append({'condition':condition,'quality':first['quality'],'nominal_tail':first['nominal_tail'],
                         'method':method,'repetitions':n,'bootstrap_resamples':args.resamples,
                         'efficiency_ratio':point,'ci_lower':float(lo),'ci_upper':float(hi),
                         'variance_ratio':float(v.mean()/vd[0]),'variance_ci_lower':float(vlo),'variance_ci_upper':float(vhi),
                         'mean_runtime_seconds':float(t.mean()),'direct_mean_runtime_seconds':float(td.mean()),
                         'approval_count':sum(r['approved'] for r in data),'seed':args.seed})
    with (output/'efficiency_bootstrap.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    metadata={'seed':args.seed,'resamples':args.resamples,'confidence_level':.95,
              'interval':'Percentile interval with linear quantiles',
              'resampling_unit':'Independent repetition block within condition; common indices across every method and its direct comparator',
              'statistic':'E[V]*E[T]/(V_direct*E[T_direct]), estimated using replicate means',
              'target':'Finite-ensemble conditional design variance and warm-pool complete-pipeline runtime',
              'block_shapes':block_shapes,'summary_rows':len(rows),
              'source_data_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'bootstrap_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'metadata':metadata,'proportional':[r for r in rows if r['method']=='proportional']},indent=2))


if __name__=='__main__':main()
