"""Generate a large, independent diffusion ensemble and declared refinement audits."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
import math
import platform
import sys
import time
import numpy as np
import scipy
try:
    import pde2d
except ImportError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
    import pde2d

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--size',type=int,default=131072)
    parser.add_argument('--design-size',type=int,default=32768)
    parser.add_argument('--seed',type=int,default=2026120329)
    parser.add_argument('--output',type=Path,default=ROOT/'data')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    child=np.random.SeedSequence(args.seed).spawn(2)
    x=np.random.default_rng(child[0]).uniform(-1,1,(args.size,13))
    xd=np.random.default_rng(child[1]).uniform(-1,1,(args.design_size,13))
    values={'inputs':x,'design_inputs':xd};elapsed={};start=time.perf_counter()
    checks=pde2d.numerical_checks()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key,grid in [('high',64),('accurate',8),('coarse',4)]:
            t=time.perf_counter();parts=[]
            for i in range(0,len(x),16384):
                parts.append(pde2d.evaluate(x[i:i+16384],grid,pool))
                print(f'{key}: {min(i+16384,len(x))}/{len(x)}',flush=True)
            values[key]=np.concatenate(parts);elapsed[key]=time.perf_counter()-t
        t=time.perf_counter();values['design_high']=pde2d.evaluate(xd,64,pool);elapsed['design_high']=time.perf_counter()-t
        uniform_indices=np.arange(min(2048,len(x)))
        tail_count=max(1,math.ceil(.001*len(x)))
        tail_indices=np.sort(np.argsort(values['high'],kind='stable')[-tail_count:])
        refined_indices=np.union1d(uniform_indices,tail_indices)
        t=time.perf_counter();values['refined_check']=pde2d.evaluate(x[refined_indices],128,pool);elapsed['refined']=time.perf_counter()-t
        values['refined_indices']=refined_indices
        values['refined_uniform_indices']=uniform_indices
        values['refined_tail_indices']=tail_indices
    path=args.output/'pde2d_large.npz';np.savez_compressed(path,**values)
    tails=(.1,.03,.01,.003,.001,.0003)
    thresholds={str(p):float(np.quantile(values['design_high'],1-p,method='linear')) for p in tails}
    refinement={}
    for name,indices in [('outcome_unselected',uniform_indices),('largest_001_fraction',tail_indices),('combined',refined_indices)]:
        loc=np.searchsorted(refined_indices,indices);fine=values['refined_check'][loc];high=values['high'][indices];error=fine-high
        refinement[name]={'cases':len(indices),'max_absolute_error':float(np.max(abs(error))),
            'max_relative_error':float(np.max(abs(error)/fine)),
            'relative_rmse_to_sd':float(np.sqrt(np.mean(error**2))/np.std(high)),
            'threshold_label_changes':{str(p):int(np.sum((fine>thresholds[str(p)])!=(high>thresholds[str(p)]))) for p in tails}}
    metadata={'model':'pde2d_large','seed':args.seed,'size':args.size,'design_size':args.design_size,'dim':13,
        'thresholds':thresholds,'event_counts':{str(p):int(np.sum(values['high']>thresholds[str(p)])) for p in tails},
        'grids':{'high':64,'accurate':8,'coarse':4,'refined':128},
        'input_distribution':'13 independent Uniform[-1,1] coordinates; separate SeedSequence child streams for ensemble and threshold design',
        'equation':'-div(k grad u)=1+0.5*a13 on unit square, homogeneous Dirichlet boundaries',
        'conductivity_modes':pde2d.MODES,'conductivity_amplitudes':pde2d.AMPLITUDES.tolist(),
        'refinement':refinement,'numerical_checks':checks,
        'refinement_design':'First2048 input indices are outcome-unselected; separate extreme check includes all ceil(0.001*N) largest high-grid responses. Combined indices are their union.',
        'generation_seconds':elapsed,'elapsed_seconds':time.perf_counter()-start,
        'cost_scenario':'The original frozen cost_model.json is retained for statistical comparisons; generation timings are provenance only.',
        'workers':args.workers,'blas_threads':1,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
        'system':platform.system(),'architecture':platform.machine(),'created_utc':datetime.now(timezone.utc).isoformat(),
        'data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'solver_sha256':hashlib.sha256(Path(pde2d.__file__).read_bytes()).hexdigest()}
    (args.output/'pde2d_large_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)

if __name__=='__main__':main()
