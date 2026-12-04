"""Reproduce a dimensionless two-dimensional random-conductivity diffusion ensemble.

Equation: -div(k grad u) = f on (0,1)^2, with u=0 on the boundary.
Independent inputs are uniform on [-1,1]. Conductivity is an exponentiated
smooth cosine expansion; it is positive and bounded, rather than exactly
lognormal. The response is the maximum interior nodal solution.

Examples
--------
python pde2d.py --pilot --workers 8
python pde2d.py --workers 8 --size 32768 --design-size 2048 --refined-size 512
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026120317
MODES = ((0,0),(1,0),(0,1),(1,1),(2,0),(0,2),
         (2,1),(1,2),(2,2),(3,0),(0,3),(3,1))
AMPLITUDES = np.array([.70 if p+q == 0 else .60/np.sqrt(p*p+q*q)
                       for p,q in MODES], dtype=float)
LEVELS = {'high':64, 'accurate':8, 'coarse':4, 'refined':128}


@lru_cache(maxsize=8)
def basis(interior: int) -> np.ndarray:
    """Basis sampled at all interior and boundary nodes; x varies fastest."""
    z = np.linspace(0., 1., interior+2)
    xx, yy = np.meshgrid(z, z, indexing='xy')
    return np.stack([a*np.cos(np.pi*p*xx)*np.cos(np.pi*q*yy)
                     for (p,q),a in zip(MODES, AMPLITUDES)])


def conductivity(inputs: np.ndarray, interior: int) -> np.ndarray:
    return np.exp(np.einsum('k,kij->ij', inputs[:12], basis(interior), optimize=False))


def assemble(conductivity_nodes: np.ndarray):
    """Symmetric harmonic-face operator multiplied by mesh spacing squared."""
    k = conductivity_nodes
    n = k.shape[0]-2
    # xfaces has n rows and n+1 interfaces, including Dirichlet boundaries.
    left, right = k[1:-1,:-1], k[1:-1,1:]
    xfaces = 2*left*right/(left+right)
    bottom, top = k[:-1,1:-1], k[1:,1:-1]
    yfaces = 2*bottom*top/(bottom+top)
    diagonal = (xfaces[:,:-1]+xfaces[:,1:]+yfaces[:-1,:]+yfaces[1:,:]).ravel()
    east = -xfaces[:,1:].copy()
    east[:,-1] = 0.  # Remove coupling across row boundaries.
    east = east.ravel()[:-1]
    north = -yfaces[1:-1,:].ravel()
    return diags((north,east,diagonal,east,north),(-n,-1,0,1,n),
                 shape=(n*n,n*n), format='csc')


def solve_field(inputs: np.ndarray, interior: int, source=None) -> np.ndarray:
    """Return the interior nodal field using sparse direct factorization."""
    matrix = assemble(conductivity(inputs,interior))
    forcing = 1.+.5*float(inputs[12])
    rhs = np.full(interior*interior,forcing) if source is None else np.asarray(source).ravel()
    h = 1./(interior+1)
    return spsolve(matrix,rhs*h*h,permc_spec='COLAMD').reshape(interior,interior)


def solve_one(args):
    inputs, interior = args
    return float(np.max(solve_field(inputs,interior)))


def evaluate(inputs, interior, executor=None):
    jobs = ((row,interior) for row in inputs)
    if executor is None:
        return np.fromiter(map(solve_one,jobs),dtype=float,count=len(inputs))
    return np.fromiter(executor.map(solve_one,jobs,chunksize=32),dtype=float,count=len(inputs))


def numerical_checks():
    """Check manufactured solution, linear source scaling, and matrix symmetry."""
    a = np.zeros(13)
    errors = []
    for n in (16,32,64,128):
        z = np.arange(1,n+1)/(n+1)
        xx,yy = np.meshgrid(z,z,indexing='xy')
        exact = np.sin(np.pi*xx)*np.sin(np.pi*yy)
        actual = solve_field(a,n,2*np.pi*np.pi*exact)
        errors.append(float(np.max(np.abs(actual-exact))))
    matrix = assemble(conductivity(a,32))
    symmetry = float(np.max(np.abs((matrix-matrix.T).data))) if (matrix-matrix.T).nnz else 0.
    source_low = a.copy();source_low[12]=-1
    source_high = a.copy();source_high[12]=1
    linear_error = float(np.max(np.abs(solve_field(source_high,32)-3*solve_field(source_low,32))))
    if not (all(errors[i+1]<errors[i]/3.5 for i in range(3)) and symmetry<1e-12 and linear_error<1e-12):
        raise AssertionError({'manufactured_errors':errors,'symmetry':symmetry,'linearity':linear_error})
    return {'manufactured_max_abs_errors':dict(zip(map(str,(16,32,64,128)),errors)),
            'matrix_symmetry_max_abs':symmetry,'source_scaling_max_abs_error':linear_error}


def timing_benchmark(inputs, executor, repeats=3):
    """Wall timings after warm-up; pool creation excluded but job dispatch included."""
    timings = {}
    for level,n in LEVELS.items():
        if level == 'refined': continue
        evaluate(inputs[:8],n)
        evaluate(inputs[:32],n,executor)
        records={}
        baseline = None
        for mode,ex in [('serial',None),('parallel',executor)]:
            durations=[]
            for repeat in range(repeats):
                start=time.perf_counter();out=evaluate(inputs,n,ex);durations.append(time.perf_counter()-start)
                if baseline is None: baseline=out
                if not np.array_equal(baseline,out):
                    raise AssertionError('Solver outputs changed between repetitions or worker counts.')
            median=float(np.median(durations))
            records[mode]={'seconds':durations,'median_seconds':median,
                           'per_case_seconds':median/len(inputs),'cases':len(inputs)}
        timings[level]=records
    return timings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--size',type=int,default=32768)
    parser.add_argument('--design-size',type=int,default=2048)
    parser.add_argument('--refined-size',type=int,default=512)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'data')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter(); checks=numerical_checks()
    # Separate child streams ensure design independence and fixed benchmarks.
    seeds=np.random.SeedSequence(SEED).spawn(3)
    rng=np.random.default_rng(seeds[0]);design_rng=np.random.default_rng(seeds[1]);timing_rng=np.random.default_rng(seeds[2])
    timing_inputs=timing_rng.uniform(-1,1,(100 if args.pilot else 512,13))
    pool_start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        evaluate(timing_inputs[:32],8,executor)
        pool_startup=time.perf_counter()-pool_start
        timings=timing_benchmark(timing_inputs,executor)
        if args.pilot:
            high=evaluate(timing_inputs,64,executor);fine=evaluate(timing_inputs,128,executor)
            payload={'seed':SEED,'workers':args.workers,'timings':timings,'numerical_checks':checks,
                     'pool_startup_seconds':pool_startup,'refinement_max_abs':float(np.max(np.abs(fine-high))),
                     'refinement_relative_to_response_max':float(np.max(np.abs(fine-high)/fine)),
                     'refinement_rel_rmse':float(np.sqrt(np.mean((fine-high)**2))/np.std(high)),
                     'estimated_generation_seconds':timings['high']['parallel']['per_case_seconds']*(args.size+args.design_size)}
            (args.output/'pde2d_pilot.json').write_text(json.dumps(payload,indent=2)+'\n')
            print(json.dumps(payload,indent=2),flush=True);return
        x=rng.uniform(-1,1,(args.size,13));xd=design_rng.uniform(-1,1,(args.design_size,13))
        values={'inputs':x,'design_inputs':xd};generation_times={}
        for level in ['high','accurate','coarse']:
            t=time.perf_counter();values[level]=evaluate(x,LEVELS[level],executor)
            generation_times[level]=time.perf_counter()-t
            print(f'{level}: {args.size} cases in {generation_times[level]:.2f} s',flush=True)
        t=time.perf_counter();values['design_high']=evaluate(xd,64,executor);generation_times['design_high']=time.perf_counter()-t
        # The first cases are an independent, outcome-unselected refinement sample.
        r=min(args.refined_size,args.size);values['refined_indices']=np.arange(r)
        t=time.perf_counter();values['refined_check']=evaluate(x[:r],128,executor);generation_times['refined']=time.perf_counter()-t
    path=args.output/'pde2d.npz';np.savez_compressed(path,**values)
    error=values['refined_check']-values['high'][:r]
    thresholds={str(p):float(np.quantile(values['design_high'],1-p,method='linear')) for p in [.1,.03,.01,.003]}
    metadata={'seed':SEED,'size':args.size,'design_size':args.design_size,'dim':13,
              'input_distribution':'13 independent Uniform[-1,1] coordinates; first 12 conductivity, last forcing f=1+0.5*x[12]',
              'equation':'-div(k grad u)=f on unit square, homogeneous Dirichlet boundary; dimensionless',
              'conductivity':'k=exp(sum_j amplitudes[j]*inputs[j]*cos(pi*p_j*x)*cos(pi*q_j*y))',
              'modes':MODES,'amplitudes':AMPLITUDES.tolist(),
              'response':'maximum interior nodal solution',
              'parameters':{k:{'interior':n,'spacing':1/(n+1)} for k,n in LEVELS.items()},
              'discretization':'symmetric five-point finite difference, harmonic nodal conductivities at interfaces; scipy sparse direct spsolve with COLAMD',
              'times':{k:v['parallel'] for k,v in timings.items()},'serial_times':{k:v['serial'] for k,v in timings.items()},
              'generation_seconds':generation_times,'pool_startup_seconds':pool_startup,
              'timing_protocol':'Three warm serial and parallel repeats on 512 independent timing inputs, including assembly/solve/response and worker dispatch; pool startup excluded and reported separately.',
              'thresholds':thresholds,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'refinement_max_abs':float(np.max(abs(error))),
              'refinement_max_relative_to_response':float(np.max(abs(error)/values['refined_check'])),
              'refinement_rel_rmse':float(np.sqrt(np.mean(error**2))/np.std(values['high'][:r])),
              'refinement_disagreements':{str(p):int(np.sum((values['high'][:r]>t)!=(values['refined_check']>t))) for p,t in [(p,thresholds[str(p)]) for p in [.1,.03,.01,.003]]},
              'numerical_checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
                             'os':platform.system(),'architecture':platform.machine(),'workers':args.workers,'blas_threads':1},
              'elapsed_seconds':time.perf_counter()-start}
    (args.output/'pde2d_metadata.json').write_text(json.dumps({'pde2d':metadata},indent=2)+'\n')
    print(json.dumps({'saved':str(path),'metadata':metadata},indent=2),flush=True)


if __name__=='__main__':
    main()
