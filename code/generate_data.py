"""Generate independent threshold-design and benchmark ensembles with timed solvers."""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','10')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import time,json,hashlib,platform,sys,argparse
import numpy as np
import numba
from simulators import MODEL_SPECS
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--size',type=int,default=65536);p.add_argument('--design-size',type=int,default=8192);p.add_argument('--models',nargs='+',default=['oscillator','epidemic']);args=p.parse_args()
 (ROOT/'data').mkdir(exist_ok=True,parents=True); metadata=json.loads((ROOT/'data'/'metadata.json').read_text()) if (ROOT/'data'/'metadata.json').exists() else {}
 for mi,(name,spec) in enumerate(MODEL_SPECS.items()):
    if name not in args.models: continue
    rng=np.random.default_rng(2026120300+mi); x=rng.uniform(-1,1,(args.size,spec['dim'])); xd=rng.uniform(-1,1,(args.design_size,spec['dim']))
    fun=spec['function']; values={'inputs':x,'design_inputs':xd}; times={}
    for level in ['high','accurate','coarse']:
        fun(x[:16],**spec[level]) # compilation and thread warm-up excluded
        durations=[]
        for repeat in range(3):
            start=time.perf_counter(); y=fun(x,**spec[level]); durations.append(time.perf_counter()-start)
        values[level]=y; times[level]={'seconds':durations,'median_seconds':float(np.median(durations)),'per_case_seconds':float(np.median(durations)/len(x))}
    values['design_high']=fun(xd,**spec['high'])
    values['refined_check']=fun(x[:2048],**spec['refined'])
    values['refined_indices']=np.arange(2048)
    path=ROOT/'data'/f'{name}.npz';np.savez_compressed(path,**values)
    thresholds={str(p):float(np.quantile(values['design_high'],1-p,method='linear')) for p in [.1,.03,.01,.003]}
    metadata[name]={'seed':2026120300+mi,'size':args.size,'design_size':args.design_size,'dim':spec['dim'],'parameters':{k:spec[k] for k in ['high','accurate','coarse','refined']},'times':times,'thresholds':thresholds,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'refinement_max_abs':float(np.max(abs(values['refined_check']-values['high'][:2048]))),'refinement_rel_rmse':float(np.sqrt(np.mean((values['refined_check']-values['high'][:2048])**2))/np.std(values['high'][:2048]))}
    print(name,json.dumps(metadata[name]),flush=True)
 metadata['environment']={'python':sys.version,'numpy':np.__version__,'numba':numba.__version__,'os':platform.system(),'architecture':platform.machine(),'threads':numba.get_num_threads()}
 (ROOT/'data'/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
if __name__=='__main__':main()
