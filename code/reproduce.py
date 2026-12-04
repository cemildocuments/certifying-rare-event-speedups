"""Recompute sequential experiments and validate numerical research outputs."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,json,math,subprocess,sys,os
ROOT=Path(__file__).resolve().parents[1]
SEQUENTIAL_KEYS=('model','quality','tail','budget_fraction','method')
IGNORED_TS={'simulation_wall_seconds','threads'}

def command(*args,output=None):
    print('Running: '+' '.join(map(str,args)),flush=True)
    env=os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):env[name]='1'
    if output:
        with Path(output).open('w') as stream:subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,stdout=stream,check=True)
    else:subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,check=True)

def same(a,b):
    if str(a).lower() in ('','nan') and str(b).lower() in ('','nan'):return True
    try:
        a,b=float(a),float(b)
        return (math.isnan(a) and math.isnan(b)) or a==b or math.isclose(a,b,rel_tol=2e-10,abs_tol=2e-12)
    except ValueError:return a==b

def compare(actual,reference,keys=(),ignored=()):
    with actual.open(newline='') as f:r=csv.DictReader(f);fields=r.fieldnames;rows=list(r)
    with reference.open(newline='') as f:r=csv.DictReader(f);rf=r.fieldnames;ref=list(r)
    if fields!=rf or len(rows)!=len(ref):raise AssertionError(f'Different table shape: {actual}')
    if keys:
        rows.sort(key=lambda r:tuple(r[k] for k in keys));ref.sort(key=lambda r:tuple(r[k] for k in keys))
    bad=[]
    for i,(a,b) in enumerate(zip(rows,ref)):
        for f in fields:
            if f not in ignored and not same(a[f],b[f]):bad.append((i,f,a[f],b[f]))
    if bad:raise AssertionError(f'{actual.name}: {len(bad)} differences; first {bad[:5]}')
    return {'file':str(actual.relative_to(ROOT)),'rows':len(rows),'compared_fields':len(fields)-len(set(fields)&set(ignored))}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--check-only',action='store_true',help='Run mathematical checks and validate bundled research results.')
    ap.add_argument('--regenerate-data',action='store_true',help='Recompute the four numerical ensembles before sampling experiments.')
    ap.add_argument('--fixed-audit-study',action='store_true',help='Also rerun the original 144 fixed-audit configurations.')
    ap.add_argument('--online',action='store_true',help='Also execute a fresh on-demand diffusion timing session.')
    ap.add_argument('--online-output',type=Path)
    args=ap.parse_args()
    if args.workers<1:ap.error('workers must be positive')
    if args.check_only and (args.regenerate_data or args.fixed_audit_study or args.online):ap.error('check-only is a validation-only mode')
    command(ROOT/'code/test_certificate.py')
    command(ROOT/'revision/code/test_sequential_certificate.py')
    command(ROOT/'revision/code/check_adaptive_paths.py',output=ROOT/'revision/checks/independent_adaptive_paths.json')
    if args.regenerate_data:
        command(ROOT/'code/generate_data.py','--models','oscillator','epidemic','--size',65536,'--design-size',8192)
        command(ROOT/'code/pde2d.py','--workers',args.workers,'--size',32768,'--design-size',2048,'--refined-size',512)
        command(ROOT/'revision/code/generate_large_pde.py','--workers',args.workers)
    if not args.check_only:
        command(ROOT/'revision/code/run_sequential.py','--workers',args.workers,'--reps',1000,'--fresh')
        command(ROOT/'revision/code/run_sequential.py','--workers',args.workers,'--reps',1000,'--large','--fresh')
        command(ROOT/'revision/code/ts_neyman.py','--threads',args.workers,'--replicates',1000)
        command(ROOT/'revision/code/optional_stopping_stress.py','--workers',min(args.workers,2))
        command(ROOT/'revision/code/sequential_stress_cases.py','--replicates',250)
    else:command(ROOT/'revision/code/ts_neyman.py','--threads',args.workers,'--checks-only')
    if args.fixed_audit_study:command(ROOT/'code/reproduce_fixed_audit.py','--workers',args.workers)
    command(ROOT/'revision/code/audit_sequential_results.py')
    command(ROOT/'revision/code/audit_online.py')
    command(ROOT/'revision/code/analyze_online.py','--resamples',5000,'--seed',2026120341)
    checks=[]
    for name in ('sequential','sequential_large'):
        checks.append(compare(ROOT/'revision/results'/name/'summary.csv',ROOT/'revision/results'/f'reference_{name}_summary.csv',SEQUENTIAL_KEYS))
    checks.append(compare(ROOT/'revision/results/ts_neyman/summary.csv',ROOT/'revision/results/reference_ts_neyman_summary.csv',('configuration',),IGNORED_TS))
    checks.append(compare(ROOT/'revision/checks/optional_stopping/results.csv',ROOT/'revision/checks/optional_stopping/reference_results.csv',('negative_size','budget_fraction','screen_fraction','negative_total_events','method')))
    for path in sorted((ROOT/'revision/checks/reference_sequential_cases').glob('*.csv')):
        checks.append(compare(ROOT/'revision/checks/sequential_cases'/path.name,path))
    checks.append(compare(ROOT/'revision/results/online/efficiency_bootstrap.csv',ROOT/'revision/results/reference_online_bootstrap.csv',('condition','method')))
    online_output=None
    if args.online:
        online_output=args.online_output or ROOT/'revision/results'/('online_reproduced_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        command(ROOT/'revision/code/online_benchmark.py','--workers',args.workers,'--reps',20,'--size',8192,'--budget',2048,'--cost-model',ROOT/'data/cost_model.json','--design-metadata',ROOT/'data/pde2d_metadata.json','--output',online_output)
        command(ROOT/'revision/code/audit_online.py','--input',online_output,'--output',online_output/'independent_audit.json')
        command(ROOT/'revision/code/analyze_online.py','--input',online_output,'--resamples',5000,'--seed',2026120341)
    report={'status':'passed','version':'1.1.0','check_only':args.check_only,'fresh_sampling_recomputation':not args.check_only,'regenerated_data':args.regenerate_data,'fixed_audit_study':args.fixed_audit_study,'online_output':str(online_output) if online_output else None,'csv_checks':checks,'tolerances':{'relative':2e-10,'absolute':2e-12},'excluded_runtime_fields':sorted(IGNORED_TS)}
    (ROOT/'revision/checks'/('bundled_validation.json' if args.check_only else 'reproduction_validation.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
