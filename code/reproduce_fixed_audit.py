"""Reproduce experiments and compare their numerical results with fixed references."""
from pathlib import Path
import argparse
import csv
import json
import math
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RUNTIME_FIELDS={'median_allocator_seconds','max_allocator_seconds','wall_approval_count'}
KEYS=('model','surrogate','tail_design','budget_fraction','audit_budget','method')


def command(*arguments):
    print('Running: '+' '.join(map(str,arguments)),flush=True)
    subprocess.run([sys.executable,*map(str,arguments)],cwd=ROOT,check=True)


def same_value(a,b):
    if str(a).lower() in ('', 'nan') and str(b).lower() in ('', 'nan'):
        return True
    try:
        x,y=float(a),float(b)
        return (math.isnan(x) and math.isnan(y)) or x==y or math.isclose(x,y,rel_tol=2e-10,abs_tol=2e-12)
    except ValueError:
        return a==b


def compare_csv(actual,expected,keys=None,ignored=()):
    with actual.open(newline='') as f: reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    with expected.open(newline='') as f: reader=csv.DictReader(f);ref_fields=reader.fieldnames;reference=list(reader)
    if fields!=ref_fields or len(rows)!=len(reference):raise AssertionError(f'Shape differs: {actual.name}')
    if keys:
        rows.sort(key=lambda r:tuple(r[k] for k in keys));reference.sort(key=lambda r:tuple(r[k] for k in keys))
    mismatches=[]
    for i,(a,b) in enumerate(zip(rows,reference)):
        for field in fields:
            if field not in ignored and not same_value(a[field],b[field]):mismatches.append((i,field,a[field],b[field]))
    if mismatches:raise AssertionError(f'{actual.name}: {len(mismatches)} mismatches, first={mismatches[:5]}')
    return {'file':str(actual.relative_to(ROOT)),'rows':len(rows),'compared_fields':len(fields)-len(set(fields)&set(ignored))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--regenerate-data',action='store_true',help='Recompute all numerical simulations before replay.')
    parser.add_argument('--check-only',action='store_true',help='Validate the bundled outputs without repeating experiments.')
    args=parser.parse_args()
    if args.regenerate_data and args.check_only:parser.error('Choose regeneration or check-only.')
    command(ROOT/'code/test_certificate.py')
    if args.regenerate_data:
        command(ROOT/'code/generate_data.py','--models','oscillator','epidemic','--size','65536','--design-size','8192')
        command(ROOT/'code/pde2d.py','--workers',args.workers,'--size','32768','--design-size','2048','--refined-size','512')
    if not args.check_only:
        command(ROOT/'code/run_study.py','--workers',args.workers,'--replicates','1000','--production-reps','10','--models','pde2d','oscillator','epidemic','--output','summary.csv')
        command(ROOT/'code/hidden_failure.py','--workers',min(args.workers,2),'--output',ROOT/'checks/hidden_failure')
    command(ROOT/'code/audit_results.py')
    checks=[compare_csv(ROOT/'results/summary.csv',ROOT/'results/reference_summary.csv',KEYS,RUNTIME_FIELDS)]
    for path in sorted((ROOT/'checks/reference_hidden_failure').glob('*.csv')):
        checks.append(compare_csv(ROOT/'checks/hidden_failure'/path.name,path))
    # Direct consistency checks of the two-dimensional numerical discretization.
    from pde2d import numerical_checks
    numerical=numerical_checks()
    payload={'status':'passed','comparison_tolerance':{'relative':2e-10,'absolute':2e-12},
             'runtime_dependent_summary_fields':sorted(RUNTIME_FIELDS),'csv_checks':checks,
             'diffusion_numerical_checks':numerical,'regenerated_data':args.regenerate_data,
             'check_only':args.check_only}
    (ROOT/'checks/reproduction_validation.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2),flush=True)

if __name__=='__main__':main()
