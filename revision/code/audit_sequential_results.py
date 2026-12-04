"""Independently reconstruct finite-population variances and stored summaries."""
from pathlib import Path
import csv,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def close(a,b,label):
    if not np.allclose(a,b,rtol=2e-10,atol=2e-12,equal_nan=True):raise AssertionError(label)

def run():
    checked=0;paths=0;groups={}
    for name in ('sequential','sequential_large'):
        folder=ROOT/'revision/results'/name
        with (folder/'summary.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
        expected=912 if name=='sequential' else 456
        assert len(rows)==expected
        bycfg={}
        for row in rows:
            key=(row['model'],row['quality'],row['tail'],row['budget_fraction']);bycfg.setdefault(key,[]).append(row)
        for (model,quality,tail,bf),rr in bycfg.items():
            data_path=ROOT/'revision/data/pde2d_large.npz' if model=='pde2d_large' else ROOT/'data'/f'{model}.npz'
            with np.load(data_path) as d:
                threshold=np.quantile(d['design_high'],1-float(tail),method='linear');y=d['high']>threshold;z=d[quality]>threshold
            N=len(y);sizes=np.array([np.sum(~z),np.sum(z)]);K=np.array([np.sum(y&~z),np.sum(y&z)]);p=y.mean();B=int(N*float(bf));direct=p*(1-p)*(N-B)/(B*(N-1))
            slug=f'{model}_{quality}_{float(tail)}_{float(bf)}'
            with np.load(folder/(slug+'.npz')) as saved:
                for row in rr:
                    method=row['method'];reps=int(row['reps']);screen=int(row['screen'])
                    close(float(row['p']),p,'population probability');close(float(row['threshold']),threshold,'threshold');close(float(row['direct_variance']),direct,'direct variance')
                    if not reps:
                        total=B-screen;low=max(1,total-int(sizes[1]));high=min(int(sizes[0]),total-1);n0=int(np.clip(round(total*sizes[0]/N),low,high));n=np.array([n0,total-n0]);q=K/sizes
                        v=np.sum((sizes/N)**2*q*(1-q)*(sizes-n)/(n*(sizes-1)))
                        close(float(row['mean_ratio']),v/direct,'proportional variance');continue
                    def arr(key):return saved[method+'__'+key]
                    m,k,n=arr('audit'),arr('success'),arr('allocation');U=arr('upper');error=arr('error')
                    assert m.shape==k.shape==n.shape==(reps,2)
                    assert np.all(m>=0) and np.all(m<=sizes) and np.all(k>=0) and np.all(k<=m) and np.all(k<=K) and np.all(m-k<=sizes-K)
                    assert np.all(m.sum(1)+n.sum(1)+screen==B)
                    if method=='discard512':L=np.broadcast_to(sizes,m.shape);q=np.broadcast_to(K/sizes,m.shape)
                    else:L=sizes-m;q=np.divide(K-k,L,out=np.zeros_like(L,dtype=float),where=L>0)
                    assert np.all(n>=0) and np.all(n<=L) and np.all(n[L>0]>=1)
                    factor=np.divide(L-n,n*(L-1),out=np.zeros_like(L,dtype=float),where=L>1)
                    ratio=np.sum((L/N)**2*q*(1-q)*factor,axis=1)/direct
                    close(arr('ratio'),ratio,'per-path variance');close(float(row['mean_ratio']),ratio.mean(),'mean ratio');close(float(row['ratio_se']),ratio.std(ddof=1)/np.sqrt(reps),'ratio standard error')
                    close(float(row['empirical_mse_ratio']),np.mean(error**2)/direct,'empirical MSE');close(float(row['bias']),error.mean(),'bias')
                    target=float(row['target']);approve=U<=target
                    close(float(row['approval_rate']),approve.mean(),'approval rate')
                    assert int(row['false_approval'])==int(np.sum(approve&(ratio>target+1e-9)))
                    assert int(row['harmful'])==int(np.sum(ratio>1+1e-9))
                    assert int(row['bound_failures'])==int(np.sum(ratio>U+1e-9))
                    assert int(row['coverage_failures'])==int(np.sum(~arr('coverage')))
                    checked+=1;paths+=reps
        groups[name]={'configurations':len(bycfg),'method_rows':len(rows)}
    with (ROOT/'revision/results/ts_neyman/summary.csv').open(newline='') as stream:tsrows=list(csv.DictReader(stream))
    assert len(tsrows)==48
    for row in tsrows:
        with np.load(ROOT/'revision/results/ts_neyman'/(row['configuration']+'.npz')) as d:
            pop=d['populations'];K=d['events'];n=d['allocation'];k=d['successes'];p=K.sum()/pop.sum();B=int(d['budget']);direct=p*(1-p)*(pop.sum()-B)/(B*(pop.sum()-1))
            assert np.all(n.sum(1)==int(d['reference_calls'])) and np.all(n<=pop)
            assert np.all(k<=K) and np.all(n-k<=pop-K)
            estimates=(pop*k/n).sum(1)/pop.sum();close(d['estimates'],estimates,'TS terminal estimate')
            error=estimates-p;rat=error**2/direct;close(float(row['bias']),error.mean(),'TS bias');close(float(row['mse_ratio']),rat.mean(),'TS MSE ratio');close(float(row['mse_ratio_se']),rat.std(ddof=1)/np.sqrt(len(rat)),'TS MSE Monte Carlo SE')
    report={'status':'passed','sequential':groups,'independent_variance_rows':checked,'independent_variance_paths':paths,'ts_neyman_configurations':len(tsrows),'purpose':'Reconstruction from generated populations and per-path stored observations; includes uncertified paths and independent direct-SRS denominators.'}
    (ROOT/'revision/checks/sampling_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':run()
