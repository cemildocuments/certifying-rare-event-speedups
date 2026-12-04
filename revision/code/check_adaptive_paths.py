import sys,math,json,time
from fractions import Fraction
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'revision/code'))
from audit_policy import run_policy,clear_cache
from sequential_certificate import conditional_variance,audit_region
class Next(Exception):
    def __init__(self,h,n):self.h=h;self.n=n

def evaluate(K,policy):
    sizes=np.array([60,60]);B=60;screen=2;M=int(sizes.sum());p=sum(K)/M;vd=p*(1-p)*(M-B)/(B*(M-1))
    stats={'paths':0,'approved_mass':Fraction(0),'false_approval_mass':Fraction(0),'ever_excluded_mass':Fraction(0),'mass':Fraction(0),'mean_ratio':0.,'mean_audit':0.,'max_stages':0}
    def walk(history,prob):
        pos=0
        def observe(h,n):
            nonlocal pos
            if pos==len(history):raise Next(h,n)
            oh,on,k=history[pos];assert(oh,on)==(h,n);pos+=1;return k
        try:r=run_policy(sizes,B,screen,observe,policy=policy)
        except Next as nxt:
            m=sum(n for h,n,k in history if h==nxt.h);k=sum(k for h,n,k in history if h==nxt.h)
            L=int(sizes[nxt.h])-m;R=K[nxt.h]-k;n=nxt.n
            assert 0<=n<=L
            for z in range(max(0,n-(L-R)),min(n,R)+1):
                pr=Fraction(math.comb(R,z)*math.comb(L-R,n-z),math.comb(L,n))
                walk(history+[(nxt.h,n,z)],prob*pr)
            return
        stats['paths']+=1;stats['mass']+=prob;stats['max_stages']=max(stats['max_stages'],len(r['stages']))
        m=np.array(r['audit_counts']);k=np.array(r['audit_successes']);n=np.array(r['allocation']);L=sizes-m
        assert screen+int(m.sum())+int(n.sum())==B
        assert np.all(n<=L) and np.all(n[L>0]>=1)
        # Exact conditional first moment from the remaining hypergeometric means.
        first=(Fraction(int(k.sum()))+sum(Fraction(int(L[h]))*Fraction(K[h]-int(k[h]),int(L[h])) for h in (0,1) if L[h]))/M
        assert first==Fraction(sum(K),M)
        rat=conditional_variance(sizes,K,k,m,n)/vd
        stats['mean_ratio']+=float(prob)*rat;stats['mean_audit']+=float(prob)*int(m.sum())
        if r['approved']:
            stats['approved_mass']+=prob
            if rat>1+1e-9:stats['false_approval_mass']+=prob
        bad=False
        for stage in r['stages']:
            bounds=audit_region(sizes,stage['k'],stage['m'],mode='uniform' if 'uniform' in policy else 'spike')['total_bounds']
            bad |= any(not bounds[h][0]<=K[h]<=bounds[h][1] for h in (0,1))
        if bad:stats['ever_excluded_mass']+=prob
    walk([],Fraction(1))
    assert stats['mass']==1 and stats['false_approval_mass']<=Fraction(1,20)
    assert stats['ever_excluded_mass']<=Fraction(1,20)
    return {'K':K,'policy':policy,**{k:(float(v) if isinstance(v,Fraction) else v) for k,v in stats.items()}}
start=time.perf_counter();out=[]
for K in [(0,60),(3,56),(12,48),(30,30)]:
    for policy in ['adaptive','proportional','adaptive_uniform']:
        out.append(evaluate(K,policy));clear_cache()
print(json.dumps({'population_sizes':[60,60],'budget':60,'screen_cost':2,'results':out,'elapsed_seconds':time.perf_counter()-start},indent=2))
