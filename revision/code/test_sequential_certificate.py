import math
import unittest
from fractions import Fraction
import numpy as np
from scipy.stats import hypergeom
from scipy.optimize import differential_evolution
from sequential_certificate import (confidence_sequence,audit_region,ratio_max_float,
    ratio_upper_exact,quadratic_max_exact,optimize_allocation,conditional_variance,production_estimate,fixed_interval)

class SequentialCertificateTests(unittest.TestCase):
    def test_spike_uniform_and_positive_spike_exactly(self):
        self.assertLess(confidence_sequence(1000,0,100,.025,mode='spike')[1],confidence_sequence(1000,0,100,.025,mode='uniform')[1])
        M=8;alpha=Fraction(1,10)
        for m in range(M+1):
            for k in range(m+1):
                masses=[]
                for K in range(M+1):
                    mass=Fraction(math.comb(K,k)*math.comb(M-K,m-k),math.comb(M,m)) if k<=K and m-k<=M-K else Fraction(0)
                    masses.append(mass)
                for mode,spike_at in [('uniform',0),('spike',0),('spike',M)]:
                    mix=sum(masses)/Fraction(M+1)
                    if mode=='spike':mix=(mix+masses[spike_at])/2
                    allowed=[K for K,mass in enumerate(masses) if mass>=alpha*mix]
                    observed=confidence_sequence(M,k,m,.1,mode=mode,spike_at=spike_at)
                    self.assertEqual(observed,(min(allowed),max(allowed)))

    def test_fixed_interval_coverage_exact_enumeration(self):
        M=12;alpha=Fraction(1,10)
        for m in range(M+1):
            intervals=[fixed_interval(M,k,m,.1,exact=True) for k in range(m+1)]
            for K in range(M+1):
                failure=Fraction(0)
                for k,(lo,hi) in enumerate(intervals):
                    if (lo<=K<=hi) or k>K or m-k>M-K:continue
                    failure+=Fraction(math.comb(K,k)*math.comb(M-K,m-k),math.comb(M,m))
                self.assertLessEqual(failure,alpha)

    def test_mixture_identity_and_integer_inversion(self):
        for M in (4,9,20):
            for m in range(M+1):
                for k in range(m+1):
                    pmfs=np.array([hypergeom.pmf(k,M,K,m) for K in range(M+1)])
                    self.assertAlmostEqual(pmfs.mean(),1/(m+1),places=13)
                    region=confidence_sequence(M,k,m,.1,mode="uniform")
                    allowed=[K for K in range(M+1) if (m+1)*pmfs[K]>=.1-1e-13]
                    self.assertEqual(region,(min(allowed),max(allowed)))

    def test_anytime_coverage_by_exact_small_population_recursion(self):
        alpha=.1
        for M in (6,12,20):
            regions={(m,k):confidence_sequence(M,k,m,alpha) for m in range(M+1) for k in range(m+1)}
            for K in range(M+1):
                alive={0:Fraction(1)};failed=Fraction(0)
                for m in range(M):
                    nextalive={}
                    for k,prob in alive.items():
                        for y,numerator in [(1,K-k),(0,M-K-(m-k))]:
                            if numerator<=0:continue
                            mass=prob*Fraction(numerator,M-m);newk=k+y
                            low,high=regions[(m+1,newk)]
                            if low<=K<=high:nextalive[newk]=nextalive.get(newk,Fraction(0))+mass
                            else:failed+=mass
                    alive=nextalive
                self.assertLessEqual(float(failed),alpha+1e-15)
                self.assertEqual(failed+sum(alive.values()),1)

    def test_fractional_ratio_against_global_optimizer_and_exact_sign(self):
        rng=np.random.default_rng(77061)
        interior_cases=0
        for _ in range(50):
            sizes=rng.integers(20,90,2);m=np.array([rng.integers(0,x//3+1) for x in sizes]);k=np.array([rng.integers(0,x+1) for x in m]);L=sizes-m
            n=np.array([rng.integers(1,x) for x in L]);B=int(m.sum()+n.sum()+1)
            if B>=sizes.sum():continue
            bounds=np.array([[rng.integers(k[h],k[h]+L[h]//2+1),rng.integers(k[h]+L[h]//2,k[h]+L[h]+1)] for h in (0,1)])
            box=(bounds-k[:,None])/L[:,None];w=L/sizes.sum();offset=k.sum()/sizes.sum();F=(sizes.sum()-B)/(sizes.sum()-1)
            a=B/F*w*w*(L-n)/(n*(L-1))
            def objective(x):
                p=offset+w@x
                if p<=0 or p>=1:return 0.
                return -np.sum(a*x*(1-x))/(p*(1-p))
            best=differential_evolution(objective,box,tol=1e-11,seed=2,polish=True)
            result,witness=ratio_max_float(sizes,k,m,n,B,bounds)
            self.assertGreaterEqual(result,-best.fun-1e-9)
            self.assertLess(abs(result+best.fun),1e-6)
            if witness is not None and np.all(np.array(witness)>box[:,0]+1e-6) and np.all(np.array(witness)<box[:,1]-1e-6):interior_cases+=1
            checked=ratio_upper_exact(sizes,k,m,n,B,bounds)
            exact,_=quadratic_max_exact(sizes,k,m,n,B,bounds,checked['upper'])
            self.assertLessEqual(exact,0)
        # Offset denominators genuinely permit interior maxima.
        sizes=(100,100);m=(50,50);k=(25,25);n=(20,20);B=150;bounds=((25,75),(25,75))
        value,witness=ratio_max_float(sizes,k,m,n,B,bounds)
        self.assertTrue(np.allclose(witness,(.5,.5)))

    def test_integer_allocation_exhaustively(self):
        rng=np.random.default_rng(38248)
        for _ in range(30):
            sizes=rng.integers(8,30,2);m=np.minimum(sizes-1,rng.integers(0,5,2));k=np.array([rng.integers(x+1) for x in m]);L=sizes-m
            T=int(rng.integers(2,min(L.sum(),20)));B=int(m.sum()+T+1)
            if B>=sizes.sum():continue
            bounds=audit_region(sizes,k,m)['total_bounds']
            opt=optimize_allocation(sizes,k,m,T,B,total_bounds=bounds)
            vals=[ratio_max_float(sizes,k,m,(n0,T-n0),B,bounds)[0] for n0 in range(max(1,T-L[1]),min(L[0],T-1)+1)]
            self.assertAlmostEqual(opt['ratio_float'],min(vals),places=9)

    def test_audit_reuse_conditional_unbiasedness_and_variance(self):
        sizes=np.array((9,7));K=np.array((3,5));m=np.array((3,2));n=np.array((4,3));target=K.sum()/sizes.sum()
        for k0 in range(4):
            for k1 in range(3):
                k=np.array((k0,k1));remaining=sizes-m;events=K-k
                if np.any(events<0) or np.any(events>remaining):continue
                first=second=0.
                for y0 in range(n[0]+1):
                    for y1 in range(n[1]+1):
                        y=np.array((y0,y1));mass=np.prod(hypergeom.pmf(y,remaining,events,n))
                        est=production_estimate(sizes,k,m,y,n);first+=mass*est;second+=mass*(est-target)**2
                self.assertAlmostEqual(first,target,places=13)
                self.assertAlmostEqual(second,conditional_variance(sizes,K,k,m,n),places=13)

    def test_audited_census_and_singleton(self):
        sizes=(3,20);k=(2,1);m=(3,2);B=15;T=9
        region=audit_region(sizes,k,m)
        self.assertEqual(region['total_bounds'][0],(2,2))
        out=optimize_allocation(sizes,k,m,T,B)
        self.assertEqual(out['n0'],0);self.assertEqual(out['n1'],9)
        maximum,_=quadratic_max_exact(sizes,k,m,(0,9),B,out['total_bounds'],out['ratio_upper'])
        self.assertLessEqual(maximum,0)

if __name__=='__main__':unittest.main()
