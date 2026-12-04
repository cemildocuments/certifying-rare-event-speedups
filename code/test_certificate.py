"""Independent checks of the two-stratum variance certificate."""
import unittest
import numpy as np
from scipy.optimize import differential_evolution
from certificate import (audit_rectangle, ratio_max_float, ratio_upper_exact,
                         quadratic_max_exact, optimize_allocation)

class CertificateTests(unittest.TestCase):
    def test_known_unrestricted_rectangle(self):
        # Weighted total variance gives the sharp unrestricted supremum.
        for w,n,B in [((.9,.1),(20,80),120),((.5,.5),(50,50),150),((.999,.001),(100,1),200)]:
            actual,_=ratio_max_float(w,((0,1),(0,1)),n,B)
            self.assertAlmostEqual(actual,B*max(w[i]/n[i] for i in (0,1)),places=9)
            checked=ratio_upper_exact(w,((0,1),(0,1)),n,B)
            self.assertGreaterEqual(checked['upper'],actual)
            self.assertLess(checked['upper']-actual,1e-7)

    def test_random_boxes_against_independent_global_optimizer(self):
        rng=np.random.default_rng(930172)
        for _ in range(30):
            weights=np.array([rng.uniform(.001,.999),0.]); weights[1]=1-weights[0]
            box=np.sort(rng.uniform(0,1,(2,2)),axis=1)
            n=rng.integers(1,100,2); B=250
            def negative_ratio(x):
                p=weights@x
                return -B*np.sum(weights**2*x*(1-x)/n)/(p*(1-p))
            numerical=differential_evolution(negative_ratio,box,tol=1e-10,seed=42,polish=True)
            analytic,_=ratio_max_float(weights,box,n,B)
            self.assertGreaterEqual(analytic,-numerical.fun-1e-9)
            self.assertLess(abs(analytic+numerical.fun),2e-6)
            checked=ratio_upper_exact(weights,box,n,B)
            exact_max,_=quadratic_max_exact(weights,box,n,B,checked['upper'])
            self.assertLessEqual(exact_max,0)

    def test_finite_population_against_grid_and_exhaustive_integer_search(self):
        rng=np.random.default_rng(776194)
        for _ in range(30):
            sizes=rng.integers(5,80,2); population=int(sizes.sum()); weights=sizes/population
            N=int(rng.integers(2,min(60,population-2))); B=min(population-1,N+5)
            box=np.sort(rng.uniform(0,1,(2,2)),axis=1)
            out=optimize_allocation(weights,box,N,B,stratum_sizes=sizes)
            all_values=[ratio_max_float(weights,box,(k,N-k),B,stratum_sizes=sizes)[0]
                        for k in range(max(1,N-sizes[1]),min(sizes[0],N-1)+1)]
            self.assertAlmostEqual(out['ratio_float'],min(all_values),places=9)
            maximum,_=quadratic_max_exact(weights,box,(out['n0'],out['n1']),B,out['ratio_upper'],stratum_sizes=sizes)
            self.assertLessEqual(maximum,0)
            x,y=np.meshgrid(np.linspace(*box[0],101),np.linspace(*box[1],101))
            p=weights[0]*x+weights[1]*y
            n=np.array([out['n0'],out['n1']]); f=(sizes-n)/(n*(sizes-1))
            fpc=(population-B)/(population-1)
            truth=B/fpc*(weights[0]**2*f[0]*x*(1-x)+weights[1]**2*f[1]*y*(1-y))/(p*(1-p))
            self.assertGreaterEqual(out['ratio_upper'],float(truth.max())-1e-10)

    def test_census_small_stratum(self):
        weights=(.999,.001); sizes=(999,1)
        out=optimize_allocation(weights,((0,.01),(.1,1)),80,100,stratum_sizes=sizes)
        self.assertEqual(out['n1'],1)
        self.assertEqual(out['n0'],79)

    def test_binomial_zero_error_endpoint(self):
        alpha=.05; m=100
        box=audit_rectangle((0,m),(m,m),alpha=alpha,padding=0)
        expected=1-(alpha/4)**(1/m)
        self.assertAlmostEqual(box[0,1],expected,places=13)
        self.assertAlmostEqual(box[1,0],1-expected,places=13)

if __name__=='__main__': unittest.main()
