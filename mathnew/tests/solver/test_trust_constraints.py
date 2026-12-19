import unittest
import numpy as np
from scipy import sparse
from mathnew.src.trust_constraints import constrained_proposal
from mathnew.src.trust_newton import solve


class TestConstrainedDirection(unittest.TestCase):
    def test_blocked_normal_does_not_shrink_tangent(self):
        step,failed=constrained_proposal(np.array([-10.,-1.]),sparse.eye(2),2.,
            sparse.csr_matrix([[1.,0.],[0.,0.]]),np.array([-100.,-1.]),np.array([.1,1.]))
        self.assertFalse(failed)
        np.testing.assert_allclose(step,[.1,1.],atol=1e-7)

    def test_full_objective_and_ccd_still_decide_acceptance(self):
        def objective(x):
            if x[0]>=1.:raise ValueError('Invalid domain')
            e=.5*(x[0]-.8)**2+.5*(x[1]-2.)**2-.01*np.log(1-x[0])
            g=np.array([x[0]-.8+.01/(1-x[0]),x[1]-2.])
            return e,g,sparse.diags([1.+.01/(1-x[0])**2,1.])
        def constraints(x,indices):
            return sparse.csr_matrix([[1.,0.]])[:,indices],np.array([-100.]),np.array([.99*(1-x[0])])
        def ccd(a,b):
            return min(1.,.99*(1-a[0])/(b[0]-a[0])) if b[0]>a[0] else 1.
        result=solve(np.array([.95,-1.]),objective,np.arange(2),step_size=ccd,
                     linear_constraints=constraints,record_iterates=True)
        self.assertEqual(result['status'],'converged')
        np.testing.assert_allclose(result['parameters'],[(1.8-np.sqrt(.08))/2,2.],atol=1e-6)
        self.assertTrue(np.all(result['accepted_iterates']['parameters'][:,0]<1.))


if __name__=='__main__':unittest.main()
