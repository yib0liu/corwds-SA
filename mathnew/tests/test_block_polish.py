"""A conditional prepass must preserve coupling, fixed data and feasibility."""
import unittest
import numpy as np
from scipy import sparse
from mathnew.src.block_polish import polish
from mathnew.src.trust_newton import solve


class TestBlockPolish(unittest.TestCase):
    def test_block_convergence_is_not_global_convergence(self):
        H=np.zeros((4,4));H[np.ix_([1,3],[1,3])]=[[4.,3.],[3.,4.]]
        def objective(x,derivative_order=2):
            return .5*x@H@x,H@x,sparse.csc_matrix(H)
        x=np.array([9.,2.,8.,-1.]);free=np.array([[False,True],[False,True]])
        calls=[]
        def ccd(a,b):
            calls.append((a.copy(),b.copy()))
            return 1.
        result,report=polish(x,objective,free,rounds=1,trials=20,step_size=ccd,record_iterates=True)
        np.testing.assert_array_equal(result[[0,2,3]],x[[0,2,3]])
        self.assertAlmostEqual(result[1],.75)
        self.assertGreater(report['rounds'][0]['global_gradient_after'],1.)
        self.assertTrue(calls)
        self.assertTrue(all(np.array_equal(a[[0,2,3]],b[[0,2,3]]) for a,b in calls))
        energies=[objective(q)[0] for q in report['snapshots']]
        self.assertTrue(np.all(np.diff(energies)<=0))
        final=solve(result,objective,np.flatnonzero(free.ravel()),derivative_orders=True)
        self.assertEqual(final['status'],'converged')
        np.testing.assert_allclose(final['parameters'][[1,3]],0,atol=1e-7)


if __name__=='__main__':unittest.main()
