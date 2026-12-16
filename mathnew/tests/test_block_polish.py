"""A conditional prepass must preserve coupling, fixed data and feasibility."""
import unittest
import numpy as np
from scipy import sparse
from mathnew.src.block_polish import polish
from mathnew.src.trust_newton import solve


class TestBlockPolish(unittest.TestCase):
    def test_selected_columns_leave_geometry_fixed_and_keep_coupling(self):
        H=np.diag([0.,4.,3.,0.,5.,2.])
        H[1,2]=H[2,1]=.5;H[4,5]=H[5,4]=.4;H[2,5]=H[5,2]=1.
        def objective(x,derivative_order=2):
            return .5*x@H@x,H@x,sparse.csc_matrix(H)
        x=np.array([9.,10.,2.,8.,-10.,-1.])
        free=np.array([[False,True,True],[False,True,True]])
        calls=[]
        def ccd(a,b):
            calls.append((a.copy(),b.copy()))
            return 1.
        result,report=polish(x,objective,free,columns=[2],rounds=1,trials=20,
            step_size=ccd,record_iterates=True)
        unchanged=[0,1,3,4,5]
        np.testing.assert_array_equal(result[unchanged],x[unchanged])
        self.assertAlmostEqual(result[2],-4./3.)
        self.assertEqual(report['active_columns'],[2])
        self.assertGreater(report['rounds'][0]['global_gradient_after'],10.)
        self.assertTrue(calls)
        self.assertTrue(all(np.array_equal(a[unchanged],b[unchanged]) for a,b in calls))
        final=solve(result,objective,np.flatnonzero(free.ravel()),derivative_orders=True)
        self.assertEqual(final['status'],'converged')
        np.testing.assert_allclose(final['parameters'][free.ravel()],0.,atol=1e-7)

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
