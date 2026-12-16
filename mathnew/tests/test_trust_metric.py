"""A stiff constraint normal must not suppress its soft tangent directions."""
import unittest
import numpy as np
from scipy import sparse
from mathnew.src.trust_metric import agent_block_scale
from mathnew.src.trust_newton import solve


class TestTrustMetric(unittest.TestCase):
    def test_rank_one_barrier_retains_tangent(self):
        normal=np.array([1.,1.])/np.sqrt(2);tangent=np.array([1.,-1.])/np.sqrt(2)
        H=sparse.csc_matrix(1e12*np.outer(normal,normal)+.1*np.eye(2))
        S=agent_block_scale(H,np.ones(2),[2]).toarray()
        np.testing.assert_allclose(S@tangent,tangent,rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(S@normal,normal/1e6,rtol=1e-8,atol=1e-12)
        diagonal=1/np.sqrt(H.diagonal())
        self.assertLess(np.linalg.norm(diagonal*tangent),2e-6)

    def test_blocks_preserve_global_cross_hessian(self):
        H=sparse.csc_matrix([[4.,1.,.5,0.],[1.,2.,0.,.2],[.5,0.,5.,1.],[0.,.2,1.,3.]])
        S=agent_block_scale(H,np.array([1.,.3,2.,1.]),[2,2])
        np.testing.assert_array_equal(S.toarray()[:2,2:],0.)
        self.assertGreater(np.linalg.norm((S.T@H@S).toarray()[:2,2:]),0.)

    def test_coupled_quadratic_and_fixed_controls(self):
        H=sparse.csc_matrix([[5.,1.,0.,1.],[1.,2.,.1,0.],[0.,.1,3.,1.],[1.,0.,1.,4.]])
        b=np.array([1.,2.,3.,4.]);initial=np.array([5.,3.,4.,1.]);free=[1,2,3]
        def objective(x):return .5*x@(H@x)-b@x,H@x-b,H
        result=solve(initial,objective,free,block_sizes=[1,2],solver_params={'initial_radius':100.})
        expected=np.linalg.solve(H.toarray()[1:,1:],b[1:]-H.toarray()[1:,0]*initial[0])
        self.assertEqual(result['status'],'converged')
        np.testing.assert_allclose(result['parameters'][1:],expected,atol=1e-9)
        self.assertEqual(result['parameters'][0],initial[0])
        self.assertEqual(result['solver_params']['metric'],'agent-block')

    def test_log_barrier_keeps_ccd_and_original_gradient_tolerance(self):
        normal=np.ones(2);tangent=np.array([1.,-1.]);mu=1e-4
        def objective(x):
            gap=1.-x.sum()
            if gap<=0:raise ValueError('outside barrier domain')
            a=x.sum()-.5;b=x@tangent-2.
            return (.5*(a*a+b*b)-mu*np.log(gap),
                    (a+mu/gap)*normal+b*tangent,
                    sparse.csc_matrix((1+mu/gap**2)*np.outer(normal,normal)+np.outer(tangent,tangent)))
        def ccd(x,y):
            change=(y-x).sum()
            return min(1.,.99*(1-x.sum())/change) if change>0 else 1.
        result=solve(np.array([.5-5e-9,.5-5e-9]),objective,[0,1],block_sizes=[2],
                     step_size=ccd,record_iterates=True,solver_params={'max_iterations':200})
        self.assertEqual(result['status'],'converged')
        states=result['accepted_iterates']['parameters']
        self.assertTrue(np.all(states.sum(axis=1)<1.))
        self.assertTrue(np.all(np.diff([objective(x)[0] for x in states])<0.))
        self.assertLessEqual(result['history'][-1]['gradient_norm'],1e-6)


if __name__=='__main__':unittest.main()
