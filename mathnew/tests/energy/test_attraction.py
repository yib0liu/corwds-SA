"""Full explicit C++ control derivatives against autograd and structural checks."""
import unittest
import numpy as np
from scipy import sparse
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import reparam_curve
from mathnew.tests.energy.test_pair_collision import fixture


class TestAttraction(unittest.TestCase):
    def test_control_derivatives_against_autograd(self):
        for ng, nd, kg in ((5,5,4),(7,7,5),(15,7,5)):
            x=fixture(ng,nd)
            pairs=[(0,1),(2,0),(1,2)]
            times=np.array([.3,.5,.95,1.5,1.8],dtype=np.float64)
            weights=np.zeros(len(times));weights[:-1]+=np.diff(times)/2;weights[1:]+=np.diff(times)/2
            z=torch.tensor(x.ravel(),dtype=torch.float64,requires_grad=True)
            def reference(flat):
                points=[reparam_curve.evaluate(torch.tensor(times),row[:2*ng].reshape(ng,2),row[2*ng:],2.3,
                        n_g=ng,n_d=nd,k_g=kg)[0] for row in flat.reshape(3,-1)]
                value=flat.sum()*0.
                for i,j in pairs:
                    rho=torch.linalg.vector_norm(points[i]-points[j],dim=-1)
                    excess=rho-2.
                    value=value+(torch.tensor(weights)*torch.where(excess>0,excess**3/3,0.)).sum()
                return value
            expected=[reference(z).detach().numpy(),torch.autograd.functional.jacobian(reference,z).numpy(),
                      torch.autograd.functional.hessian(reference,z).numpy()]
            cfg=dict(t1=2.3,n_g=ng,n_d=nd,k_g=kg)
            e,g,csc=cpp.attraction_energy(x,pairs,times,**cfg)
            H=sparse.csc_matrix(csc,shape=(x.size,x.size)).toarray()
            for actual,want in zip((e,g,H),expected):
                np.testing.assert_allclose(actual,want,rtol=2e-9,atol=2e-9)
            self.assertGreater(e,0.)
            np.testing.assert_allclose(H,H.T,atol=1e-11)
            for order in (0,1):
                v,grad,h=cpp.attraction_energy(x,pairs,times,derivative_order=order,**cfg)
                self.assertEqual(v,e);self.assertEqual(len(h[0]),0)
                if order:np.testing.assert_array_equal(grad,g)
                else:self.assertEqual(grad.size,0)
            # A global translation leaves all pair distances unchanged.
            direction=np.zeros_like(x);direction[:,:2*ng:2]=1.
            self.assertAlmostEqual(g@direction.ravel(),0.,places=10)
            np.testing.assert_allclose(H@direction.ravel(),0.,atol=1e-9)

    def test_inactive_coincident_and_threshold_pairs(self):
        ng,nd=5,5
        row=np.r_[np.tile([0.,0.],(ng,1)).ravel(),np.full(nd,.5)]
        for distance in (0.,1.,2.):
            x=np.tile(row,(2,1));x[1,1:2*ng:2]=distance
            e,g,h=cpp.attraction_energy(x,[(0,1)],np.array([10.,30.]),t1=40.,n_g=ng,n_d=nd,k_g=4)
            self.assertEqual(e,0.);np.testing.assert_array_equal(g,0.);self.assertEqual(len(h[0]),0)
        # Constant locations have an exact integral of a constant penalty.
        x[1,1:2*ng:2]=3.
        e=cpp.attraction_energy(x,[(0,1)],np.array([10.,13.,30.]),t1=40.,n_g=ng,n_d=nd,k_g=4)[0]
        self.assertAlmostEqual(e,20/3,places=12)

    def test_only_selected_pairs_and_sum_of_pair_hessians(self):
        x=fixture(7,7);D=x.shape[1];times=np.linspace(3.,35.,7)
        cfg=dict(t1=40.,n_g=7,n_d=7,k_g=5)
        pairs=[(0,2),(2,1)]
        e,g,csc=cpp.attraction_energy(x,pairs,times,**cfg)
        expected_e=0.;expected_g=np.zeros(x.size);expected_h=np.zeros((x.size,x.size))
        for a,b in pairs:
            v,j,h=cpp.attraction_energy(x[[a,b]].copy(),[(0,1)],times,**cfg)
            indices=np.r_[np.arange(a*D,(a+1)*D),np.arange(b*D,(b+1)*D)]
            expected_e+=v;expected_g[indices]+=j
            expected_h[np.ix_(indices,indices)]+=sparse.csc_matrix(h,shape=(2*D,2*D)).toarray()
        self.assertAlmostEqual(e,expected_e,places=11)
        np.testing.assert_allclose(g,expected_g,atol=1e-10)
        np.testing.assert_allclose(sparse.csc_matrix(csc,shape=expected_h.shape).toarray(),expected_h,atol=1e-9)

    def test_invalid_inputs_raise(self):
        x=fixture(7,7);cfg=dict(t1=40.,n_g=7,n_d=7)
        for pairs in ([(0,0)],[(0,3)],[(0,1),(1,0)]):
            with self.assertRaises(ValueError):cpp.attraction_energy(x,pairs,np.array([0.,40.]),**cfg)
        for times in ([1.],[2.,1.],[-1.,40.],[0.,41.],[0.,np.nan]):
            with self.assertRaises(ValueError):cpp.attraction_energy(x,[(0,1)],np.array(times),**cfg)
        for radius in (0.,-1.,float('inf')):
            with self.assertRaises(ValueError):cpp.attraction_energy(x,[(0,1)],np.array([0.,40.]),maximum_distance=radius,**cfg)


if __name__=='__main__':unittest.main()
