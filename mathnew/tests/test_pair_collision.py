"""Full control derivatives versus PyTorch autograd, and sparse pair semantics."""
import unittest
import numpy as np
from scipy import sparse
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import reparam_curve


def fixture(ng,nd):
    s=np.linspace(0.,1.,ng)
    cg=np.column_stack((2*s,.04*np.sin(2*np.pi*s)))
    rows=[]
    for shift,lo,hi in ((0.,.08,.9),(.72,.1,.88),(4.,.1,.9)):
        rows.append(np.r_[(cg+[0.,shift]).ravel(),np.linspace(lo,hi,nd)])
    return np.array(rows)


class TestPairCollision(unittest.TestCase):
    def test_sparse_blocks_equal_sum_of_individual_pairs(self):
        ng,nd=7,7
        base=fixture(ng,nd)[0]
        rows=[]
        for i in range(4):
            row=base.copy()
            row[1:2*ng:2]+=.66*i
            row[2*ng:]=np.linspace(.08+.01*i,.92-.01*i,nd)
            rows.append(row)
        x=np.array(rows)
        D=x.shape[1]
        cfg=dict(t1=40.,samples=129,minimum_distance=.6,
                 activation_distance=1.5,n_g=ng,n_d=nd)
        value,gradient,csc=cpp.pair_collision_energy(x,**cfg)
        expected_value=0.
        expected_gradient=np.zeros(x.size)
        expected_hessian=np.zeros((x.size,x.size))
        for i in range(len(x)):
            for j in range(i+1,len(x)):
                e,g,h=cpp.pair_collision_energy(x[[i,j]].copy(),**cfg)
                indices=np.r_[np.arange(i*D,(i+1)*D),np.arange(j*D,(j+1)*D)]
                expected_value+=e
                expected_gradient[indices]+=g
                expected_hessian[np.ix_(indices,indices)]+=sparse.csc_matrix(
                    h,shape=(2*D,2*D)).toarray()
        self.assertAlmostEqual(value,expected_value,places=11)
        np.testing.assert_allclose(gradient,expected_gradient,rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(sparse.csc_matrix(csc,shape=expected_hessian.shape).toarray(),
                                   expected_hessian,rtol=1e-12,atol=1e-9)

    def test_noninteger_duration_includes_exact_endpoint(self):
        x=fixture(7,7)
        # Multiplying t1 by the sample index before dividing rounded the last
        # internally generated sample above t1 for this duration and count.
        cfg=dict(t1=3.7,samples=19,n_g=7,n_d=7)
        self.assertGreater(3.7*18/18,3.7)
        self.assertGreater(energy_value:=cpp.pair_collision_energy(x,**cfg)[0],0.)
        self.assertTrue(np.isfinite(energy_value))
        self.assertEqual(cpp.pair_collision_step_size(x,x,**cfg),1.)

    def test_cpp_against_autograd_in_all_controls(self):
        for ng,nd,kg in ((5,5,4),(7,7,5),(15,7,5)):
            x=fixture(ng,nd)
            t1,Q,r,h=2.3,9,.6,.25
            z=torch.tensor(x.ravel(),dtype=torch.float64,requires_grad=True)
            t=torch.linspace(0.,t1,Q,dtype=torch.float64)
            weights=torch.full((Q,),t1/(Q-1),dtype=torch.float64);weights[[0,-1]]*=.5
            def reference(flat):
                points=[]
                for row in flat.reshape(3,-1):
                    points.append(reparam_curve.evaluate(t,row[:2*ng].reshape(ng,2),row[2*ng:],t1,
                                  n_g=ng,n_d=nd,k_g=kg)[0])
                result=flat.new_zeros(())
                for i in range(3):
                    for j in range(i+1,3):
                        gap=torch.linalg.vector_norm(points[i]-points[j],dim=-1)-r
                        barrier=torch.where(gap<h,-(gap-h)**2*torch.log(gap/h),0.)
                        result=result+(weights*barrier).sum()
                return result
            expected=(float(reference(z).detach()),torch.autograd.functional.jacobian(reference,z),
                      torch.autograd.functional.hessian(reference,z))
            cfg=dict(t1=t1,samples=Q,minimum_distance=r,activation_distance=h,n_g=ng,n_d=nd,k_g=kg)
            e,g,csc=cpp.pair_collision_energy(x,**cfg)
            H=sparse.csc_matrix(csc,shape=(x.size,x.size)).toarray()
            for actual,want in zip((e,g,H),expected):
                np.testing.assert_allclose(actual,want,rtol=2e-9,atol=2e-10)
            self.assertGreater(e,0.)
            D=x.shape[1]
            self.assertGreater(np.linalg.norm(H[:D,D:2*D]),1e-3)
            np.testing.assert_allclose(H,H.T,atol=2e-12)
            np.testing.assert_array_equal(H[2*D:],0.)
            for order in (0,1):
                part=cpp.pair_collision_energy(x,derivative_order=order,**cfg)
                self.assertAlmostEqual(part[0],e,places=13)
                if order==1:np.testing.assert_allclose(part[1],g,atol=1e-12)
                else:self.assertEqual(part[1].size,0)
                self.assertEqual(len(part[2][0]),0)

    def test_global_translation_and_agent_permutation(self):
        x=fixture(7,7);D=x.shape[1]
        cfg=dict(t1=40.,samples=17,n_g=7,n_d=7)
        e,g,csc=cpp.pair_collision_energy(x,**cfg)
        H=sparse.csc_matrix(csc,shape=(x.size,x.size)).toarray()
        for axis in (0,1):
            direction=np.zeros_like(x);direction[:,axis:14:2]=1.
            self.assertAlmostEqual(float(g@direction.ravel()),0.,places=11)
            np.testing.assert_allclose(H@direction.ravel(),0.,atol=1e-10)
        permutation=np.array([2,0,1])
        indices=(permutation[:,None]*D+np.arange(D)).ravel()
        ep,gp,hp=cpp.pair_collision_energy(x[permutation].copy(),**cfg)
        self.assertAlmostEqual(ep,e,places=12)
        np.testing.assert_allclose(gp,g[indices],rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(sparse.csc_matrix(hp,shape=H.shape).toarray(),
                                   H[np.ix_(indices,indices)],rtol=1e-10,atol=1e-10)

    def test_same_time_only_and_infeasible_inputs(self):
        # Full geometric curves intersect, but the agents pass at different times.
        s=np.linspace(-2.,2.,5)
        x=np.array([np.r_[np.column_stack((s,np.zeros(5))).ravel(),np.linspace(.05,.95,5)],
                    np.r_[np.column_stack((np.zeros(5),s)).ravel(),np.linspace(.05,.35,5)]])
        cfg=dict(t1=40.,samples=101,n_g=5,n_d=5)
        e,g,h=cpp.pair_collision_energy(x,**cfg)
        self.assertEqual(e,0.);np.testing.assert_array_equal(g,0.)
        self.assertEqual(len(h[0]),0)
        collision=np.tile(x[:1],(2,1))
        for order in (0,1,2):
            with self.assertRaisesRegex(ValueError,'inter-agent gap'):
                cpp.pair_collision_energy(collision,derivative_order=order,**cfg)
        bad=x.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):cpp.pair_collision_energy(bad,**cfg)
        bad=x.copy();bad[0,-1]=1.1
        with self.assertRaises(ValueError):cpp.pair_collision_energy(bad,**cfg)

    def test_ccd_blocks_swapping_agents_with_feasible_endpoints(self):
        x0=np.array([np.r_[np.tile([x,0.],(5,1)).ravel(),np.full(5,.5)] for x in (-1.,1.)])
        x1=x0[::-1].copy()
        cfg=dict(t1=40.,samples=9,n_g=5,n_d=5,minimum_distance=.6)
        self.assertEqual(cpp.pair_collision_energy(x0,**cfg)[0],0.)
        self.assertEqual(cpp.pair_collision_energy(x1,**cfg)[0],0.)
        alpha=cpp.pair_collision_step_size(x0,x1,**cfg)
        self.assertGreater(alpha,0.);self.assertLess(alpha,.35)
        for a in np.linspace(0.,alpha,41):
            cpp.pair_collision_energy(np.ascontiguousarray((1-a)*x0+a*x1),derivative_order=0,**cfg)
        self.assertEqual(cpp.pair_collision_step_size(x0,x0,**cfg),1.)

    def test_ccd_checks_nonlinear_control_step(self):
        cg=np.array([[-1.,0.],[-1.,1.],[0.,1.],[1.,1.],[1.,0.]])
        x0=np.array([np.r_[cg.ravel(),np.full(5,.1)],
                     np.r_[np.tile([0.,.875],(5,1)).ravel(),np.full(5,.5)]])
        x1=x0.copy();x1[0,10:]=.9
        cfg=dict(t1=40.,samples=7,n_g=5,n_d=5,minimum_distance=.6)
        cpp.pair_collision_energy(x0,**cfg);cpp.pair_collision_energy(x1,**cfg)
        with self.assertRaises(ValueError):cpp.pair_collision_energy((x0+x1)/2,**cfg)
        alpha=cpp.pair_collision_step_size(x0,x1,**cfg)
        self.assertGreater(alpha,0.);self.assertLess(alpha,.5)
        for a in np.linspace(0.,alpha,101):
            cpp.pair_collision_energy(np.ascontiguousarray((1-a)*x0+a*x1),derivative_order=0,**cfg)

    def test_ccd_remote_agents_preserve_contact_step(self):
        def row(x,y):
            return np.r_[np.tile([x,y],(5,1)).ravel(),np.full(5,.5)]
        pair=np.array([row(-1.,0.),row(1.,0.)])
        cfg=dict(t1=40.,samples=9,n_g=5,n_d=5,minimum_distance=.6)
        expected=cpp.pair_collision_step_size(pair,pair[::-1].copy(),**cfg)
        start=np.vstack((pair,[row(50.+5*i,20.) for i in range(48)]))
        end=start.copy();end[:2]=pair[::-1]
        for permutation in (np.arange(50),np.random.default_rng(123).permutation(50)):
            actual=cpp.pair_collision_step_size(start[permutation].copy(),end[permutation].copy(),**cfg)
            self.assertEqual(actual,expected)

    def test_ccd_allows_departure_from_tiny_pair_gap(self):
        x0=np.array([np.r_[np.tile([x,0.],(5,1)).ravel(),np.full(5,.5)] for x in (0.,.6+1e-13)])
        x1=x0.copy();x1[1,:10:2]+=1.
        alpha=cpp.pair_collision_step_size(x0,x1,t1=40.,samples=9,n_g=5,n_d=5)
        self.assertEqual(alpha,1.)

    def test_swept_broadphase_retains_collision_among_distant_agents(self):
        pair=np.array([np.r_[np.tile([x,0.],(5,1)).ravel(),np.full(5,.5)]
                       for x in (-1.,1.)])
        distant=np.array([np.r_[np.tile([20.+3*j,20.],(5,1)).ravel(),np.full(5,.5)]
                          for j in range(30)])
        start=np.concatenate((pair,distant))
        end=start.copy();end[:2]=pair[::-1]
        cfg=dict(t1=40.,samples=9,n_g=5,n_d=5,minimum_distance=.6)
        expected=cpp.pair_collision_step_size(pair,pair[::-1].copy(),**cfg)
        # Endpoints alone are safe; swept positions must retain this pair.
        cpp.pair_collision_energy(end,derivative_order=0,**cfg)
        for permutation in (np.arange(len(start)),np.random.default_rng(123).permutation(len(start))):
            alpha=cpp.pair_collision_step_size(start[permutation].copy(),end[permutation].copy(),**cfg)
            self.assertAlmostEqual(alpha,expected,places=13)
            self.assertLess(alpha,.35)

    def test_ccd_uses_only_derivative_supports_reached_by_the_step(self):
        ng,nd=15,7
        # Remote geometry has huge derivatives but is never reached by g.
        cg=np.tile([-1.,0.],(ng,1));cg[-1]=[1e9,1e9]
        other=np.tile([1.,0.],(ng,1))
        x0=np.array([np.r_[cg.ravel(),np.full(nd,.05)],
                     np.r_[other.ravel(),np.full(nd,.5)]])
        x1=x0.copy();x1[0,2*ng:]=.06
        for kg in (4,5):
            cfg=dict(t1=40.,samples=7,n_g=ng,n_d=nd,k_g=kg)
            self.assertEqual(cpp.pair_collision_step_size(x0,x1,**cfg),1.)
            for alpha in np.linspace(0.,1.,11):
                self.assertEqual(cpp.pair_collision_energy(
                    np.ascontiguousarray(x0+alpha*(x1-x0)),derivative_order=0,**cfg)[0],0.)

    def test_local_ccd_bounds_with_random_geometry_and_time_updates(self):
        rng=np.random.default_rng(471)
        for ng,nd,kg in ((5,5,4),(7,7,5),(15,7,4),(15,7,5)):
            for repeat in range(2):
                x0=fixture(ng,nd);x0[1,:2*ng:2]+=2.
                x1=x0.copy()
                x1[:,:2*ng]+=rng.normal(0.,2.,x1[:,:2*ng].shape)
                x1[:,2*ng:]=rng.uniform(.04,.96,x1[:,2*ng:].shape)
                cfg=dict(t1=40.,samples=11,n_g=ng,n_d=nd,k_g=kg)
                alpha=cpp.pair_collision_step_size(x0,x1,**cfg)
                self.assertGreater(alpha,0.)
                for a in np.linspace(0.,alpha,51):
                    cpp.pair_collision_energy(np.ascontiguousarray(x0+a*(x1-x0)),
                                              derivative_order=0,**cfg)


if __name__=='__main__':unittest.main()
