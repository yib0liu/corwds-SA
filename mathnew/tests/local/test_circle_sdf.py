"""Circle-softmin formulas, control derivatives and sampled-step protection."""
from functools import partial
import unittest

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy import sparse

from mathnew._cpp import energy as cpp
from mathnew.src import energy as py


class TestCircleSDF(unittest.TestCase):
    def test_field_derivatives_and_nearest_circle_switch(self):
        centers=torch.tensor([[-.2,0.],[.2,0.],[.6,-.3]],dtype=torch.float64)
        points=torch.tensor([[-1e-8,.5],[0.,.5],[1e-8,.5],[3.,4.],[1000.,1000.]],dtype=torch.float64)
        for beta in (2.,30.,1000.):
            def reference(x):
                distance=torch.linalg.vector_norm(x[None,:]-centers,dim=-1)-.3
                return -torch.logsumexp(-beta*distance,dim=0)/beta
            expected=(torch.stack([reference(x) for x in points]),
                      torch.stack([torch.autograd.functional.jacobian(reference,x) for x in points]),
                      torch.stack([torch.autograd.functional.hessian(reference,x) for x in points]))
            results=(py.circle_sdf(points,centers,circle_radius=.3,beta=beta),
                     cpp.circle_sdf(points.numpy(),centers.numpy(),circle_radius=.3,beta=beta))
            for result in results:
                for actual,want in zip(result,expected):
                    np.testing.assert_allclose(actual,want,atol=2e-9,rtol=2e-9)
                self.assertLess(np.max(np.abs(np.asarray(result[2])[0]-np.asarray(result[2])[2])),1e-3)

    def test_wall_controls_and_joint_against_independent_autograd(self):
        centers=np.array([[-.2,0.],[.2,0.]])
        field=partial(cpp.circle_sdf,centers=centers,circle_radius=.3,beta=30.)
        torch_field=partial(py.circle_sdf,centers=torch.tensor(centers),circle_radius=.3,beta=30.)
        rng=np.random.default_rng(51);ng,nd,Q=7,7,19
        cg=rng.uniform([-.12,.52],[.12,.60],(ng,2));cd=np.linspace(.01,.99,nd)
        N=torch.tensor(BSpline(np.r_[np.zeros(5),np.arange(1,ng-4)/(ng-4),np.ones(5)],np.eye(ng),4)(np.linspace(0,1,Q)))
        weights=torch.full((Q,),1/(Q-1),dtype=torch.float64);weights[[0,-1]]*=.5
        controls=torch.tensor(np.r_[cg.ravel(),cd],requires_grad=True)
        def reference(z):
            points=N@z[:2*ng].reshape(ng,2)
            distance=torch.linalg.vector_norm(points[:,None,:]-torch.tensor(centers),dim=-1)-.3
            gap=-torch.logsumexp(-30*distance,dim=1)/30-.1
            return (weights*torch.where(gap<.3,-(gap-.3)**2*torch.log(gap/.3),0.)).sum()
        expected=(reference(controls).detach(),torch.autograd.functional.jacobian(reference,controls),
                  torch.autograd.functional.hessian(reference,controls))
        cfg=dict(radius=.1,samples=Q,activation_distance=.3,n_g=ng,n_d=nd)
        a=py.wall_energy(torch.tensor(cg),torch.tensor(cd),torch_field,**cfg)
        b=cpp.wall_energy(cg,cd,field,**cfg)
        self.assertGreater(float(a[0]),0.)
        for result in (a,b):
            for actual,want in zip(result,expected):np.testing.assert_allclose(actual,want,atol=2e-10,rtol=2e-9)
        x=np.tile(controls.detach().numpy(),(2,1))
        settings=dict(t1=2.,n_g=ng,n_d=nd)
        base=cpp.joint_energy(x,np.ones((2,2)),np.ones(4),**settings)
        out=cpp.joint_energy(x,np.ones((2,2)),np.ones(4),sdf=field,wall_samples=Q,
                             radius=.1,wall_activation_distance=.3,**settings)
        self.assertAlmostEqual(out[0]-base[0],2*b[0],places=11)
        H=sparse.csc_matrix(out[2],shape=(42,42))-sparse.csc_matrix(base[2],shape=(42,42))
        np.testing.assert_allclose(H.toarray(),sparse.block_diag([b[2]]*2).toarray(),atol=1e-10)

    def test_sampled_ccd_prevents_crossing_with_feasible_endpoints(self):
        centers=np.array([[0.,0.]])
        cd=np.full(7,.5)
        x0=np.r_[np.tile([-1.,0.],(5,1)).ravel(),cd][None,:]
        x1=np.r_[np.tile([1.,0.],(5,1)).ravel(),cd][None,:]
        cfg=dict(circle_radius=.3,beta=30.,radius=.1,samples=9,n_g=5,n_d=7)
        alpha=cpp.circle_wall_step_size(x0,x1,centers,**cfg)
        self.assertGreater(alpha,0.);self.assertLess(alpha,.3)
        for a in np.linspace(0.,alpha,51):
            point=((1-a)*x0+a*x1)[0,:2][None,:].copy()
            self.assertGreater(cpp.circle_sdf(point,centers,circle_radius=.3,beta=30.)[0][0]-.1,0.)
        self.assertEqual(cpp.circle_wall_step_size(x0,x0.copy(),centers,**cfg),1.)
        # Deliberately sample just the endpoints; no hidden whole-curve constraint.
        cg=np.column_stack((np.linspace(-1.,1.,5),np.zeros(5)))
        both=np.r_[cg.ravel(),cd][None,:]
        cfg['samples']=2
        self.assertEqual(cpp.circle_wall_step_size(both,both.copy(),centers,**cfg),1.)

    def test_softmin_boundary_and_errors(self):
        centers=np.array([[-.2,0.],[.2,0.]])
        point=np.array([[0.,.24]])
        # Outside both raw circles but inside the chosen softmin wall.
        self.assertTrue(np.all(np.linalg.norm(point-centers,axis=1)>.3))
        self.assertLess(cpp.circle_sdf(point,centers,circle_radius=.3,beta=30.)[0][0],0.)
        cg=np.tile(point,(5,1));cd=np.full(7,.5)
        field=partial(cpp.circle_sdf,centers=centers,circle_radius=.3,beta=30.)
        with self.assertRaises(ValueError):cpp.wall_energy(cg,cd,field,radius=0.,n_g=5)
        x=np.r_[cg.ravel(),cd][None,:]
        with self.assertRaises(ValueError):
            cpp.circle_wall_step_size(x,x.copy(),centers,circle_radius=.3,beta=30.,radius=0.,n_g=5)
        for backend in (py,cpp):
            convert=torch.tensor if backend is py else np.array
            with self.assertRaises(ValueError):backend.circle_sdf(convert([[0.,0.]]),convert([[0.,0.]]),circle_radius=.3,beta=30.)
            with self.assertRaises(ValueError):backend.circle_sdf(convert([[1.,0.]]),convert([[0.,0.]]),circle_radius=.3,beta=0.)

    def test_ccd_safe_samples_preserve_contact_and_still_validate_start(self):
        centers=np.array([[0.,0.]])
        def row(x,y):
            return np.r_[np.tile([x,y],(5,1)).ravel(),np.full(7,.5)]
        contact0=np.array([row(-1.,0.)]);contact1=np.array([row(1.,0.)])
        cfg=dict(circle_radius=.3,beta=30.,radius=.1,samples=9,n_g=5,n_d=7)
        expected=cpp.circle_wall_step_size(contact0,contact1,centers,**cfg)
        start=np.vstack((contact0,[row(4.+i,3.) for i in range(49)]))
        end=start.copy();end[0]=contact1[0];end[1:,:10:2]+=.1
        for permutation in (np.arange(50),np.random.default_rng(17).permutation(50)):
            actual=cpp.circle_wall_step_size(start[permutation].copy(),end[permutation].copy(),centers,**cfg)
            self.assertEqual(actual,expected)
        # A stationary invalid point must be rejected, even though it has no motion.
        start[-1]=row(.2,0.);end[-1]=start[-1]
        with self.assertRaisesRegex(ValueError,'Initial sampled circle wall gap'):
            cpp.circle_wall_step_size(start,end,centers,**cfg)

    def test_ccd_allows_departure_from_tiny_wall_gap(self):
        centers=np.array([[0.,0.]])
        x0=np.r_[np.tile([.62+1e-13,0.],(5,1)).ravel(),np.full(7,.5)][None,:]
        x1=x0.copy();x1[0,:10:2]+=1.
        alpha=cpp.circle_wall_step_size(x0,x1,centers,circle_radius=.5,beta=30.,
                                        radius=.12,samples=9,n_g=5,n_d=7)
        self.assertEqual(alpha,1.)

    def test_softmin_quadratic_lower_bound(self):
        rng=np.random.default_rng(301)
        centers=rng.normal(size=(9,2))
        points=rng.normal(size=(40,2))
        motion=rng.normal(size=(40,2))
        for beta in (1.,30.):
            value,gradient,H=cpp.circle_sdf(points,centers,circle_radius=.5,beta=beta)
            self.assertGreaterEqual(np.linalg.eigvalsh(H).min(),-beta-1e-12)
            slope=np.einsum('qi,qi->q',gradient,motion)
            curvature=beta*np.sum(motion**2,axis=1)
            for alpha in (.001,.1,1.,3.):
                trial=cpp.circle_sdf(points+alpha*motion,centers,circle_radius=.5,beta=beta)[0]
                lower=value+alpha*slope-.5*alpha**2*curvature
                self.assertTrue(np.all(trial>=lower-2e-12))


if __name__=='__main__':unittest.main()
