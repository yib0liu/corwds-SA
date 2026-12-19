"""Fixed-node range barrier: independent derivatives and matching feasibility."""
import unittest
import numpy as np
import sympy as sp
import torch
from scipy import sparse
from scipy.interpolate import BSpline
from mathnew._cpp import energy as cpp
from mathnew.src import energy as python
from mathnew.src.newton import optimize_joint
from mathnew.src.time_domain import (validate_time_map, time_map_step_size, time_map_bounds,
    shared_time_nodes, uniform_time_nodes, sampled_time_gaps)


def knots(n):
    return np.r_[np.zeros(4),np.arange(1,n-3)/(n-3),np.ones(4)]


class TestTimeRangeEnergy(unittest.TestCase):
    def test_symbolic_ipc_and_c2(self):
        d,h=sp.symbols('d h',positive=True)
        b=-(d-h)**2*sp.log(d/h)
        self.assertEqual(sp.simplify(sp.diff(b,d)+2*(d-h)*sp.log(d/h)+(d-h)**2/d),0)
        self.assertEqual(sp.simplify(sp.diff(b,d,2)+2*sp.log(d/h)+4*(d-h)/d-((d-h)/d)**2),0)
        for k in range(3): self.assertEqual(sp.limit(sp.diff(b,d,k),d,h,dir='-'),0)
        self.assertEqual(sp.limit(b,d,0,dir='+'),sp.oo)

    def test_explicit_derivatives_against_scipy_basis_autograd(self):
        for n in (5,7,10,15):
            for nodes in (None,np.array([0.,.013,.09,.32,.51,.8,.97,1.])):
                tau=uniform_time_nodes(33,40.) if nodes is None else nodes
                T=torch.tensor(BSpline(knots(n),np.eye(n),3)(tau))
                widths=40*np.diff(tau)
                w=np.zeros(len(tau));w[:-1]+=widths/2;w[1:]+=widths/2
                w=torch.tensor(w);h=.2;cg=np.zeros((5,2));cd=np.linspace(.02,.98,n)
                theta=torch.tensor(np.r_[cg.ravel(),cd],requires_grad=True)
                def reference(x):
                    g=T@x[10:];d=torch.stack((g,1-g))
                    b=torch.where(d<h,-(d-h)**2*torch.log(d/h),torch.zeros_like(d))
                    return (w*b.sum(0)).sum()
                expected=(reference(theta).detach(),torch.autograd.functional.jacobian(reference,theta),
                          torch.autograd.functional.hessian(reference,theta))
                for backend in (cpp,python):
                    controls=(cg,cd) if backend is cpp else tuple(map(torch.from_numpy,(cg,cd)))
                    options={} if nodes is None else dict(time_nodes=nodes)
                    actual=backend.time_range_energy(*controls,40.,33,n_g=5,n_d=n,activation_distance=h,**options)
                    for a,b in zip(actual,expected): np.testing.assert_allclose(a,b,rtol=3e-10,atol=3e-10)
                    self.assertGreater(np.linalg.eigvalsh(np.asarray(actual[2])[10:,10:]).min(),-1e-9)

    def test_between_node_violation_is_not_enforced(self):
        n=7;B=BSpline(knots(n),np.eye(n),3)
        greville=np.array([knots(n)[i+1:i+4].mean() for i in range(n)])
        cd=np.linalg.solve(B(greville),.4*(greville-.4935)**2-1e-6)
        self.assertLess(time_map_bounds(cd,n_d=n)[0],0)
        validate_time_map(cd,n_d=n,strict=True,samples=65)
        self.assertEqual(time_map_step_size(np.full(n,.5),cd,n_d=n,strict=True,samples=65),1.)
        for backend in (cpp,python):
            controls=(np.zeros((5,2)),cd)
            if backend is python: controls=tuple(map(torch.from_numpy,controls))
            self.assertGreater(backend.time_range_energy(*controls,40.,65,n_g=5,n_d=n)[0],0)
            nodes=shared_time_nodes(40.,65,1601)
            with self.assertRaises(ValueError):
                backend.time_range_energy(*controls,40.,65,n_g=5,n_d=n,time_nodes=nodes)
        with self.assertRaises(ValueError): validate_time_map(cd,n_d=n,strict=True,time_nodes=nodes)
        self.assertLess(time_map_step_size(np.full(n,.5),cd,n_d=n,strict=True,time_nodes=nodes),1.)

    def test_endpoint_has_positive_weight_and_strong_gradient(self):
        energies=[];gradients=[]
        for gap in (1e-6,1e-10,np.spacing(1.)/2):
            cd=np.linspace(.2,.8,7);cd[-1]=1-gap
            nodes=shared_time_nodes(40.,65,1601)
            outputs=[]
            for backend in (cpp,python):
                controls=(np.zeros((5,2)),cd)
                if backend is python: controls=tuple(map(torch.from_numpy,controls))
                outputs.append(backend.time_range_energy(*controls,40.,65,n_g=5,time_nodes=nodes))
            for a,b in zip(*outputs): np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-12)
            e,g,H=outputs[0];energies.append(e);gradients.append(g[-1])
            self.assertGreater(H[-1,-1],0)
            validate_time_map(cd,n_d=7,strict=True,time_nodes=nodes)
        self.assertTrue(np.all(np.diff(energies)>0));self.assertTrue(np.all(np.diff(gradients)>0))
        self.assertGreater(gradients[-1],1e9)

    def test_domain_errors_and_no_clamp(self):
        for value in (0.,1.,-1e-8,1+1e-8,np.nan):
            cd=np.full(7,value)
            with self.assertRaises(ValueError): validate_time_map(cd,n_d=7,strict=True)
            for backend in (cpp,python):
                controls=(np.zeros((5,2)),cd)
                if backend is python: controls=tuple(map(torch.from_numpy,controls))
                with self.assertRaises(ValueError): backend.time_range_energy(*controls,40.,65,n_g=5)
        for nodes in ([.1,1.],[0.,.5,.5,1.],[0.,np.nan,1.],[0.,.8,.2,1.]):
            with self.assertRaises(ValueError): cpp.time_range_energy(np.zeros((5,2)),np.full(7,.5),40.,65,n_g=5,time_nodes=nodes)

    def test_step_is_continuous_in_alpha_at_shared_nodes(self):
        rng=np.random.default_rng(4);nodes=shared_time_nodes(40.,65,402)
        for n in (5,7,15):
            start=rng.uniform(.1,.9,(10,n));end=rng.normal(.5,2,(10,n))
            original=end.copy()
            alpha=time_map_step_size(start,end,n_d=n,strict=True,time_nodes=nodes)
            self.assertGreater(alpha,0);self.assertLess(alpha,1)
            for a in np.linspace(0,alpha,11): validate_time_map(start+a*(end-start),n_d=n,strict=True,time_nodes=nodes)
            np.testing.assert_array_equal(end,original)
        np.testing.assert_array_equal(shared_time_nodes(40.,65,1601),uniform_time_nodes(1601,40.))

    def test_joint_uses_explicit_shared_nodes_and_skips_disabled_term(self):
        cd=np.linspace(.003,.997,7);cg=np.zeros((5,2));x=np.r_[cg.ravel(),cd][None,:]
        nodes=shared_time_nodes(40.,65,402)
        e,g,H=cpp.time_range_energy(cg,cd,40.,65,n_g=5,time_nodes=nodes)
        for order in (0,1,2):
            value,gradient,csc=cpp.joint_energy(x,np.zeros((1,2)),np.array([0.,0.,0.,1.]),
                t1=40.,n_g=5,n_d=7,time_nodes=nodes,derivative_order=order)
            self.assertAlmostEqual(value,e)
            if order>=1: np.testing.assert_allclose(gradient,g)
            if order==2: np.testing.assert_allclose(sparse.csc_matrix(csc,shape=(17,17)).toarray(),H)
        x[:,-1]=1.2
        value,_,_=cpp.joint_energy(x,np.zeros((1,2)),np.zeros(4),t1=40.,n_g=5,n_d=7,time_nodes=nodes)
        self.assertEqual(value,0)

    def test_newton_with_barrier_and_sampled_step_hook(self):
        cg = np.zeros((5, 2))
        calls = []
        evaluated = []
        def validate(x):
            validate_time_map(np.full(7, x[0]), n_d=7, lower=0., upper=1., strict=True)
        def step_size(x0, x1):
            calls.append(1)
            return time_map_step_size(np.full(7, x0[0]), np.full(7, x1[0]), n_d=7,
                                      lower=0., upper=1., strict=True)
        def objective(x):
            evaluated.append(x[0])
            e, g, H = cpp.time_range_energy(cg, np.full(7, x[0]), 1., 9,
                                           activation_distance=.2, n_g=5, n_d=7)
            return (.5*(x[0]-1.2)**2+10*e,
                    np.array([x[0]-1.2+10*g[10:].sum()]),
                    sparse.csc_matrix([[1+10*H[10:, 10:].sum()]]))
        result = optimize_joint(np.array([.5]), objective, np.array([0]),
                                validate=validate, step_size=step_size)
        self.assertEqual(result['status'], 'converged')
        self.assertTrue(calls)
        self.assertTrue(all(0. < x < 1. for x in evaluated))
        self.assertLess(result['history'][-1]['gradient_norm'], 1e-6)


if __name__=='__main__': unittest.main()
