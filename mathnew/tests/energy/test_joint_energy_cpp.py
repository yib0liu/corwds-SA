"""Batch CSC assembly and demand-driven derivatives against scalar analytic kernels."""

import unittest

import numpy as np
from scipy import sparse

from mathnew._cpp import energy
from mathnew.src.newton import assemble_energy, _JointProblem, optimize_joint


class TestJointEnergy(unittest.TestCase):
    def test_disabled_speed_is_not_evaluated(self):
        ng,nd=15,7
        cg=np.column_stack((np.linspace(0.,3.,ng),np.sin(np.linspace(0.,3.,ng))))
        cd=np.linspace(.005,.995,nd)
        x=np.r_[cg.ravel(),cd][None,:];target=cg[-1:].copy()
        terms=(energy.squared_length_energy(cg,cd,65,n_g=ng,n_d=nd),
               energy.target_energy(cg,cd,target[0],n_g=ng,n_d=nd),
               energy.time_range_energy(cg,cd,2.,65,n_g=ng,n_d=nd))
        expected=[sum(w*term[j] for w,term in zip((1.,10.,1.),terms)) for j in range(3)]
        for order in (0,1,2):
            # Invalid v_max proves the disabled speed kernel is never called.
            e,g,csc=energy.joint_energy(x,target,np.array([1.,10.,0.,1.]),
                t1=2.,n_g=ng,n_d=nd,v_max=0.,derivative_order=order)
            np.testing.assert_allclose(e,expected[0])
            if order>=1:np.testing.assert_allclose(g,expected[1],atol=1e-12)
            if order==2:
                np.testing.assert_allclose(sparse.csc_matrix(csc,shape=(37,37)).toarray(),expected[2],atol=1e-12)

    def test_batch_matches_scalar_all_orders(self):
        rng = np.random.default_rng(102)
        for ng, nd in ((5, 7), (15, 7), (10, 15)):
            D, agents = 2*ng+nd, 3
            controls = np.column_stack((rng.normal(size=(agents, 2*ng)),
                                        np.tile(np.linspace(.005, .995, nd), (agents, 1))))
            controls[0, :2*ng] = 0.  # Valid stationary agent.
            targets = rng.normal(size=(agents, 2))
            weights = np.array([.7, 10., 1.3, 2.])
            settings = dict(n_g=ng, n_d=nd, t1=2., length_samples=17, time_samples=19,
                            v_max=2., activation_distance=.01)
            terms = []
            for a, row in enumerate(controls):
                cg, cd = row[:2*ng].reshape(ng, 2).copy(), row[2*ng:].copy()
                outputs = [energy.squared_length_energy(cg, cd, 17, n_g=ng, n_d=nd),
                           energy.target_energy(cg, cd, targets[a], n_g=ng, n_d=nd),
                           energy.speed_energy(cg, cd, 2., 19, n_g=ng, n_d=nd),
                           energy.time_range_energy(cg, cd, 2., 19, n_g=ng, n_d=nd)]
                indices = np.arange(a*D, (a+1)*D)
                for w, out in zip(weights, outputs):
                    terms.append((indices, tuple(w*x for x in out)))
            expected = assemble_energy(terms, agents*D)
            values = []
            for order in (0, 1, 2):
                e, g, csc = energy.joint_energy(controls, targets, weights, derivative_order=order, **settings)
                values.append(e)
                np.testing.assert_allclose(e, expected[0], rtol=2e-14)
                if order >= 1:
                    np.testing.assert_allclose(g, expected[1], rtol=2e-13, atol=1e-10)
                else:
                    self.assertEqual(g.size, 0)
                if order >= 2:
                    H = sparse.csc_matrix(csc, shape=(agents*D, agents*D))
                    self.assertTrue(H.has_canonical_format)
                    np.testing.assert_allclose(H.toarray(), expected[2].toarray(), rtol=2e-13, atol=1e-9)
                else:
                    self.assertTrue(all(x.size == 0 for x in csc))
            self.assertEqual(values[0], values[1])
            self.assertEqual(values[1], values[2])

    def test_invalid_values_rejected_even_in_value_only_mode(self):
        x = np.column_stack((np.zeros((1, 10)), np.linspace(.1, .9, 7)[None, :]))
        for bad in (0., 1., np.nan):
            invalid = x.copy(); invalid[0, 10] = bad
            for order in (0, 1, 2):
                with self.assertRaises(ValueError):
                    energy.joint_energy(invalid, np.zeros((1, 2)), np.ones(4),
                                        t1=1., n_g=5, n_d=7, derivative_order=order)

    def test_ordered_cache_and_optimizer(self):
        calls, checked = [], []
        def objective(x, derivative_order=2):
            calls.append(derivative_order)
            e = .25*np.sum(x**4)+.5*np.sum((x-1)**2)
            g = x**3+x-1 if derivative_order >= 1 else None
            H = sparse.diags(3*x*x+1, format='csc') if derivative_order >= 2 else None
            return e, g, H
        def validate(x):
            checked.append(x.copy())
        x = np.array([3., 4.])
        problem = _JointProblem(x, objective, np.arange(2), validate=validate, derivative_orders=True)
        problem.value(x); problem.value(x)
        problem.gradient(x); problem.value(x)
        problem.hessian(x); problem.gradient(x)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(len(checked), 1)
        problem.value(x+1)
        self.assertEqual(calls, [0, 1, 2, 0])
        self.assertEqual(len(checked), 2)
        result = optimize_joint(x, objective, np.arange(2), derivative_orders=True)
        reference = optimize_joint(x, objective, np.arange(2))
        self.assertEqual(result['status'], 'converged')
        np.testing.assert_allclose(result['parameters'], reference['parameters'], atol=1e-12)
        self.assertEqual(result['iterations'], reference['iterations'])
        self.assertGreater(result['derivative_order_evaluations'][0], 0)

    def test_value_only_does_not_compute_singularly_large_hessian(self):
        controls = np.column_stack((np.zeros((1, 10)), np.full((1, 7), 1e-200)))
        settings = dict(t1=1., n_g=5, n_d=7, time_samples=3)
        for order in (0, 1):
            e, g, _ = energy.joint_energy(controls, np.zeros((1, 2)), np.ones(4),
                                         derivative_order=order, **settings)
            self.assertTrue(np.isfinite(e))
            self.assertTrue(np.all(np.isfinite(g)))
        with self.assertRaises(OverflowError):
            energy.joint_energy(controls, np.zeros((1, 2)), np.ones(4), derivative_order=2, **settings)


if __name__ == '__main__':
    unittest.main()
