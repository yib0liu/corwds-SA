"""IPC range energy: symbolic derivatives, independent basis oracle and Newton integration."""

import unittest

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
import sympy as sp
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import energy as python
from mathnew.src.newton import optimize_joint
from mathnew.src.time_domain import validate_time_map, time_map_step_size


class TestTimeRangeEnergy(unittest.TestCase):
    def test_invalid_initial_map_rejected_before_objective(self):
        called = []
        def objective(x):
            called.append(True)
            raise AssertionError('Invalid initial map reached energy evaluation')
        def validate(x):
            validate_time_map(x, n_d=7, lower=0., upper=1., strict=True)
        for cd in (np.linspace(0., 1., 7), np.zeros(7), np.ones(7)):
            with self.assertRaises(ValueError):
                optimize_joint(cd, objective, np.arange(7), validate=validate)
        self.assertEqual(called, [])

    def test_random_interior_initialization(self):
        rng = np.random.default_rng(20261209)
        margin = .01
        for n in (5, 7, 15):
            increments = rng.uniform(.7, 1.3, (100, n-1))
            cd = np.column_stack((np.zeros(100), increments.cumsum(axis=1)))
            cd /= cd[:, -1:]
            cd = margin+(1-2*margin)*cd
            # Include zero derivative at both time endpoints.
            cd[:10, 1] = margin
            cd[:10, -2] = 1-margin
            validate_time_map(cd, n_d=n, lower=0., upper=1., strict=True)

    def test_ipc_formula_and_c2_threshold(self):
        d, h = sp.symbols('d h', positive=True)
        b = -(d-h)**2*sp.log(d/h)
        first = -2*(d-h)*sp.log(d/h)-(d-h)**2/d
        second = -2*sp.log(d/h)-4*(d-h)/d+((d-h)/d)**2
        self.assertEqual(sp.simplify(sp.diff(b, d)-first), 0)
        self.assertEqual(sp.simplify(sp.diff(b, d, 2)-second), 0)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(b, d, order), d, h, dir='-'), 0)
        self.assertEqual(sp.limit(b, d, 0, dir='+'), sp.oo)

    def test_both_backends_against_independent_autograd(self):
        for n in (5, 7, 15):
            ng, h, t1, samples = 5, .12, 2.5, 33
            cg = np.zeros((ng, 2))
            cd = np.linspace(.02, .98, n)
            knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
            T = torch.tensor(BSpline(knots, np.eye(n), 3)(np.linspace(0, 1, samples)))
            w = torch.full((samples,), t1/(samples-1), dtype=torch.float64)
            w[[0, -1]] *= .5
            theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
            def reference(x):
                g = T @ x[2*ng:]
                gaps = torch.stack((g, 1-g))
                b = torch.where(gaps < h, -(gaps-h)**2*torch.log(gaps/h), torch.zeros_like(gaps))
                return (w*b.sum(0)).sum()
            expected = (reference(theta).detach(),
                        torch.autograd.functional.jacobian(reference, theta),
                        torch.autograd.functional.hessian(reference, theta))
            for backend in (cpp, python):
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                actual = backend.time_range_energy(*controls, t1, samples,
                                                   activation_distance=h, n_g=ng, n_d=n)
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-11)
                self.assertGreater(float(actual[0]), 0.)
                self.assertGreaterEqual(np.linalg.eigvalsh(np.asarray(actual[2])[2*ng:, 2*ng:]).min(), -1e-12)

    def test_inactive_stops_and_errors(self):
        cg = np.zeros((5, 2))
        for backend in (cpp, python):
            def evaluate(value):
                controls = (cg, np.full(7, value))
                if backend is python:
                    controls = tuple(map(torch.from_numpy, controls))
                return backend.time_range_energy(*controls, 2., 17,
                                                  activation_distance=.125, n_g=5, n_d=7)
            for value in (.125, .25, .5, .75, .875):
                for out in evaluate(value):
                    np.testing.assert_allclose(out, 0., atol=1e-14)
            for value in (-.01, 0., 1., 1.01, np.nan):
                with self.assertRaises(ValueError):
                    evaluate(value)
            self.assertGreater(evaluate(1e-8)[0], evaluate(1e-4)[0])
            for value in (1e-8, 1-1e-8):
                self.assertTrue(np.isfinite(float(evaluate(value)[0])))

    def test_newton_with_barrier_and_continuous_step_hook(self):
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


if __name__ == '__main__':
    unittest.main()
