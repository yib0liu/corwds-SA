"""Speed penalty: independent SciPy polynomial oracle and test-only autograd."""

import math
import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch
import sympy as sp

from mathnew._cpp import energy as cpp
from mathnew.src import energy as python


class TestSpeedEnergy(unittest.TestCase):
    def test_sympy_density_chain_rule_and_threshold(self):
        vx, vy, limit = sp.symbols('vx vy limit', real=True)
        v = sp.Matrix([vx, vy])
        r = v.dot(v)-limit**2
        e = r**3/3
        gradient = sp.Matrix([sp.diff(e, a) for a in v])
        self.assertEqual(sp.simplify(gradient-2*r**2*v), sp.zeros(2, 1))
        self.assertEqual(sp.simplify(sp.hessian(e, v)-(2*r**2*sp.eye(2)+8*r*v*v.T)), sp.zeros(2))
        x, y = sp.symbols('x y', real=True)
        v = sp.Matrix([sp.Function('vx')(x, y), sp.Function('vy')(x, y)])
        r = v.dot(v)-limit**2
        J = v.jacobian([x, y])
        Jv = J.T*v
        exact = 8*r*Jv*Jv.T+2*r**2*(J.T*J+sum(
            (v[a]*sp.hessian(v[a], (x, y)) for a in range(2)), sp.zeros(2)))
        self.assertEqual(sp.simplify(sp.hessian(r**3/3, (x, y))-exact), sp.zeros(2))
        z = sp.symbols('z', real=True)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(z**3/3, z, order), z, 0, dir='+'), 0)

    def test_explicit_control_derivatives_against_scipy_polynomials(self):
        for ng, nd, kg, kd, samples in ((5, 6, 5, 4, 9), (7, 7, 5, 4, 17),
                                       (15, 5, 5, 4, 9), (6, 7, 4, 4, 9)):
            with self.subTest(ng=ng, nd=nd, kg=kg):
                cg = np.column_stack((np.linspace(0., 3., ng), .4*np.sin(np.arange(ng))))
                cd = np.linspace(.03, .97, nd)
                t1, vmax = 1.8, 2.
                ug = np.r_[np.zeros(kg), np.arange(1, ng-kg+1)/(ng-kg+1), np.ones(kg)]
                ud = np.r_[np.zeros(kd), np.arange(1, nd-kd+1)/(nd-kd+1), np.ones(kd)]
                tau = np.linspace(0., 1., samples)
                temporal = BSpline(ud, np.eye(nd), kd-1)
                T, Tt = (torch.tensor(temporal(tau, nu=r)/t1**r) for r in (0, 1))
                s0 = temporal(tau)@cd
                spatial = BSpline(ug, np.eye(ng), kg-1)
                # Local Taylor polynomials give independent control derivatives at s0.
                coefficients = [torch.tensor(spatial(s0, nu=r+1)/math.factorial(r))
                                for r in range(kg-1)]
                weights = torch.full((samples,), t1/(samples-1), dtype=torch.float64)
                weights[[0, -1]] *= .5
                theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)

                def reference(z):
                    delta = T@z[2*ng:]-torch.tensor(s0)
                    Ns = sum(c*delta[:, None]**r for r, c in enumerate(coefficients))
                    velocity = (Ns@z[:2*ng].reshape(ng, 2))*(Tt@z[2*ng:])[:, None]
                    residual = velocity.square().sum(-1)-vmax**2
                    return (weights*torch.where(residual > 0, residual**3/3,
                                                torch.zeros_like(residual))).sum()

                expected = (reference(theta).detach(),
                            torch.autograd.functional.jacobian(reference, theta),
                            torch.autograd.functional.hessian(reference, theta))
                self.assertGreater(float(expected[0]), 0.)
                self.assertGreater(float(expected[1][2*ng:].abs().max()), 0.)
                self.assertGreater(float(expected[2][:2*ng, 2*ng:].abs().max()), 0.)
                for backend in (cpp, python):
                    controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                    actual = backend.speed_energy(*controls, t1, samples, v_max=vmax,
                                                  n_g=ng, n_d=nd, k_g=kg, k_d=kd)
                    for a, b in zip(actual, expected):
                        np.testing.assert_allclose(a, b, rtol=2e-9, atol=1e-8)
                    np.testing.assert_allclose(actual[2], np.asarray(actual[2]).T, atol=1e-9)

    def test_threshold_zero_speed_and_time_scaling(self):
        # A single quartic span represents g(t)=t/t1 and gamma(s)=(speed*s,0).
        cd = np.arange(5, dtype=float)/4
        for backend in (cpp, python):
            for speed in (0., 1., 2., 2.+1e-6, 3.):
                cg = np.column_stack((speed*cd, np.zeros(5)))
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                for t1 in (1., 2.):
                    e, g, h = backend.speed_energy(*controls, t1, 3, n_g=5, n_d=5, k_d=5)
                    r = (speed/t1)**2-4.
                    expected = t1*r**3/3 if r > 0 else 0.
                    self.assertAlmostEqual(float(e), expected, places=10)
                    if r <= 0:
                        self.assertEqual(float(e), 0.)
                        np.testing.assert_array_equal(g, 0.)
                        np.testing.assert_array_equal(h, 0.)
            # A constant time map stops a nonconstant spatial curve.
            cg = np.column_stack((10*cd, cd**2))
            stopped = np.full(5, .5)
            controls = (cg, stopped) if backend is cpp else tuple(map(torch.from_numpy, (cg, stopped)))
            for value in backend.speed_energy(*controls, 1., 9, n_g=5, n_d=5):
                np.testing.assert_array_equal(value, 0.)

    def test_c2_threshold_limit(self):
        cd = np.arange(5, dtype=float)/4
        for backend in (cpp, python):
            previous = None
            for delta in (1e-3, 1e-4, 1e-5):
                cg = np.column_stack(((2.+delta)*cd, np.zeros(5)))
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                e, g, h = backend.speed_energy(*controls, 1., 3, n_g=5, n_d=5, k_d=5)
                sizes = np.array([float(e), np.linalg.norm(g), np.linalg.norm(h)])
                if previous is not None:
                    self.assertTrue(np.all(sizes/previous < np.array([.002, .02, .2])))
                previous = sizes

    def test_invalid_domain_and_limits_raise_without_clipping(self):
        cg = np.column_stack((np.linspace(0., 3., 7), np.zeros(7)))
        cd = np.linspace(0., 1., 7)
        for backend in (cpp, python):
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            for t1, samples, vmax in ((0., 9, 2.), (-1., 9, 2.), (np.inf, 9, 2.),
                                       (1., 1, 2.), (1., 9, 0.), (1., 9, -1.), (1., 9, np.nan)):
                with self.assertRaises(ValueError):
                    backend.speed_energy(*controls, t1, samples, v_max=vmax)
            for outside in (-.01, 1.01):
                invalid = np.full(7, outside)
                if backend is python:
                    invalid = torch.from_numpy(invalid)
                with self.assertRaises(ValueError):
                    backend.speed_energy(controls[0], invalid, 1., 9)
            with self.assertRaises(OverflowError):
                backend.speed_energy(*controls, 1., 9, v_max=1e200)
            with self.assertRaises(OverflowError):
                backend.speed_energy(controls[0]*1e100, controls[1], 1., 9)


if __name__ == '__main__':
    unittest.main()
