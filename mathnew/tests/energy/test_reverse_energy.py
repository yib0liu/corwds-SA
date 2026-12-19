"""Backward-progress integral: symbolic derivation and independent oracles."""
import unittest

import sympy as sp
import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy import sparse
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import energy as python


def reference(cg, cd, t1):
    n = len(cd)
    knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
    spline = BSpline(knots, cd, 3)
    roots = PPoly.from_spline(spline).derivative().roots(extrapolate=False)
    cuts = np.unique(np.r_[knots, roots[np.isfinite(roots) & (roots > 0) & (roots < 1)]])
    nodes, weights = np.polynomial.legendre.leggauss(8)
    tau = np.concatenate([(a+b)/2+(b-a)/2*nodes for a, b in zip(cuts[:-1], cuts[1:])])
    w = torch.tensor(np.concatenate([weights*(b-a)/2*t1 for a, b in zip(cuts[:-1], cuts[1:])]))
    Tt = torch.tensor(BSpline(knots, np.eye(n), 3)(tau, nu=1)/t1)
    z = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)

    def evaluate(x):
        rate = Tt @ x[2*len(cg):]
        return (w*torch.where(rate < 0, -rate**3/3, 0.)).sum()

    return (evaluate(z).detach().numpy(), torch.autograd.functional.jacobian(evaluate, z).numpy(),
            torch.autograd.functional.hessian(evaluate, z).numpy())


class TestReverseSymbolic(unittest.TestCase):
    def test_density_and_control_derivatives(self):
        u = sp.symbols('u', real=True)
        density = -u**3/3
        self.assertEqual(sp.diff(density, u), -u**2)
        self.assertEqual(sp.diff(density, u, 2), -2*u)
        for order in range(3):
            self.assertEqual(sp.limit(sp.diff(density, u, order), u, 0, dir='-'), 0)
        self.assertEqual(sp.diff(density, u, 3), -2)
        d = sp.symbols('d:4', real=True)
        T = sp.symbols('Tdot:4', real=True)
        rate = sum(a*b for a, b in zip(d, T))
        for j in range(4):
            self.assertEqual(sp.simplify(sp.diff(-rate**3/3, d[j])+rate**2*T[j]), 0)
            for h in range(4):
                self.assertEqual(sp.simplify(sp.diff(-rate**3/3, d[j], d[h])
                                             +2*rate*T[j]*T[h]), 0)

    def test_moving_root_integral(self):
        # g_dot(t)=t-a: the negative interval moves when the control a changes.
        t, a = sp.symbols('t a', positive=True)
        value = sp.integrate(-(t-a)**3/3, (t, 0, a))
        self.assertEqual(value, a**4/12)
        self.assertEqual(sp.diff(value, a), sp.integrate((t-a)**2, (t, 0, a)))
        self.assertEqual(sp.diff(value, a, 2), sp.integrate(-2*(t-a), (t, 0, a)))


class TestReverseEnergy(unittest.TestCase):
    def test_independent_scipy_autograd_and_psd(self):
        rng = np.random.default_rng(613)
        for ng, nd in ((5, 5), (7, 7), (15, 15)):
            cg = rng.normal(size=(ng, 2))
            cd = rng.uniform(.1, .9, nd)
            expected = reference(cg, cd, 40.)
            self.assertGreater(expected[0], 0.)
            for backend in (cpp, python):
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                actual = backend.reverse_energy(*controls, 40., n_g=ng, n_d=nd)
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-13)
                np.testing.assert_array_equal(np.asarray(actual[1])[:2*ng], 0.)
                np.testing.assert_array_equal(np.asarray(actual[2])[:2*ng], 0.)
                self.assertGreater(np.linalg.eigvalsh(actual[2]).min(), -1e-12)

    def test_stops_forward_and_time_scaling(self):
        cg = np.zeros((7, 2))
        for backend in (cpp, python):
            for cd in (np.full(7, .5), np.linspace(.1, .9, 7)):
                controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
                for value in backend.reverse_energy(*controls, 40.):
                    np.testing.assert_array_equal(value, 0.)
            cd = np.linspace(.9, .1, 7)
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            for a, b in zip(backend.reverse_energy(*controls, 40.), backend.reverse_energy(*controls, 1.)):
                np.testing.assert_allclose(np.asarray(a)*1600, b, rtol=1e-13, atol=1e-13)

    def test_narrow_reversal_between_uniform_samples(self):
        n, center, width = 7, .5075, .003
        knots = np.r_[np.zeros(4), [.25, .5, .75], np.ones(4)]
        tau = np.array([np.mean(knots[j+1:j+4]) for j in range(n)])
        cd = np.linalg.solve(BSpline(knots, np.eye(n), 3)(tau),
                             .5+(tau-center)**3/3-width**2*tau)
        self.assertGreater(BSpline(knots, cd, 3)(np.linspace(0, 1, 65), nu=1).min(), 0.)
        expected = 32/105*width**7
        for backend in (cpp, python):
            cg = np.zeros((7, 2))
            controls = (cg, cd) if backend is cpp else tuple(map(torch.from_numpy, (cg, cd)))
            actual = backend.reverse_energy(*controls, 1.)
            np.testing.assert_allclose(actual[0], expected, rtol=1e-8, atol=0.)

    def test_c2_at_stop_and_finite_difference(self):
        cg = np.zeros((7, 2))
        direction = np.array([0., .2, -.3, .1, -.2, .4, -.1])
        original = cpp.reverse_energy(cg, .5+direction, 3.)
        for scale in (1e-2, 1e-4, 1e-6):
            actual = cpp.reverse_energy(cg, .5+scale*direction, 3.)
            for order in range(3):
                np.testing.assert_allclose(actual[order], original[order]*scale**(3-order), atol=1e-16, rtol=1e-8)
        cd = .5+direction
        step = 1e-5
        for j in range(7):
            delta = np.eye(7)[j]*step
            plus, minus = cpp.reverse_energy(cg, cd+delta, 3.), cpp.reverse_energy(cg, cd-delta, 3.)
            np.testing.assert_allclose((plus[0]-minus[0])/(2*step), original[1][14+j], atol=1e-9)
            np.testing.assert_allclose((plus[1]-minus[1])/(2*step), original[2][:, 14+j], atol=1e-8)

    def test_joint_all_orders_and_disabled_term(self):
        cg = np.zeros((5, 2)); cd = np.array([.2, .7, .1, .8, .3, .4, .1])
        controls = np.tile(np.r_[cg.ravel(), cd], (2, 1))
        outputs = cpp.reverse_energy(cg, cd, 40., n_g=5)
        for order in (0, 1, 2):
            value, gradient, csc = cpp.joint_energy(controls, np.zeros((2, 2)), np.zeros(4),
                t1=40., n_g=5, derivative_order=order, reverse_weight=1000.)
            np.testing.assert_allclose(value, 2000*outputs[0])
            if order >= 1:
                np.testing.assert_allclose(gradient, np.tile(1000*outputs[1], 2))
            if order == 2:
                np.testing.assert_allclose(sparse.csc_matrix(csc, shape=(34, 34)).toarray(),
                    sparse.block_diag([1000*outputs[2]]*2).toarray())
        # No enabled time energy: its duration is irrelevant and is not checked.
        value, _, _ = cpp.joint_energy(controls, np.zeros((2, 2)), np.array([1., 0., 0., 0.]),
                                      t1=-1., n_g=5, reverse_weight=0.)
        self.assertEqual(value, 0.)
        with self.assertRaises(ValueError):
            cpp.reverse_energy(cg, cd, 0., n_g=5)


if __name__ == '__main__':
    unittest.main()
