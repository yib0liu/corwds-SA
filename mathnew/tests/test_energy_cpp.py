"""Independent energy/gradient/Hessian checks; autograd is test-only."""

import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

from mathnew._cpp import energy, bspline as cpp_basis
from mathnew.src import energy as python_energy


class TestEnergyCpp(unittest.TestCase):
    def setUp(self):
        self.cg = np.array([
            [0., 0.], [.7, 1.3], [1.4, -.4], [2.2, 1.8],
            [3.1, .5], [4., -.8], [5., .9],
        ])
        self.cd = np.linspace(0., 1., 7)
        self.target = np.array([6., 2.])
        self.theta = torch.tensor(np.concatenate((self.cg.ravel(), self.cd)), requires_grad=True)

    def check_oracle(self, actual, function):
        value, gradient, hessian = actual
        self.assertEqual(gradient.shape, (21,))
        self.assertEqual(hessian.shape, (21, 21))
        np.testing.assert_allclose(value, function(self.theta).detach(), rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(gradient, torch.autograd.functional.jacobian(function, self.theta),
                                   rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(hessian, torch.autograd.functional.hessian(function, self.theta),
                                   rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(hessian, hessian.T, atol=1e-14)
        np.testing.assert_array_equal(gradient[14:], 0.)
        np.testing.assert_array_equal(hessian[14:], 0.)
        np.testing.assert_array_equal(hessian[:, 14:], 0.)

    def test_length_matches_independent_scipy_and_autograd(self):
        knots = [0., 0., 0., 0., .25, .5, .75, 1., 1., 1., 1.]
        for samples in (2, 5, 18, 65):
            with self.subTest(samples=samples):
                weights = torch.tensor(BSpline(knots, np.eye(7), 3)(np.linspace(0., 1., samples)))
                def reference(theta):
                    positions = weights @ theta[:14].reshape(7, 2)
                    return torch.linalg.vector_norm(positions[1:] - positions[:-1], dim=1).sum()
                self.check_oracle(energy.length_energy(self.cg, self.cd, samples, k=4), reference)

    def test_target_matches_autograd_and_exact_arrival(self):
        for target in (self.target, self.cg[-1].copy()):
            with self.subTest(target=target):
                def reference(theta):
                    return .5 * ((theta[12:14] - torch.tensor(target))**2).sum()
                actual = energy.target_energy(self.cg, self.cd, target)
                self.check_oracle(actual, reference)
                np.testing.assert_array_equal(actual[1][:12], 0.)
                np.testing.assert_array_equal(actual[2][:12], 0.)
        self.assertEqual(actual[0], 0.)
        np.testing.assert_array_equal(actual[1], 0.)

    def test_two_samples_use_only_endpoints(self):
        expected = np.linalg.norm(self.cg[-1] - self.cg[0])
        value, gradient, hessian = energy.length_energy(self.cg, self.cd, 2, k=4)
        self.assertAlmostEqual(value, expected, places=14)
        np.testing.assert_array_equal(gradient[2:12], 0.)
        np.testing.assert_array_equal(hessian[2:12], 0.)
        np.testing.assert_array_equal(hessian[:, 2:12], 0.)

    def test_straight_path_and_refinement(self):
        straight = np.column_stack((np.linspace(0., 3., 7), np.linspace(0., 4., 7)))
        lengths = []
        for samples in (2, 5, 17, 65):
            self.assertAlmostEqual(energy.length_energy(straight, self.cd, samples, k=4)[0], 5.)
            lengths.append(energy.length_energy(self.cg, self.cd, samples, k=4)[0])
        self.assertTrue(np.all(np.diff(lengths) >= 0.))

    def test_small_segments_scaling_and_translation(self):
        value, gradient, hessian = energy.length_energy(self.cg, self.cd, 17, k=4)
        for scale in (1e-12, 3.):
            actual = energy.length_energy(scale*self.cg, self.cd, 17, k=4)
            np.testing.assert_allclose(actual[0], scale*value, rtol=2e-12, atol=0.)
            np.testing.assert_allclose(actual[1], gradient, atol=2e-12)
            np.testing.assert_allclose(actual[2]*scale, hessian, atol=2e-11)
        translated = energy.length_energy(self.cg + np.array([5., -8.]), self.cd, 17, k=4)
        for actual, expected in zip(translated, (value, gradient, hessian)):
            np.testing.assert_allclose(actual, expected, atol=2e-11)

    def test_cd_independence_including_stopped_time_map(self):
        for call, argument in ((energy.length_energy, 17), (energy.target_energy, self.target)):
            expected = call(self.cg, self.cd, argument)
            for cd in (np.zeros(7), np.ones(7)):
                for actual, reference in zip(call(self.cg, cd, argument), expected):
                    np.testing.assert_array_equal(actual, reference)

    def test_zero_segments_raise_without_regularization(self):
        constant = np.full((7, 2), .1)
        flat_start = self.cg.copy()
        flat_start[:4] = 0.
        closed = self.cg.copy()
        closed[-1] = closed[0]
        for cg, samples in ((constant, 18), (flat_start, 9), (closed, 2)):
            with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, 'segment 1'):
                energy.length_energy(cg, self.cd, samples, k=4)

    def test_input_contracts(self):
        for samples in (-1, 0, 1):
            with self.assertRaisesRegex(ValueError, 'samples >= 2'):
                energy.length_energy(self.cg, self.cd, samples, k=4)
        with self.assertRaises(TypeError):
            energy.length_energy(self.cg, self.cd, 2.5, k=4)
        for call, argument in ((energy.length_energy, 17), (energy.target_energy, self.target)):
            with self.assertRaises(ValueError):
                call(self.cg.ravel(), self.cd, argument)
            with self.assertRaises(ValueError):
                call(self.cg, self.cd.reshape(1, -1), argument)
            with self.assertRaises(TypeError):
                call(self.cg.astype(np.float32), self.cd, argument)
            with self.assertRaises(TypeError):
                call(self.cg[::-1], self.cd, argument)
        with self.assertRaises(ValueError):
            energy.target_energy(self.cg, self.cd, np.zeros(3))
        with self.assertRaises(ValueError):
            energy.target_energy(self.cg, self.cd, np.array([np.nan, 1.]))
        invalid = self.cg.copy()
        invalid[3, 0] = np.inf
        with self.assertRaises(ValueError):
            energy.length_energy(invalid, self.cd, 17, k=4)

    def test_python_formulas_match_cpp_and_independent_oracles(self):
        cg, cd, target = map(torch.from_numpy, (self.cg, self.cd, self.target))
        knots = [0., 0., 0., 0., .25, .5, .75, 1., 1., 1., 1.]
        for samples in (2, 5, 18, 300):
            weights = torch.tensor(BSpline(knots, np.eye(7), 3)(np.linspace(0., 1., samples)))
            def reference(theta):
                positions = weights @ theta[:14].reshape(7, 2)
                return torch.linalg.vector_norm(positions[1:] - positions[:-1], dim=1).sum()
            actual = python_energy.length_energy(cg, cd, samples, k=4)
            self.check_oracle(actual, reference)
            for a, b in zip(actual, energy.length_energy(self.cg, self.cd, samples, k=4)):
                np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-10)
        for a, b in zip(python_energy.target_energy(cg, cd, target),
                        energy.target_energy(self.cg, self.cd, self.target)):
            np.testing.assert_allclose(a, b, atol=1e-14)

    def test_python_zero_segments_and_stop_boundary(self):
        cg, cd = map(torch.from_numpy, (self.cg, self.cd))
        for samples in (0, 1):
            with self.assertRaises(ValueError):
                python_energy.length_energy(cg, cd, samples, k=4)
        with self.assertRaisesRegex(ValueError, 'positive segment lengths'):
            python_energy.length_energy(torch.full_like(cg, .1), cd, 18, k=4)
        for a, b in zip(python_energy.length_energy(cg, cd, 18, k=4),
                        python_energy.length_energy(cg, torch.zeros_like(cd), 18, k=4)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        value, gradient, hessian = python_energy.target_energy(cg, cd, cg[-1])
        self.assertEqual(value, 0.)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))
        torch.testing.assert_close(hessian[12:14, 12:14], torch.eye(2, dtype=cg.dtype))


class TestVariableEnergyCpp(unittest.TestCase):
    def test_squared_length_matches_scipy_autograd_and_constant_hessian(self):
        for k in (4, 5):
            for n in (5, 7, 10, 15):
                nd = 3
                cg = np.column_stack((np.linspace(-1., 3., n), np.sin(np.arange(n))))
                cd = np.zeros(nd)
                theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
                knots = np.r_[np.zeros(k), np.arange(1, n-k+1)/(n-k+1), np.ones(k)]
                for samples in (2, 33):
                    N = torch.tensor(BSpline(knots, np.eye(n), k-1)(np.linspace(0., 1., samples)))
                    def reference(z):
                        positions = N @ z[:2*n].reshape(n, 2)
                        return (positions[1:]-positions[:-1]).square().sum()
                    expected = (reference(theta).detach(),
                                torch.autograd.functional.jacobian(reference, theta),
                                torch.autograd.functional.hessian(reference, theta))
                    for backend in (energy, python_energy):
                        with self.subTest(k=k, n=n, samples=samples, backend=backend.__name__):
                            controls = (cg, cd) if backend is energy else tuple(map(torch.from_numpy, (cg, cd)))
                            actual = backend.squared_length_energy(*controls, samples, n_g=n, n_d=nd, k=k)
                            for a, b in zip(actual, expected):
                                np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-11)
                            constant = np.full_like(cg, .1)
                            if backend is python_energy:
                                constant = torch.from_numpy(constant)
                            zero = backend.squared_length_energy(constant, controls[1], samples, n_g=n, n_d=nd, k=k)
                            self.assertEqual(float(zero[0]), 0.)
                            np.testing.assert_array_equal(zero[1], 0.)
                            np.testing.assert_array_equal(zero[2], actual[2])
                            np.testing.assert_array_equal(actual[1][2*n:], 0.)
                            np.testing.assert_array_equal(actual[2][2*n:], 0.)
                            np.testing.assert_array_equal(actual[2][:, 2*n:], 0.)

    def test_squared_length_rejects_invalid_inputs(self):
        for backend in (energy, python_energy):
            cg, cd = np.zeros((7, 2)), np.zeros(7)
            if backend is python_energy:
                cg, cd = map(torch.from_numpy, (cg, cd))
            with self.assertRaises(ValueError):
                backend.squared_length_energy(cg, cd, 1)
            cg[2, 0] = float('nan')
            with self.assertRaises(ValueError):
                backend.squared_length_energy(cg, cd, 17)
            cg[2, 0] = 1e200
            with self.assertRaises(OverflowError):
                backend.squared_length_energy(cg, cd, 17)

    def test_quartic_basis_all_sizes_and_derivatives(self):
        for n in range(5, 16):
            breaks = np.arange(n-3)/(n-4)
            nodes = np.concatenate((breaks, (breaks[:-1]+breaks[1:])/2,
                                    np.nextafter(breaks[1:-1], 0.),
                                    np.nextafter(breaks[1:-1], 1.)))
            knots = np.r_[np.zeros(5), breaks[1:-1], np.ones(5)]
            reference = BSpline(knots, np.eye(n), 4)
            for derivative in range(5):
                with self.subTest(n=n, derivative=derivative):
                    actual = cpp_basis.basis(nodes, n=n, k=5, derivative=derivative)
                    np.testing.assert_allclose(actual, reference(nodes, nu=derivative), rtol=3e-11, atol=1e-8)
            np.testing.assert_array_equal(cpp_basis.basis(0., n=n, k=5), np.eye(n)[0])
            np.testing.assert_array_equal(cpp_basis.basis(1., n=n, k=5), np.eye(n)[-1])
            self.assertEqual(cpp_basis.basis(np.empty((0, 2)), n=n, k=5).shape, (0, 2, n))

    def test_variable_controls_match_independent_oracle(self):
        for n in range(5, 16):
            x = np.linspace(0., 3., n)
            cg = np.column_stack((x, np.sin(2*x)))
            target = np.array([3.5, .5])
            for nd in (0, 3, 7, 10):
                cd = np.linspace(0., 1., nd)
                dimension = 2*n+nd
                theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
                samples = 2*(n-4)+1
                knots = np.r_[np.zeros(5), np.arange(1, n-4)/(n-4), np.ones(5)]
                weights = torch.tensor(BSpline(knots, np.eye(n), 4)(np.linspace(0., 1., samples)))
                def length_ref(z):
                    positions = weights @ z[:2*n].reshape(n, 2)
                    return (positions[1:]-positions[:-1]).norm(dim=-1).sum()
                def target_ref(z):
                    return .5*(z[2*n-2:2*n]-torch.tensor(target)).square().sum()
                for name, function in (('length', length_ref), ('target', target_ref)):
                    reference = (function(theta).detach(),
                                 torch.autograd.functional.jacobian(function, theta),
                                 torch.autograd.functional.hessian(function, theta))
                    for backend in (energy, python_energy):
                        controls = (cg, cd) if backend is energy else tuple(map(torch.from_numpy, (cg, cd)))
                        with self.subTest(n=n, nd=nd, term=name, backend=backend.__name__):
                            actual = (backend.length_energy(*controls, samples, n_g=n, n_d=nd, k=5) if name == 'length'
                                      else backend.target_energy(*controls, target if backend is energy else torch.from_numpy(target), n_g=n, n_d=nd))
                            self.assertEqual(actual[1].shape, (dimension,))
                            self.assertEqual(actual[2].shape, (dimension, dimension))
                            for a, b in zip(actual, reference):
                                np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-11)
                            np.testing.assert_array_equal(actual[1][2*n:], 0.)
                            np.testing.assert_array_equal(actual[2][2*n:], 0.)
                            np.testing.assert_array_equal(actual[2][:, 2*n:], 0.)

    def test_variable_boundaries_and_unsupported_configurations(self):
        for n in range(5, 16):
            cg = np.column_stack((np.linspace(0., 3., n), np.linspace(0., 4., n)))
            for backend in (energy, python_energy):
                controls = (cg, np.ones(3)) if backend is energy else tuple(map(torch.from_numpy, (cg, np.ones(3))))
                value, gradient, hessian = backend.length_energy(*controls, samples=2, n_g=n, n_d=3, k=5)
                self.assertAlmostEqual(float(value), 5.)
                np.testing.assert_array_equal(gradient[2:2*n-2], 0.)
                np.testing.assert_array_equal(hessian[2:2*n-2], 0.)
                constant = np.full((n, 2), .1)
                if backend is python_energy:
                    constant = torch.from_numpy(constant)
                with self.assertRaises(ValueError):
                    backend.length_energy(constant, controls[1], 17, n_g=n, n_d=3, k=5)
        for n, k in ((4, 5), (16, 5), (4, 4), (7, 6)):
            cg = np.arange(2*n, dtype=np.float64).reshape(n, 2)
            with self.assertRaises(ValueError):
                energy.length_energy(cg, np.zeros(3), 9, n_g=n, n_d=3, k=k)
            with self.assertRaises(ValueError):
                cpp_basis.basis(np.empty(0), n=n, k=k)
        # Target only uses the endpoint; it does not require any basis configuration.
        for n in (1, 4, 17):
            cg = np.arange(2*n, dtype=np.float64).reshape(n, 2)
            value, gradient, hessian = energy.target_energy(cg, np.zeros(3), cg[-1].copy(), n_g=n, n_d=3)
            self.assertEqual(value, 0.)
            self.assertEqual(gradient.shape, (2*n+3,))
            np.testing.assert_array_equal(gradient, 0.)
            np.testing.assert_array_equal(hessian[2*n-2:2*n, 2*n-2:2*n], np.eye(2))


if __name__ == '__main__':
    unittest.main()
