"""Independent SciPy basis + test-only autograd oracle for the smooth energy."""

import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

from mathnew._cpp import energy as cpp
from mathnew.src import energy as python


class TestSmoothLength(unittest.TestCase):
    def test_control_derivatives_against_independent_oracle(self):
        for ng, nd, k, samples, epsilon in ((5, 3, 5, 2, .1), (7, 7, 4, 17, .02), (15, 6, 5, 33, .1)):
            with self.subTest(ng=ng, k=k):
                cg = np.random.default_rng(ng).normal(size=(ng, 2))
                cd = np.linspace(0., 1., nd)
                knots = [0.]*k + [j/(ng-k+1) for j in range(1, ng-k+1)] + [1.]*k
                N = torch.tensor(BSpline(knots, np.eye(ng), k-1)(np.linspace(0, 1, samples)))
                theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
                def reference(x):
                    edges = torch.diff(N @ x[:2*ng].reshape(ng, 2), dim=0)
                    return (torch.sqrt(edges.square().sum(dim=1)+epsilon**2)-epsilon).sum()
                expected = (reference(theta).detach().numpy(),
                            torch.autograd.functional.jacobian(reference, theta).numpy(),
                            torch.autograd.functional.hessian(reference, theta).numpy())
                actuals = (cpp.smooth_length_energy(cg, cd, samples, epsilon, n_g=ng, n_d=nd, k=k),
                           python.smooth_length_energy(torch.from_numpy(cg), torch.from_numpy(cd),
                                                       samples, epsilon, n_g=ng, n_d=nd, k=k))
                for actual in actuals:
                    for a, b in zip(actual, expected):
                        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
                    self.assertGreaterEqual(np.linalg.eigvalsh(np.asarray(actual[2])).min(), -1e-10)
                    np.testing.assert_array_equal(actual[1][2*ng:], 0.)
                    np.testing.assert_array_equal(actual[2][2*ng:], 0.)

    def test_zero_and_tiny_chords_have_correct_finite_derivatives(self):
        epsilon = .1
        for distance in (0., 1e-13, 1e-5, 1.):
            cg = np.full((7, 2), .5)
            cg[-1, 0] += distance
            cd = np.zeros(7)
            actual_distance = cg[-1, 0]-cg[0, 0]
            q = np.hypot(actual_distance, epsilon)
            for backend, controls in ((cpp, (cg, cd)), (python, tuple(map(torch.from_numpy, (cg, cd))))):
                e, g, h = backend.smooth_length_energy(*controls, 2, epsilon)
                self.assertAlmostEqual(float(e), actual_distance**2/(q+epsilon), places=15)
                self.assertAlmostEqual(float(g[12]), actual_distance/q, places=13)
                self.assertAlmostEqual(float(h[12, 12]), epsilon**2/q**3, places=12)
                self.assertAlmostEqual(float(h[13, 13]), 1/q, places=12)
                self.assertTrue(np.all(np.isfinite(np.asarray(h))))
                if distance == 0.:
                    self.assertEqual(float(e), 0.)
                    np.testing.assert_array_equal(g, 0.)
                    with self.assertRaises(ValueError):
                        backend.length_energy(*controls, 2)

    def test_error_bound_translation_and_stop(self):
        cg = np.column_stack((np.linspace(0., 3., 7), np.sin(np.linspace(0., 5., 7))))
        cd = np.zeros(7)
        for epsilon in (.001, .1, 1.):
            exact = cpp.length_energy(cg, cd, 33)[0]
            result = cpp.smooth_length_energy(cg, cd, 33, epsilon)
            self.assertGreaterEqual(exact-result[0], 0.)
            self.assertLessEqual(exact-result[0], 32*epsilon)
            translated = cpp.smooth_length_energy(cg+[2., -3.], np.linspace(0., 1., 7), 33, epsilon)
            for a, b in zip(result, translated):
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)

    def test_invalid_epsilon_and_samples_raise(self):
        for backend, controls in ((cpp, (np.zeros((7, 2)), np.zeros(7))),
                                  (python, (torch.zeros((7, 2), dtype=torch.float64), torch.zeros(7)))):
            for epsilon in (0., -1., np.nan, np.inf):
                with self.assertRaises(ValueError):
                    backend.smooth_length_energy(*controls, 2, epsilon)
            with self.assertRaises(ValueError):
                backend.smooth_length_energy(*controls, 1, .1)


if __name__ == '__main__':
    unittest.main()
