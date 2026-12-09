"""Independent numerical checks of the 5–15-control-point quartic bases."""

import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

from mathnew.src.spline_basis import basis
from mathnew.src import bspline


class TestSplineBasis(unittest.TestCase):
    def test_bspline_entry_point_and_knots(self):
        for n, k in [(n, k) for k in (4,5) for n in range(5,16)]:
            with self.subTest(n=n, k=k):
                knots = bspline.knots(n=n, k=k)
                expected_knots = (0.,)*k + tuple(j/(n-k+1) for j in range(1, n-k+1)) + (1.,)*k
                self.assertEqual(knots, expected_knots)
                self.assertEqual(len(knots), n+k)
                reference = BSpline(knots, np.eye(n), k-1)
                s = torch.linspace(0, 1, 101, dtype=torch.float64)
                for derivative in range(k):
                    np.testing.assert_allclose(
                        bspline.basis(s, n=n, k=k, derivative=derivative),
                        reference(s.numpy(), nu=derivative), rtol=3e-12, atol=2e-9,
                    )
                for derivative, function in enumerate(
                    (bspline.basis_s, bspline.basis_ss, bspline.basis_sss), start=1,
                ):
                    np.testing.assert_allclose(function(s, n=n, k=k),
                                               reference(s.numpy(), nu=derivative),
                                               rtol=3e-12, atol=2e-9)
                self.assertEqual(bspline.basis(0.5, n=n, k=k).shape, (n,))
                self.assertEqual(bspline.basis(0.5, n=n, k=k).dtype, torch.float64)
        for n, k in [(4, 4), (4, 5), (16, 5), (7, 6)]:
            with self.assertRaises(ValueError):
                bspline.knots(n, k)
            with self.assertRaises(ValueError):
                bspline.basis(0.5, n=n, k=k)
        for k in (4, 5):
            for derivative in (-1, k):
                with self.assertRaises(ValueError):
                    bspline.basis(0.5, n=7, k=k, derivative=derivative)
        for function in (bspline.basis, bspline.basis_s, bspline.basis_ss, bspline.basis_sss):
            for s in (-1e-12, 1+1e-12, float('nan')):
                with self.assertRaises(ValueError):
                    function(s, n=15, k=5)

    def test_values_and_four_derivatives_against_scipy(self):
        rng = np.random.default_rng(2026)
        for n in range(5, 16):
            m = n - 4
            breaks = np.arange(1, m) / m
            knots = np.r_[np.zeros(5), breaks, np.ones(5)]
            reference = BSpline(knots, np.eye(n), 4)
            # Include both neighboring floating-point values: fourth derivatives
            # jump at knots, so selecting the correct span matters.
            samples = np.r_[0., 1., rng.uniform(size=300), breaks,
                            np.nextafter(breaks, 0), np.nextafter(breaks, 1)]
            s = torch.tensor(samples, dtype=torch.float64)
            for derivative in range(5):
                with self.subTest(n=n, derivative=derivative):
                    actual = basis(s, n, derivative).numpy()
                    np.testing.assert_allclose(actual, reference(samples, nu=derivative),
                                               rtol=3e-12, atol=2e-9)
                    np.testing.assert_allclose(actual.sum(axis=-1), 1 if derivative == 0 else 0,
                                               rtol=0, atol=2e-9)
            np.testing.assert_allclose(basis(torch.tensor([0., 1.], dtype=torch.float64), n),
                                       np.eye(n)[[0, -1]], rtol=0, atol=2e-15)

    def test_derivative_formulas_against_autograd_inside_spans(self):
        for n in range(5, 16):
            m = n - 4
            s = ((torch.arange(m, dtype=torch.float64)+0.37)/m).requires_grad_()
            weights = torch.arange(1, n+1, dtype=torch.float64).square()
            for derivative in range(4):
                value = (basis(s, n, derivative)*weights).sum()
                actual = torch.autograd.grad(value, s)[0]
                expected = (basis(s, n, derivative+1)*weights).sum(-1)
                torch.testing.assert_close(actual, expected, rtol=1e-11, atol=2e-8)

    def test_shapes_and_float32(self):
        for n in range(5, 16):
            s = torch.linspace(0, 1, 24, dtype=torch.float32).reshape(4, 6).T
            reference = BSpline(np.r_[np.zeros(5), np.arange(1, n-4)/(n-4), np.ones(5)],
                                np.eye(n), 4)
            for derivative in range(5):
                actual = basis(s, n, derivative)
                self.assertEqual(actual.shape, (6, 4, n))
                self.assertEqual(actual.dtype, s.dtype)
                np.testing.assert_allclose(actual, reference(s.numpy(), nu=derivative),
                                           rtol=3e-4, atol=1e-4*(n-4)**derivative)
                self.assertEqual(basis(torch.tensor(0.3), n, derivative).shape, (n,))
                self.assertEqual(basis(torch.empty(0, 2), n, derivative).shape, (0, 2, n))

    def test_invalid_parameters_raise_without_clamping(self):
        for value in (-1e-12, 1+1e-12, float('inf'), float('nan')):
            with self.subTest(s=value), self.assertRaisesRegex(ValueError, 'finite values'):
                basis(torch.tensor(value, dtype=torch.float64), 7)
        for n in (4, 16):
            with self.assertRaisesRegex(ValueError, 'Expected n=5..15'):
                basis(torch.tensor(0.5), n)
        for derivative in (-1, 5):
            with self.assertRaisesRegex(ValueError, 'derivative must'):
                basis(torch.tensor(0.5), 7, derivative)
        with self.assertRaises(TypeError):
            basis(torch.tensor(0), 7)


if __name__ == '__main__':
    unittest.main()
