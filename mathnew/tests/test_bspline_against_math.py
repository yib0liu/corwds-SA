"""Compare math/bspline.py's public API with the explicit cubic formulas.

Scope: k=4, n=7, s in [0, 1], derivatives of order 0, 1, and 2.
The original module is imported without modifying it or calling its helpers.
"""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


original = load_module("original_math_bspline", ROOT / "math" / "bspline.py")
explicit = load_module("explicit_mathnew_bspline", ROOT / "mathnew" / "src" / "bspline.py")
FUNCTIONS = (explicit.basis, explicit.basis_s, explicit.basis_ss)


def explicit_derivatives(s):
    """Match the original API's leading derivative axis."""
    return torch.stack([function(s) for function in FUNCTIONS], dim=0)


class TestOriginalBSpline(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        # The public constructor creates knots using PyTorch's default dtype.
        torch.set_default_dtype(torch.float64)
        self.spline = original.Bspline(k=4, n=7)

    def test_knot_vector(self):
        torch.testing.assert_close(
            self.spline.knots, torch.tensor(explicit.knots(n=7, k=4)), rtol=0, atol=0
        )

    def test_values_and_derivatives_over_domain(self):
        neighbours = []
        for knot in torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]):
            neighbours.append(knot)
            if knot > 0:
                neighbours.extend([
                    torch.nextafter(knot, torch.tensor(0.0)), knot - 1e-8,
                ])
            if knot < 1:
                neighbours.extend([
                    torch.nextafter(knot, torch.tensor(1.0)), knot + 1e-8,
                ])
        samples = torch.unique(torch.cat([
            torch.linspace(0, 1, 1001),
            torch.rand(128, generator=torch.Generator().manual_seed(7)),
            torch.stack(neighbours),
        ]))

        for dtype, tolerance in [(torch.float64, 1e-12), (torch.float32, 1e-4)]:
            torch.set_default_dtype(dtype)
            spline = original.Bspline(k=4, n=7)
            s = samples.to(dtype=dtype)
            actual = spline.basis_ders(s, max_deriv=2)
            expected = explicit_derivatives(s)
            self.assertEqual(actual.shape, expected.shape)
            errors = (actual - expected).abs().amax(dim=(1, 2))
            print(
                f"\nOriginal vs explicit ({dtype}, {s.numel()} points): "
                f"max errors N={errors[0]:.3e}, "
                f"dN={errors[1]:.3e}, ddN={errors[2]:.3e}"
            )
            for order in range(3):
                with self.subTest(dtype=dtype, derivative=order):
                    torch.testing.assert_close(
                        actual[order], expected[order], rtol=0, atol=tolerance
                    )

    def test_scalar_batched_and_noncontiguous_inputs(self):
        samples = (
            torch.tensor(0.25),
            torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
            torch.linspace(0, 1, 12).reshape(2, 2, 3),
            torch.linspace(0, 1, 12).reshape(3, 4).T,
            torch.empty(2, 0),
        )
        for s in samples:
            for order in range(3):
                with self.subTest(shape=s.shape, derivative=order):
                    actual = self.spline.basis_ders(s, max_deriv=order)
                    self.assertEqual(actual.shape, (order + 1,) + s.shape + (7,))
                    torch.testing.assert_close(
                        actual, explicit_derivatives(s)[:order + 1],
                        rtol=0, atol=1e-12,
                    )

    def test_public_batch_function_and_default_derivative_prefix(self):
        s = torch.tensor([[0.0, 0.25, 0.4], [0.5, 0.75, 1.0]])
        expected = explicit_derivatives(s)
        actual = original.bspline_basis_ders_batch(
            s, self.spline.knots, k=4, n=7, max_deriv=2
        )
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

        # The old default also returns a third derivative; this comparison
        # deliberately covers only the first three rows (orders 0 through 2).
        default = self.spline.basis_ders(s)
        self.assertEqual(default.shape, (4,) + s.shape + (7,))
        torch.testing.assert_close(default[:3], expected, rtol=0, atol=1e-12)

    def test_autograd_through_original_public_api(self):
        s = torch.tensor(
            [[0.0, 0.13, 0.25, 0.5], [0.75, 0.83, 0.97, 1.0]],
            requires_grad=True,
        )
        actual = self.spline.basis_ders(s, max_deriv=2)
        first = torch.stack([
            torch.autograd.grad(
                actual[0, ..., i].sum(), s, create_graph=True, retain_graph=True
            )[0]
            for i in range(7)
        ], dim=-1)
        second = torch.stack([
            torch.autograd.grad(first[..., i].sum(), s, retain_graph=True)[0]
            for i in range(7)
        ], dim=-1)
        torch.testing.assert_close(first, explicit.basis_s(s), rtol=0, atol=1e-12)
        torch.testing.assert_close(second, explicit.basis_ss(s), rtol=0, atol=1e-12)

        differentiated_first = torch.stack([
            torch.autograd.grad(actual[1, ..., i].sum(), s, retain_graph=True)[0]
            for i in range(7)
        ], dim=-1)
        torch.testing.assert_close(
            differentiated_first, explicit.basis_ss(s), rtol=0, atol=1e-12
        )

    def test_output_dtype_follows_original_knots(self):
        torch.set_default_dtype(torch.float32)
        spline = original.Bspline(k=4, n=7)
        s = torch.tensor([0.13, 0.37, 0.89], dtype=torch.float64)
        self.assertEqual(spline.basis_ders(s, max_deriv=2).dtype, torch.float32)
        self.assertEqual(explicit_derivatives(s).dtype, torch.float64)

    def test_outside_domain_behaviour_is_different(self):
        outside = torch.tensor([-0.1, 1.1])
        endpoints = torch.tensor([0.0, 1.0])
        # The old API evaluates basis derivatives at the clamped parameter.
        torch.testing.assert_close(
            self.spline.basis_ders(outside, max_deriv=2),
            self.spline.basis_ders(endpoints, max_deriv=2), rtol=0, atol=0,
        )
        for function in FUNCTIONS:
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(outside)


if __name__ == "__main__":
    unittest.main(verbosity=2)
