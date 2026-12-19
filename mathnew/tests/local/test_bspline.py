"""Numerical checks of the bases and their first two derivatives.

Optional plot: python -m mathnew.tests.local.test_bspline --plot /tmp/bspline_basis.png
"""

import argparse
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
_SPEC = importlib.util.spec_from_file_location(
    "mathnew_bspline", Path(__file__).resolve().parents[2] / "src" / "bspline.py"
)
bspline = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bspline)

KNOTS = np.array([0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1])
REFERENCE = BSpline(KNOTS, np.eye(7), 3)
FUNCTIONS = (bspline.basis, bspline.basis_s, bspline.basis_ss)


def plot_basis(output):
    """Render basis curves only when explicitly requested."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    samples = torch.linspace(0, 1, 1001, dtype=torch.float64)
    figure = Figure(figsize=(11, 10), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    figure.suptitle(r"Cubic B-spline basis ($k_g=4$, $n_g=7$)", fontsize=16)

    titles = ("Basis values", "First derivatives", "Second derivatives")
    ylabels = (
        r"$N^g_{i,4}(s)$",
        r"$\frac{dN^g_{i,4}}{ds}(s)$",
        r"$\frac{d^2N^g_{i,4}}{ds^2}(s)$",
    )
    for axis, function, title, ylabel in zip(axes, FUNCTIONS, titles, ylabels):
        values = function(samples).detach().numpy()
        for i in range(7):
            axis.plot(
                samples.numpy(), values[:, i],
                color=f"C{i}", linewidth=1.8, label=rf"$i={i}$",
            )
        for knot in (0.25, 0.5, 0.75):
            axis.axvline(knot, color="0.65", linestyle="--", linewidth=0.9)
        axis.axhline(0, color="0.7", linewidth=0.7, zorder=0)
        axis.set_title(title, loc="left", fontsize=12)
        axis.set_ylabel(ylabel, fontsize=13)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].legend(loc="upper center", ncol=7, frameon=False)
    axes[-1].set_xlabel(r"$s$", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


class TestBSpline(unittest.TestCase):
    def test_against_scipy_at_grid_knots_and_neighbours(self):
        points = list(np.linspace(0, 1, 501))
        for knot in np.unique(KNOTS):
            points.append(knot)
            if knot > 0:
                points.extend([np.nextafter(knot, 0), knot - 1e-8])
            if knot < 1:
                points.extend([np.nextafter(knot, 1), knot + 1e-8])

        for dtype, tolerance in [(torch.float64, 1e-12), (torch.float32, 1e-4)]:
            samples = torch.tensor(np.unique(points), dtype=dtype)
            for order, function in enumerate(FUNCTIONS):
                with self.subTest(dtype=dtype, derivative=order):
                    expected = torch.tensor(
                        REFERENCE(samples.numpy(), nu=order), dtype=dtype
                    )
                    torch.testing.assert_close(
                        function(samples), expected, rtol=0, atol=tolerance
                    )

    def test_endpoint_interpolation_and_partition(self):
        endpoints = bspline.basis(torch.tensor([0.0, 1.0], dtype=torch.float64))
        torch.testing.assert_close(
            endpoints, torch.eye(7, dtype=torch.float64)[[0, 6]],
            rtol=0, atol=1e-13,
        )
        samples = torch.linspace(0, 1, 301, dtype=torch.float64)
        self.assertTrue(torch.all(bspline.basis(samples) >= -1e-13).item())
        for order, function in enumerate(FUNCTIONS):
            with self.subTest(derivative=order):
                expected = torch.ones_like(samples) if order == 0 else torch.zeros_like(samples)
                torch.testing.assert_close(
                    function(samples).sum(dim=-1), expected, rtol=0, atol=1e-12
                )

    def test_autograd_matches_first_and_second_derivatives(self):
        samples = torch.tensor(
            [[0.0, 0.13, 0.25, 0.5], [0.75, 0.83, 0.97, 1.0]],
            dtype=torch.float64, requires_grad=True,
        )
        values = bspline.basis(samples)
        first = torch.stack([
            torch.autograd.grad(
                values[..., i].sum(), samples,
                create_graph=True, retain_graph=True,
            )[0]
            for i in range(7)
        ], dim=-1)
        second = torch.stack([
            torch.autograd.grad(
                first[..., i].sum(), samples, retain_graph=True
            )[0]
            for i in range(7)
        ], dim=-1)
        torch.testing.assert_close(first, bspline.basis_s(samples), rtol=0, atol=1e-12)
        torch.testing.assert_close(second, bspline.basis_ss(samples), rtol=0, atol=1e-12)

        analytic_first = bspline.basis_s(samples)
        differentiated_first = torch.stack([
            torch.autograd.grad(
                analytic_first[..., i].sum(), samples, retain_graph=True
            )[0]
            for i in range(7)
        ], dim=-1)
        torch.testing.assert_close(
            differentiated_first, bspline.basis_ss(samples), rtol=0, atol=1e-12
        )

    def test_shapes_dtype_device_and_gradient_connection(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                for shape in ((), (5,), (2, 3), (2, 1, 3), (2, 0)):
                    samples = torch.full(
                        shape, 0.37, dtype=dtype, device=device, requires_grad=True
                    )
                    for function in FUNCTIONS:
                        with self.subTest(device=device, dtype=dtype, shape=shape, function=function.__name__):
                            actual = function(samples)
                            self.assertEqual(actual.shape, shape + (7,))
                            self.assertEqual(actual.dtype, dtype)
                            self.assertEqual(actual.device, samples.device)
                            self.assertTrue(actual.requires_grad)

    def test_scalar_and_nonfloating_inputs_use_float64(self):
        inputs = (0, 1, 0.25, True, torch.tensor([0, 1]), torch.tensor([False, True]))
        for value in inputs:
            for function in FUNCTIONS:
                with self.subTest(value=value, function=function.__name__):
                    actual = function(value)
                    self.assertEqual(actual.dtype, torch.float64)
                    self.assertEqual(actual.shape, torch.as_tensor(value).shape + (7,))

    def test_invalid_inputs(self):
        invalid = (
            -0.1, 1.1,
            float(np.nextafter(0.0, -1.0)), float(np.nextafter(1.0, 2.0)),
            float("nan"), float("inf"), -float("inf"),
            torch.tensor([[0.2, float("nan")]]),
            torch.tensor([0.2, -0.01]), torch.tensor([0.2, 1.01]),
        )
        for function in FUNCTIONS:
            for value in invalid:
                with self.subTest(value=value, function=function.__name__):
                    with self.assertRaises(ValueError):
                        function(value)
            with self.assertRaises(TypeError):
                function(torch.tensor([0.5 + 0j]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    args, test_args = parser.parse_known_args()
    if args.plot is not None:
        plot_basis(args.plot)
    unittest.main(argv=[sys.argv[0], *test_args])
