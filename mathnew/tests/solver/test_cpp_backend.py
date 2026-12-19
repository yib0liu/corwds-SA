"""Verify the NumPy C++ backend against SciPy, Python formulas, and test-only AD."""

import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.interpolate import BSpline
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mathnew._cpp import bspline, reparam_curve
from mathnew.src import bspline as py_bspline
from mathnew.src import reparam_curve as py_curve


class TestCppBackend(unittest.TestCase):
    def setUp(self):
        self.t1 = 3.2
        self.cg = np.array([
            [0., 0.], [1., .2], [1.4, 1.4], [2.3, 1.1],
            [3.2, 2.], [4., .9], [5., 1.3],
        ], dtype=np.float64)
        self.cd = np.array([.04, .10, .26, .51, .69, .86, .97], dtype=np.float64)
        self.t = np.array([.17, .98, 1.84, 3.03], dtype=np.float64)
        self.theta = np.concatenate((self.cg.ravel(), self.cd))

    def assert_numpy_output(self, actual, shape):
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.shape, shape)
        self.assertEqual(actual.dtype, np.dtype(np.float64))
        self.assertTrue(actual.flags.c_contiguous)
        self.assertTrue(np.isfinite(actual).all())

    def scipy_evaluate(self, theta, t):
        spatial = BSpline(py_bspline.knots(n=7, k=4), theta[:14].reshape(7, 2), 3)
        temporal = BSpline(py_bspline.knots(n=7, k=4), theta[14:], 3)
        s = temporal(t / self.t1)
        s_t = temporal.derivative()(t / self.t1) / self.t1
        return np.stack((
            spatial(s), spatial.derivative()(s) * s_t,
        ))

    def test_all_basis_derivatives_match_scipy_at_knots_and_adjacent_floats(self):
        knots = np.array([.25, .5, .75])
        s = np.concatenate((
            np.array([0., .13, .39, .62, .88, 1.]),
            np.nextafter(knots, 0), knots, np.nextafter(knots, 1),
        ))
        reference = BSpline(py_bspline.knots(n=7, k=4), np.eye(7), 3)
        for order, function in enumerate((
            bspline.basis, bspline.basis_s, bspline.basis_ss, bspline.basis_sss,
        )):
            with self.subTest(order=order):
                actual = function(s)
                self.assert_numpy_output(actual, s.shape + (7,))
                np.testing.assert_allclose(actual, reference(s, nu=order), atol=2e-11, rtol=2e-12)
                np.testing.assert_allclose(actual.sum(-1), 1 if order == 0 else 0, atol=2e-11)

    def test_basis_scalar_multidimensional_and_empty_shapes(self):
        for s in (np.asarray(.37), np.array([[0., .25], [.75, 1.]]), np.empty((0, 2))):
            for cpp, python in zip(
                (bspline.basis, bspline.basis_s, bspline.basis_ss, bspline.basis_sss),
                (py_bspline.basis, py_bspline.basis_s, py_bspline.basis_ss, py_bspline.basis_sss),
            ):
                with self.subTest(function=cpp.__name__, shape=s.shape):
                    actual = cpp(s)
                    self.assert_numpy_output(actual, s.shape + (7,))
                    np.testing.assert_allclose(actual, python(torch.from_numpy(s)).numpy(), atol=2e-11)

    def test_time_map_matches_scipy_and_exact_constant_maps(self):
        temporal = BSpline(py_bspline.knots(n=7, k=4), self.cd, 3)
        actual = reparam_curve.spatial_parameter(self.t, self.cd, self.t1)
        for order, value in enumerate(actual):
            self.assert_numpy_output(value, self.t.shape)
            np.testing.assert_allclose(
                value, temporal(self.t / self.t1, nu=order) / self.t1**order,
                atol=2e-12, rtol=2e-12,
            )
        for constant in (0., .5, 1.):
            s, s_t = reparam_curve.spatial_parameter(
                self.t, np.full(7, constant), self.t1,
            )
            np.testing.assert_array_equal(s, np.full_like(self.t, constant))
            np.testing.assert_array_equal(s_t, np.zeros_like(self.t))

    def test_curve_and_full_control_derivatives_match_python_in_four_spans(self):
        s = reparam_curve.spatial_parameter(self.t, self.cd, self.t1)[0]
        np.testing.assert_array_equal(np.floor(4 * s), np.arange(4))
        for name, tail in (("evaluate", (2,)), ("jacobian", (2, 21)),
                           ("hessian", (2, 21, 21))):
            with self.subTest(function=name):
                actual = getattr(reparam_curve, name)(self.t, self.cg, self.cd, self.t1)
                expected = getattr(py_curve, name)(
                    torch.from_numpy(self.t), torch.from_numpy(self.cg),
                    torch.from_numpy(self.cd), self.t1,
                )
                self.assertEqual(len(actual), 2)
                for value, reference in zip(actual, expected):
                    self.assert_numpy_output(value, self.t.shape + tail)
                    np.testing.assert_allclose(value, reference.numpy(), atol=2e-10, rtol=2e-11)
        for value in reparam_curve.hessian(self.t, self.cg, self.cd, self.t1, k_g=4):
            np.testing.assert_allclose(value, np.swapaxes(value, -1, -2), atol=2e-12, rtol=0)
            np.testing.assert_array_equal(value[..., :14, :14], 0)

    def test_control_derivatives_match_autograd_at_an_open_span(self):
        t = np.asarray(1.09)
        theta = torch.from_numpy(self.theta)

        def values(controls):
            return torch.stack(py_curve.evaluate(
                torch.from_numpy(t), controls[:14].reshape(7, 2), controls[14:], self.t1,
                k_g=4,
            ))

        expected_j = torch.autograd.functional.jacobian(values, theta, vectorize=True)
        actual_j = np.stack(reparam_curve.jacobian(t, self.cg, self.cd, self.t1, k_g=4))
        np.testing.assert_allclose(actual_j, expected_j.numpy(), atol=2e-10, rtol=2e-11)
        actual_h = reparam_curve.hessian(t, self.cg, self.cd, self.t1, k_g=4)
        for output in range(2):
            for axis in range(2):
                with self.subTest(output=output, axis=axis):
                    expected_h = torch.autograd.functional.hessian(
                        lambda controls: values(controls)[output, axis], theta, vectorize=True,
                    )
                    np.testing.assert_allclose(
                        actual_h[output][axis], expected_h.numpy(), atol=2e-10, rtol=2e-11,
                    )

    def test_selected_control_derivatives_match_independent_finite_differences(self):
        t = np.asarray(1.09)
        jacobian = np.stack(reparam_curve.jacobian(t, self.cg, self.cd, self.t1, k_g=4))
        hessian = np.stack(reparam_curve.hessian(t, self.cg, self.cd, self.t1, k_g=4))
        for control in (2, 5, 13, 15, 16, 18):
            offset = np.zeros(21)
            offset[control] = 1e-5
            reference = (
                self.scipy_evaluate(self.theta + offset, t.item())
                - self.scipy_evaluate(self.theta - offset, t.item())
            ) / 2e-5
            np.testing.assert_allclose(jacobian[..., control], reference, atol=1e-7, rtol=1e-7)
        for first, second in ((2, 5), (2, 16), (5, 18), (13, 18), (15, 15), (16, 18)):
            a, b = np.zeros(21), np.zeros(21)
            a[first], b[second] = 1e-4, 1e-4
            reference = (
                self.scipy_evaluate(self.theta + a + b, t.item())
                - self.scipy_evaluate(self.theta + a - b, t.item())
                - self.scipy_evaluate(self.theta - a + b, t.item())
                + self.scipy_evaluate(self.theta - a - b, t.item())
            ) / 4e-8
            np.testing.assert_allclose(
                hessian[..., first, second], reference, atol=2e-5, rtol=2e-5,
            )

    def test_curve_scalar_multidimensional_and_empty_shapes(self):
        for t in (np.asarray(.7), self.t.reshape(2, 2), np.empty((2, 0))):
            for name, tail in (("spatial_parameter", ()), ("evaluate", (2,)),
                               ("jacobian", (2, 21)), ("hessian", (2, 21, 21))):
                with self.subTest(function=name, shape=t.shape):
                    arguments = (t, self.cd, self.t1) if name == "spatial_parameter" else (
                        t, self.cg, self.cd, self.t1,
                    )
                    actual = getattr(reparam_curve, name)(*arguments)
                    self.assertEqual(len(actual), 2)
                    for value in actual:
                        self.assert_numpy_output(value, t.shape + tail)
                    if t.size:
                        scalar_arguments = (np.asarray(t.flat[0]), self.cd, self.t1) if name == "spatial_parameter" else (
                            np.asarray(t.flat[0]), self.cg, self.cd, self.t1,
                        )
                        reference = getattr(reparam_curve, name)(*scalar_arguments)
                        for value, scalar in zip(actual, reference):
                            np.testing.assert_allclose(value.reshape((-1,) + tail)[0], scalar, atol=2e-11)

    def test_terminal_stop_and_degenerate_geometry(self):
        t = np.array([3.5, 3.7, 4.])
        cd = np.array([0., .2, .6, 1., 1., 1., 1.])
        p, p_t = reparam_curve.evaluate(t, self.cg, cd, 4., k_g=4)
        np.testing.assert_allclose(p, np.broadcast_to(self.cg[-1], p.shape), atol=2e-12)
        np.testing.assert_array_equal(p_t, 0)
        for name in ("jacobian", "hessian"):
            stopped = getattr(reparam_curve, name)(t, self.cg, cd, 4.)
            reference = getattr(py_curve, name)(
                torch.from_numpy(t), torch.from_numpy(self.cg), torch.from_numpy(cd), 4.,
            )
            for value, expected in zip(stopped, reference):
                np.testing.assert_allclose(value, expected.numpy(), atol=2e-10, rtol=2e-11)
        self.assertGreater(np.max(np.abs(reparam_curve.jacobian(t, self.cg, cd, 4., k_g=4)[1][..., 14:])), .01)
        cg = np.zeros_like(self.cg)
        for value in reparam_curve.evaluate(self.t, cg, self.cd, self.t1, k_g=4):
            np.testing.assert_array_equal(value, 0)
        for value in reparam_curve.jacobian(self.t, cg, self.cd, self.t1, k_g=4):
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_array_equal(value[..., 14:], 0)
        for value in reparam_curve.hessian(self.t, cg, self.cd, self.t1, k_g=4):
            self.assertTrue(np.isfinite(value).all())
            np.testing.assert_array_equal(value[..., 14:, 14:], 0)
            self.assertGreater(np.max(np.abs(value[..., :14, 14:])), .01)

    def test_physical_time_scaling_for_values_and_control_derivatives(self):
        tau = np.array([.12, .37, .63, .89])
        for name in ("evaluate", "jacobian", "hessian"):
            unit = getattr(reparam_curve, name)(tau, self.cg, self.cd, 1.)
            stretched = getattr(reparam_curve, name)(4 * tau, self.cg, self.cd, 4.)
            for order, (value, reference) in enumerate(zip(stretched, unit)):
                np.testing.assert_allclose(value, reference / 4**order, atol=2e-11, rtol=2e-12)

    def test_external_parameter_values_use_the_time_chain_rule(self):
        t = self.t.reshape(2, 2)
        s = .1 + .8 * (t / self.t1)**2
        s_t = 1.6 * t / self.t1**2
        actual = reparam_curve.evaluate(t, self.cg, self.cd, self.t1, s_values=(s, s_t), k_g=4)
        spatial = BSpline(py_bspline.knots(n=7, k=4), self.cg, 3)
        expected = (
            spatial(s), spatial(s, nu=1) * s_t[..., None],
        )
        for value, reference in zip(actual, expected):
            np.testing.assert_allclose(value, reference, atol=2e-11, rtol=2e-12)

    def test_spatial_knot_higher_control_derivatives_use_right_branch(self):
        # Exact s=d0=.5 with nonzero s_t makes the third-derivative jump visible.
        t = np.asarray(0.)
        cd = np.array([.5, .6, .7, .8, .85, .9, .95])
        self.assertEqual(reparam_curve.spatial_parameter(t, cd, self.t1)[0].item(), .5)
        for name, discontinuous_output in (("hessian", 1),):
            center = getattr(reparam_curve, name)(t, self.cg, cd, self.t1, k_g=4)
            left = getattr(reparam_curve, name)(t, self.cg, cd - 1e-8, self.t1, k_g=4)
            right = getattr(reparam_curve, name)(t, self.cg, cd + 1e-8, self.t1, k_g=4)
            for value, reference in zip(center, right):
                np.testing.assert_allclose(value, reference, rtol=1e-5, atol=1e-4)
            np.testing.assert_allclose(center[0], left[0], rtol=1e-5, atol=1e-4)
            self.assertGreater(np.max(np.abs(center[discontinuous_output] - left[discontinuous_output])), .01)

    def test_basis_and_time_domains_raise_without_clamping(self):
        invalid_unit = (np.nextafter(0., -np.inf), np.nextafter(1., np.inf), np.nan, np.inf)
        for function in (bspline.basis, bspline.basis_s, bspline.basis_ss, bspline.basis_sss):
            for value in invalid_unit:
                with self.subTest(function=function.__name__, s=value), self.assertRaises(ValueError):
                    function(np.asarray(value))
        for name in ("spatial_parameter", "evaluate", "jacobian", "hessian"):
            function = getattr(reparam_curve, name)
            controls = (self.cd,) if name == "spatial_parameter" else (self.cg, self.cd)
            for value in (np.nextafter(0., -np.inf), np.nextafter(self.t1, np.inf), np.nan, np.inf):
                with self.subTest(function=name, t=value), self.assertRaises(ValueError):
                    function(np.asarray(value), *controls, self.t1)
            for t1 in (0., -1., np.nan, np.inf):
                with self.subTest(function=name, t1=t1), self.assertRaises(ValueError):
                    function(np.asarray(.7), *controls, t1)
            for value in invalid_unit:
                controls = (np.full(7, value),) if name == "spatial_parameter" else (self.cg, np.full(7, value))
                with self.subTest(function=name, s=value), self.assertRaises(ValueError):
                    function(np.asarray(.7), *controls, self.t1)

    def test_numpy_contract_rejects_wrong_dtype_layout_and_control_shapes(self):
        invalid_samples = (np.array([.1, .3], dtype=np.float32), np.array([0, 1]), np.linspace(0, 1, 8)[::2])
        for sample in invalid_samples:
            with self.assertRaises((TypeError, ValueError)):
                bspline.basis(sample)
            for function in (reparam_curve.evaluate, reparam_curve.jacobian, reparam_curve.hessian):
                with self.assertRaises((TypeError, ValueError)):
                    function(sample, self.cg, self.cd, self.t1)
        for cg in (self.cg.astype(np.float32), np.asfortranarray(self.cg), self.cg.ravel(), self.cg[:6]):
            for function in (reparam_curve.evaluate, reparam_curve.jacobian, reparam_curve.hessian):
                with self.assertRaises((TypeError, ValueError)):
                    function(self.t, cg, self.cd, self.t1)
        for cd in (self.cd.astype(np.float32), self.cd[::-1], self.cd[:6], self.cd.reshape(1, 7)):
            with self.assertRaises((TypeError, ValueError)):
                reparam_curve.spatial_parameter(self.t, cd, self.t1)
            with self.assertRaises((TypeError, ValueError)):
                reparam_curve.evaluate(self.t, self.cg, cd, self.t1, k_g=4)

    def test_external_parameters_validate_shape_and_domain(self):
        valid = (np.full_like(self.t, .5), np.ones_like(self.t))
        for bad in (
            (np.full_like(self.t, np.nextafter(1., np.inf)), valid[1]),
            (valid[0][:-1], valid[1]),
            (valid[0].astype(np.float32), valid[1]),
            (valid[0][::-1], valid[1]),
        ):
            with self.assertRaises((TypeError, ValueError)):
                reparam_curve.evaluate(self.t, self.cg, self.cd, self.t1, s_values=bad, k_g=4)
        with self.assertRaises(ValueError):
            reparam_curve.evaluate(
                np.full_like(self.t, self.t1 + 1), self.cg, self.cd, self.t1, s_values=valid,
                k_g=4,
            )
        for index in (1,):
            for bad in (np.nan, np.inf, -np.inf):
                values = [value.copy() for value in valid]
                values[index][0] = bad
                with self.subTest(derivative=index, value=bad), self.assertRaisesRegex(ValueError, 'finite s_t'):
                    reparam_curve.evaluate(self.t, self.cg, self.cd, self.t1, s_values=tuple(values), k_g=4)


if __name__ == "__main__":
    unittest.main()
