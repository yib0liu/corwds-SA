"""Check explicit control derivatives using independent numerical and AD oracles.

The implementation uses formulas; autograd appears here only as a test oracle.
The control order is (P0_x, P0_y, ..., P6_x, P6_y, d0, ..., d6).
"""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import BSpline
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mathnew.src import bspline, reparam_curve


class TestControlDerivatives(unittest.TestCase):
    def setUp(self):
        self.t1 = 3.2
        self.cg = torch.tensor([
            [0.0, 0.0], [1.0, 0.2], [1.4, 1.4], [2.3, 1.1],
            [3.2, 2.0], [4.0, 0.9], [5.0, 1.3],
        ], dtype=torch.float64)
        self.cd = torch.tensor(
            [.04, .10, .26, .51, .69, .86, .97], dtype=torch.float64,
        )
        self.theta = torch.cat((self.cg.flatten(), self.cd))
        self.t = torch.tensor([.17, .98, 1.84, 3.03], dtype=torch.float64)

    def evaluate_controls(self, theta, t):
        return reparam_curve.evaluate(t, theta[:14].reshape(7, 2), theta[14:], self.t1, k_g=4)

    def scipy_evaluate(self, theta, t):
        spatial = BSpline(bspline.knots(n=7, k=4), theta[:14].reshape(7, 2), 3)
        temporal = BSpline(bspline.knots(n=7, k=4), theta[14:], 3)
        s = temporal(t / self.t1)
        s_t = temporal.derivative()(t / self.t1) / self.t1
        return np.stack((
            spatial(s),
            spatial.derivative()(s) * s_t,
        ))

    def test_third_basis_derivative_matches_scipy_including_knot_sides(self):
        knots = torch.tensor([.25, .5, .75], dtype=torch.float64)
        s = torch.cat((
            torch.tensor([0, .13, .39, .62, .88, 1], dtype=torch.float64),
            torch.nextafter(knots, torch.zeros_like(knots)), knots,
            torch.nextafter(knots, torch.ones_like(knots)),
        ))
        reference = BSpline(bspline.knots(n=7, k=4), np.eye(7), 3).derivative(3)(s.numpy())
        actual = bspline.basis_sss(s)
        torch.testing.assert_close(actual, torch.from_numpy(reference), rtol=0, atol=0)
        torch.testing.assert_close(actual.sum(-1), torch.zeros_like(s), rtol=0, atol=0)

    def test_jacobians_match_autograd_for_all_controls_and_spans(self):
        s = reparam_curve.spatial_parameter(self.t, self.cd, self.t1)[0]
        self.assertEqual(torch.floor(s * 4).tolist(), [0, 1, 2, 3])
        actual = reparam_curve.jacobian(self.t, self.cg, self.cd, self.t1, k_g=4)
        expected = torch.autograd.functional.jacobian(
            lambda theta: self.evaluate_controls(theta, self.t), self.theta,
            vectorize=True,
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=2e-11, atol=2e-11)

    def test_hessians_match_autograd_for_all_controls_and_spans(self):
        actual = reparam_curve.hessian(self.t, self.cg, self.cd, self.t1, k_g=4)
        for sample, t in enumerate(self.t):
            for output in range(2):
                for axis in range(2):
                    with self.subTest(sample=sample, output=output, axis=axis):
                        reference = torch.autograd.functional.hessian(
                            lambda theta: self.evaluate_controls(theta, t)[output][axis],
                            self.theta, vectorize=True,
                        )
                        torch.testing.assert_close(
                            actual[output][sample, axis], reference,
                            rtol=2e-11, atol=2e-11,
                        )

    def test_jacobians_match_independent_scipy_finite_differences(self):
        t = torch.tensor(1.09, dtype=torch.float64)
        theta = self.theta.numpy()
        actual = torch.stack(reparam_curve.jacobian(t, self.cg, self.cd, self.t1, k_g=4))
        step = 1e-5
        for control in (2, 5, 6, 9, 13, 15, 16, 18):
            with self.subTest(control=control):
                offset = np.zeros(21)
                offset[control] = step
                reference = (
                    self.scipy_evaluate(theta + offset, t.item())
                    - self.scipy_evaluate(theta - offset, t.item())
                ) / (2 * step)
                torch.testing.assert_close(
                    actual[..., control], torch.from_numpy(reference),
                    rtol=1e-7, atol=1e-7,
                )

    def test_energy_chain_rule_includes_trajectory_hessians(self):
        weights = self.t.new_tensor([.1, .2, .3, .4])
        coupling = self.t.new_tensor([.1, -.2, .3, -.4])
        metric = torch.eye(4, dtype=self.t.dtype) + torch.outer(coupling, coupling)

        def energy(theta):
            z = torch.cat(self.evaluate_controls(theta, self.t), dim=-1)
            density = .5 * torch.einsum('qa,ab,qb->q', z, metric, z) + .01 * z.pow(4).sum(-1)
            return weights @ density

        z = torch.cat(self.evaluate_controls(self.theta, self.t), dim=-1)
        J = torch.cat(reparam_curve.jacobian(self.t, self.cg, self.cd, self.t1, k_g=4), dim=-2)
        H = torch.cat(reparam_curve.hessian(self.t, self.cg, self.cd, self.t1, k_g=4), dim=-3)
        e_z = z @ metric + .04 * z.pow(3)
        e_zz = metric + torch.diag_embed(.12 * z.square())
        gradient = torch.einsum('q,qai,qa->i', weights, J, e_z)
        curvature = torch.einsum('q,qa,qaij->ij', weights, e_z, H)
        hessian = torch.einsum('q,qai,qab,qbj->ij', weights, J, e_zz, J) + curvature
        torch.testing.assert_close(
            gradient, torch.autograd.functional.jacobian(energy, self.theta),
            rtol=2e-10, atol=2e-8,
        )
        torch.testing.assert_close(
            hessian, torch.autograd.functional.hessian(energy, self.theta, vectorize=True),
            rtol=2e-10, atol=2e-8,
        )
        # Omitting the trajectory-curvature term must fail for this fixture.
        self.assertGreater(curvature.abs().max().item(), 1.)

    def test_hessians_match_independent_scipy_second_differences(self):
        t = torch.tensor(1.09, dtype=torch.float64)
        theta = self.theta.numpy()
        actual = torch.stack(reparam_curve.hessian(t, self.cg, self.cd, self.t1, k_g=4))
        center = self.scipy_evaluate(theta, t.item())
        step = 1e-4
        # Include spatial-spatial, both spatial coordinates, mixed, and d-d blocks.
        for first, second in ((2, 5), (6, 6), (2, 16), (5, 18), (9, 15),
                              (13, 18), (15, 15), (16, 18)):
            with self.subTest(first=first, second=second):
                a, b = np.zeros(21), np.zeros(21)
                a[first], b[second] = step, step
                if first == second:
                    reference = (
                        self.scipy_evaluate(theta + a, t.item()) - 2 * center
                        + self.scipy_evaluate(theta - a, t.item())
                    ) / step**2
                else:
                    reference = (
                        self.scipy_evaluate(theta + a + b, t.item())
                        - self.scipy_evaluate(theta + a - b, t.item())
                        - self.scipy_evaluate(theta - a + b, t.item())
                        + self.scipy_evaluate(theta - a - b, t.item())
                    ) / (4 * step**2)
                torch.testing.assert_close(
                    actual[..., first, second], torch.from_numpy(reference),
                    rtol=2e-5, atol=2e-5,
                )

    def test_full_hessians_are_symmetric_and_spatial_blocks_are_zero(self):
        for value in reparam_curve.hessian(self.t, self.cg, self.cd, self.t1, k_g=4):
            torch.testing.assert_close(value, value.transpose(-1, -2), rtol=0, atol=1e-12)
            torch.testing.assert_close(
                value[..., :14, :14], torch.zeros_like(value[..., :14, :14]),
                rtol=0, atol=0,
            )
            self.assertGreater(value[..., :14, 14:].abs().max().item(), .01)
            self.assertGreater(value[..., 14:, 14:].abs().max().item(), .01)

    def test_scalar_and_multidimensional_batch_shapes(self):
        for t in (self.t[0], self.t, self.t.reshape(2, 2)):
            with self.subTest(shape=t.shape):
                for function, tail in ((reparam_curve.jacobian, (2, 21)),
                                       (reparam_curve.hessian, (2, 21, 21))):
                    batch = function(t, self.cg, self.cd, self.t1)
                    single = [function(sample, self.cg, self.cd, self.t1)
                              for sample in t.reshape(-1)]
                    for output, value in enumerate(batch):
                        self.assertEqual(value.shape, t.shape + tail)
                        self.assertEqual(value.dtype, t.dtype)
                        self.assertEqual(value.device, t.device)
                        reference = torch.stack([result[output] for result in single])
                        torch.testing.assert_close(value.reshape(-1, *tail), reference)

    def test_derivatives_run_without_autograd_or_gradient_enabled_inputs(self):
        with torch.no_grad(), patch(
            'torch.autograd.grad', side_effect=AssertionError('autograd called'),
        ), patch(
            'torch.autograd.functional.jacobian', side_effect=AssertionError('AD Jacobian called'),
        ), patch(
            'torch.autograd.functional.hessian', side_effect=AssertionError('AD Hessian called'),
        ):
            for function in (reparam_curve.jacobian, reparam_curve.hessian):
                for value in function(self.t, self.cg, self.cd, self.t1):
                    self.assertTrue(torch.isfinite(value).all())
                    self.assertFalse(value.requires_grad)

    def test_stopped_target_keeps_finite_control_sensitivities(self):
        cd = torch.tensor([0, .2, .6, 1, 1, 1, 1], dtype=torch.float64)
        t = torch.tensor(.9 * self.t1, dtype=torch.float64)
        p, p_t = reparam_curve.evaluate(t, self.cg, cd, self.t1, k_g=4)
        torch.testing.assert_close(p, self.cg[-1])
        torch.testing.assert_close(p_t, torch.zeros(2, dtype=t.dtype), rtol=0, atol=0)
        actual = reparam_curve.jacobian(t, self.cg, cd, self.t1, k_g=4)
        expected = torch.autograd.functional.jacobian(
            lambda theta: self.evaluate_controls(theta, t),
            torch.cat((self.cg.flatten(), cd)), vectorize=True,
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, atol=1e-10, rtol=1e-10)
        for value in reparam_curve.hessian(t, self.cg, cd, self.t1, k_g=4):
            self.assertTrue(torch.isfinite(value).all())
        # A stopped path can start moving when its temporal controls change.
        self.assertGreater(actual[1][..., 14:].abs().max().item(), .01)

    def test_degenerate_geometry_does_not_divide_by_spatial_speed(self):
        cg = torch.zeros_like(self.cg)
        for value in reparam_curve.jacobian(self.t, cg, self.cd, self.t1, k_g=4):
            self.assertTrue(torch.isfinite(value).all())
            torch.testing.assert_close(value[..., 14:], torch.zeros_like(value[..., 14:]), rtol=0, atol=0)
        for value in reparam_curve.hessian(self.t, cg, self.cd, self.t1, k_g=4):
            self.assertTrue(torch.isfinite(value).all())
            torch.testing.assert_close(
                value[..., 14:, 14:], torch.zeros_like(value[..., 14:, 14:]),
                rtol=0, atol=0,
            )

    def test_spatial_knots_use_right_branch_without_claiming_higher_smoothness(self):
        # At t=0, s=d0 exactly; nonzero d1-d0 keeps the spatial jump visible.
        cd = torch.tensor([.5, .6, .7, .8, .85, .9, .95], dtype=torch.float64)
        t = torch.tensor(0., dtype=torch.float64)
        self.assertEqual(reparam_curve.spatial_parameter(t, cd, self.t1)[0].item(), .5)
        for function, discontinuous_output in ((reparam_curve.hessian, 1),):
            center = function(t, self.cg, cd, self.t1, k_g=4)
            left = function(t, self.cg, cd - 1e-8, self.t1, k_g=4)
            right = function(t, self.cg, cd + 1e-8, self.t1, k_g=4)
            for value, reference in zip(center, right):
                torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-4)
            # Position has continuous second control derivatives at this knot.
            torch.testing.assert_close(center[0], left[0], rtol=1e-5, atol=1e-4)
            self.assertGreater(
                (center[discontinuous_output] - left[discontinuous_output]).abs().max().item(),
                .01,
            )

    def test_invalid_time_and_mapped_parameter_raise_without_clipping(self):
        t = torch.tensor(.7, dtype=torch.float64)
        above_one = torch.nextafter(torch.tensor(1., dtype=t.dtype), torch.tensor(float('inf')))
        below_zero = torch.nextafter(torch.tensor(0., dtype=t.dtype), torch.tensor(float('-inf')))
        for function in (reparam_curve.jacobian, reparam_curve.hessian):
            for t1 in (0., -1., float('nan'), float('inf')):
                with self.subTest(function=function.__name__, t1=t1), self.assertRaises(ValueError):
                    function(t, self.cg, self.cd, t1)
            for invalid_t in (-1e-10, self.t1 + 1e-10, float('nan'), float('inf')):
                with self.subTest(function=function.__name__, t=invalid_t), self.assertRaises(ValueError):
                    function(t.new_tensor(invalid_t), self.cg, self.cd, self.t1)
            for invalid_s in (below_zero, above_one, float('nan'), float('inf')):
                with self.subTest(function=function.__name__, s=invalid_s), self.assertRaises(ValueError):
                    function(t, self.cg, torch.full_like(self.cd, invalid_s), self.t1)


if __name__ == '__main__':
    unittest.main()
