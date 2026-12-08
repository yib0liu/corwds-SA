"""Check direct time-spline composition against SciPy, autograd, and geometry identities."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from scipy.integrate import quad
from scipy.interpolate import BSpline
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mathnew.src import reparam_curve


def parameter_values(t, t1):
    return (
        0.1 + 0.8 * (t / t1) ** 2,
        1.6 * t / t1**2,
        torch.full_like(t, 1.6 / t1**2),
    )


def differentiate(values, parameter, create_graph=False):
    return torch.stack([
        torch.autograd.grad(
            values[..., axis].sum(), parameter,
            create_graph=create_graph, retain_graph=True,
        )[0]
        for axis in range(2)
    ], dim=-1)


class TestReparamCurve(unittest.TestCase):
    def setUp(self):
        self.t1 = 3.0
        self.cg = torch.tensor([
            [0.0, 0.0], [1.0, 0.2], [1.4, 1.4], [2.3, 1.1],
            [3.2, 2.0], [4.0, 0.9], [5.0, 1.3],
        ], dtype=torch.float64)
        self.cd = torch.linspace(0, 1, 7, dtype=torch.float64)
        self.start = torch.tensor([1.0, -2.0], dtype=torch.float64)
        self.direction = torch.tensor([2.0, 3.0], dtype=torch.float64)
        # Greville control values reproduce the parameter s exactly.
        greville = torch.tensor(
            [0, 1/12, 1/4, 1/2, 3/4, 11/12, 1], dtype=torch.float64,
        )
        self.line = self.start + greville[:, None] * self.direction

    def test_curved_path_derivatives_match_autograd(self):
        t = torch.tensor(
            [[0.6, 1.1, 1.7], [2.1, 2.4, 2.9]],
            dtype=torch.float64, requires_grad=True,
        )
        s, s_t, s_tt = parameter_values(t, self.t1)
        p, p_t, p_tt = reparam_curve.evaluate(
            t, self.cg, self.cd, self.t1, s_values=(s, s_t, s_tt),
        )
        expected_t = differentiate(p, t, create_graph=True)
        expected_tt = differentiate(expected_t, t)
        torch.testing.assert_close(p_t, expected_t, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(p_tt, expected_tt, rtol=1e-11, atol=1e-11)

        # Both acceleration terms must contribute to exercise the full chain rule.
        gamma_s = differentiate(p, s, create_graph=True)
        gamma_ss = differentiate(gamma_s, s)
        self.assertGreater((gamma_ss * s_t[..., None]**2).abs().max().item(), 1e-3)
        self.assertGreater((gamma_s * s_tt[..., None]).abs().max().item(), 1e-3)

    def test_exact_line_under_nonlinear_time_parameter(self):
        t = torch.tensor([0.2, 1.3, 2.8], dtype=torch.float64)
        s, s_t, s_tt = parameter_values(t, self.t1)
        actual = reparam_curve.evaluate(
            t, self.line, self.cd, self.t1, s_values=(s, s_t, s_tt),
        )
        expected = (
            self.start + s[..., None] * self.direction,
            s_t[..., None] * self.direction,
            s_tt[..., None] * self.direction,
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=1e-11, atol=1e-11)

    def test_stationary_target_has_zero_velocity_and_acceleration(self):
        t = torch.tensor([0.0, 0.5, 2.2, 3.0], dtype=torch.float64)
        p, p_t, p_tt = reparam_curve.evaluate(
            t, self.cg, self.cd, self.t1,
            s_values=(torch.ones_like(t), torch.zeros_like(t), torch.zeros_like(t)),
        )
        torch.testing.assert_close(
            p, self.cg[-1].expand(t.shape + (2,)), rtol=1e-12, atol=1e-12,
        )
        torch.testing.assert_close(p_t, torch.zeros_like(p_t), rtol=0, atol=0)
        torch.testing.assert_close(p_tt, torch.zeros_like(p_tt), rtol=0, atol=0)

    def test_zero_velocity_does_not_imply_zero_acceleration(self):
        t = torch.tensor(1.5, dtype=torch.float64)
        p, p_t, p_tt = reparam_curve.evaluate(
            t, self.line, self.cd, self.t1,
            s_values=(
                torch.full_like(t, 0.5),
                torch.zeros_like(t),
                torch.full_like(t, 0.2),
            ),
        )
        torch.testing.assert_close(p, self.start + 0.5 * self.direction)
        torch.testing.assert_close(p_t, torch.zeros_like(p_t), rtol=0, atol=0)
        torch.testing.assert_close(p_tt, 0.2 * self.direction, rtol=1e-11, atol=1e-11)

    def test_all_outputs_retain_control_point_gradients(self):
        t = torch.tensor([0.7, 1.8], dtype=torch.float64)
        s_values = parameter_values(t, self.t1)
        self.assertTrue(torch.autograd.gradcheck(
            lambda controls: reparam_curve.evaluate(
                t, controls, self.cd, self.t1, s_values=s_values,
            ),
            (self.cg.clone().requires_grad_(True),),
            eps=1e-6, atol=1e-6, rtol=1e-5,
        ))

    def test_scalar_batch_shapes_and_endpoint_positions(self):
        for values in (0.0, 1.0, [[0.0, 1.0], [1.0, 0.0]]):
            with self.subTest(values=values):
                s = torch.tensor(values, dtype=torch.float64)
                t = self.t1 * s
                outputs = reparam_curve.evaluate(
                    t, self.cg, self.cd, self.t1,
                    s_values=(
                        s, torch.full_like(s, 1/self.t1), torch.zeros_like(s),
                    ),
                )
                for value in outputs:
                    self.assertEqual(value.shape, t.shape + (2,))
                    self.assertEqual(value.dtype, t.dtype)
                    self.assertEqual(value.device, t.device)
                torch.testing.assert_close(
                    outputs[0], self.cg[0] + s[..., None] * (self.cg[-1] - self.cg[0]),
                    rtol=1e-12, atol=1e-12,
                )

    def test_direct_map_and_curve_match_independent_scipy_splines(self):
        t = torch.linspace(0, self.t1, 129, dtype=torch.float64)
        knots = [0, 0, 0, 0, .25, .5, .75, 1, 1, 1, 1]
        temporal = BSpline(knots, self.cd.numpy(), 3)
        spatial = BSpline(knots, self.cg.numpy(), 3)
        tau = (t / self.t1).numpy()
        expected_s = (
            temporal(tau),
            temporal.derivative()(tau) / self.t1,
            temporal.derivative(2)(tau) / self.t1**2,
        )
        actual_s = reparam_curve.spatial_parameter(t, self.cd, self.t1)
        for value, reference in zip(actual_s, expected_s):
            torch.testing.assert_close(value, torch.from_numpy(reference), atol=1e-12, rtol=1e-12)
        s, s_t, s_tt = expected_s
        expected = (
            spatial(s),
            spatial.derivative()(s) * s_t[:, None],
            spatial.derivative(2)(s) * s_t[:, None]**2
            + spatial.derivative()(s) * s_tt[:, None],
        )
        actual = reparam_curve.evaluate(t, self.cg, self.cd, self.t1)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, torch.from_numpy(reference), atol=1e-10, rtol=1e-10)

    def test_parameter_map_is_independent_of_geometry_and_length_sampling(self):
        t = torch.tensor([.17, .83, 1.61, 2.79], dtype=torch.float64)
        parameter = reparam_curve.spatial_parameter(t, self.cd, self.t1)
        with patch.object(reparam_curve, 'arc_length_table', side_effect=AssertionError('unexpected sampling')):
            for geometry in (self.cg, 2 * self.cg, torch.zeros_like(self.cg)):
                actual = reparam_curve.evaluate(t, geometry, self.cd, self.t1)
                expected = reparam_curve.evaluate(
                    t, geometry, self.cd, self.t1, s_values=parameter,
                )
                for value, reference in zip(actual, expected):
                    torch.testing.assert_close(value, reference, atol=0, rtol=0)

    def test_polygon_length_converges_to_independent_quadrature(self):
        curve = BSpline(
            [0, 0, 0, 0, .25, .5, .75, 1, 1, 1, 1], self.cg.numpy(), 3,
        )
        derivative = curve.derivative()
        exact, _ = quad(
            lambda s: float((derivative(s)**2).sum()**.5),
            0, 1, points=[.25, .5, .75], epsabs=1e-11,
        )
        previous_error = float('inf')
        for count in (17, 65, 257, 1025):
            samples, lengths = reparam_curve.arc_length_table(self.cg, count)
            points = curve(samples.numpy())
            polygon_length = (((points[1:] - points[:-1])**2).sum(axis=-1)**.5).sum()
            self.assertEqual(samples.numel(), count)
            self.assertAlmostEqual(lengths[-1].item(), polygon_length, places=11)
            error = abs(lengths[-1].item() - exact)
            self.assertLess(error, previous_error)
            previous_error = error
        self.assertLess(previous_error, 1e-5)

    def test_direct_map_time_derivatives_match_autograd(self):
        t = torch.tensor([[.371, .813], [1.419, 2.617]], dtype=torch.float64, requires_grad=True)
        p, p_t, p_tt = reparam_curve.evaluate(t, self.cg, self.cd, self.t1)
        expected_t = differentiate(p, t, create_graph=True)
        expected_tt = differentiate(expected_t, t)
        torch.testing.assert_close(p_t, expected_t, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(p_tt, expected_tt, rtol=1e-10, atol=1e-10)

    def test_outputs_are_c2_across_time_and_spatial_knots(self):
        knots = [0, 0, 0, 0, .25, .5, .75, 1, 1, 1, 1]
        temporal = BSpline(knots, self.cd.numpy(), 3)
        transitions = [.25 * self.t1, .5 * self.t1, .75 * self.t1]
        transitions += [
            brentq(lambda t: temporal(t / self.t1) - s, 0, self.t1)
            for s in (.25, .5, .75)
        ]
        for transition in transitions:
            with self.subTest(t=transition):
                center = torch.tensor(transition, dtype=torch.float64)
                expected = reparam_curve.evaluate(center, self.cg, self.cd, self.t1)
                previous_error = float('inf')
                for epsilon in (1e-4, 1e-5, 1e-6, 1e-7):
                    neighbors = center + torch.tensor([-epsilon, epsilon], dtype=torch.float64)
                    actual = reparam_curve.evaluate(neighbors, self.cg, self.cd, self.t1)
                    error = max(
                        (value - reference).abs().max().item()
                        for value, reference in zip(actual, expected)
                    )
                    self.assertLess(error, previous_error / 5)
                    previous_error = error
                self.assertLess(previous_error, 1e-4)

    def test_control_gradients_and_hessians_match_finite_differences(self):
        cg = self.cg.clone().requires_grad_(True)
        cd = self.cd.clone().requires_grad_(True)
        # Evaluations avoid knots, where the third spatial derivative may jump.
        t = torch.tensor([.371, 1.419], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(
            lambda geometry, progress: reparam_curve.evaluate(
                t, geometry, progress, self.t1,
            ), (cg, cd), eps=1e-6, atol=1e-5, rtol=1e-4,
        ))

        def energy(geometry, progress):
            values = reparam_curve.evaluate(t, geometry, progress, self.t1)
            return sum(value.square().sum() for value in values)

        self.assertTrue(torch.autograd.gradgradcheck(
            energy, (cg, cd), eps=1e-6, atol=1e-4, rtol=1e-4,
        ))
        for _ in range(3):
            energy(cg, cd).backward()
            self.assertTrue(torch.isfinite(cg.grad).all())
            self.assertTrue(torch.isfinite(cd.grad).all())
            cg.grad = cd.grad = None

    def test_direct_map_allows_stopping_at_target(self):
        cd = torch.tensor([0, 0, .25, 1, 1, 1, 1], dtype=torch.float64)
        t = torch.linspace(.75 * self.t1, self.t1, 129, dtype=torch.float64)
        s, s_t, s_tt = reparam_curve.spatial_parameter(t, cd, self.t1)
        torch.testing.assert_close(s, torch.ones_like(s), atol=0, rtol=0)
        torch.testing.assert_close(s_t, torch.zeros_like(s_t), atol=0, rtol=0)
        torch.testing.assert_close(s_tt, torch.zeros_like(s_tt), atol=0, rtol=0)
        p, p_t, p_tt = reparam_curve.evaluate(t, self.cg, cd, self.t1)
        torch.testing.assert_close(p, self.cg[-1].expand_as(p), atol=1e-11, rtol=0)
        torch.testing.assert_close(p_t, torch.zeros_like(p_t), atol=0, rtol=0)
        torch.testing.assert_close(p_tt, torch.zeros_like(p_tt), atol=0, rtol=0)
        scalar = reparam_curve.evaluate(t[-1], self.cg, cd, self.t1)
        for value in scalar:
            self.assertEqual(value.shape, (2,))

    def test_terminal_stop_supports_c2_stationary_continuation(self):
        cd = torch.tensor([0, .1, .2, .4, 1, 1, 1], dtype=torch.float64)
        t = torch.tensor(self.t1, dtype=torch.float64)
        p, p_t, p_tt = reparam_curve.evaluate(t, self.cg, cd, self.t1)
        torch.testing.assert_close(p, self.cg[-1], atol=1e-11, rtol=0)
        torch.testing.assert_close(p_t, torch.zeros_like(p_t), atol=1e-11, rtol=0)
        torch.testing.assert_close(p_tt, torch.zeros_like(p_tt), atol=1e-11, rtol=0)

    def test_constant_geometry_and_zero_length_are_valid(self):
        cg = torch.zeros_like(self.cg)
        samples, lengths = reparam_curve.arc_length_table(cg, 17)
        torch.testing.assert_close(lengths, torch.zeros_like(samples), atol=0, rtol=0)
        t = torch.linspace(0, self.t1, 33, dtype=torch.float64)
        for value in reparam_curve.evaluate(t, cg, self.cd, self.t1):
            torch.testing.assert_close(value, torch.zeros_like(value), atol=0, rtol=0)
        cg[4:] = self.cg[4:]
        _, lengths = reparam_curve.arc_length_table(cg, 17)
        self.assertTrue(torch.all(lengths.diff() >= 0))
        self.assertTrue(torch.any(lengths.diff() == 0))

    def test_length_utility_preserves_geometry_gradients(self):
        cg = self.cg.clone().requires_grad_(True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda controls: reparam_curve.arc_length_table(controls, 17)[1][-1],
            (cg,), eps=1e-6, atol=1e-6, rtol=1e-5,
        ))

    def test_invalid_length_samples_and_nonfinite_geometry_are_rejected(self):
        with self.assertRaises(ValueError):
            reparam_curve.arc_length_table(self.cg, 1)
        with self.assertRaises(ValueError):
            reparam_curve.arc_length_table(torch.full_like(self.cg, float('nan')), 17)

    def test_even_one_ulp_outside_parameter_range_raises(self):
        zero = torch.tensor(0., dtype=torch.float64)
        one = torch.tensor(1., dtype=torch.float64)
        invalid = [torch.nextafter(zero, -one), torch.nextafter(one, one + 1),
                   torch.tensor(float('nan')), torch.tensor(float('inf'))]
        t = torch.tensor(.5, dtype=torch.float64)
        for value in invalid:
            with self.subTest(value=value.item()), self.assertRaisesRegex(ValueError, 's = g'):
                reparam_curve.evaluate(
                    t, self.cg, torch.full_like(self.cd, value.item()), self.t1,
                )

    def test_invalid_time_is_rejected_even_with_supplied_parameter(self):
        zero = torch.tensor(0., dtype=torch.float64)
        end = torch.tensor(self.t1, dtype=torch.float64)
        invalid = [torch.nextafter(zero, -end), torch.nextafter(end, end + 1),
                   torch.tensor(float('nan')), torch.tensor(float('inf'))]
        for value in invalid:
            for supplied in (None, (zero, zero, zero)):
                with self.subTest(t=value.item(), supplied=supplied), self.assertRaises(ValueError):
                    reparam_curve.evaluate(
                        value, self.cg, self.cd, self.t1, s_values=supplied,
                    )
        for duration in (0, -1, float('nan'), float('inf')):
            with self.subTest(t1=duration), self.assertRaises(ValueError):
                reparam_curve.evaluate(zero, self.cg, self.cd, duration)

    def test_invalid_supplied_spatial_parameter_is_rejected(self):
        zero = torch.tensor(0., dtype=torch.float64)
        one = torch.tensor(1., dtype=torch.float64)
        for s in (torch.nextafter(zero, -one), torch.nextafter(one, one + 1)):
            with self.subTest(s=s.item()), self.assertRaises(ValueError):
                reparam_curve.evaluate(
                    zero, self.cg, self.cd, self.t1, s_values=(s, zero, zero),
                )

    def test_supplied_parameter_shapes_must_match_time(self):
        t = torch.tensor([0.5, 1.0], dtype=torch.float64)
        with self.assertRaises(AssertionError):
            reparam_curve.evaluate(
                t, self.cg, self.cd, self.t1,
                s_values=(
                    torch.tensor(0.5, dtype=torch.float64),
                    torch.ones_like(t),
                    torch.zeros_like(t),
                ),
            )


if __name__ == "__main__":
    unittest.main()
