"""Check reparameterized curve time derivatives against autograd and an exact straight path."""

import sys
from pathlib import Path
import unittest

import torch
from scipy.integrate import quad
from scipy.interpolate import BSpline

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

    def test_default_table_matches_explicit_table(self):
        t = torch.tensor([[0.0, 0.5], [1.7, 3.0]], dtype=torch.float64)
        table = reparam_curve.arc_length_table(self.cg, num_samples=257)
        actual = reparam_curve.evaluate(t, self.cg, self.cd, self.t1, num_samples=257)
        cached = reparam_curve.evaluate(t, self.cg, self.cd, self.t1, table=table)
        for value, reference in zip(actual, cached):
            torch.testing.assert_close(value, reference)
        torch.testing.assert_close(actual[0][0, 0], self.cg[0])
        torch.testing.assert_close(actual[0][-1, -1], self.cg[-1])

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

    def test_line_lookup_and_derivatives_are_exact(self):
        t = torch.tensor([0.0, .37, 1.41, 3.0], dtype=torch.float64)
        table = reparam_curve.arc_length_table(self.line, 65)
        torch.testing.assert_close(table[1][-1], self.direction.norm())
        actual = reparam_curve.evaluate(t, self.line, self.cd, self.t1, table=table)
        curve = BSpline(
            [0, 0, 0, 0, .25, .5, .75, 1, 1, 1, 1], self.cd.numpy(), 3,
        )
        g = torch.from_numpy(curve((t/self.t1).numpy()))
        g_t = torch.from_numpy(curve.derivative()((t/self.t1).numpy())) / self.t1
        g_tt = torch.from_numpy(curve.derivative(2)((t/self.t1).numpy())) / self.t1**2
        expected = (
            self.start + g[:, None] * self.direction,
            g_t[:, None] * self.direction,
            g_tt[:, None] * self.direction,
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, atol=1e-9, rtol=1e-9)

    def test_inverse_lookup_converges_to_requested_arc_fraction(self):
        knots = [0, 0, 0, 0, .25, .5, .75, 1, 1, 1, 1]
        derivative = BSpline(knots, self.cg.numpy(), 3).derivative()
        speed = lambda s: float((derivative(s)**2).sum()**.5)
        exact_length = quad(speed, 0, 1, points=[.25, .5, .75], epsabs=1e-11)[0]
        t = torch.tensor([.17, .83, 1.61, 2.79], dtype=torch.float64)
        g = BSpline(knots, self.cd.numpy(), 3)((t/self.t1).numpy())
        previous_error = float('inf')
        for count in (17, 129, 1025):
            s, _, _ = reparam_curve.spatial_parameter(
                t, self.cg, self.cd, self.t1, num_samples=count,
            )
            error = max(
                abs(quad(speed, 0, float(value), epsabs=1e-10)[0] / exact_length - fraction)
                for value, fraction in zip(s, g)
            )
            self.assertLess(error, previous_error)
            previous_error = error
        self.assertLess(previous_error, 2e-6)

    def test_lookup_derivatives_match_autograd_with_frozen_geometry(self):
        table = reparam_curve.arc_length_table(self.cg, 65)
        changed_cg = self.cg * torch.tensor([1.2, .7])
        t = torch.tensor([[.371, .813], [1.419, 2.617]], dtype=torch.float64, requires_grad=True)
        p, p_t, p_tt = reparam_curve.evaluate(t, changed_cg, self.cd, self.t1, table=table)
        expected_t = differentiate(p, t, create_graph=True)
        expected_tt = differentiate(expected_t, t)
        torch.testing.assert_close(p_t, expected_t, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(p_tt, expected_tt, rtol=1e-10, atol=1e-10)

    def test_cache_snapshot_and_explicit_refresh(self):
        cg = self.cg.clone().requires_grad_(True)
        with torch.no_grad():
            table = reparam_curve.arc_length_table(cg, 65)
        snapshot = tuple(value.clone() for value in table)
        t = torch.tensor([.37, 1.41, 2.61], dtype=torch.float64)
        before = reparam_curve.spatial_parameter(t, cg, self.cd, self.t1, table=table)
        with torch.no_grad():
            cg[1, 1] += 3
        after = reparam_curve.spatial_parameter(t, cg, self.cd, self.t1, table=table)
        for old, new in zip(before, after):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        for value, original in zip(table, snapshot):
            self.assertFalse(value.requires_grad)
            torch.testing.assert_close(value, original, atol=0, rtol=0)
        with torch.no_grad():
            refreshed = reparam_curve.arc_length_table(cg, 65)
        self.assertGreater(abs((refreshed[1][-1] - table[1][-1]).item()), .1)
        refreshed_s = reparam_curve.spatial_parameter(t, cg, self.cd, self.t1, table=refreshed)[0]
        self.assertGreater((refreshed_s - before[0]).abs().max().item(), .01)

    def test_frozen_cache_supports_repeated_backward_and_control_gradients(self):
        cg = self.cg.clone().requires_grad_(True)
        cd = self.cd.clone().requires_grad_(True)
        with torch.no_grad():
            table = reparam_curve.arc_length_table(cg, 65)
        t = torch.tensor([.371, 1.419], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(
            lambda geometry, progress: reparam_curve.evaluate(
                t, geometry, progress, self.t1, table=table,
            ), (cg, cd), eps=1e-6, atol=1e-5, rtol=1e-4,
        ))
        for _ in range(3):
            outputs = reparam_curve.evaluate(t, cg, cd, self.t1, table=table)
            sum(value.square().sum() for value in outputs).backward()
            self.assertTrue(torch.isfinite(cg.grad).all())
            self.assertTrue(torch.isfinite(cd.grad).all())
            cg.grad = cd.grad = None

    def test_fresh_map_preserves_geometry_and_progress_gradients(self):
        cg = self.cg.clone().requires_grad_(True)
        cd = self.cd.clone().requires_grad_(True)
        table = reparam_curve.arc_length_table(cg, 65)
        self.assertTrue(table[1].requires_grad)
        t = torch.tensor([.371, 1.419], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(
            lambda geometry, progress: reparam_curve.evaluate(
                t, geometry, progress, self.t1, num_samples=65,
            ), (cg, cd), eps=1e-6, atol=1e-5, rtol=1e-4,
        ))

        def energy(geometry, progress):
            values = reparam_curve.evaluate(t, geometry, progress, self.t1, num_samples=65)
            return sum(value.square().sum() for value in values)

        self.assertTrue(torch.autograd.gradgradcheck(
            energy, (cg, cd), eps=1e-6, atol=1e-4, rtol=1e-4,
        ))

    def test_lookup_allows_stopping_at_target(self):
        cd = torch.tensor([0, 0, .25, 1, 1, 1, 1], dtype=torch.float64)
        t = torch.linspace(.75 * self.t1, self.t1, 129, dtype=torch.float64)
        p, p_t, p_tt = reparam_curve.evaluate(t, self.cg, cd, self.t1, num_samples=65)
        torch.testing.assert_close(p, self.cg[-1].expand_as(p), atol=1e-11, rtol=0)
        torch.testing.assert_close(p_t, torch.zeros_like(p_t), atol=1e-11, rtol=0)
        torch.testing.assert_close(p_tt, torch.zeros_like(p_tt), atol=1e-11, rtol=0)
        scalar = reparam_curve.evaluate(t[-1], self.cg, cd, self.t1, num_samples=65)
        for value in scalar:
            self.assertEqual(value.shape, (2,))

    def test_invalid_table_and_progress_are_rejected(self):
        with self.assertRaises(ValueError):
            reparam_curve.arc_length_table(self.cg, 1)
        with self.assertRaises(ValueError):
            reparam_curve.arc_length_table(torch.zeros_like(self.cg), 17)
        with self.assertRaises(ValueError):
            reparam_curve.evaluate(
                torch.tensor(1.0, dtype=torch.float64), self.cg,
                torch.full_like(self.cd, 1.1), self.t1,
            )

    def test_even_one_ulp_outside_progress_range_raises(self):
        zero = torch.tensor(0., dtype=torch.float64)
        one = torch.tensor(1., dtype=torch.float64)
        invalid = [torch.nextafter(zero, -one), torch.nextafter(one, one + 1),
                   torch.tensor(float('nan')), torch.tensor(float('inf'))]
        t = torch.tensor(.5, dtype=torch.float64)
        for value in invalid:
            with self.subTest(value=value.item()), self.assertRaisesRegex(ValueError, 'progress'):
                reparam_curve.evaluate(
                    t, self.cg, torch.full_like(self.cd, value.item()), self.t1, num_samples=17,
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
                        value, self.cg, self.cd, self.t1, s_values=supplied, num_samples=17,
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

    def test_invalid_supplied_table_is_rejected(self):
        t = torch.tensor(.5, dtype=torch.float64)
        cases = [([0, 1.1], [0, 1]), ([0, 1], [1, 2]),
                 ([0, 1], [0, 0]), ([0, .8, .7, 1], [0, 1, 2, 3])]
        for samples, lengths in cases:
            table = tuple(torch.tensor(values, dtype=torch.float64) for values in (samples, lengths))
            with self.subTest(table=table), self.assertRaises(ValueError):
                reparam_curve.evaluate(t, self.cg, self.cd, self.t1, table=table)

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
