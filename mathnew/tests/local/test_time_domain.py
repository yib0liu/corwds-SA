import unittest

import numpy as np
from scipy.interpolate import BSpline, PPoly

from mathnew.src.time_domain import (time_map_bounds,
    validate_time_map_continuous as validate_time_map,
    time_map_step_size_continuous as time_map_step_size)


class TestTimeDomain(unittest.TestCase):
    def test_continuous_step_cap(self):
        start = np.full((2, 7), .5)
        end = np.array([np.full(7, -.5), np.full(7, 2.)])
        original = end.copy()
        alpha = time_map_step_size(start, end, n_d=7)
        self.assertAlmostEqual(alpha, .99/3, places=14)
        for fraction in np.linspace(0., alpha, 11):
            validate_time_map((1-fraction)*start+fraction*end, n_d=7)
        np.testing.assert_array_equal(end, original)
        self.assertEqual(time_map_step_size(start, np.full_like(start, .8), n_d=7), 1.)
        self.assertEqual(time_map_step_size(np.zeros(7), -np.ones(7), n_d=7), 0.)

    def test_strict_bounds_step_cap(self):
        start, end = np.full(7, .5), np.full(7, 1.)
        alpha = time_map_step_size(start, end, n_d=7, lower=.1, upper=.9, strict=True)
        self.assertAlmostEqual(alpha, .99*.8, places=14)
        validate_time_map((1-alpha)*start+alpha*end, n_d=7, lower=.1, upper=.9, strict=True)
        with self.assertRaises(ValueError):
            time_map_step_size(np.zeros(7), end, n_d=7, lower=.1, upper=.9, strict=True)
        with self.assertRaises(ValueError):
            validate_time_map(np.full(7, .1), n_d=7, lower=.1, upper=.9, strict=True)

    def test_extrema_against_scipy(self):
        rng = np.random.default_rng(42)
        for n in range(5, 16):
            knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
            cd = rng.normal(size=(20, n))
            lower, upper, argmin, argmax = time_map_bounds(cd, n_d=n, return_parameters=True)
            plain = time_map_bounds(cd, n_d=n)
            np.testing.assert_array_equal(lower, plain[0])
            np.testing.assert_array_equal(upper, plain[1])
            for i, controls in enumerate(cd):
                spline = BSpline(knots, controls, 3)
                roots = PPoly.from_spline(spline).derivative().roots(extrapolate=False)
                roots = roots[np.isfinite(roots) & (roots >= 0) & (roots <= 1)]
                values = spline(np.r_[0., 1., roots])
                np.testing.assert_allclose([lower[i], upper[i]], [values.min(), values.max()], atol=2e-13)
                np.testing.assert_allclose(spline([argmin[i], argmax[i]]),
                                           [lower[i], upper[i]], atol=2e-13)
                self.assertTrue(0 <= argmin[i] <= 1 and 0 <= argmax[i] <= 1)

    def test_extremum_times_for_batched_and_constant_maps(self):
        controls = np.full((2, 3, 7), .3)
        lower, upper, argmin, argmax = time_map_bounds(
            controls, n_d=7, return_parameters=True)
        for result in (lower, upper, argmin, argmax):
            self.assertEqual(result.shape, (2, 3))
        np.testing.assert_array_equal(lower, .3)
        np.testing.assert_array_equal(upper, .3)
        np.testing.assert_array_equal(argmin, 0.)
        np.testing.assert_array_equal(argmax, 0.)

    def test_extremum_time_finds_unobserved_direction_violation(self):
        knots = np.r_[np.zeros(4), [.25, .5, .75], np.ones(4)]
        greville = np.array([knots[i+1:i+4].mean() for i in range(7)])
        basis = BSpline(knots, np.eye(7), 3)
        # This could be a fraction-to-boundary residual: all 65 checked
        # inequalities pass, but the direction violates one between them.
        controls = np.linalg.solve(basis(greville), (greville-.007)**2-1e-5)
        self.assertGreater((basis(np.linspace(0., 1., 65)) @ controls).min(), 0.)
        minimum, _, time, _ = time_map_bounds(controls, n_d=7, return_parameters=True)
        self.assertAlmostEqual(float(time), .007, places=13)
        self.assertAlmostEqual(float(minimum), -1e-5, places=15)
        self.assertLess(basis(float(time)) @ controls, 0.)

    def test_violation_between_65_nodes(self):
        n = 7
        knots = np.r_[np.zeros(4), [.25, .5, .75], np.ones(4)]
        greville = np.array([knots[i+1:i+4].mean() for i in range(n)])
        basis = BSpline(knots, np.eye(n), 3)
        cd = np.linalg.solve(basis(greville), greville*(greville-.01)/.99)
        cd[0], cd[-1] = 0., 1.
        sampled = basis(np.linspace(0., 1., 65)) @ cd
        self.assertGreaterEqual(sampled.min(), 0.)
        self.assertLessEqual(sampled.max(), 1.)
        self.assertLess(time_map_bounds(cd, n_d=n)[0], -2e-5)
        start = np.full(n, .5)
        alpha = time_map_step_size(start, cd, n_d=n)
        self.assertLess(alpha, 1.)
        validate_time_map((1-alpha)*start+alpha*cd, n_d=n)
        with self.assertRaises(ValueError):
            validate_time_map(cd, n_d=n)
        with self.assertRaises(ValueError):
            validate_time_map(1-cd, n_d=n)

    def test_endpoints_stops_and_degenerate_polynomials(self):
        for n in range(5, 16):
            knots = np.r_[np.zeros(4), np.arange(1, n-3)/(n-3), np.ones(4)]
            linear = np.array([knots[i+1:i+4].mean() for i in range(n)])
            stopped = linear.copy(); stopped[1] = 0.; stopped[-2] = 1.
            for cd in (np.zeros(n), np.ones(n), np.full(n, .3), linear, stopped):
                validate_time_map(cd, n_d=n)
            for invalid in (np.full(n, -.01), np.full(n, 1.01), np.full(n, np.nan)):
                with self.assertRaises(ValueError):
                    validate_time_map(invalid, n_d=n)

    def test_control_bounds_are_not_required(self):
        cd = np.array([.5, .5, -.1, .5, .5, .5, .5])
        validate_time_map(cd, n_d=7)
        self.assertLess(cd.min(), 0.)

    def test_tiny_violation_next_to_endpoint_is_not_rounded_away(self):
        cd = np.linspace(0., 1., 7)
        cd[-2] = 1.+1e-11
        with self.assertRaises(ValueError):
            validate_time_map(cd, n_d=7)
        with self.assertRaises(ValueError):
            validate_time_map(1-cd, n_d=7)


if __name__ == '__main__':
    unittest.main()
