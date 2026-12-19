import unittest
from unittest.mock import patch

import numpy as np

from mathnew.src.spacetime_init import (SpaceTimeGrid, moving_distance, fit_plan, motion,
                                      audit_fit, fit_reserved_timing)


class TestSpaceTimeInitialization(unittest.TestCase):
    @staticmethod
    def grid(occupancy=None, **kwargs):
        if occupancy is None:
            occupancy = np.zeros((5, 5), dtype=int)
        return SpaceTimeGrid(occupancy, lambda p: np.full(len(p), 10.), t1=12.,
                             vmax=1., pair_distance=.6, pair_margin=.05, **kwargs)

    def test_linear_crossings_and_stationary_segments(self):
        self.assertAlmostEqual(float(moving_distance([0., 0.], [1., 0.],
                                                     [1., 0.], [0., 0.])), 0.)
        self.assertAlmostEqual(float(moving_distance([0., 0.], [1., 1.],
                                                     [1., 0.], [0., 1.])), 0.)
        self.assertAlmostEqual(float(moving_distance([0., 0.], [0., 0.],
                                                     [0., 1.], [0., 1.])), 1.)
        self.assertAlmostEqual(float(moving_distance([0., 0.], [1., 0.],
                                                     [3., 0.], [4., 0.])), 3.)

    def test_crossing_agents_use_time_and_hold_goals(self):
        grid = self.grid()
        first = grid.search(10, 14)  # horizontal through the centre
        reserved = np.column_stack([np.interp(grid.reservation_times, np.arange(13.),
                                              first.positions[:, a]) for a in (0, 1)])
        grid.reserve(reserved)
        second = grid.search(2, 22)  # vertical through the centre
        a = first.positions; b = second.positions
        self.assertGreater(moving_distance(a[:-1], a[1:], b[:-1], b[1:]).min(), .65)
        np.testing.assert_array_equal(b[second.arrival_layer:],
                                      np.tile(grid.points[22], (13-second.arrival_layer, 1)))
        self.assertTrue(np.any(np.linalg.norm(np.diff(b, axis=0), axis=1) == 0))

    def test_single_lane_swap_fails_instead_of_tunnelling(self):
        grid = self.grid(np.zeros((1, 5), dtype=int))
        first = grid.search(0, 4)
        grid.reserve(np.column_stack([np.interp(grid.reservation_times, np.arange(13.),
                                                first.positions[:, a]) for a in (0, 1)]))
        with self.assertRaises(RuntimeError):
            grid.search(4, 0)

    def test_sdf_filters_grid_and_intermediate_edge(self):
        # Endpoints are free, but the centre of their connecting edge is blocked.
        sdf = lambda p: np.linalg.norm(p-[1., .5], axis=-1)-.2
        grid = SpaceTimeGrid(np.zeros((1, 2)), sdf, t1=2., dt=1., vmax=1.,
                             radius=.01, wall_margin=.01)
        self.assertTrue(grid.free.all())
        with self.assertRaises(RuntimeError):
            grid.search(0, 1)

    def test_fitted_controls_domain_and_audit_detects_pair_collision(self):
        grid = self.grid()
        plan = grid.search(10, 14)
        cg, cd = fit_plan(plan, t1=12.)
        self.assertTrue(np.all(cd > 0) and np.all(cd < 1))
        self.assertGreaterEqual(np.diff(cd).min(), -1e-12)
        times = grid.reservation_times
        p, _ = motion(cg, cd, times, 12.)
        np.testing.assert_allclose(p[0], grid.points[10], atol=1e-10)
        check = audit_fit(cg, cd, t1=12., times=times,
                          sdf=lambda p: np.full(len(p), 10.), previous=[p])
        self.assertFalse(check['legal'])
        self.assertEqual(check['pair_min_distance'], 0.)

    def test_reserved_timing_derivatives(self):
        grid = self.grid()
        cg, cd = fit_plan(grid.search(10, 14), t1=12.)
        times = grid.reservation_times
        p, _ = motion(cg, cd, times, 12.)
        class Verified(Exception):
            pass
        def verify(fun, initial, **kwargs):
            x = np.linspace(.1, .9, 6)
            direction = np.random.default_rng(12).normal(size=6)
            h = 1e-6
            np.testing.assert_allclose((fun(x+h*direction)[0]-fun(x-h*direction)[0])/(2*h),
                                       fun(x)[1]@direction, rtol=1e-6)
            for constraint in kwargs['constraints']:
                finite = (constraint['fun'](x+h*direction)-constraint['fun'](x-h*direction))/(2*h)
                np.testing.assert_allclose(finite, constraint['jac'](x)@direction,
                                           rtol=1e-5, atol=1e-6)
            raise Verified
        with patch('mathnew.src.spacetime_init.minimize', verify):
            with self.assertRaises(Verified):
                fit_reserved_timing(cg, cd, [p+[.2, .4]], times, t1=12.)

    def test_fifteen_temporal_controls(self):
        grid = self.grid()
        plan = grid.search(10, 14)
        cg, cd = fit_plan(plan, t1=12., n_d=15)
        self.assertEqual(cg.shape, (15, 2))
        self.assertEqual(cd.shape, (15,))
        self.assertTrue(np.all(cd > 0) and np.all(cd < 1))
        p, v = motion(cg, cd, grid.reservation_times, 12.)
        self.assertTrue(np.isfinite(p).all() and np.isfinite(v).all())
        np.testing.assert_allclose(p[0], grid.points[10], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
