"""The block kernel is an exact restriction of the same coupled objective."""
import unittest

import numpy as np
from scipy import sparse

from mathnew._cpp import energy, reparam_curve
from mathnew.tests.energy.test_pair_collision import fixture


class TestPairCollisionBlock(unittest.TestCase):
    def test_block_ccd_matches_joint_ccd_with_one_moving_agent(self):
        rng = np.random.default_rng(84)
        for ng, nd, kg in ((5, 5, 4), (7, 7, 5), (15, 7, 5)):
            start = fixture(ng, nd)
            cfg = dict(t1=3.7, samples=41, n_g=ng, n_d=nd, k_g=kg)
            times = cfg['t1']*(np.arange(cfg['samples'])/(cfg['samples']-1))
            positions = np.array([reparam_curve.evaluate(
                times, row[:2*ng].reshape(ng, 2).copy(), row[2*ng:].copy(),
                cfg['t1'], n_g=ng, n_d=nd, k_g=kg)[0] for row in start])
            for agent in range(len(start)):
                end = start.copy()
                end[agent, :2*ng] += rng.normal(0., 1., 2*ng)
                end[agent, 2*ng:] = rng.uniform(.1, .9, nd)
                other = np.delete(positions, agent, axis=0).copy()
                cap = energy.pair_collision_block_step_size(
                    start[agent, :2*ng].reshape(ng, 2).copy(), start[agent, 2*ng:].copy(),
                    end[agent, :2*ng].reshape(ng, 2).copy(), end[agent, 2*ng:].copy(),
                    other, **cfg)
                joint = energy.pair_collision_step_size(start, end, **cfg)
                np.testing.assert_allclose(cap, joint, rtol=1e-10, atol=1e-12)
                for alpha in np.linspace(0., cap, 21):
                    energy.pair_collision_energy(
                        np.ascontiguousarray(start+alpha*(end-start)), derivative_order=0, **cfg)

    def test_block_ccd_blocks_crossing_and_allows_departure(self):
        cg = np.tile([-1., 0.], (7, 1))
        cd = np.full(7, .5)
        other = np.zeros((1, 17, 2))
        cfg = dict(t1=40., samples=17, n_g=7, n_d=7, k_g=5)
        end = -cg
        cap = energy.pair_collision_block_step_size(cg, cd, end, cd, other, **cfg)
        self.assertGreater(cap, .19)
        self.assertLess(cap, .2)  # First contact at alpha=(1-.6)/2.
        cg[:, 0] = -.6-1e-12
        end = cg.copy(); end[:, 0] -= 1.
        self.assertEqual(energy.pair_collision_block_step_size(cg, cd, end, cd, other, **cfg), 1.)
        with self.assertRaisesRegex(ValueError, 'Initial conditional inter-agent gaps'):
            energy.pair_collision_block_step_size(np.zeros_like(cg), cd, end, cd, other, **cfg)
        empty = np.empty((0, 17, 2))
        self.assertEqual(energy.pair_collision_block_step_size(cg, cd, end, cd, empty, **cfg), 1.)
        invalid = cd.copy(); invalid[-1] = 1.1
        with self.assertRaises(ValueError):
            energy.pair_collision_block_step_size(cg, cd, end, invalid, empty, **cfg)
        other[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite conditional pair CCD input'):
            energy.pair_collision_block_step_size(cg, cd, end, cd, other, **cfg)

    def test_value_changes_and_derivatives_match_global_objective(self):
        for ng, nd, kg in ((5, 5, 4), (7, 7, 5), (15, 7, 5)):
            controls = fixture(ng, nd)
            controls = np.vstack((controls, controls[0]))
            controls[-1, 1:2*ng:2] += 1.45
            D = controls.shape[1]
            cfg = dict(t1=3.7, samples=19, n_g=ng, n_d=nd, k_g=kg)
            times = np.linspace(0., cfg['t1'], cfg['samples'])
            positions = np.array([reparam_curve.evaluate(
                times, c[:2*ng].reshape(ng, 2).copy(), c[2*ng:].copy(),
                cfg['t1'], n_g=ng, n_d=nd, k_g=kg)[0] for c in controls])
            for agent in range(len(controls)):
                fixed = np.delete(positions, agent, axis=0).copy()
                constant = energy.pair_collision_energy(
                    np.delete(controls, agent, axis=0).copy(), derivative_order=0, **cfg)[0]
                for shift in (0., .007):
                    changed = controls.copy()
                    changed[agent, 2:2*ng] += shift
                    changed[agent, 2*ng:] += shift
                    row = changed[agent]
                    want_e, want_g, csc = energy.pair_collision_energy(changed, **cfg)
                    want_h = sparse.csc_matrix(csc, shape=(changed.size, changed.size)).toarray()
                    block = slice(agent*D, (agent+1)*D)
                    for order in (0, 1, 2):
                        e, g, h = energy.pair_collision_block_energy(
                            row[:2*ng].reshape(ng, 2).copy(), row[2*ng:].copy(), fixed,
                            derivative_order=order, **cfg)
                        np.testing.assert_allclose(e, want_e-constant, rtol=1e-10, atol=1e-12)
                        if order >= 1:
                            np.testing.assert_allclose(g, want_g[block], rtol=2e-10, atol=1e-10)
                        else:
                            self.assertEqual(g.size, 0)
                        if order == 2:
                            np.testing.assert_allclose(h, want_h[block, block], rtol=2e-10, atol=1e-9)
                        else:
                            self.assertEqual(h.shape, (0, 0))

    def test_invalid_points_and_gaps_raise_without_clipping(self):
        row = fixture(7, 7)[0]
        cg, cd = row[:14].reshape(7, 2).copy(), row[14:].copy()
        cfg = dict(t1=40., samples=17, n_g=7, n_d=7, k_g=5)
        times = np.linspace(0., 40., 17)
        same = reparam_curve.evaluate(times, cg, cd, 40., n_g=7, n_d=7, k_g=5)[0][None].copy()
        for order in (0, 1, 2):
            with self.assertRaisesRegex(ValueError, 'Nonpositive conditional inter-agent gap'):
                energy.pair_collision_block_energy(cg, cd, same, derivative_order=order, **cfg)
        same[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite conditional pair input'):
            energy.pair_collision_block_energy(cg, cd, same, **cfg)
        with self.assertRaises(ValueError):
            energy.pair_collision_block_energy(cg, cd, np.zeros((1, 16, 2)), **cfg)

    def test_empty_other_set_has_zero_derivatives_and_checks_domain(self):
        row = fixture(7, 7)[0]
        cg, cd = row[:14].reshape(7, 2).copy(), row[14:].copy()
        cfg = dict(t1=40., samples=17, n_g=7, n_d=7, k_g=5)
        empty = np.empty((0, 17, 2))
        e, g, h = energy.pair_collision_block_energy(cg, cd, empty, **cfg)
        self.assertEqual(e, 0.)
        np.testing.assert_array_equal(g, 0.)
        np.testing.assert_array_equal(h, 0.)
        cd[-1] = 1.1
        with self.assertRaises(ValueError):
            energy.pair_collision_block_energy(cg, cd, empty, **cfg)


if __name__ == '__main__':
    unittest.main()
