"""The block kernel is an exact restriction of the same coupled objective."""
import unittest

import numpy as np
from scipy import sparse

from mathnew._cpp import energy, reparam_curve
from mathnew.tests.test_pair_collision import fixture


class TestPairCollisionBlock(unittest.TestCase):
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
