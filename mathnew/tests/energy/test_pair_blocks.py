import unittest

import numpy as np
from scipy import sparse

from mathnew._cpp import energy
from mathnew.src.pair_blocks import PairBlocks
from mathnew.tests.energy.test_pair_collision import fixture


class TestPairBlocks(unittest.TestCase):
    def test_exact_subset_energy_and_control_derivatives(self):
        for ng, nd, kg in ((5, 5, 4), (7, 7, 5), (15, 7, 5)):
            controls = fixture(ng, nd)
            D = controls.shape[1]
            cfg = dict(t1=3.7, samples=19, n_g=ng, n_d=nd, k_g=kg)
            blocks = PairBlocks(controls, **cfg)
            for agents in ([0], [0, 1], [2, 1], [0, 1, 2]):
                select = np.concatenate([np.arange(a*D, (a+1)*D) for a in agents])
                for shift in (0., .002):
                    trial = controls.copy()
                    trial[agents, 2:2*ng] += shift
                    trial[agents, 2*ng:] += shift
                    e, g, csc = energy.pair_collision_energy(trial, **cfg)
                    H = sparse.csc_matrix(csc, shape=(trial.size, trial.size)).toarray()
                    fixed = np.delete(trial, agents, axis=0).copy()
                    constant = energy.pair_collision_energy(fixed, derivative_order=0, **cfg)[0]
                    for order in (0, 1, 2):
                        value, gradient, hessian = blocks.evaluate(agents, trial[agents], order)
                        np.testing.assert_allclose(value, e-constant, rtol=1e-10, atol=1e-11)
                        if order:
                            np.testing.assert_allclose(gradient, g[select], rtol=1e-10, atol=1e-10)
                        else:
                            self.assertIsNone(gradient)
                        if order == 2:
                            np.testing.assert_allclose(hessian, H[np.ix_(select, select)],
                                                       rtol=1e-10, atol=1e-10)
                        else:
                            self.assertIsNone(hessian)

    def test_subset_ccd_and_cache_refresh(self):
        rng = np.random.default_rng(45)
        for ng, nd, kg in ((5, 5, 4), (7, 7, 5), (15, 7, 5)):
            controls = fixture(ng, nd)
            cfg = dict(t1=3.7, samples=19, n_g=ng, n_d=nd, k_g=kg)
            blocks = PairBlocks(controls, **cfg)
            for agents in ([0], [0, 1], [2, 1], [0, 1, 2]):
                trial = controls.copy()
                trial[agents, :2*ng] += rng.normal(0., 1., (len(agents), 2*ng))
                trial[agents, 2*ng:] = rng.uniform(.1, .9, (len(agents), nd))
                alpha = blocks.step_size(agents, controls[agents], trial[agents])
                full = energy.pair_collision_step_size(controls, trial, **cfg)
                np.testing.assert_allclose(alpha, full, rtol=1e-10, atol=1e-12)
                for fraction in np.linspace(0., alpha, 15):
                    energy.pair_collision_energy(np.ascontiguousarray(
                        controls+fraction*(trial-controls)), derivative_order=0, **cfg)
                accepted = controls+alpha*(trial-controls)
                blocks.update(agents, accepted[agents])
                fresh = PairBlocks(accepted, **cfg)
                np.testing.assert_array_equal(blocks.positions, fresh.positions)
                # The next evaluation uses updated fixed-agent positions.
                for actual, expected in zip(blocks.evaluate([0], accepted[[0]]),
                                            fresh.evaluate([0], accepted[[0]])):
                    np.testing.assert_array_equal(actual, expected)
                controls = accepted

    def test_invalid_update_leaves_cache_unchanged(self):
        controls = fixture(7, 7)
        blocks = PairBlocks(controls, t1=40., samples=17, n_g=7, n_d=7)
        before = blocks.positions.copy()
        trial = controls[:2].copy()
        trial[0, :14] += .001
        trial[1, -1] = 1.1
        with self.assertRaises(ValueError):
            blocks.update([0, 1], trial)
        np.testing.assert_array_equal(blocks.positions, before)
        for agents in ([0, 0], [-1], [3], [0.5]):
            with self.assertRaises(ValueError):
                blocks.evaluate(agents, controls[:len(agents)])
        with self.assertRaises(ValueError):
            blocks.evaluate([0], controls[[0]], 3)


if __name__ == '__main__':
    unittest.main()
