"""Regression tests for direction changes after a trust subproblem solve."""

import unittest

import numpy as np
from scipy import sparse

from mathnew.src.trust_direction import choose_step


class TrustDirectionTests(unittest.TestCase):
    def test_filter_can_destroy_newton_descent(self):
        hessian = np.array([[1.0, 0.9], [0.9, 1.0]])
        gradient = np.array([1.0, 2.0])
        proposal = -np.linalg.solve(hessian, gradient)
        self.assertLess(gradient @ proposal, 0)

        def hold_second_direction(step):
            return np.array([step[0], 0.0])

        self.assertGreater(gradient @ hold_second_direction(proposal), 0)
        result = choose_step(gradient, hessian, proposal, 20,
                             hold_second_direction)
        self.assertEqual(result["source"], "cauchy")
        self.assertGreater(result["predicted_reduction"], 0)
        self.assertEqual(result["step"][1], 0)

    def test_ccd_is_applied_to_both_candidates(self):
        gradient = np.array([-2.0, 1.0])
        hessian = sparse.diags([1.0, 8.0])
        visited = []

        def limit_first_coordinate(step):
            visited.append(step.copy())
            alpha = min(1.0, 0.05 / step[0]) if step[0] > 0 else 1.0
            return alpha * step

        result = choose_step(gradient, hessian, np.array([2.0, -0.125]),
                             3.0, limit_first_coordinate)
        self.assertEqual(len(visited), 2)
        self.assertLessEqual(result["step"][0], 0.05)
        self.assertGreater(result["predicted_reduction"], 0)
        self.assertFalse(result["boundary"])

    def test_scalar_minimum_after_direction_change(self):
        gradient = np.array([-1.0])
        result = choose_step(gradient, np.array([[4.0]]), np.array([1.0]),
                             10.0, lambda step: 2 * step)
        np.testing.assert_allclose(result["step"], [0.25])
        self.assertAlmostEqual(result["predicted_reduction"], 0.125)
        self.assertFalse(result["boundary"])

    def test_negative_curvature_can_keep_full_step(self):
        gradient = np.array([1.0])
        result = choose_step(gradient, np.array([[-2.0]]), np.array([-1.0]), 1)
        np.testing.assert_array_equal(result["step"], [-1.0])
        self.assertTrue(result["boundary"])
        self.assertAlmostEqual(result["predicted_reduction"], 2)

    def test_unusable_newton_proposal_uses_cauchy(self):
        result = choose_step(np.array([1.0]), np.eye(1), np.array([np.nan]), 1)
        self.assertEqual(result["source"], "cauchy")
        np.testing.assert_array_equal(result["step"], [-1.0])

    def test_feasible_step_is_shortened_to_trust_radius(self):
        result = choose_step(np.array([-1.0]), np.zeros((1, 1)), np.array([1.0]),
                             1.0, lambda step: 2 * step)
        self.assertEqual(result["step"][0], 1.0)
        self.assertTrue(result["boundary"])


if __name__ == "__main__":
    unittest.main()
