"""Checks for the opt-in joint trust-region solver and its feasibility hooks."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from mathnew.src.trust_newton import solve


class TestTrustNewton(unittest.TestCase):
    def test_checkpoint_receives_copies_and_original_reference(self):
        records=[]
        def objective(x):
            return .5*x@x,x.copy(),sparse.eye(len(x),format='csc')
        def checkpoint(x,reference,accepted):
            records.append((x.copy(),reference,accepted))
            x[:]=999.  # A diagnostic cannot modify the optimization state.
        result=solve(np.array([3.,4.]),objective,[0,1],checkpoint_callback=checkpoint,
                     solver_params={'initial_radius':10.})
        self.assertEqual(result['status'],'converged')
        np.testing.assert_allclose(result['parameters'],0.,atol=1e-12)
        np.testing.assert_array_equal(records[0][0],[3.,4.])
        self.assertTrue(all(row[1]==5. for row in records))
        self.assertEqual([r[2] for r in records],list(range(result['iterations']+1)))

    def test_coupled_sparse_quadratic_and_fixed_coordinates(self):
        matrix = np.array([[1., 2., 0., 0.], [0., 1., 1., 0.],
                           [0., 0., 1., 1.], [2., 0., 1., 0.]])
        target = np.array([1., -1., .5, 2.])
        initial = np.array([.7, -2., 3., 8.])
        free = np.array([1, 2])
        hessian = sparse.csc_matrix(matrix.T @ matrix)

        def objective(x, derivative_order):
            self.assertEqual(derivative_order, 2)
            residual = matrix @ x-target
            return .5*residual @ residual, matrix.T @ residual, hessian

        observed = []
        result = solve(initial, objective, free, derivative_orders=True,
            parameter_scale=np.array([1., .3, 2., 1.]), record_iterates=True,
            iteration_callback=observed.append,
            solver_params={'initial_radius': 100., 'grad_norm_tol': 1e-9})
        fixed = initial.copy(); fixed[free] = 0.
        optimum = np.linalg.lstsq(matrix[:, free], target-matrix @ fixed, rcond=None)[0]
        self.assertEqual(result['status'], 'converged')
        np.testing.assert_allclose(result['parameters'][free], optimum, atol=1e-9)
        np.testing.assert_array_equal(result['parameters'][[0, 3]], initial[[0, 3]])
        states = result['accepted_iterates']['parameters']
        np.testing.assert_array_equal(states[:, [0, 3]], np.tile(initial[[0, 3]], (len(states), 1)))
        self.assertEqual(len(states), result['iterations']+1)
        self.assertEqual(result['iterations'], len(observed))
        self.assertEqual(result['trials'], result['iterations']+result['rejected_steps'])
        self.assertEqual(observed, result['history'][:-1])

    def test_continuation_uses_explicit_original_gradient_reference(self):
        def objective(x):
            return .5*x @ x, x.copy(), sparse.eye(len(x), format='csc')

        result = solve(np.array([.01]), objective, [0], reference_gradient_norm=100.,
            solver_params={'grad_norm_tol': 1e-6, 'rel_grad_norm_tol': 1e-3})
        self.assertEqual(result['status'], 'relative_gradient_tolerance')
        self.assertEqual(result['iterations'], 0)
        self.assertEqual(result['trials'], 0)
        self.assertEqual(result['initial_gradient_norm'], .01)
        self.assertEqual(result['reference_gradient_norm'], 100.)
        self.assertEqual(result['relative_gradient_norm'], .0001)

    def test_filter_that_destroys_newton_descent_uses_cauchy(self):
        hessian = sparse.csc_matrix([[1., 2.], [2., 5.]])
        initial = np.array([1., -1.])

        def objective(x):
            return .5*x @ (hessian @ x), hessian @ x, hessian

        def filter_direction(x, direction, scale):
            direction[1] = 0.
            return direction

        result = solve(initial, objective, [0, 1], direction_filter=filter_direction,
            solver_params={'max_iterations': 1, 'initial_radius': 100.})
        # Exact Newton proposes (-1,+1), but the filter leaves (-1,0), uphill.
        self.assertEqual(result['iterations'], 1)
        self.assertEqual(result['history'][0]['step_source'], 'cauchy')
        self.assertGreater(result['parameters'][0], initial[0])
        self.assertEqual(result['parameters'][1], initial[1])
        self.assertLess(result['value'], objective(initial)[0])

    def test_invalid_trials_rejected_before_objective_and_only_accepted_states_recorded(self):
        evaluated, invalid = [], []

        def validate(x):
            if not 0. <= x[0] <= 1.:
                invalid.append(x[0])
                raise ValueError('Parameter outside [0,1]')

        def objective(x):
            evaluated.append(x[0])
            q = np.hypot(x[0], .1)
            return q-.5*x[0], np.array([x[0]/q-.5]), sparse.csc_matrix([[.01/q**3]])

        result = solve(np.array([.8]), objective, [0], validate=validate,
                       record_iterates=True, solver_params={'grad_norm_tol': 1e-8})
        self.assertTrue(invalid)
        self.assertTrue(all(0. <= z <= 1. for z in evaluated))
        self.assertEqual(result['status'], 'converged')
        self.assertGreater(result['rejected_steps'], 0)
        states = result['accepted_iterates']['parameters'][:, 0]
        self.assertTrue(np.all((states >= 0.) & (states <= 1.)))
        values = np.hypot(states, .1)-.5*states
        self.assertTrue(np.all(np.diff(values) < 0.))
        np.testing.assert_allclose(result['parameters'], [.1/np.sqrt(3.)], atol=1e-7)

    def test_ccd_restriction_applies_to_both_candidates_without_control_clamping(self):
        checked = []

        def objective(x):
            return .5*x @ x, x.copy(), sparse.eye(len(x), format='csc')

        def ccd(x, trial):
            checked.append((x.copy(), trial.copy()))
            return .5

        result = solve(np.array([1.]), objective, [0], step_size=ccd,
            record_iterates=True, solver_params={'max_iterations': 1})
        self.assertEqual(len(checked), 2)
        np.testing.assert_allclose(result['parameters'], [.55])
        self.assertFalse(result['history'][0]['boundary'])
        self.assertEqual(result['history'][0]['trust_radius'], 1.)

    def test_feasible_model_decrease_still_requires_actual_objective_decrease(self):
        def objective(x):
            exponential = np.exp(x[0])
            return exponential-x[0], np.array([exponential-1.]), sparse.csc_matrix([[exponential]])

        result = solve(np.array([-4.]), objective, [0], record_iterates=True,
            solver_params={'initial_radius': 8., 'grad_norm_tol': 1e-8})
        self.assertEqual(result['status'], 'converged')
        rejected = [row for row in result['trial_history'] if not row['accepted']]
        self.assertTrue(any(row['reason'] == 'objective_ratio' and row['reduction_ratio'] < 0.
                            for row in rejected))
        states = result['accepted_iterates']['parameters'][:, 0]
        values = np.exp(states)-states
        self.assertTrue(np.all(np.diff(values) < 0.))
        np.testing.assert_allclose(result['parameters'], [0.], atol=1e-8)

    def test_failed_private_subproblem_still_uses_cauchy(self):
        def objective(x):
            return .5*x @ x, x.copy(), sparse.eye(len(x), format='csc')

        with patch('scipy.optimize._trlib.get_trlib_quadratic_subproblem', side_effect=RuntimeError('failure')):
            result = solve(np.array([1.]), objective, [0],
                solver_params={'dense_fallback_limit': 0, 'max_iterations': 1})
        self.assertEqual(result['status'], 'converged')
        self.assertEqual(result['history'][0]['model_fallbacks'], 1)
        np.testing.assert_array_equal(result['parameters'], [0.])

    def test_filter_cannot_change_fixed_controls(self):
        def objective(x):
            return .5*x @ x, x.copy(), sparse.eye(len(x), format='csc')

        def invalid_filter(x, direction, scale):
            direction[1] = 1.
            return direction

        with self.assertRaisesRegex(ValueError, 'fixed coordinate'):
            solve(np.array([1., 2.]), objective, [0], direction_filter=invalid_filter)


if __name__ == '__main__':
    unittest.main()
