"""Optimization checks against a known optimum and the standalone energies."""

import unittest
from pathlib import Path

import yaml
from scipy.interpolate import BSpline

import numpy as np

from mathnew._cpp import energy
from mathnew.src.newton import assemble_energy, optimize, optimize_joint


class TestNewton(unittest.TestCase):
    def test_optional_iterate_recording_preserves_solve_and_excludes_invalid_trials(self):
        initial = np.array([.8, 7.])
        free = np.array([0])

        def run(record):
            evaluated, rejected = [], []
            observed = []

            def validate(x):
                if not 0. <= x[0] <= 1.:
                    rejected.append(x[0])
                    raise ValueError('Parameter outside [0,1]')

            def objective(x, derivative_order):
                evaluated.append((x.copy(), derivative_order))
                q = np.hypot(x[0], .1)
                value = q-.5*x[0]
                if derivative_order == 0:
                    return value, None, None
                gradient = np.array([x[0]/q-.5, 0.])
                if derivative_order == 1:
                    return value, gradient, None
                return assemble_energy([(free,
                    (value, gradient[free], np.array([[.01/q**3]])))], 2)

            result = optimize_joint(initial, objective, free, validate=validate,
                derivative_orders=True, record_iterates=record,
                iteration_callback=observed.append if record else None,
                solver_params={'newton_decrement_tol': 0.})
            if record:
                self.assertEqual(observed, [entry for entry in result['history'] if 'iteration' in entry])
            return result, evaluated, rejected

        plain, plain_evaluations, plain_rejected = run(False)
        recorded, recorded_evaluations, recorded_rejected = run(True)
        self.assertNotIn('accepted_iterates', plain)
        for key in ('status', 'iterations', 'evaluations', 'rejected_steps',
                    'derivative_order_evaluations', 'value', 'termination_reason'):
            self.assertEqual(recorded[key], plain[key])
        np.testing.assert_array_equal(recorded['parameters'], plain['parameters'])
        np.testing.assert_array_equal(recorded_rejected, plain_rejected)
        self.assertTrue(recorded_rejected)
        self.assertEqual(len(recorded_evaluations), len(plain_evaluations))
        for (a, a_order), (b, b_order) in zip(recorded_evaluations, plain_evaluations):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a_order, b_order)

        snapshots = recorded['accepted_iterates']
        controls = snapshots['parameters']
        self.assertGreater(len(controls), 2)
        np.testing.assert_array_equal(controls[0], initial)
        np.testing.assert_array_equal(controls[-1], recorded['parameters'])
        np.testing.assert_array_equal(controls[:, 1], np.full(len(controls), initial[1]))
        self.assertTrue(np.all((controls[:, 0] >= 0.) & (controls[:, 0] <= 1.)))
        self.assertEqual(snapshots['kind'][0], 'initial')
        self.assertEqual(snapshots['kind'][-1], 'final')
        self.assertTrue(np.all(snapshots['kind'][1:-1] == 'post_step'))
        self.assertTrue(np.all(snapshots['solver_status'][1:-1] != -1))
        np.testing.assert_array_equal(snapshots['iteration'][1:-1],
            [row['iteration'] for row in recorded['history'] if 'iteration' in row])
        values = np.hypot(controls[:, 0], .1)-.5*controls[:, 0]
        self.assertTrue(np.all(np.diff(values) <= 1e-14))

    def test_domain_hook_runs_before_energy_and_reports_blocked_step(self):
        evaluated = []
        def validate(x):
            if x[0] > 0:
                raise ValueError(f'Expected x <= 0, got {x[0]}')
        def objective(x):
            evaluated.append(x[0])
            return assemble_energy([(np.array([0]),
                (.5*(x[0]-1)**2, np.array([x[0]-1]), np.ones((1, 1))))], 1)
        result = optimize_joint(np.array([0.]), objective, np.array([0]), validate=validate,
                                record_iterates=True,
                                solver_params={'newton_decrement_tol': 0., 'rel_grad_norm_tol': 0.})
        self.assertEqual(result['status'], 'line_search_failed')
        self.assertGreater(result['rejected_steps'], 0)
        np.testing.assert_array_equal(result['parameters'], [0.])
        snapshots = result['accepted_iterates']
        self.assertTrue(np.all(snapshots['parameters'] == 0.))
        self.assertEqual(snapshots['kind'][-1], 'final')
        self.assertEqual(snapshots['solver_status'][-1], 11)
        self.assertTrue(all(x <= 0 for x in evaluated))
        with self.assertRaises(ValueError):
            optimize_joint(np.array([1.]), objective, np.array([0]), validate=validate)

    def test_relative_gradient_stop_is_not_reported_as_stagnation(self):
        def objective(x):
            return assemble_energy([(np.array([0]),
                (x[0]**4, np.array([4*x[0]**3]), np.array([[12*x[0]**2]])))], 1)

        result = optimize_joint(np.array([10.]), objective, np.array([0]),
                                solver_params={'grad_norm_tol': 1e-12,
                                               'rel_grad_norm_tol': .5,
                                               'newton_decrement_tol': 0.})
        self.assertEqual(result['solver_info']['status'], 6)
        self.assertEqual(result['status'], 'relative_gradient_tolerance')
        self.assertEqual(result['termination_reason'], 'relative_gradient_tolerance')
        self.assertGreater(result['history'][-1]['gradient_norm'], 1e-12)
        self.assertLess(result['relative_gradient_norm'], .5)
        self.assertEqual(result['initial_gradient_norm'], 4000.)

    def test_global_scatter_coupling_and_sparse_newton(self):
        # Rows couple nonadjacent global variables and add duplicate Hessian
        # entries, as multi-agent pair terms do. Two variables remain fixed.
        matrix = np.array([[0., 1., 0., 0., 0.], [0., 0., 0., 1., 0.],
                           [0., 1., -1., 0., 0.], [0., 0., 1., -1., 0.],
                           [1., 0., -1., 0., 0.]])
        rhs = np.array([2., -1., .2, .4, .1])
        initial = np.array([.7, -3., 4., 5., 8.])
        free = np.array([1, 2, 3])

        def objective(x):
            terms = []
            for row, target in zip(matrix, rhs):
                indices = np.flatnonzero(row)
                local = row[indices]
                residual = row@x-target
                terms.append((indices, (.5*residual**2, local*residual, np.outer(local, local))))
            return assemble_energy(terms, 5)

        value, g, h = objective(initial)
        np.testing.assert_allclose(value, .5*np.sum((matrix@initial-rhs)**2))
        np.testing.assert_allclose(g, matrix.T@(matrix@initial-rhs))
        np.testing.assert_allclose(h.toarray(), matrix.T@matrix)
        self.assertNotEqual(h[1, 2], 0.)
        self.assertNotEqual(h[2, 3], 0.)
        # Compare the first global sparse direction with a full dense solve.
        one = optimize_joint(initial, objective, free, solver_params={'max_iterations': 1})
        dense_h = (matrix.T@matrix)[np.ix_(free, free)]
        direction = np.linalg.solve(dense_h, -g[free])
        np.testing.assert_allclose(one['parameters'][free], initial[free]+direction)
        result = optimize_joint(initial, objective, free, solver_params={'grad_norm_tol': 1e-8})
        self.assertEqual(result['status'], 'converged')
        self.assertEqual(result['linear_solver_params'], {'solver': 'Eigen::PardisoLDLT'})
        config = yaml.safe_load((Path(__file__).resolve().parents[2]/'math/config.yml').read_text())
        self.assertEqual(result['solver_params']['Newton'],
                         {'reg_weight_min': float(config['newton_reg_weight_min_full'])})
        self.assertEqual(result['solver_params']['max_iterations'], config['max_iter_full'])
        self.assertEqual(result['solver_params']['newton_decrement_tol'], float(config['newton_decrement_tol']))
        self.assertEqual(one['solver_params']['grad_norm_tol'], float(config['tol_full']))
        fixed = initial.copy()
        fixed[free] = 0.
        exact = np.linalg.lstsq(matrix[:, free], rhs-matrix@fixed, rcond=None)[0]
        np.testing.assert_allclose(result['parameters'][free], exact, atol=1e-8)
        np.testing.assert_array_equal(result['parameters'][[0, 4]], initial[[0, 4]])

    def test_global_invalid_initial_evaluation_raises(self):
        def objective(x):
            raise ValueError(f'Parameter outside domain: {x}')
        with self.assertRaises(ValueError):
            optimize_joint(np.array([-1.]), objective, np.array([0]))

    def test_global_invalid_trials_are_rejected_without_clamping(self):
        rejected = []

        def objective(x):
            if not 0. <= x[0] <= 1.:
                rejected.append(x[0])
                raise ValueError(f'Parameter outside [0,1]: {x[0]}')
            q = np.hypot(x[0], .1)
            return assemble_energy([(np.array([0]),
                (q-.5*x[0], np.array([x[0]/q-.5]), np.array([[.01/q**3]])))], 1)

        result = optimize_joint(np.array([.8]), objective, np.array([0]),
                                solver_params={'newton_decrement_tol': 0.})
        self.assertTrue(rejected)
        self.assertLess(min(rejected), 0.)
        self.assertEqual(result['status'], 'converged')
        np.testing.assert_allclose(result['parameters'], [.1/np.sqrt(3.)], atol=1e-6)

    def test_known_length_target_optimum_and_fixed_start(self):
        # With P0=(0,0), target=(5,0), weights=(1,2), the optimal end is (4.5,0).
        for n_g, n_d, k in ((7, 7, 4), (5, 6, 5), (10, 8, 5)):
            with self.subTest(n_g=n_g, n_d=n_d, k=k):
                cg = np.column_stack((np.linspace(0., 6., n_g),
                                      .3*np.sin(np.linspace(0., np.pi, n_g))))
                cd = np.linspace(0., 1., n_d)
                original = cg.copy()
                target = np.array([5., 0.])
                def original_length_objective(c):
                    length = energy.length_energy(c, cd, 33, n_g=n_g, n_d=n_d, k=k)
                    end = energy.target_energy(c, cd, target, n_g=n_g, n_d=n_d)
                    return tuple(a+2*b for a, b in zip(length, end))
                result = optimize(cg, cd, target, n_g=n_g, n_d=n_d, k=k,
                                  samples=33, target_weight=2., objective=original_length_objective)
                self.assertEqual(result['status'], 'converged')
                np.testing.assert_allclose(result['c_g'][-1], [4.5, 0.], atol=1e-6)
                self.assertAlmostEqual(result['value'], 4.75, places=10)
                np.testing.assert_array_equal(result['c_g'][0], cg[0])
                np.testing.assert_array_equal(result['c_d'], cd)
                np.testing.assert_array_equal(cg, original)
                self.assertTrue(np.all(np.diff([r['value'] for r in result['history']]) < 0))
                self.assertLessEqual(result['history'][-1]['gradient_norm'], 1e-7)
                e, g, _ = energy.length_energy(result['c_g'], cd, 33, n_g=n_g, n_d=n_d, k=k)
                et, gt, _ = energy.target_energy(result['c_g'], cd, target, n_g=n_g, n_d=n_d)
                self.assertAlmostEqual(result['value'], e + 2*et)
                np.testing.assert_allclose((g+2*gt)[2:2*n_g], 0., atol=1e-7)

    def test_target_only_allows_constant_geometry(self):
        cg = np.zeros((7, 2))
        cd = np.zeros(7)
        result = optimize(cg, cd, np.array([2., -1.]), length_weight=0.)
        self.assertEqual(result['status'], 'converged')
        np.testing.assert_allclose(result['c_g'][-1], [2., -1.], atol=1e-7)
        np.testing.assert_array_equal(result['c_g'][:-1], cg[:-1])

    def test_default_squared_length_and_global_newton(self):
        for n_g, n_d, k in ((5, 0, 4), (7, 7, 5), (15, 3, 5)):
            with self.subTest(n_g=n_g, n_d=n_d, k=k):
                cg = np.column_stack((np.linspace(1., 4., n_g), np.sin(np.arange(n_g))))
                cd = np.zeros(n_d)
                target = np.array([5., 2.])
                samples = 65
                knots = np.r_[np.zeros(k), np.arange(1, n_g-k+1)/(n_g-k+1), np.ones(k)]
                N = BSpline(knots, np.eye(n_g), k-1)(np.linspace(0., 1., samples))
                B = np.diff(N, axis=0)
                H = 2*np.kron(B.T@B, np.eye(2))
                H[-2:, -2:] += 2*np.eye(2)
                rhs = np.zeros(2*n_g)
                rhs[-2:] = 2*target
                expected = np.linalg.solve(H[2:, 2:], rhs[2:]-H[2:, :2]@cg[0])
                result = optimize(cg, cd, target, n_g=n_g, n_d=n_d, k=k,
                                  samples=samples, target_weight=2., max_iterations=200)
                self.assertEqual(result['status'], 'converged')
                np.testing.assert_allclose(result['c_g'].ravel()[2:], expected, atol=3e-5)
                expected_value = np.sum((B@result['c_g'])**2) + np.sum((result['c_g'][-1]-target)**2)
                self.assertAlmostEqual(result['value'], expected_value, places=12)
                np.testing.assert_array_equal(result['c_g'][0], cg[0])
                np.testing.assert_array_equal(result['c_d'], cd)

                def objective(x):
                    controls = x[:2*n_g].reshape(n_g, 2).copy()
                    a = energy.squared_length_energy(controls, cd, samples, n_g=n_g, n_d=n_d, k=k)
                    b = energy.target_energy(controls, cd, target, n_g=n_g, n_d=n_d)
                    return assemble_energy([(np.arange(x.size), tuple(v+2*w for v, w in zip(a, b)))], x.size)

                joint = optimize_joint(np.r_[cg.ravel(), cd], objective, np.arange(2, 2*n_g))
                self.assertEqual(joint['status'], 'converged')
                self.assertEqual(joint['iterations'], 1)
                np.testing.assert_allclose(joint['parameters'][2:2*n_g], expected, atol=1e-10)

        constant = np.full((7, 2), .1)
        result = optimize(constant, np.zeros(7), constant[-1].copy())
        self.assertEqual(result['status'], 'converged')
        self.assertEqual(result['value'], 0.)

    def test_invalid_parameters_raise(self):
        cg = np.zeros((7, 2))
        cd = np.zeros(7)
        for kwargs in ({'samples': 1}, {'length_weight': -1.},
                       {'length_weight': 0., 'target_weight': 0.}, {'damping': 0.}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                optimize(cg, cd, np.ones(2), **kwargs)

    def test_iteration_limit_is_not_convergence(self):
        cg = np.column_stack((np.linspace(0., 3., 7), np.zeros(7)))
        result = optimize(cg, np.linspace(0., 1., 7), np.array([5., 0.]), max_iterations=0)
        self.assertEqual(result['status'], 'max_iterations')
        self.assertEqual(result['iterations'], 0)
        np.testing.assert_array_equal(result['c_g'], cg)


if __name__ == '__main__':
    unittest.main()
