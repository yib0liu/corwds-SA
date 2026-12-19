"""Offline diagnostics must separate the actual energies without changing them."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mathnew.scripts.audit_iteration_energy import TermEvaluator, audit_iterations, independent_boundary, recorded_start


class TestIterationEnergyAudit(unittest.TestCase):
    def test_segment_start_does_not_replace_original_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'curves.npz'
            original=np.array([[1.,2.,3.]])
            warm=np.array([[1.,4.,5.]])
            targets=np.array([[9.,8.]])
            np.savez(path,initial=original,targets=targets,final=warm)
            saved=dict(initial=original,targets=targets)
            np.testing.assert_array_equal(recorded_start(dict(warm_started_from=str(path)),saved),warm)
            np.testing.assert_array_equal(saved['initial'],original)
            with self.assertRaises(AssertionError):
                recorded_start(dict(warm_started_from=str(path)),dict(initial=original,targets=targets+1))

    def settings(self, nd=7):
        return dict(t1=2., n_g=5, n_d=nd, k_g=5, k_d=4, length_samples=17,
                    time_samples=17, v_max=.2, activation_distance=.05,
                    radius=.12, wall_activation_distance=.3, wall_weight=2.,
                    wall_samples=17, reverse_weight=1000.)

    def controls(self, nd=7):
        cg = np.column_stack((np.linspace(0., 2., 5), np.zeros(5)))
        return np.r_[cg.ravel(), np.linspace(.005, .995, nd)]

    def evaluator(self, settings):
        return TermEvaluator(settings, [1., 10., 1., 2.], np.array([[2.3, 0.]]),
                             centers=np.array([[1., .8]]),
                             geometry=dict(circle_radius=.5, beta=30.), wall_enabled=True)

    def test_separate_boundary_matches_independent_sampled_sum(self):
        for nd in (5, 7, 15):
            cfg, row = self.settings(nd), self.controls(nd)
            evaluator = self.evaluator(cfg)
            for cd in (np.linspace(.005, .995, nd), np.full(nd, .003),
                       np.full(nd, .997), np.full(nd, .5)):
                row[10:] = cd
                for side in (0, 1):
                    actual, gradient = evaluator.boundary(row, evaluator.targets[0], side)
                    reference, derivative, _ = independent_boundary(cd, cfg, side)
                    np.testing.assert_allclose(actual, 2*reference, rtol=2e-9, atol=2e-12)
                    np.testing.assert_allclose(gradient[10:], 2*derivative, rtol=2e-8, atol=2e-11)

    def test_weighted_terms_sum_to_combined_objective(self):
        evaluator = self.evaluator(self.settings())
        row = self.controls()
        row[10:] = [.005, .9, .1, .5, .9, .1, .995]
        values, gradients = evaluator.evaluate(row.reshape(1, -1))
        expected_value, expected_gradient = evaluator.combined(row.reshape(1, -1))
        np.testing.assert_allclose(values.sum(), expected_value, rtol=2e-10, atol=2e-11)
        np.testing.assert_allclose(gradients.sum(axis=1).ravel(), expected_gradient, rtol=2e-8, atol=2e-10)
        self.assertTrue(np.all(values[0] > 0), values)
        self.assertGreater(np.linalg.norm(gradients[0, 5, evaluator.free]), 0.)

    def test_boundary_split_preserves_tiny_interior_gap(self):
        cfg=self.settings()
        cfg.update(t1=40.,activation_distance=.01,reverse_weight=0.,
                   time_nodes=(40*(np.arange(1601)/1600))/40)
        row=self.controls()
        # A recorded feasible map with an interior upper gap around 1e-11.
        # Transforming float64 controls to (1-cd)/2 changed this gap enough
        # to fail the energy-component gradient audit.
        row[10:]=[.005,.6529211441720773,1.4958628223277206,-.2805955500431722,
                  .7708995899263869,.5649527152935278,.9688581386914064]
        evaluator=TermEvaluator(cfg,[0.,0.,0.,1.],np.array([[2.,0.]]))
        pieces=[evaluator.boundary(row,evaluator.targets[0],side) for side in (0,1)]
        value,gradient=evaluator.combined(row[None,:])
        np.testing.assert_allclose(sum(p[0] for p in pieces),value,rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(sum(p[1] for p in pieces),gradient,rtol=2e-12,atol=2e-10)
        for side,(v,g) in enumerate(pieces):
            reference,derivative,_=independent_boundary(row[10:],cfg,side)
            np.testing.assert_allclose(v,reference,rtol=2e-8,atol=2e-11)
            np.testing.assert_allclose(g[10:],derivative,rtol=2e-7,atol=2e-10)

    def test_pair_values_are_not_double_counted_and_gradients_remain_coupled(self):
        x = np.tile(self.controls(), (3, 1))
        x[1, 1:10:2] += .72
        x[2, 1:10:2] += 4.
        cfg = self.settings()
        evaluator = TermEvaluator(cfg, [1., 10., 0., 0.], x[:, 8:10].copy(),
            pair_weight=3., pair_settings=dict(t1=cfg['t1'], samples=17, minimum_distance=.6,
                                              activation_distance=.25, n_g=5, n_d=7, k_g=5))
        values, gradients = evaluator.evaluate(x)
        value, gradient = evaluator.combined(x)
        np.testing.assert_allclose(values.sum(), value, rtol=1e-12)
        np.testing.assert_allclose(gradients.sum(axis=1).ravel(), gradient, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(values[0, -1], values[1, -1])
        self.assertEqual(values[2, -1], 0.)
        self.assertEqual(evaluator.active_pairs, {(0, 1)})
        self.assertAlmostEqual(evaluator.minimum_pair_distance, .72)

    def test_zero_rate_roundoff_is_preserved_without_clipping(self):
        evaluator = self.evaluator(self.settings())
        row = self.controls()
        row[10:] = [.005, .15713329788510394, .4947964858866633,
                    .9949999999999999, .995, .995, .995]
        raw_value, raw_gradient = evaluator._call(row, evaluator.targets[0], 5)
        values, gradients = evaluator.evaluate(row.reshape(1, -1))
        self.assertEqual(values[0, 5], raw_value)
        np.testing.assert_array_equal(gradients[0, 5], raw_gradient)

    def test_pair_mismatch_preserves_reduction_inputs(self):
        from mathnew._cpp import energy
        x=np.tile(self.controls(),(2,1));x[1,1:10:2]+=.72
        evaluator=TermEvaluator(self.settings(),[0.,0.,0.,0.],x[:,8:10].copy(),
            pair_weight=1.,pair_settings=dict(t1=2.,samples=17,minimum_distance=.6,
                activation_distance=.25,n_g=5,n_d=7,k_g=5))
        original=energy.pair_collision_energy
        def changed_value(*args,**kwargs):
            value,gradient,hessian=original(*args,**kwargs)
            return value+1.,gradient,hessian
        with patch.object(energy,'pair_collision_energy',side_effect=changed_value):
            with self.assertRaises(AssertionError):evaluator.evaluate(x)
        data=evaluator.failure_data
        self.assertTrue(np.all(data['pair_integrands']>=0.))
        self.assertTrue(np.all(data['pair_time_weights']>0.))
        total=np.sum(data['pair_integrands']*data['pair_time_weights'])
        self.assertAlmostEqual(total,data['pair_values'].sum())
        self.assertAlmostEqual(float(data['pair_cpp_value'])-total,1.)
        evaluator.evaluate(x)
        self.assertEqual(evaluator.failure_data,{})

    def test_pair_distance_failure_preserves_coordinates_and_distances(self):
        x=np.tile(self.controls(),(2,1));x[1,1:10:2]+=.72
        evaluator=TermEvaluator(self.settings(),[0.,0.,0.,0.],x[:,8:10].copy(),
            pair_weight=1.,pair_settings=dict(t1=2.,samples=17,minimum_distance=.6,
                activation_distance=.25,n_g=5,n_d=7,k_g=5))
        with patch('mathnew.scripts.audit_iteration_energy.np.hypot',return_value=np.zeros((1,17))):
            with self.assertRaisesRegex(ValueError,'infeasible sampled'):
                evaluator.evaluate(x)
        data=evaluator.failure_data
        np.testing.assert_array_equal(data['pair_indices'],[[0,1]])
        np.testing.assert_array_equal(data['pair_distances'],np.zeros((1,17)))
        np.testing.assert_allclose(data['pair_gaps'],-.6)
        np.testing.assert_allclose(np.linalg.norm(data['pair_deltas'],axis=-1),.72)
        np.testing.assert_array_equal(data['pair_deltas'][0],data['pair_points'][0]-data['pair_points'][1])
        self.assertGreater(data['pair_cpp_value'],0.)

    def test_near_contact_values_use_the_recorded_position_arithmetic(self):
        x=np.tile(self.controls(),(2,1))
        x[:,:10]+=20.
        x[1,1:10:2]+=.600000001
        evaluator=TermEvaluator(self.settings(),[0.,0.,0.,0.],x[:,8:10].copy(),
            pair_weight=1.,pair_settings=dict(t1=2.,samples=65,minimum_distance=.6,
                activation_distance=.25,n_g=5,n_d=7,k_g=5))
        values,gradients=evaluator.evaluate(x)
        value,gradient=evaluator.combined(x)
        np.testing.assert_allclose(values.sum(),value,rtol=2e-10,atol=2e-9)
        np.testing.assert_array_equal(gradients.sum(axis=1).ravel(),gradient)

    def test_attraction_and_collision_remain_separate_terms(self):
        x = np.tile(self.controls(), (3, 1))
        x[1, 1:10:2] += .72
        x[2, 1:10:2] += 4.
        cfg = self.settings()
        evaluator = TermEvaluator(cfg, [1., 10., 0., 0.], x[:, 8:10].copy(),
            pair_weight=3., pair_settings=dict(t1=2., samples=17, minimum_distance=.6,
                activation_distance=.25, n_g=5, n_d=7, k_g=5),
            attraction_weight=2., attraction_settings=dict(t1=2., pairs=[(0,2),(1,2)],
                times=[.2,.7,1.8], maximum_distance=2., n_g=5, n_d=7, k_g=5))
        values, gradients = evaluator.evaluate(x)
        value, gradient = evaluator.combined(x)
        np.testing.assert_allclose(values.sum(), value, rtol=1e-12)
        np.testing.assert_allclose(gradients.sum(axis=1).ravel(), gradient, rtol=1e-12, atol=1e-11)
        self.assertGreater(values[:, evaluator.names.index('pair_collision')].sum(), 0.)
        self.assertGreater(values[:, evaluator.names.index('attraction')].sum(), 0.)

    def test_materially_negative_energy_fails_the_audit(self):
        evaluator = self.evaluator(self.settings())
        with patch.object(evaluator, '_call', return_value=(-.1, np.zeros(evaluator.dimension))):
            with self.assertRaisesRegex(ValueError, 'Materially negative weighted'):
                evaluator.evaluate(self.controls().reshape(1, -1))

    def test_attraction_audit_uses_each_group_window(self):
        from mathnew.src.attraction import window_terms
        x=np.tile(self.controls(),(3,1));x[1,1:10:2]+=3.;x[2,1:10:2]+=6.
        groups=[dict(agents=[0,1],time_window=[.1,.5]),dict(agents=[1,2],time_window=[1.,1.8])]
        cfg=dict(t1=2.,n_g=5,n_d=7,k_g=5,maximum_distance=2.,
                 terms=window_terms(groups,t1=2.,agents=3,sample_dt=.1))
        evaluator=TermEvaluator(self.settings(),[1.,10.,0.,0.],x[:,8:10].copy(),
            attraction_weight=.01,attraction_settings=cfg)
        values,gradients=evaluator.evaluate(x)
        e,g=evaluator.combined(x)
        np.testing.assert_allclose(values.sum(),e,rtol=1e-12)
        np.testing.assert_allclose(gradients.sum(axis=1).ravel(),g,atol=1e-12)

    def test_saved_replay_keeps_duplicate_labels_and_zero_activation(self):
        settings = self.settings()
        evaluator = self.evaluator(settings)
        initial = self.controls().reshape(1, -1)
        final = initial.copy()
        final[0, 8] += .1
        value, gradient = evaluator.combined(final)
        result = dict(settings=settings, weights=[1., 10., 1., 2.], wall_enabled=True,
                      geometry=dict(circle_radius=.5, beta=30.),
                      fixed_controls=['P0.x', 'P0.y', 'd0'], value=value, status='synthetic_fixture',
                      history=[dict(gradient_norm=float(np.linalg.norm(gradient[evaluator.free])))])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory/'results.json').write_text(json.dumps(result))
            np.savez(directory/'curves.npz', initial=initial, final=final,
                     targets=evaluator.targets, centers=np.array([[1., .8]]))
            np.savez(directory/'accepted_iterates.npz',
                     parameters=np.array([initial.ravel(), initial.ravel(), final.ravel(), final.ravel()]),
                     kind=['initial', 'post_step', 'post_step', 'final'],
                     iteration=[-1, 0, 1, 1], solver_status=[-1, 0, 0, 1])
            report = audit_iterations(directory)
            self.assertEqual(report['snapshots'], 4)
            self.assertEqual(report['distinct_snapshots'], 2)
            self.assertEqual(report['sampled_wall_feasibility']['status'], 'passed')
            self.assertEqual(report['sampled_wall_feasibility']['evaluated_distinct_sample_points'], 34)
            self.assertEqual(report['sampled_wall_feasibility']['covered_recorded_sample_points'], 68)
            self.assertFalse(report['terms']['reverse']['strict_positive_in_any_recorded_state'])
            arrays = np.load(directory/'iteration_energy_audit.npz')
            np.testing.assert_array_equal(arrays['alias_of_snapshot'], [0, 0, 2, 2])
            np.testing.assert_array_equal(arrays['kind'], ['initial', 'post_step', 'post_step', 'final'])
            self.assertTrue((directory/'iteration_energy_history.png').is_file())


if __name__ == '__main__':
    unittest.main()
