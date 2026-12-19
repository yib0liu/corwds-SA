"""Loading optimized controls must not silently change the geometric target."""
import inspect
from argparse import Namespace
from unittest.mock import patch

import numpy as np
import pytest

from mathnew.scripts import bench_wall_newton as bench


@pytest.mark.parametrize('explicit_endpoint', [False, True])
@pytest.mark.parametrize('pair_samples', [None, 402])
@pytest.mark.parametrize('range_samples', [65, 1601])
@pytest.mark.parametrize('solver', ['polysolve', 'trust-region'])
def test_fixture_targets_reach_actual_objective_unchanged(tmp_path, explicit_endpoint, pair_samples, range_samples, solver):
    cg = np.column_stack((np.linspace(3., 8., 15), np.full(15, 4.)))
    cd = np.linspace(.005, .995, 7)
    controls = np.r_[cg.ravel(), cd][None, :]
    # A checkpoint's current endpoint differs from the original target.
    targets = np.array([[10., 4.5]])
    centers = np.array([[0., 0.]])
    scene = tmp_path/'scene.npz'
    fixture = tmp_path/'checkpoint_fixture.npz'
    np.savez(scene, centers=centers, circle_radius=.5, beta=30., extent=[0., 30., 0., 30.])
    np.savez(fixture, initial=controls, targets=targets, centers=centers,
             times=np.linspace(0., 40., 2001), regimes=['checkpoint'])
    argv = ['--t1', '40', '--scene', str(scene), '--fixture', str(fixture),
            '--agents', '1', '--output', str(tmp_path/'result'), '--range-samples',str(range_samples),
            '--solver',solver]
    if pair_samples is not None:
        argv += ['--pair-weight','1','--pair-samples',str(pair_samples)]
    if explicit_endpoint:
        argv += ['--target-mode', 'endpoint']
    args = bench.parse_args(argv)
    expected = cg[-1: ] if explicit_endpoint else targets

    class ObjectiveChecked(Exception):
        pass

    def check_objective(parameters, objective, free, **kwargs):
        state = inspect.getclosurevars(objective).nonlocals
        np.testing.assert_array_equal(state['targets'], expected)
        from mathnew.src.time_domain import shared_time_nodes
        counts=[range_samples,65] if pair_samples is None else [range_samples,65,pair_samples]
        nodes=shared_time_nodes(40.,*counts)
        np.testing.assert_array_equal(state['cfg']['time_nodes'],nodes)
        for hook in ('validate','step_size'):
            domain=inspect.getclosurevars(kwargs[hook]).nonlocals['domain']
            np.testing.assert_array_equal(domain['time_nodes'],nodes)
        kwargs['validate'](parameters)
        assert kwargs['step_size'](parameters,parameters)==1.
        # Exercise the objective that would actually be optimized, not only its metadata.
        value = objective(parameters, derivative_order=0)[0]
        cfg = {k: v for k, v in state['cfg'].items() if k != 'k_d'}
        expected_value = bench.energy.joint_energy(
            controls, expected, state['weights'], sdf=state['field'], derivative_order=0, **cfg)[0]
        assert value == pytest.approx(expected_value, rel=1e-13, abs=1e-13)
        raise ObjectiveChecked

    selected_optimizer=(patch.object(bench,'optimize_joint',check_objective) if solver=='polysolve'
                        else patch('mathnew.src.trust_newton.solve',check_objective))
    with patch.object(bench, 'plot_initialization'), selected_optimizer:
        with pytest.raises(ObjectiveChecked):
            bench.run(args)
    np.testing.assert_array_equal(np.load(tmp_path/'result'/'initialization.npz')['targets'], expected)
    np.testing.assert_array_equal(np.load(fixture)['targets'], targets)


@pytest.mark.parametrize('resume', [False, True])
def test_initialization_repair_preserves_source_targets(tmp_path, resume):
    from mathnew.scripts import repair_pair_fixture as repair

    source = tmp_path/'source'
    source.mkdir()
    cg = np.column_stack((np.linspace(3., 8., 15), np.full(15, 4.)))
    controls = np.array([np.r_[row.ravel(), np.linspace(.005, .995, 7)]
                         for row in (cg, cg+[0., 3.])])
    targets = np.array([[10., 4.5], [9., 7.5]])
    centers = np.array([[0., 0.]])
    scene = tmp_path/'scene.npz'
    np.savez(scene, centers=centers, circle_radius=.5, beta=30., extent=[0., 30., 0., 30.])
    np.savez(source/'mixed.npz', initial=controls, targets=targets,
             regimes=['walking', 'walking'], centers=centers, circle_radius=.5, beta=30.)
    checkpoint = tmp_path/'checkpoint.npz'
    resumed = controls.copy()
    resumed[0, 3:28:2] += .1
    np.savez(checkpoint, mixed=resumed)
    args = Namespace(input=source, output=tmp_path/'repaired', scene=scene,
                     t1=40., samples=9, minimum_distance=.6, seed=1, rounds=0,
                     resample_geometry=False, resume=checkpoint if resume else None)
    # Exercise saving and the independent fixture audit with targets away from endpoints.
    with patch.object(repair, 'plot_initialization'):
        repair.repair(args)
    for mode in ('mixed', 'walking'):
        saved = np.load(args.output/f'{mode}.npz')
        np.testing.assert_array_equal(saved['targets'], targets)
        np.testing.assert_array_equal(saved['initial'][:, :30],
                                      (resumed if resume else controls)[:, :30])
    np.testing.assert_array_equal(np.load(source/'mixed.npz')['targets'], targets)
