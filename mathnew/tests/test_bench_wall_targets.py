"""Loading optimized controls must not silently change the geometric target."""
import inspect
from unittest.mock import patch

import numpy as np
import pytest

from mathnew.tests import bench_wall_newton as bench


@pytest.mark.parametrize('explicit_endpoint', [False, True])
def test_fixture_targets_reach_actual_objective_unchanged(tmp_path, explicit_endpoint):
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
            '--agents', '1', '--output', str(tmp_path/'result')]
    if explicit_endpoint:
        argv += ['--target-mode', 'endpoint']
    args = bench.parse_args(argv)
    expected = cg[-1: ] if explicit_endpoint else targets

    class ObjectiveChecked(Exception):
        pass

    def check_objective(parameters, objective, free, **kwargs):
        state = inspect.getclosurevars(objective).nonlocals
        np.testing.assert_array_equal(state['targets'], expected)
        # Exercise the objective that would actually be optimized, not only its metadata.
        value = objective(parameters, derivative_order=0)[0]
        cfg = {k: v for k, v in state['cfg'].items() if k != 'k_d'}
        expected_value = bench.energy.joint_energy(
            controls, expected, state['weights'], sdf=state['field'], derivative_order=0, **cfg)[0]
        assert value == pytest.approx(expected_value, rel=1e-13, abs=1e-13)
        raise ObjectiveChecked

    with patch.object(bench, 'plot_initialization'), patch.object(bench, 'optimize_joint', check_objective):
        with pytest.raises(ObjectiveChecked):
            bench.run(args)
    np.testing.assert_array_equal(np.load(tmp_path/'result'/'initialization.npz')['targets'], expected)
    np.testing.assert_array_equal(np.load(fixture)['targets'], targets)
