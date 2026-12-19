"""Independently check paired initialization using SciPy splines and distances."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.distance import pdist

from mathnew._cpp import energy
from mathnew.src.time_domain import time_map_bounds
from mathnew.scripts.build_map2_fixture import field
from mathnew.scripts.visualize_curves import knots


def motion(x, times, t1):
    spatial = BSpline(knots(15, 5), np.eye(15), 4)
    temporal = BSpline(knots(7, 4), np.eye(7), 3)
    T, Td = temporal(times/t1), temporal.derivative()(times/t1)/t1
    s, sd = x[:, 30:]@T.T, x[:, 30:]@Td.T
    cg = x[:, :30].reshape(-1, 15, 2)
    p = np.einsum('aqi,aic->aqc', spatial(s), cg)
    v = np.einsum('aqi,aic->aqc', spatial.derivative()(s), cg)*sd[:, :, None]
    return p, v


def audit(directory, *, t1=40., samples=401, minimum_distance=.6, activation_distance=.25):
    directory = Path(directory)
    fixtures = {mode: np.load(directory/f'{mode}.npz') for mode in ('mixed', 'walking')}
    np.testing.assert_array_equal(fixtures['mixed']['initial'][:, :30], fixtures['walking']['initial'][:, :30])
    np.testing.assert_array_equal(fixtures['mixed']['targets'], fixtures['walking']['targets'])
    scene = fixtures['mixed']
    geometry = dict(radius=float(scene['circle_radius']), beta=float(scene['beta']))
    cg = scene['initial'][:, :30].reshape(-1, 15, 2)
    spatial = BSpline(knots(15, 5), np.eye(15), 4)
    report = dict(t1=t1, samples=samples, minimum_distance=minimum_distance,
                  activation_distance=activation_distance, same_geometry=True, modes={})
    for q in (65, 2001):
        points = np.einsum('qi,aic->aqc', spatial(np.linspace(0., 1., q)), cg)
        gaps = field(points.reshape(-1, 2), scene['centers'], **geometry)-.12
        if np.any(gaps<=0.):
            raise ValueError(f'Initialization has illegal wall gap on {q} nodes: {gaps.min()}')
        report[f'wall_min_gap_{q}'] = float(gaps.min())
    plotted = {}
    for mode, fixture in fixtures.items():
        x = fixture['initial']
        low, high = time_map_bounds(x[:, 30:], n_d=7)
        if np.any(low<=0.) or np.any(high>=1.):
            raise ValueError('Initialization must satisfy strict time-map bounds')
        times = np.linspace(0., t1, samples)
        p, _ = motion(x, times, t1)
        distances = np.array([pdist(points) for points in p.transpose(1, 0, 2)])
        if np.any(distances<=minimum_distance):
            raise ValueError(f'{mode} initial sampled pair distance {distances.min()}')
        gaps = distances-minimum_distance
        active = gaps<activation_distance
        terms = np.zeros_like(gaps)
        terms[active] = -(gaps[active]-activation_distance)**2*np.log(gaps[active]/activation_distance)
        weights = np.full(samples, t1/(samples-1)); weights[[0, -1]] *= .5
        reference = weights@terms.sum(axis=1)
        actual = energy.pair_collision_energy(x, t1=t1, samples=samples,
                         minimum_distance=minimum_distance, activation_distance=activation_distance,
                         derivative_order=0)[0]
        np.testing.assert_allclose(actual, reference, rtol=2e-10, atol=2e-9)
        _, velocities = motion(x, np.linspace(0., t1, 2001), t1)
        speeds = np.linalg.norm(velocities, axis=-1)
        refined = {}
        for q in (2*samples-1, 4*samples-3):
            positions, _ = motion(x, np.linspace(0., t1, q), t1)
            refined[q] = float(min(pdist(points).min() for points in positions.transpose(1, 0, 2)))
        report['modes'][mode] = dict(agents=len(x), g_range=[float(low.min()), float(high.max())],
                minimum_distance=float(distances.min()), active_pairs=int(np.any(active, axis=0).sum()),
                active_pair_time_nodes=int(active.sum()), pair_energy=float(actual),
                independent_value_error=float(abs(actual-reference)),
                refined_time_grid_minimum_distances=refined,
                starting_speed_range=[float(speeds[:, 0].min()), float(speeds[:, 0].max())],
                median_speed_range=[float(np.median(speeds,axis=1).min()),float(np.median(speeds,axis=1).max())],
                peak_speed_range=[float(speeds.max(axis=1).min()), float(speeds.max())],
                overspeed_agents=int(np.count_nonzero(speeds.max(axis=1)>2.)),
                regimes={str(k):int(v) for k, v in zip(*np.unique(fixture['regimes'], return_counts=True))})
        plotted[mode] = distances.min(axis=1)
    (directory/'independent_audit.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    for mode, distance in plotted.items():
        ax.plot(times, distance, label=mode)
    ax.axhline(minimum_distance, color='red', linestyle='--', label='minimum allowed distance')
    ax.set(xlabel='Physical time (s)', ylabel='Closest pair center distance (m)',
           title=f'Initial pair separation at {samples} common time nodes')
    ax.legend(); ax.grid(alpha=.2)
    fig.savefig(directory/'pair_distances.png', dpi=160); plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--t1', type=float, required=True)
    parser.add_argument('--samples', type=int, default=401)
    parser.add_argument('--minimum-distance', type=float, default=.6)
    parser.add_argument('--activation-distance', type=float, default=.25)
    args = vars(parser.parse_args())
    audit(**args)
