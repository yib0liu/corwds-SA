"""Create legal, obstacle-detouring curves on the map2 circle-softmin scene.

Geometry is generated first. Temporal controls then supply varied physical
speed profiles without changing those curves. Planning clearance is only an
initialization setting, not an optimization constraint.
"""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from mathnew._cpp import bspline, reparam_curve
from mathnew.src.time_domain import time_map_bounds, validate_time_map
from mathnew.scripts.bench_wall_newton import fit_time_controls, fit_walking_time_controls
from mathnew.scripts.visualize_curves import knots, plot_initialization


def field(points, centers, radius, beta):
    points = np.asarray(points)
    values = []
    for batch in np.array_split(points, max(1, int(np.ceil(len(points)/512)))):
        distances = np.linalg.norm(batch[:, None] - centers, axis=2) - radius
        values.append(-logsumexp(-beta*distances, axis=1)/beta)
    return np.concatenate(values)


def route(free, start, goal, rng):
    """Eight-neighbor A*, forbidding diagonal passage through blocked corners."""
    rows, cols = free.shape
    queue = [(0., 0., *start)]
    costs = {start: 0.}
    parents = {}
    # Random tie breaking changes route choice without changing the map.
    neighbors = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    rng.shuffle(neighbors)
    while queue:
        _, distance, r, c = heapq.heappop(queue)
        if distance != costs.get((r, c)):
            continue
        if (r, c) == goal:
            path = [(r, c)]
            while path[-1] != start:
                path.append(parents[path[-1]])
            return np.array(path[::-1])
        for dy, dx in neighbors:
            nr, nc = r+dy, c+dx
            if not (0 <= nr < rows and 0 <= nc < cols and free[nr, nc]):
                continue
            if dy and dx and not (free[r+dy, c] and free[r, c+dx]):
                continue
            next_distance = distance + np.hypot(dy, dx)
            if next_distance < costs.get((nr, nc), np.inf):
                costs[nr, nc] = next_distance
                parents[nr, nc] = (r, c)
                heuristic = np.hypot(nr-goal[0], nc-goal[1])
                heapq.heappush(queue, (next_distance+heuristic, next_distance, nr, nc))
    return None


def spatial_routes(scene, rng, max_pairs=20000):
    """Yield independently planned legal spatial curves and their initialization audit."""
    centers = scene['centers']
    radius, beta = float(scene['circle_radius']), float(scene['beta'])
    ng, nd, kg = 15, 7, 5
    grid_axis = np.arange(0., 30.0001, .25)
    xx, yy = np.meshgrid(grid_axis, grid_axis)
    grid_gap = field(np.column_stack((xx.ravel(), yy.ravel())), centers, radius, beta).reshape(xx.shape)-.12
    candidates = np.argwhere(grid_gap > 1.)
    s_fit = np.linspace(0., 1., 401)
    basis_fit = bspline.basis(s_fit, n=ng, k=kg)
    interior_inverse = np.linalg.pinv(basis_fit[:, 1:-1])
    s_dense = np.linspace(0., 1., 2001)
    basis_dense = bspline.basis(s_dense, n=ng, k=kg)
    basis_sampled = bspline.basis(np.linspace(0., 1., 65), n=ng, k=kg)
    greville = np.array([np.mean(knots(ng, kg)[i+1:i+kg]) for i in range(ng)])
    attempts = 0
    while True:
        attempts += 1
        if attempts>max_pairs:
            raise RuntimeError(f'No further feasible route after {max_pairs} endpoint pairs')
        a, b = candidates[rng.integers(len(candidates), size=2)]
        start, goal = np.array([grid_axis[a[1]], grid_axis[a[0]]]), np.array([grid_axis[b[1]], grid_axis[b[0]]])
        if not 12. < np.linalg.norm(start-goal) < 31.:
            continue
        direct = np.linspace(start, goal, 501)
        direct_gap = field(direct, centers, radius, beta)-.12
        if direct_gap.min() >= -.2:
            continue
        accepted = None
        for clearance in (.15, .3, .55, .8, 1.1, 1.5):
            free = grid_gap > clearance
            if not (free[tuple(a)] and free[tuple(b)]):
                continue
            path = route(free, tuple(a), tuple(b), rng)
            if path is None:
                continue
            xy = np.column_stack((grid_axis[path[:, 1]], grid_axis[path[:, 0]]))
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            desired = np.column_stack([np.interp(s_fit*arc[-1], arc, xy[:, k]) for k in (0, 1)])
            cg = np.vstack((start, interior_inverse@(desired-basis_fit[:, :1]*start-basis_fit[:, -1:]*goal), goal))
            # An alternative convex smoothing of the same route can avoid
            # least-squares oscillation near a tight turn.
            convex = np.column_stack([np.interp(greville*arc[-1], arc, xy[:, k]) for k in (0, 1)])
            for controls in (cg, convex):
                gap = field(basis_dense@controls, centers, radius, beta)-.12
                if gap.min() > .025:
                    sampled_gap = field(basis_sampled@controls, centers, radius, beta)-.12
                    accepted = (controls, gap, sampled_gap, clearance, arc[-1])
                    break
            if accepted:
                break
        if accepted is None:
            continue
        cg, gap, sampled_gap, clearance, planned_length = accepted
        length = np.linalg.norm(np.diff(basis_dense@cg, axis=0), axis=1).sum()
        audit = dict(direct_distance=float(np.linalg.norm(start-goal)),
                     direct_min_gap=float(direct_gap.min()), spatial_length=float(length),
                     planning_length=float(planned_length), planning_clearance=clearance,
                     dense_min_gap=float(gap.min()), sampled_min_gap=float(sampled_gap.min()),
                     wall_initially_active=bool(sampled_gap.min()<.3), pair_attempts=attempts)
        yield cg, audit


def build(args):
    scene = np.load(args.scene)
    centers = scene['centers']
    radius, beta = float(scene['circle_radius']), float(scene['beta'])
    rng = np.random.default_rng(args.seed)
    ng, nd, kg = 15, 7, 5
    spatial, audits = [], []
    for cg, audit in spatial_routes(scene, rng):
        spatial.append(cg)
        audits.append(dict(agent=len(spatial)-1, **audit))
        if len(spatial)%10 == 0:
            print(f'{len(spatial)}/{args.agents} legal detouring curves; {audit["pair_attempts"]} pairs', flush=True)
        if len(spatial) == args.agents:
            break
    attempts = audits[-1]['pair_attempts']

    spatial = np.array(spatial)
    times = np.linspace(0., args.t1, 2001)
    time_rng = np.random.default_rng(args.seed+1)
    # All spatial curves already exist before any speed category is assigned.
    categories = np.array(['walking', 'walking', 'stationary', 'slow', 'stop_go',
                           'threshold', 'overspeed_early', 'overspeed_late', 'backward', 'full_progress'])
    categories = categories[rng.permutation(np.arange(args.agents)%len(categories))]
    controls, labels = [], []
    for i, (cg, category) in enumerate(zip(spatial, categories)):
        if category == 'walking':
            cd = fit_walking_time_controls(cg, 1., times, args.t1)
            label = 'walking fit 1 m/s'
        elif category == 'stationary':
            cd = np.full(nd, .005); label = 'stationary'
        elif category in ('slow', 'stop_go', 'threshold'):
            peak = dict(slow=.25, stop_go=1.5, threshold=1.999)[category]
            cd = fit_time_controls(cg, peak, category=='stop_go', time_rng, times, args.t1)
            label = f'{category} peak {peak:g} m/s'
        elif category == 'backward':
            cd = np.array([.005, .7, .95, .2, .1, .6, .995])
            label = 'forward-backward-forward'
        elif category == 'full_progress':
            cd = .005 + .99*np.array([0., 1/12, 1/4, 1/2, 3/4, 11/12, 1.])
            label = 'full progress to 0.995'
        else:
            template = np.full(nd, .005)
            template[1 if category=='overspeed_early' else -1:] = .995
            requested = 3. if category=='overspeed_early' else 4.
            def peak(scale):
                velocity = reparam_curve.evaluate(times, cg, .005+scale*(template-.005), args.t1,
                                                  n_g=ng, n_d=nd, k_g=kg)[1]
                return np.linalg.norm(velocity, axis=1).max()
            available = peak(1.)
            if available < requested:
                raise RuntimeError(f'Agent {i}: geometry supports only {available} m/s with this temporal template')
            scale = brentq(lambda scale: peak(scale)-requested, 0., 1., xtol=1e-14)
            cd = .005+scale*(template-.005)
            label = f'{category} peak {requested:g} m/s'
        controls.append(np.r_[cg.ravel(), cd]); labels.append(label)
    initial = np.array(controls)
    targets = spatial[:, -1].copy()
    validate_time_map(initial[:, 2*ng:], n_d=nd, strict=True)
    gmin, gmax = time_map_bounds(initial[:, 2*ng:], n_d=nd)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'fixture.npz', initial=initial, targets=targets, centers=centers,
                        regimes=labels, times=times, circle_radius=radius, beta=beta)
    summary = dict(seed=args.seed, agents=args.agents, scene=str(args.scene), t1=args.t1,
                   n_g=ng, n_d=nd, k_g=kg, k_d=4,
                   all_direct_paths_blocked=True, blocked_direct_paths=len(spatial),
                   min_dense_wall_gap=min(a['dense_min_gap'] for a in audits),
                   min_sampled_wall_gap=min(a['sampled_min_gap'] for a in audits),
                   initially_wall_active_agents=sum(a['wall_initially_active'] for a in audits),
                   time_range=[float(gmin.min()), float(gmax.max())],
                   regimes={label:labels.count(label) for label in dict.fromkeys(labels)},
                   spatial_length_range=[min(a['spatial_length'] for a in audits), max(a['spatial_length'] for a in audits)],
                   pair_attempts=attempts, agents_audit=audits)
    (args.output/'fixture_audit.json').write_text(json.dumps(summary, indent=2))
    cfg=dict(t1=args.t1, n_g=ng, n_d=nd, k_g=kg, k_d=4, v_max=2.)
    plot_initialization(args.output, initial, targets, labels, cfg, scene)
    print(json.dumps({key:value for key,value in summary.items() if key!='agents_audit'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--agents', type=int, default=100)
    parser.add_argument('--t1', type=float, required=True)
    build(parser.parse_args())
