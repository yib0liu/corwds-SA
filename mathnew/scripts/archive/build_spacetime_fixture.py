"""Build an independent space-time A* fixture, audit it, and reuse existing media.

Run from crowds-SA; --t1 is always physical seconds. This does not run or change
the trajectory optimizer, its energies, constraints, or fixed variables.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from mathnew.src.spacetime_init import (SpaceTimeGrid, circle_field, fit_plan, motion,
                                      audit_fit, fit_reserved_timing)
from mathnew.scripts.result_layout import artifact_path
from mathnew.scripts.visualize_curves import plot_initialization, animate


def choose_endpoints(grid, rng, agents, *, minimum_length=10.):
    """Draw endpoints once. Restarts change priority, never replace difficult agents."""
    nodes = np.flatnonzero(grid.free)
    starts, goals = [], []
    used = set()
    for _ in range(agents):
        for _ in range(20000):
            start, goal = rng.choice(nodes, 2, replace=False).tolist()
            if start in used or goal in used:
                continue
            if np.linalg.norm(grid.points[start]-grid.points[goal]) < minimum_length:
                continue
            if not np.isfinite(grid._distances_to(goal)[start]):
                continue
            starts.append(start); goals.append(goal); used.update((start, goal))
            break
        else:
            raise RuntimeError('Could not draw enough distinct connected endpoint pairs')
    return np.asarray(starts), np.asarray(goals)


def build(args):
    started = perf_counter()
    with np.load(args.scene) as data:
        scene = dict(data)
    sdf = lambda points: circle_field(points, scene['centers'],
                                      float(scene['circle_radius']), float(scene['beta']))
    grid = SpaceTimeGrid(scene['occupancy'], sdf, t1=args.t1, dt=args.dt,
                         vmax=args.vmax, preferred_speed=args.preferred_speed,
                         radius=args.radius, wall_margin=args.wall_margin,
                         pair_distance=args.minimum_distance, pair_margin=args.pair_margin,
                         reservation_substeps=args.reservation_substeps)
    rng = np.random.default_rng(args.seed)
    starts, goals = choose_endpoints(grid, rng, args.agents, minimum_length=args.minimum_length)
    setup_seconds = perf_counter()-started
    times = grid.reservation_times
    attempts = []
    completed = None
    for restart in range(args.restarts):
        order = np.arange(args.agents) if restart == 0 else rng.permutation(args.agents)
        grid.reservations.clear()
        rows, plans, audits, positions = {}, {}, {}, []
        for agent in order:
            errors = []
            for delay in (0, 1, 2, 4, 6):
                try:
                    plan = grid.search(int(starts[agent]), int(goals[agent]), minimum_departure_layer=delay)
                    cg, cd = fit_plan(plan, t1=args.t1, n_d=args.time_controls)
                    check = audit_fit(cg, cd, t1=args.t1, sdf=sdf, times=times,
                                      wall_radius=args.radius, pair_distance=args.minimum_distance,
                                      previous=positions)
                    timing_fit = None
                    if (check['wall_min_gap'] > 0 and check['pair_min_distance'] is not None
                            and check['pair_min_distance'] <= args.minimum_distance):
                        cd, timing_fit = fit_reserved_timing(cg, cd, positions, times, t1=args.t1,
                                                             minimum_distance=args.minimum_distance)
                        check = audit_fit(cg, cd, t1=args.t1, sdf=sdf, times=times,
                                          wall_radius=args.radius, pair_distance=args.minimum_distance,
                                          previous=positions)
                    if not check['legal']:
                        raise ValueError(f'Spline fit is infeasible at evaluator nodes: {check}')
                    p, _ = motion(cg, cd, times, args.t1)
                    reference = np.column_stack([np.interp(times, np.linspace(0., args.t1, len(plan.positions)),
                                                          plan.positions[:, c]) for c in (0, 1)])
                    check.update(arrival_time=plan.arrival_layer*args.dt, search_cost=plan.cost,
                                 reserved_timing_fit=timing_fit,
                                 expanded_states=plan.expanded, departure_delay_layers=delay,
                                 grid_wait_seconds=float(np.sum(np.linalg.norm(np.diff(plan.positions, axis=0), axis=-1)
                                                                 == 0)*args.dt),
                                 max_schedule_fit_error=float(np.linalg.norm(p-reference, axis=-1).max()),
                                 fitting_attempts=errors.copy())
                    rows[int(agent)] = np.r_[cg.ravel(), cd]
                    plans[int(agent)] = plan.positions
                    audits[int(agent)] = check
                    positions.append(p)
                    grid.reserve(p)
                    print(f'restart {restart}: {len(rows)}/{args.agents}; agent {agent}; '
                          f'arrival {check["arrival_time"]:g}s; fit error {check["max_schedule_fit_error"]:.3f}m', flush=True)
                    break
                except (ValueError, RuntimeError) as error:
                    errors.append(dict(delay=delay, reason=str(error)))
            else:
                attempts.append(dict(restart=restart, order=order.tolist(), accepted=len(rows),
                                     failed_agent=int(agent), failures=errors))
                print(f'restart {restart}: failed agent {agent}; {errors[-1]}', flush=True)
                break
        else:
            completed = (rows, plans, audits, order)
            break
    elapsed = perf_counter()-started
    if completed is None:
        raise RuntimeError(json.dumps(dict(status='initialization_failed', seconds=elapsed,
                                          seed=args.seed, agents=args.agents, attempts=attempts), indent=2))
    rows, plans, audits, order = completed
    initial = np.array([rows[i] for i in range(args.agents)])
    targets = grid.points[goals]
    labels = ['space-time A*']*args.agents
    cfg = dict(t1=args.t1, n_g=15, n_d=args.time_controls, k_g=5, k_d=4, v_max=args.vmax)
    # Run the repository's C++ evaluators as a second independent verification.
    from mathnew._cpp import reparam_curve, energy
    cpp_error = 0.
    cpp_wall_values, cpp_range_values = [], []
    cpp_sdf = lambda p: energy.circle_sdf(p, scene['centers'],
                                         circle_radius=float(scene['circle_radius']), beta=float(scene['beta']))
    for row in initial:
        cg, cd = row[:30].reshape(15, 2), row[30:]
        actual = reparam_curve.evaluate(times, cg, cd, args.t1, n_g=15, n_d=args.time_controls, k_g=5)
        reference = motion(cg, cd, times, args.t1)
        cpp_error = max(cpp_error, *(float(np.max(np.abs(a-b))) for a, b in zip(actual, reference)))
        np.testing.assert_allclose(actual[0], reference[0], atol=2e-9, rtol=2e-10)
        np.testing.assert_allclose(actual[1], reference[1], atol=2e-9, rtol=2e-10)
        cpp_wall_values.append(float(energy.wall_energy(cg, cd, cpp_sdf, radius=args.radius,
                                     n_g=15, n_d=args.time_controls, k_g=5)[0]))
        cpp_range_values.append(float(energy.time_range_energy(cg, cd, args.t1, len(times),
                                      n_g=15, n_d=args.time_controls)[0]))
    if not np.isfinite(cpp_wall_values+cpp_range_values).all():
        raise ValueError('Production wall/time-range barrier evaluated to a nonfinite value')
    pair_value = (float(energy.pair_collision_energy(initial, t1=args.t1, samples=len(times),
                        minimum_distance=args.minimum_distance, activation_distance=.25,
                        n_g=15, n_d=args.time_controls, k_g=5,
                        derivative_order=0)[0]) if args.agents > 1 else 0.)
    summary = dict(status='sampled_feasible_initialization', optimization_run=False,
                   seed=args.seed, agents=args.agents, seconds=elapsed, setup_seconds=setup_seconds,
                   settings=cfg, scene=str(args.scene.resolve()),
                   planner=dict(dt=args.dt, layers=grid.layers+1, cell_size=1.,
                                preferred_speed=args.preferred_speed, vmax=args.vmax,
                                wall_margin=args.wall_margin, pair_margin=args.pair_margin,
                                radius=args.radius, minimum_distance=args.minimum_distance,
                                reservation_substeps=args.reservation_substeps,
                                priority_order=order.tolist()),
                   validation_scope='65 spatial wall samples and the declared reservation/evaluator time nodes; '
                                    'exact linear-edge conflict checks, no continuous spline certificate',
                   previous_attempts=attempts, cpp_motion_max_error=cpp_error,
                   cpp_pair_energy=pair_value,
                   cpp_wall_energy_sum=float(sum(cpp_wall_values)),
                   cpp_range_energy_sum=float(sum(cpp_range_values)),
                   audits=[audits[i] for i in range(args.agents)])
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to replace existing output: {output}')
    output.mkdir(parents=True, exist_ok=True)
    for directory in ('plots', 'animations', 'checks', 'history', 'logs'):
        (output/directory).mkdir()
    (output/'layout.json').write_text(json.dumps(dict(version=1, kind='initialization_only')))
    payload = dict(initial=initial, targets=targets, regimes=labels, times=times,
                   centers=scene['centers'], circle_radius=scene['circle_radius'], beta=scene['beta'])
    np.savez_compressed(output/'fixture.npz', **payload)
    np.savez_compressed(output/'initialization.npz', **payload)
    np.savez_compressed(output/'planned_routes.npz', routes=np.array([plans[i] for i in range(args.agents)]),
                        times=np.linspace(0., args.t1, grid.layers+1), starts=starts, goals=goals)
    (output/'initialization.json').write_text(json.dumps(summary, indent=2)+'\n')
    artifact_path(output, 'fixture_audit.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot_initialization(output, initial, targets, labels, cfg, scene)
    animate(output, args.agents, initial, {}, cfg, targets, scene)
    minimum_pair = min((a['pair_min_distance'] for a in audits.values()
                        if a['pair_min_distance'] is not None), default=float('inf'))
    report = f'''# Space-time A* initialization

Initialization only; no trajectory optimization or energy changes.

| Measure | Value |
| --- | --- |
| Agents / seed | {args.agents} / {args.seed} |
| Physical horizon / layer spacing | {args.t1:g} s / {args.dt:g} s |
| Grid / layers | {grid.shape} / {grid.layers+1} |
| Initialization including failed restarts | {elapsed:.3f} s |
| Minimum sampled wall gap | {min(a['wall_min_gap'] for a in audits.values()):.6g} m |
| Minimum sampled pair centre distance | {minimum_pair:.6g} m (required > {args.minimum_distance:g}) |
| Largest fitted physical speed | {max(a['max_speed'] for a in audits.values()):.6g} m/s |
| Largest actual end-position error | {max(a['endpoint_error'] for a in audits.values()):.6g} m |
| SciPy / production C++ motion discrepancy | {cpp_error:.3g} |

The original occupancy grid is filtered with circle-softmin SDF clearance.
A* reserves accepted fitted trajectories as time-sampled polylines, including
the remainder of the horizon. Its linear-edge conflict test is exact for those
polylines. Spline acceptance checks 65 spatial wall nodes and {len(times)} common
physical-time nodes. This is not a continuous-time spline collision guarantee.

Spatial controls: 15, order 5. Temporal controls: {args.time_controls}, order 4. Temporal fitting
uses monotone controls inside [0.005, 0.995] only during initialization; the
simulation optimizer is unchanged. Spline fitting can exceed the grid speed
limit and need not reproduce an exact waiting plateau or exact arrival time.
Those errors are reported rather than clamped. Priority retries keep endpoints
fixed; all failed restarts are recorded in the audit.
When smoothing introduces a pair conflict, a {args.time_controls-1}-variable constrained
least-squares fit adjusts only initial temporal controls against the same time
samples. It does not change the trajectory optimization energies or solver.

[Full spatial curves](plots/initialization.png) · [Physical speed](plots/initial_speeds.png)
· [Motion GIF](animations/motion_{args.agents}.gif) · [Motion MP4](animations/motion_{args.agents}.mp4)
'''
    (output/'REPORT.md').write_text(report)
    print(json.dumps(dict(output=str(output), seconds=elapsed, pair_min_distance=minimum_pair,
                          max_speed=max(a['max_speed'] for a in audits.values())), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--t1', type=float, required=True)
    parser.add_argument('--agents', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--dt', type=float, default=1.)
    parser.add_argument('--vmax', type=float, default=2.)
    parser.add_argument('--preferred-speed', type=float, default=1.)
    parser.add_argument('--time-controls', type=int, default=7, choices=range(5, 16))
    parser.add_argument('--radius', type=float, default=.12)
    parser.add_argument('--wall-margin', type=float, default=.15)
    parser.add_argument('--minimum-distance', type=float, default=.6)
    parser.add_argument('--pair-margin', type=float, default=.15)
    parser.add_argument('--minimum-length', type=float, default=10.)
    parser.add_argument('--reservation-substeps', type=int, default=10)
    parser.add_argument('--restarts', type=int, default=3)
    build(parser.parse_args())
