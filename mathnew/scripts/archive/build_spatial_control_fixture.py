"""Matched spatial-only A* baseline; no time layers or reservations.

Use the same endpoints and spline fitter as build_spacetime_fixture. A local
geometry fit repairs initial overlaps, following build_pair_fixture's approach;
it is initialization work, not a change to the joint optimizer or its energies.
"""
import argparse
import heapq
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize

from mathnew._cpp import bspline, energy
from mathnew.src.spacetime_init import SpaceTimeGrid, Plan, circle_field, fit_plan, motion, audit_fit, fit_reserved_timing
from mathnew.scripts.build_spacetime_fixture import choose_endpoints
from mathnew.scripts.bench_wall_newton import fit_walking_time_controls


def spatial_path(grid, start, goal):
    queue = [(0., 0., int(start))]
    costs = {int(start): 0.}
    parent = {}
    expanded = 0
    while queue:
        _, distance, node = heapq.heappop(queue)
        if distance != costs[node]:
            continue
        expanded += 1
        if node == goal:
            route = [node]
            while route[-1] != start:
                route.append(parent[route[-1]])
            return grid.points[route[::-1]], expanded
        for other, _, length in grid.edges[node]:
            if other == node:
                continue
            candidate = distance+length
            if candidate < costs.get(other, np.inf):
                costs[other], parent[other] = candidate, node
                heuristic = np.linalg.norm(grid.points[other]-grid.points[goal])
                heapq.heappush(queue, (candidate+heuristic, candidate, other))
    raise RuntimeError('No spatial path for the fixed endpoints')


def repair_geometry(cg, cd, previous, times, scene, *, t1, n_d):
    # Preserve both geometric endpoints and the actual positions at g=.005,.995.
    Z = null_space(bspline.basis(np.array([0., .005, .995, 1.]), n=15, k=5))
    T = bspline.basis(times/t1, n=n_d, k=4)
    N = bspline.basis(T@cd, n=15, k=5)
    W = bspline.basis(np.linspace(0., 1., 65), n=15, k=5)
    prior = np.asarray(previous)
    def objective(z):
        displacement = Z@z.reshape(-1, 2)
        x = cg+displacement
        value = .01*np.sum(displacement**2)
        gradient = .02*displacement
        if len(prior):
            delta = (N@x)[None]-prior
            rho = np.linalg.norm(delta, axis=-1)
            active = rho < .66
            if np.any(rho[active] == 0.):
                raise ValueError('Coincident baseline fit points')
            residual = rho[active]-.66
            value += 100.*np.sum(residual**2)
            forces = np.zeros_like(delta)
            forces[active] = (200.*residual/rho[active])[:, None]*delta[active]
            gradient += N.T@forces.sum(axis=0)
        gap, normal, _ = energy.circle_sdf(np.ascontiguousarray(W@x), scene['centers'],
            circle_radius=float(scene['circle_radius']), beta=float(scene['beta']))
        active = gap < .22
        residual = gap[active]-.22
        value += 1000.*np.sum(residual**2)
        gradient += W[active].T@((2000.*residual)[:, None]*normal[active])
        return value, (Z.T@gradient).ravel()
    result = minimize(objective, np.zeros(Z.shape[1]*2), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=500, ftol=1e-13, gtol=1e-8, maxls=40))
    return cg+Z@result.x.reshape(-1, 2), dict(iterations=int(result.nit),
        success=bool(result.success), message=str(result.message), residual=float(result.fun))


def build(args):
    started = perf_counter()
    scene = dict(np.load(args.scene))
    sdf = lambda p: circle_field(p, scene['centers'], float(scene['circle_radius']), float(scene['beta']))
    grid = SpaceTimeGrid(scene['occupancy'], sdf, t1=args.t1, pair_margin=.15)
    starts, goals = choose_endpoints(grid, np.random.default_rng(args.seed), args.agents)
    times = grid.reservation_times
    fitting_times = np.linspace(0., args.t1, 2001)
    args.output.mkdir(parents=True, exist_ok=True)
    order = list(range(args.agents))
    failed_attempts = []
    for restart in range(4):
        rows, previous, audits = {}, [], {}
        failed = None
        for agent in order:
            start, goal = starts[agent], goals[agent]
            path, expanded = spatial_path(grid, start, goal)
            cg, _ = fit_plan(Plan(path, len(path)-1, 0., expanded), t1=args.t1, n_d=args.time_controls)
            reference = cg.copy()
            repairs = []
            cd = fit_walking_time_controls(cg, 1., fitting_times, args.t1, n_d=args.time_controls)
            for cycle in range(13):
                check = audit_fit(cg, cd, t1=args.t1, sdf=sdf, previous=previous, times=times)
                if check['legal']:
                    break
                if cycle == 4:
                    try:
                        candidate, info = fit_reserved_timing(reference, cd, previous, times, t1=args.t1)
                        cg, cd = reference.copy(), candidate
                        repairs.append(dict(temporal_fallback=info))
                        continue
                    except RuntimeError as error:
                        repairs.append(dict(temporal_fallback_failed=str(error)))
                if cycle == 12:
                    failed = dict(agent=agent, check=check, repairs=repairs,
                        cumulative_seconds=perf_counter()-started, priority_order=order.copy())
                    break
                cg, repair = repair_geometry(cg, cd, previous, times, scene, t1=args.t1, n_d=args.time_controls)
                repairs.append(repair)
            if failed is not None:
                failed_attempts.append(failed)
                # Retry the same endpoints, with the conflicting agent fitted first.
                order.remove(agent); order.insert(0, agent)
                print(f'restart {restart}: local feasibility fit failed for agent {agent}; retry priority', flush=True)
                break
            previous.append(motion(cg, cd, times, args.t1)[0])
            rows[agent] = np.r_[cg.ravel(), cd]
            check.update(agent=agent, repairs=repairs, expanded_states=expanded,
                max_control_displacement=float(np.linalg.norm(cg-reference, axis=1).max()))
            audits[agent] = check
            print(f'restart {restart}: {len(rows)}/{args.agents}; agent {agent}; repairs {len(repairs)}; {perf_counter()-started:.2f}s', flush=True)
        if failed is None:
            break
    if failed is not None:
        failure = dict(status='initialization_failed', agents=args.agents,
                       seconds=perf_counter()-started, failed_attempts=failed_attempts)
        (args.output/'failure.json').write_text(json.dumps(failure, indent=2)+'\n')
        raise RuntimeError(json.dumps(failure))
    elapsed = perf_counter()-started
    controls = np.array([rows[i] for i in range(args.agents)])
    audits = [audits[i] for i in range(args.agents)]
    energy.pair_collision_energy(controls, t1=args.t1, samples=len(times),
        minimum_distance=.6, n_g=15, n_d=args.time_controls, k_g=5, derivative_order=0)
    np.savez_compressed(args.output/'fixture.npz', initial=controls, targets=grid.points[goals],
        regimes=['spatial A* + walking fit + geometry feasibility repair']*args.agents,
        times=times, centers=scene['centers'], circle_radius=scene['circle_radius'], beta=scene['beta'])
    summary=dict(status='sampled_feasible_initialization', seconds=elapsed, agents=args.agents,
        seed=args.seed, t1=args.t1, time_controls=args.time_controls, starts=starts.tolist(),
        goals=goals.tolist(), audits=audits, mode='spatial_only', priority_order=order, failed_attempts=failed_attempts,
        note='No space-time graph search; local geometry/timing feasibility repairs and priority retries included in initialization cost.')
    (args.output/'initialization.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(dict(seconds=elapsed, agents=args.agents, status=summary['status'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--agents', type=int, required=True)
    p.add_argument('--seed', type=int, default=20261216)
    p.add_argument('--t1', type=float, required=True)
    p.add_argument('--time-controls', type=int, default=15)
    build(p.parse_args())
