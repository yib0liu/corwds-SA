"""Construct A* curves legal for both mixed and walking time controls.

Repair overlapping candidates with their geometric endpoints fixed, then refit
physical speeds through temporal controls. Accept only verified feasible routes.
This construction changes the initialization, not the optimization objective.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq, minimize

from mathnew._cpp import reparam_curve, bspline, energy
from mathnew.src.time_domain import validate_time_map
from mathnew.scripts.build_map2_fixture import spatial_routes, field
from mathnew.scripts.bench_wall_newton import fit_time_controls, fit_walking_time_controls
from mathnew.scripts.visualize_curves import plot_initialization


def mixed_controls(cg, category, rng, times, t1, walking):
    if category == 'walking':
        return walking.copy()
    if category == 'stationary':
        return np.full(7, .005)
    if category in ('slow', 'stop_go', 'threshold'):
        return fit_time_controls(cg, dict(slow=.25, stop_go=1.5, threshold=1.999)[category],
                                 category == 'stop_go', rng, times, t1)
    if category == 'backward':
        return np.array([.005, .7, .95, .2, .1, .6, .995])
    if category == 'full_progress':
        return .005+.99*np.array([0., 1/12, 1/4, 1/2, 3/4, 11/12, 1.])
    template = np.full(7, .005)
    template[1 if category == 'overspeed_early' else -1:] = .995
    requested = 3. if category == 'overspeed_early' else 4.
    def peak(scale):
        v = reparam_curve.evaluate(times, cg, .005+scale*(template-.005), t1,
                                  n_g=15, n_d=7, k_g=5)[1]
        return np.linalg.norm(v, axis=1).max()
    if peak(1.) < requested:
        raise ValueError('Requested overspeed unavailable for this spatial route')
    scale = brentq(lambda scale: peak(scale)-requested, 0., 1., xtol=1e-14)
    return .005+scale*(template-.005)


def repair_candidate(cg, controls, positions, scene, times, t1, distance):
    """Fit one initial route away from overlaps; retain its geometric endpoints.

    This feasibility construction has an overlap penalty, not the simulation's
    log barrier. No invalid point is passed to a log barrier or clamped. Only a
    subsequently verified feasible route is accepted into the actual problem.
    """
    T = bspline.basis(times/t1, n=7, k=4)
    N = {mode: bspline.basis(T@cd, n=15, k=5) for mode, cd in controls.items()}
    W = bspline.basis(np.linspace(0., 1., 65), n=15, k=5)
    previous = {mode: np.array(points) for mode, points in positions.items()}
    reference = cg.copy()
    def objective(free):
        x = reference.copy(); x[1:-1] = free.reshape(-1, 2)
        gradient = .02*(x-reference)
        value = .01*np.sum((x-reference)**2)
        for mode, basis in N.items():
            delta = (basis@x)[None, :, :]-previous[mode]
            rho = np.linalg.norm(delta, axis=-1)
            active = rho<distance+.06
            if np.any(rho[active] == 0.):
                raise ValueError('Coincident initialization points need a different route')
            residual = rho[active]-(distance+.06)
            value += 100.*np.sum(residual**2)
            force = np.zeros_like(delta)
            force[active] = (200.*residual/rho[active])[:, None]*delta[active]
            gradient += basis.T@force.sum(axis=0)
        gap, normal, _ = energy.circle_sdf(W@x, scene['centers'],
                       circle_radius=float(scene['circle_radius']), beta=float(scene['beta']))
        active = gap<.18
        residual = gap[active]-.18
        value += 1000.*np.sum(residual**2)
        gradient += W[active].T@((2000.*residual)[:, None]*normal[active])
        return value, gradient[1:-1].ravel()
    fit = minimize(objective, cg[1:-1].ravel(), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=300, ftol=1e-12, gtol=1e-7, maxls=40))
    result = cg.copy(); result[1:-1] = fit.x.reshape(-1, 2)
    return result


def build(args):
    scene = np.load(args.scene)
    rng = np.random.default_rng(args.seed)
    time_rng = np.random.default_rng(args.seed+1)
    names = np.array(['walking', 'walking', 'stationary', 'slow', 'stop_go',
                      'threshold', 'overspeed_early', 'overspeed_late', 'backward', 'full_progress'])
    categories = names[rng.permutation(np.arange(args.agents)%len(names))]
    route_seed = getattr(args, 'route_seed', None)
    route_rng = rng if route_seed is None else np.random.default_rng(route_seed)
    times = np.linspace(0., args.t1, args.samples)
    fit_times = np.linspace(0., args.t1, 2001)
    rows = {mode: [] for mode in ('mixed', 'walking')}
    positions = {mode: [] for mode in rows}
    audits = []
    if args.resume:
        saved = np.load(args.resume)
        for mode in rows:
            rows[mode] = list(saved[mode])
            positions[mode] = [reparam_curve.evaluate(times, row[:30].reshape(15, 2), row[30:],
                                                     args.t1, n_g=15, n_d=7, k_g=5)[0] for row in rows[mode]]
        audits = [dict(agent=i, category=categories[i], resumed_from=str(args.resume))
                  for i in range(len(rows['mixed']))]
    dense_basis = bspline.basis(np.linspace(0., 1., 2001), n=15, k=5)
    sampled_basis = bspline.basis(np.linspace(0., 1., 65), n=15, k=5)
    started = perf_counter()
    for candidate, (cg, audit) in enumerate(spatial_routes(scene, route_rng, args.max_candidates*50), 1):
        i = len(audits)
        if i == args.agents:
            break
        if candidate > args.max_candidates:
            raise RuntimeError(f'Only {i}/{args.agents} accepted after {candidate-1} legal routes')
        # Reject nearby starts/targets cheaply; the full test below is decisive.
        if rows['walking']:
            previous = np.array(rows['walking'])[:, :30].reshape(-1, 15, 2)
            if np.min(np.linalg.norm(previous[:, 0]-cg[0], axis=1)) < args.minimum_distance+.1:
                continue
            if np.min(np.linalg.norm(previous[:, -1]-cg[-1], axis=1)) < args.minimum_distance+.1:
                continue
        original = cg.copy()
        profile_seed = time_rng.integers(2**32)
        clearance = dict(mixed=0., walking=0.)
        for repairs in range(6):
            try:
                walk = fit_walking_time_controls(cg, 1., fit_times, args.t1)
                mixed = mixed_controls(cg, categories[i], np.random.default_rng(profile_seed), fit_times, args.t1, walk)
                controls = dict(mixed=mixed, walking=walk)
                point = {mode: reparam_curve.evaluate(times, cg, cd, args.t1,
                                                     n_g=15, n_d=7, k_g=5)[0]
                         for mode, cd in controls.items()}
                for mode in rows:
                    clearance[mode] = (float(np.linalg.norm(np.array(positions[mode])-point[mode], axis=-1).min())
                                       if positions[mode] else float('inf'))
                if min(clearance.values()) > args.minimum_distance+args.initial_margin:
                    break
                cg = repair_candidate(cg, controls, positions, scene, times, args.t1, args.minimum_distance)
            except (ValueError, RuntimeError):
                clearance = dict(mixed=0., walking=0.)
                break
        if min(clearance.values()) <= args.minimum_distance+args.initial_margin:
            if candidate%100 == 0:
                print(f'{i}/{args.agents} accepted; {candidate} legal route candidates', flush=True)
            continue
        dense_gap = field(dense_basis@cg, scene['centers'], float(scene['circle_radius']), float(scene['beta']))-.12
        if dense_gap.min()<=.025:
            continue
        audit.update(repair_cycles=repairs, maximum_control_displacement=float(np.linalg.norm(cg-original, axis=1).max()),
                     dense_min_gap=float(dense_gap.min()),
                     spatial_length=float(np.linalg.norm(np.diff(dense_basis@cg, axis=0), axis=1).sum()))
        sampled_gap = field(sampled_basis@cg, scene['centers'], float(scene['circle_radius']), float(scene['beta']))-.12
        audit.update(sampled_min_gap=float(sampled_gap.min()), wall_initially_active=bool(sampled_gap.min()<.3))
        for mode in rows:
            rows[mode].append(np.r_[cg.ravel(), controls[mode]])
            positions[mode].append(point[mode])
        audits.append(dict(agent=i, category=categories[i], candidate=candidate,
                           pair_distance={k: v if np.isfinite(v) else None for k, v in clearance.items()}, **audit))
        print(f'{len(audits)}/{args.agents} accepted; {candidate} candidates; {perf_counter()-started:.1f}s', flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output/'candidate_checkpoint.pending.npz',
                            mixed=np.array(rows['mixed']), walking=np.array(rows['walking']))
        (args.output/'candidate_checkpoint.pending.npz').replace(args.output/'candidate_checkpoint.npz')
        (args.output/'candidate_checkpoint.json').write_text(json.dumps(audits, indent=2))
        if len(audits) == args.agents:
            break
    for mode in rows:
        initial = np.array(rows[mode])
        validate_time_map(initial[:, 30:], n_d=7, strict=True)
        targets = initial[:, :30].reshape(-1, 15, 2)[:, -1].copy()
        labels = categories.tolist() if mode == 'mixed' else ['walking fit 1 m/s']*args.agents
        np.savez_compressed(args.output/f'{mode}.npz', initial=initial, targets=targets,
                            regimes=labels, times=fit_times, centers=scene['centers'],
                            circle_radius=scene['circle_radius'], beta=scene['beta'])
        (args.output/mode).mkdir(parents=True, exist_ok=True)
        plot_initialization(args.output/mode, initial, targets, labels,
                            dict(t1=args.t1, n_g=15, n_d=7, k_g=5, k_d=4, v_max=2.), scene)
    summary = dict(seed=args.seed, route_seed=route_seed, agents=args.agents, t1=args.t1, samples=args.samples,
                   minimum_distance=args.minimum_distance, initial_margin=args.initial_margin,
                   scene=str(args.scene), seconds=perf_counter()-started, routes=audits)
    (args.output/'fixture_audit.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--route-seed', type=int, help='Optional independent route proposals; preserves speed categories')
    parser.add_argument('--agents', type=int, default=100)
    parser.add_argument('--t1', type=float, required=True)
    parser.add_argument('--samples', type=int, default=401)
    parser.add_argument('--minimum-distance', type=float, default=.6)
    parser.add_argument('--initial-margin', type=float, default=.02)
    parser.add_argument('--max-candidates', type=int, default=30000)
    parser.add_argument('--resume', type=Path)
    build(parser.parse_args())
