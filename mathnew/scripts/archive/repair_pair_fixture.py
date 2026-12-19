"""Construct feasible paired initial states by fitting all initial routes jointly.

This is an initialization fit, separate from the trajectory objective. Geometric
endpoints and temporal controls stay fixed during the feasibility fit. Actual
physical speeds are audited afterward.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from mathnew._cpp import bspline, energy, reparam_curve
from mathnew.scripts.bench_wall_newton import fit_walking_time_controls
from mathnew.scripts.build_pair_fixture import mixed_controls
from mathnew.scripts.build_map2_fixture import field
from mathnew.src.time_domain import validate_time_map
from mathnew.scripts.visualize_curves import plot_initialization
from mathnew.scripts.audit_pair_fixture import audit


def nearby_pairs(points, distance):
    agents, samples, _ = points.shape
    # Different physical times are separated in an additional coordinate.
    # Thus a radius query returns exactly same-time pairs within distance.
    coordinates = np.column_stack((points.reshape(-1, 2),
                         np.tile(2*distance*np.arange(samples), agents)))
    return cKDTree(coordinates).query_pairs(distance, output_type='ndarray')


def repair(args):
    source = Path(args.input)
    fixture = np.load(source/'mixed.npz')
    targets = fixture['targets'].copy()
    reference = fixture['initial'][:, :30].reshape(-1, 15, 2).copy()
    cg = reference.copy()
    categories = fixture['regimes']
    times = np.linspace(0., args.t1, args.samples)
    fitting_times = np.linspace(0., args.t1, 2001)
    if args.resample_geometry:
        u = np.linspace(0., 1., 513)
        M = bspline.basis(u, n=15, k=5)
        inverse = np.linalg.pinv(M[:, 1:-1])
        dense = bspline.basis(np.linspace(0., 1., 4097), n=15, k=5)
        for row in cg:
            points = dense@row
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            desired = np.column_stack([np.interp(u*arc[-1], arc, points[:, a]) for a in range(2)])
            row[1:-1] = inverse@(desired-M[:, :1]*row[0]-M[:, -1:]*row[-1])
        reference = cg.copy()
    if getattr(args, 'resume', None):
        cg = np.load(args.resume)['mixed'][:, :30].reshape(-1,15,2).copy()
        np.testing.assert_array_equal(cg[:,[0,-1]],reference[:,[0,-1]])
    T = bspline.basis(times/args.t1, n=7, k=4)
    wall_basis = bspline.basis(np.linspace(0., 1., 257), n=15, k=5)
    dense_basis = bspline.basis(np.linspace(0., 1., 2001), n=15, k=5)
    geometry = dict(circle_radius=float(fixture['circle_radius']), beta=float(fixture['beta']))
    centers = fixture['centers']
    center_tree = cKDTree(centers)
    sdf_offset = geometry['circle_radius']+np.log(len(centers))/geometry['beta']
    radius = args.minimum_distance+.06
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    walking = np.array([fit_walking_time_controls(row, 1., fitting_times, args.t1) for row in reference])
    mixed = np.array([mixed_controls(row, label, np.random.default_rng(args.seed+i),
                      fitting_times, args.t1, walking[i]) for i, (row, label) in enumerate(zip(reference, categories))])
    controls = dict(mixed=mixed, walking=walking)
    basis = {mode: bspline.basis(cd@T.T, n=15, k=5) for mode, cd in controls.items()}
    for iteration in range(args.rounds+1):
        positions = {mode: np.einsum('aqi,aic->aqc', N, cg) for mode, N in basis.items()}
        overlaps = {}
        for mode, points in positions.items():
            pairs = nearby_pairs(points, args.minimum_distance+.02)
            overlaps[mode] = len(pairs)
        dense_gap = field((dense_basis@cg).reshape(-1, 2), centers,
                            geometry['circle_radius'], geometry['beta'])-.12
        stats = dict(round=iteration, seconds=perf_counter()-started,
                     pairs_below_initial_margin=overlaps, min_wall_gap=float(dense_gap.min()))
        print(json.dumps(stats), flush=True)
        initial = {mode: np.column_stack((cg.reshape(len(cg), -1), cd)) for mode, cd in controls.items()}
        np.savez_compressed(args.output/'checkpoint.npz', **initial)
        with (args.output/'repair.jsonl').open('a') as stream:
            stream.write(json.dumps(stats)+'\n')
        if not any(overlaps.values()) and dense_gap.min()>.025:
            scene = np.load(args.scene)
            np.testing.assert_array_equal(scene['centers'],centers)
            for mode, x in initial.items():
                validate_time_map(x[:, 30:], n_d=7, strict=True)
                labels = categories if mode=='mixed' else np.array(['walking fit 1 m/s']*len(cg))
                np.savez_compressed(args.output/f'{mode}.npz', initial=x, targets=targets,
                    regimes=labels, times=fitting_times, centers=centers, **geometry)
                (args.output/mode).mkdir(exist_ok=True)
                plot_initialization(args.output/mode,x,targets,list(labels),
                    dict(t1=args.t1,n_g=15,n_d=7,k_g=5,k_d=4,v_max=2.),scene)
            result = audit(args.output, t1=args.t1, samples=args.samples,
                           minimum_distance=args.minimum_distance)
            (args.output/'fixture_audit.json').write_text(json.dumps(dict(
                settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                accepted=result),indent=2))
            return

        if iteration==args.rounds:
            break
        progress = perf_counter()
        evaluations = 0

        def objective(free):
            nonlocal progress,evaluations
            evaluations += 1
            x = reference.copy()
            x[:, 1:-1] = free.reshape(len(cg), 13, 2)
            gradient = .02*(x-reference)
            value = .01*np.sum((x-reference)**2)
            for N in basis.values():
                p = np.einsum('aqi,aic->aqc', N, x)
                pairs = nearby_pairs(p, radius)
                flat = p.reshape(-1, 2)
                delta = flat[pairs[:, 0]]-flat[pairs[:, 1]]
                distance = np.linalg.norm(delta, axis=1)
                if np.any(distance==0.):
                    raise ValueError('Coincident initialization points')
                residual = distance-radius
                value += 100.*np.sum(residual**2)
                forces = np.zeros_like(flat)
                pair_force = (200.*residual/distance)[:, None]*delta
                np.add.at(forces, pairs[:, 0], pair_force)
                np.add.at(forces, pairs[:, 1], -pair_force)
                gradient += np.einsum('aqi,aqc->aic', N, forces.reshape(p.shape))
            wall_points = (wall_basis@x).reshape(-1, 2)
            # F >= min(circle distance) - log(number of circles)/beta.
            # Points with this lower bound >= .20 have exactly zero penalty.
            possible = center_tree.query(wall_points)[0]-sdf_offset<.20
            gaps,normal,_ = energy.circle_sdf(wall_points[possible],centers,**geometry)
            active = gaps<.20
            residual = gaps[active]-.20
            value += 1000.*np.sum(residual**2)
            forces = np.zeros_like(wall_points)
            forces[np.flatnonzero(possible)[active]] = (2000.*residual)[:, None]*normal[active]
            gradient += np.einsum('qi,aqc->aic',wall_basis,forces.reshape(len(cg),-1,2))
            if perf_counter()-progress>45.:
                print(f'Initialization fit evaluation {evaluations}: {value:.6g}',flush=True)
                progress=perf_counter()
            return value, gradient[:, 1:-1].ravel()

        fit = minimize(objective, cg[:, 1:-1].ravel(), jac=True, method='L-BFGS-B',
                options=dict(maxiter=args.iterations,ftol=1e-12,gtol=1e-7,maxls=40))
        cg[:, 1:-1] = fit.x.reshape(len(cg),13,2)
        np.savez_compressed(args.output/'checkpoint.npz', **{
            mode: np.column_stack((cg.reshape(len(cg),-1),cd)) for mode,cd in controls.items()})
        print(f'Initialization fit: {fit.nit} steps, residual objective {fit.fun:.6g}', flush=True)
    raise RuntimeError('No feasible paired initialization within the requested fitting rounds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--t1', type=float, required=True)
    parser.add_argument('--seed', type=int, default=20261214)
    parser.add_argument('--samples', type=int, default=1601)
    parser.add_argument('--minimum-distance', type=float, default=.6)
    parser.add_argument('--rounds', type=int, default=12)
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--resample-geometry', action='store_true')
    parser.add_argument('--resume', type=Path)
    repair(parser.parse_args())
