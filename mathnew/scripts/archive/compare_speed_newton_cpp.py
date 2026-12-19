"""Three native C++ energies, global Newton, independent audits and moving-dot animations."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybind11
from scipy.interpolate import BSpline
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew.scripts.visualize_curves import knots, diagnostics, animate
from mathnew._cpp import energy
from mathnew.src.newton import assemble_energy, optimize_joint
from mathnew.src.time_domain import validate_time_map, sampled_time_gaps, time_map_step_size


def audit(old, cg, cd, cfg):
    ng, nd, kg, kd = (cfg[k] for k in ('n_g', 'n_d', 'k_g', 'k_d'))
    t1, samples = cfg['t1'], cfg['speed_samples']
    tau = np.linspace(0., 1., samples)
    temporal = BSpline(knots(nd, kd), np.eye(nd), kd-1)
    T = torch.tensor(temporal(tau)); Tt = torch.tensor(temporal(tau, nu=1)/t1)
    s0 = temporal(tau)@cd
    spatial = BSpline(knots(ng, kg), np.eye(ng), kg-1)
    coefficients = [torch.tensor(spatial(s0, nu=r+1)/math.factorial(r)) for r in range(kg-1)]
    weights = torch.full((samples,), t1/(samples-1), dtype=torch.float64)
    weights[[0, -1]] *= .5
    theta = torch.tensor(np.r_[cg.ravel(), cd], requires_grad=True)
    numerical = {}
    report = {}
    for name in ('new_cpp', 'old_cpp'):
        def reference(z):
            delta = T@z[2*ng:]-torch.tensor(s0)
            Ns = sum(c*delta[:, None]**r for r, c in enumerate(coefficients))
            v = (Ns@z[:2*ng].reshape(ng, 2))*(Tt@z[2*ng:])[:, None]
            if name == 'new_cpp':
                r = v.square().sum(-1)-cfg['v_max']**2
                density = torch.where(r > 0, r**3/3, torch.zeros_like(r))
            else:
                speed = v.norm(dim=-1)
                density = (torch.nn.functional.softplus(cfg['beta']*(speed-cfg['v_max']))/cfg['beta']).square()
            return (weights*density).sum()
        expected = (reference(theta).detach().numpy(),
                    torch.autograd.functional.jacobian(reference, theta).numpy(),
                    torch.autograd.functional.hessian(reference, theta).numpy())
        actual = (energy.speed_energy(cg, cd, t1, samples, v_max=cfg['v_max'], n_g=ng, n_d=nd, k_g=kg, k_d=kd)
                  if name == 'new_cpp' else old.speed_native(cg, cd, t1, samples, cfg['v_max'], cfg['beta'], ng, nd, kg, kd))
        numerical[name] = actual
        errors = {}
        for label, a, b in zip(('value', 'gradient', 'hessian'), actual, expected):
            np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-8)
            errors[label] = dict(max_abs=float(np.max(np.abs(a-b))),
                                 relative_norm=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-300)))
        report[name] = errors
    report['native_model_difference'] = {label: float(np.max(np.abs(a-b))) for label, a, b in
        zip(('value', 'gradient', 'hessian'), numerical['new_cpp'], numerical['old_cpp'])}
    report['initial_speed_energies'] = {name: float(v[0]) for name, v in numerical.items()}
    length_new = energy.squared_length_energy(cg,cd,cfg['length_samples'],n_g=ng,n_d=nd,k=kg)
    length_old = old.length_native(cg,cfg['length_samples'],ng,nd,kg)
    target_point = cg[-1]+np.array([.2,-.3])
    target_new = energy.target_energy(cg,cd,target_point,n_g=ng,n_d=nd)
    target_old = old.target_native_half(cg,target_point,ng,nd,kg)
    for term, new, legacy in (('length',length_new,length_old),('target',target_new,target_old)):
        report[term+'_cross_backend_max_abs'] = {}
        for label,a,b in zip(('value','gradient','hessian'),new,legacy):
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
            report[term+'_cross_backend_max_abs'][label] = float(np.max(np.abs(a-b)))
    return report


def main(args):
    output = args.output; output.mkdir(parents=True, exist_ok=True)
    cfg = dict(n_g=15, n_d=7, k_g=5, k_d=4, t1=2., length_samples=65,
               speed_samples=65, v_max=2., beta=100., length_weight=1., target_weight=10., speed_weight=1.,
               range_activation_distance=1e-2, range_weight=1.)
    domain = dict(n_d=cfg['n_d'], lower=0., upper=1., strict=True,
                  samples=cfg['speed_samples'], t1=cfg['t1'])
    margin = cfg['range_activation_distance']
    assert 0 < margin < .5, f"Invalid initial margin: {margin}"
    legacy = ROOT/'math/cpp'
    sources = [Path(__file__).with_name('energy_cpp_bench.cpp'), *(legacy/n for n in ('bspline.cpp','grid_sdf.cpp','grad_hess_core.cpp'))]
    old = None
    if 'old_cpp' in args.backends:
        with tempfile.TemporaryDirectory(prefix='speed_compare_') as build:
            library = Path(build)/('_energy_cpp_bench'+sysconfig.get_config_var('EXT_SUFFIX'))
            print('Compiling unchanged legacy energy kernels...', flush=True)
            subprocess.run(['c++','-O3','-shared','-std=c++17','-fPIC','-I'+pybind11.get_include(),
                            '-I'+sysconfig.get_path('include'),'-I'+str(legacy), *map(str,sources),'-o',str(library)],check=True)
            spec = importlib.util.spec_from_file_location('_energy_cpp_bench',library)
            old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    ng, nd = cfg['n_g'], cfg['n_d']; D = 2*ng+nd
    ug = knots(ng, cfg['k_g']); ud = knots(nd, cfg['k_d'])
    greville_g = np.array([ug[i+1:i+cfg['k_g']].mean() for i in range(ng)])
    greville_d = np.array([ud[i+1:i+cfg['k_d']].mean() for i in range(nd)])
    initial, targets, regimes = [], [], []
    rng = np.random.default_rng(20261209)
    spatial = BSpline(ug, np.eye(ng), cfg['k_g']-1)
    temporal = BSpline(ud, np.eye(nd), cfg['k_d']-1)
    tau = np.linspace(0., 1., 2001)
    regime_names = ('stop_go', 'stationary', 'near_zero', 'low', 'below_limit',
                    'threshold_below', 'threshold', 'threshold_above', 'moderate', 'severe')
    for i in range(max(args.counts)):
        start = rng.uniform(-10., 10., size=2)
        angle = rng.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        distance = rng.uniform(4.3, 4.7)
        # Independent modes change each curve's shape, beyond translation/rotation.
        modes = np.sin(np.pi*greville_g[:, None]*np.arange(1, 5))
        offsets = modes @ (rng.normal(size=(4, 2))/np.arange(1, 5)[:, None])
        offsets[[0, -1]] = 0.
        cg = (start + (distance*greville_g + .4*offsets[:, 0])[:, None]*direction
              + (1.2*offsets[:, 1])[:, None]*normal)
        increments = np.diff(greville_d)*rng.uniform(.7, 1.3, size=nd-1)
        cd = np.r_[0., np.cumsum(increments)]
        cd /= cd[-1]
        # Construct an interior map; this is initialization, not projection of a trial.
        cd = margin+(1-2*margin)*cd
        regime = regime_names[i % len(regime_names)] if args.initialization == 'mixed-speed' else 'random'
        if regime == 'stationary':
            # One origin case gives exactly zero velocity without roundoff from translation.
            if i == 1:
                start = np.zeros(2)
            cg = np.tile(start, (ng, 1))
        elif regime.startswith('threshold'):
            cd = margin+(1-2*margin)*greville_d
            velocity = cfg['v_max'] + {'threshold_below': -1e-6,
                                      'threshold': 0., 'threshold_above': 1e-6}[regime]
            cg = start + cfg['t1']*velocity/(1-2*margin)*greville_g[:, None]*direction
        elif regime != 'random':
            if regime == 'stop_go':
                cd[1] = margin; cd[-2] = 1-margin
            s = temporal(tau) @ cd
            st = temporal(tau, nu=1) @ cd / cfg['t1']
            peak = np.linalg.norm((spatial(s, nu=1) @ (cg-start))*st[:, None], axis=1).max()
            bounds = {'stop_go': (2.5, 3.5), 'near_zero': (1e-8, 1e-6),
                      'low': (.2, .8), 'below_limit': (1.3, 1.9),
                      'moderate': (2.2, 3.), 'severe': (4., 8.)}
            cg = start + (cg-start)*(rng.uniform(*bounds[regime])/peak)
        initial.append(np.r_[cg.ravel(), cd])
        targets.append(cg[-1].copy())
        regimes.append(regime)
    initial, targets = np.array(initial), np.array(targets)
    validate_time_map(initial[:, 2*ng:], **domain)
    # The independent norm-based AD oracle is evaluated away from zero speed.
    audit_cd = margin+(1-2*margin)*greville_d
    validation = (audit(old,initial[0,:2*ng].reshape(ng,2).copy(),audit_cd,cfg)
                  if old is not None else dict(tests='test_speed_energy.py and test_time_range_energy.py'))
    print('Derivative audit:', json.dumps(validation), flush=True)
    report = dict(settings=cfg, seed=20261209, derivative_audit=validation, runs=[], threads=threadpool_info(),
        scope=f'Global PolySolve Newton/Pardiso, no per-agent solve or interactions. New objective: squared length, target, speed, and IPC time-range barrier. Optional old backend retains its three native energies and has no new barrier. Fixed spatial starts and d0={margin}; all other spatial/time controls, including d_last, are free. Both use strict feasibility at the energy time samples.',
        timing='Single thread; complete solve includes E/g/H, global assembly, line search and sparse solve. Compilation, audits, diagnostics and animation excluded. Three repeats unless overridden; median reported.',
        initialization=('Seeded random starts, headings and curve shapes; identical arrays for both backends. '
                        'Mixed-speed initialization stratifies stationary, near-zero, low, below-limit, '
                        'threshold +/- 1e-6, threshold, moderate/severe overspeed, and stop-go cases. '
                        'Threshold cases use straight paths and linear time maps to isolate the threshold. '
                        'Curved cases are scaled by their densely sampled initial peak speed. '
                        'Stationary cases use constant spatial curves. Targets equal initial spatial endpoints and remain fixed during optimization. '
                        'Some severe cases cannot both reach their targets in 2 s and obey 2 m/s. '
                        'Finite samples cover selected regimes, not the entire continuous domain.'
                        if args.initialization == 'mixed-speed' else
                        'Seeded random starts, headings, four shape modes and temporal increments; all cases initially overspeed.'),
        initialization_mode=args.initialization, backends=args.backends, regimes=regimes,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),*sources, ROOT/'mathnew/cpp/energy.cpp', ROOT/'mathnew/src/newton.py', ROOT/'mathnew/src/time_domain.py']})
    for size in args.counts:
        theta = initial[:size].ravel(); idx = np.arange(size*D).reshape(size,D)
        free = idx[:,np.r_[np.arange(2,2*ng),np.arange(2*ng+1,D)]].ravel()
        final_controls = {}
        info, _, speeds = diagnostics(initial[:size],cfg,targets[:size])
        report[f'initial_{size}'] = info
        coverage = []
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        for regime in dict.fromkeys(regimes[:size]):
            mask = np.array(regimes[:size]) == regime
            v = speeds[mask]
            coverage.append(dict(regime=regime, agents=int(mask.sum()), min_speed=float(v.min()),
                                 max_speed=float(v.max()),
                                 crossing_agents=int(np.sum((v.min(axis=1) < cfg['v_max']-1e-10) &
                                                            (v.max(axis=1) > cfg['v_max']+1e-10)))))
            for j, row in enumerate(v):
                ax.plot(np.linspace(0, cfg['t1'], row.size), row, alpha=.5,
                        color=f'C{regime_names.index(regime) if regime in regime_names else 0}',
                        label=regime if j == 0 else None)
        ax.axhline(cfg['v_max'], color='black', linestyle='--')
        ax.set(xlabel='Time (s)', ylabel='Initial speed (m/s)', title='Initial speed regime coverage')
        ax.legend(ncol=2); fig.savefig(output/f'initial_speeds_{size}.png', dpi=140); plt.close(fig)
        report[f'coverage_{size}'] = coverage
        np.savez_compressed(output/f'initial_{size}.npz', initial=initial[:size], targets=targets[:size], regimes=regimes[:size])
        (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Initial speed coverage:', json.dumps(coverage), flush=True)
        for repeat in range(args.repeats):
            names = args.backends if repeat%2 == 0 else args.backends[::-1]
            for name in names:
                progress = perf_counter(); rejected = 0
                last_rejected_cd = None
                def validate(x):
                    nonlocal rejected, last_rejected_cd
                    if name == 'new_cpp' and cfg['range_weight'] == 0.:
                        return
                    try:
                        validate_time_map(x.reshape(size,D)[:,2*ng:], **domain)
                    except ValueError:
                        rejected += 1
                        last_rejected_cd = x.reshape(size,D)[:,2*ng:].copy()
                        raise
                def objective(x, derivative_order=2):
                    nonlocal progress
                    rows = x.reshape(size,D)
                    if name == 'new_cpp' and not args.scalar_assembly:
                        e, gradient, csc = energy.joint_energy(rows, targets[:size],
                            np.array([cfg['length_weight'], cfg['target_weight'], cfg['speed_weight'], cfg['range_weight']]),
                            t1=cfg['t1'],length_samples=cfg['length_samples'],time_samples=cfg['speed_samples'],
                            v_max=cfg['v_max'],
                            activation_distance=cfg['range_activation_distance'],n_g=ng,n_d=nd,k_g=cfg['k_g'],
                            derivative_order=derivative_order)
                        return e, gradient, sparse.csc_matrix(csc,shape=(theta.size,theta.size)) if derivative_order >= 2 else None
                    def terms():
                        for i,row in enumerate(rows):
                            cg = row[:2*ng].reshape(ng,2); cd = row[2*ng:]
                            if name == 'new_cpp':
                                length = energy.squared_length_energy(cg,cd,cfg['length_samples'],n_g=ng,n_d=nd,k=cfg['k_g'])
                                target = energy.target_energy(cg,cd,targets[i],n_g=ng,n_d=nd)
                                speed = energy.speed_energy(cg,cd,cfg['t1'],cfg['speed_samples'],v_max=cfg['v_max'],n_g=ng,n_d=nd,k_g=cfg['k_g'],k_d=cfg['k_d'])
                            else:
                                length = old.length_native(cg,cfg['length_samples'],ng,nd,cfg['k_g'])
                                target = old.target_native_half(cg,targets[i],ng,nd,cfg['k_g'])
                                speed = old.speed_native(cg,cd,cfg['t1'],cfg['speed_samples'],cfg['v_max'],cfg['beta'],ng,nd,cfg['k_g'],cfg['k_d'])
                            yield idx[i],tuple(a+10*b+c for a,b,c in zip(length,target,speed))
                            if name == 'new_cpp' and cfg['range_weight'] != 0.:
                                barrier = energy.time_range_energy(cg,cd,cfg['t1'],cfg['speed_samples'],
                                    activation_distance=cfg['range_activation_distance'],
                                    n_g=ng,n_d=nd)
                                yield idx[i],tuple(cfg['range_weight']*a for a in barrier)
                    result = assemble_energy(terms(),theta.size)
                    if perf_counter()-progress > 20:
                        print(f'{size} {name}: trial E={result[0]:.8g}, grad_inf={np.max(np.abs(result[1][free])):.3g}',flush=True)
                        progress = perf_counter()
                    return result
                validate(theta)
                objective(theta)
                rejected = 0
                begin = perf_counter()
                step_stats = dict(calls=0, limited_calls=0, minimum_fraction=1.)
                def step_size(x0, x1):
                    alpha = time_map_step_size(x0.reshape(size,D)[:,2*ng:],
                                               x1.reshape(size,D)[:,2*ng:], **domain)
                    step_stats['calls'] += 1
                    step_stats['limited_calls'] += int(alpha < 1.)
                    step_stats['minimum_fraction'] = min(step_stats['minimum_fraction'], alpha)
                    return alpha
                result = optimize_joint(theta,objective,free,validate=validate,
                                        step_size=step_size if name == 'new_cpp' and cfg['range_weight'] != 0. else None,
                                        derivative_orders=name == 'new_cpp' and not args.scalar_assembly)
                seconds = perf_counter()-begin
                final = result.pop('parameters').reshape(size,D)
                try:
                    validate_time_map(final[:,2*ng:], **domain)
                    diag, _, _ = diagnostics(final,cfg,targets[:size])
                    diag['valid_dense_time_map'] = True
                    lower, upper_gap = sampled_time_gaps(final[:,2*ng:], n_d=nd,
                        samples=cfg['speed_samples'], t1=cfg['t1'])
                    diag.update(valid_sampled_time_map=True, min_g=float(lower.min()),
                                max_g=float(1-upper_gap.min()))
                except ValueError as error:
                    # Preserve failed validation and continue the other backend.
                    diag = dict(valid_dense_time_map=False, error=str(error), max_speed=None)
                fixed = np.setdiff1d(np.arange(theta.size),free)
                np.testing.assert_array_equal(final.ravel()[fixed],theta[fixed])
                domain_failure = None
                if last_rejected_cd is not None:
                    lower_values, upper_values = sampled_time_gaps(last_rejected_cd, n_d=nd,
                        samples=cfg['speed_samples'], t1=cfg['t1'])
                    lower, upper_gap = lower_values.min(axis=-1), upper_values.min(axis=-1)
                    bad = np.flatnonzero((lower <= 0) | (upper_gap <= 0))
                    domain_failure = dict(agent_indices_zero_based=bad.tolist(),
                        min_lower_gap=[float(lower[i]) for i in bad],
                        min_upper_gap=[float(upper_gap[i]) for i in bad])
                row = dict(agents=size,backend=name,repeat=repeat+1,seconds=seconds,
                           max_step_size=step_stats,
                           assembly='scalar_python' if args.scalar_assembly or name != 'new_cpp' else 'batch_cpp',
                           rejected_domain_evaluations=rejected,last_rejected_time_maps=domain_failure,
                           diagnostics=diag,**result)
                report['runs'].append(row); final_controls[name] = final
                (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
                print(f'{size} {name} repeat {repeat+1}: {seconds:.4f}s, {result["status"]}, {result["iterations"]} steps, grad={result["history"][-1]["gradient_norm"]:.3g}, diagnostics={diag}',flush=True)
        np.savez_compressed(output/f'controls_{size}.npz',initial=initial[:size],targets=targets[:size],**final_controls)
        if not args.skip_animation:
            animate(output,size,initial[:size],final_controls,cfg,targets[:size])
    lines = ['# Newton optimization with an interior time map','',report['scope'],'',report['initialization'],'',report['timing'],'',
             f'Settings: `{cfg}`. Same global full-stage PolySolve tolerances: absolute gradient 1e-6, relative gradient 1e-10, Newton decrement 1e-8, iteration cap 1000. Only spatial P0 and temporal d0 are fixed; the final time control is free. Both backends validate the time-map at the energy sample nodes before evaluating energy.','',
             'New speed density: `(max(v*v - 4, 0))**3/3`. Old configured box density: `(softplus(100*(v-2))/100)**2`. Their values and derivatives are intentionally different. No legacy energy implementation was modified.','',
             '| Agents | Backend | Median seconds | Seconds (all repeats) | Newton steps | Solver status | Valid dense time map | Max dense speed |',
             '|---:|---|---:|---|---|---|---|---:|']
    for size in args.counts:
        for name in args.backends:
            rows = [r for r in report['runs'] if r['agents']==size and r['backend']==name]
            lines.append(f'| {size} | {name} | {np.median([r["seconds"] for r in rows]):.4f} | '+
                         ' / '.join(f'{r["seconds"]:.4f}' for r in rows)+' | '+
                         ', '.join(str(r['iterations']) for r in rows)+' | '+', '.join(r['status'] for r in rows)+
                         f' | {rows[-1]["diagnostics"]["valid_dense_time_map"]} | {rows[-1]["diagnostics"]["max_speed"]} |')
    for row in report['runs']:
        if not row['diagnostics']['valid_dense_time_map']:
            lines += ['', f'{row["backend"]}, {row["agents"]} agents, repeat {row["repeat"]}: '
                      + row['diagnostics']['error'] + '. This is not a valid converged trajectory.']
    lines += ['', '## Verification','',
              'SymPy verifies the density derivatives, general control chain rule and C2 threshold limits in test_speed_energy.py. Autograd is used only as an independent SciPy-polynomial test oracle. Both native speed models are checked against their own mathematical definitions; cross-model differences are recorded in results.json.',
              '', '```json', json.dumps(validation,indent=2), '```','',
              'The solver rejects out-of-domain g values at the energy sample nodes. Checks precede E/g/H. No controls are clipped. Speed diagnostics still use 2001 time samples; their speed maxima are not certified continuous-time bounds.',
              'The status converged denotes the absolute gradient criterion; other native stop criteria are named explicitly. Failed line searches retain the last accepted iterate and error message. These are different objectives, so total time is not a like-for-like kernel speedup.',
              '', '## Motion animations','',
              'Dots move with physical time using p(t)=gamma(g(t)). Grey curves show the paths; red dots exceed 2 m/s, blue dots do not. Crosses mark targets. This animates before/after trajectories, not optimizer iterations.']
    for size in args.counts:
        lines += ['', f'## Initial speed coverage: {size} agents', '',
                  '| Regime | Agents | Minimum speed | Maximum speed | Crossing agents |',
                  '|---|---:|---:|---:|---:|']
        for row in report[f'coverage_{size}']:
            lines.append(f'| {row["regime"]} | {row["agents"]} | {row["min_speed"]:.9g} | {row["max_speed"]:.9g} | {row["crossing_agents"]} |')
        lines += ['', f'![Initial speeds](initial_speeds_{size}.png)']
    if not args.skip_animation:
        for size in args.counts:
            lines += ['',f'### {size} agents','',f'![Motion](motion_{size}.gif)','',f'[MP4](motion_{size}.mp4)',
                      '',f'![Speed](speed_{size}.png)']
    lines += ['', '## Continuous step checks', '',
              '| Agents | Repeat | max_step_size calls | Limited calls | Minimum fraction | Rejected domain trials |',
              '|---:|---:|---:|---:|---:|---:|']
    for row in report['runs']:
        step = row['max_step_size']
        lines.append(f'| {row["agents"]} | {row["repeat"]} | {step["calls"]} | {step["limited_calls"]} | '
                     f'{step["minimum_fraction"]} | {row["rejected_domain_evaluations"]} |')
    lines += ['', 'PolySolve performs invalid-value backtracking before its max_step_size hook. '
              'A returned fraction of 1 therefore means the already backtracked trial is feasible; '
              'the rejected-domain counter records earlier sampled-range failures.']
    lines += ['', 'Reproduce:', '', '```bash',
              'LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python mathnew/scripts/compare_speed_newton_cpp.py '
              + '--counts ' + ' '.join(map(str,args.counts)) + f' --repeats {args.repeats} --initialization {args.initialization} --backends ' + ' '.join(args.backends)
              + (' --skip-animation' if args.skip_animation else '')
              + (' --scalar-assembly' if args.scalar_assembly else ''), '```']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts',nargs='+',type=int,default=[1,100])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--backends',nargs='+',choices=['new_cpp','old_cpp'],default=['new_cpp'])
    parser.add_argument('--initialization',choices=['random', 'mixed-speed'],default='mixed-speed')
    parser.add_argument('--output',type=Path,default=ROOT/'mathnew/results/time_range_cpp')
    parser.add_argument('--skip-animation', action='store_true')
    parser.add_argument('--scalar-assembly', action='store_true', help='Reference: per-agent calls, Python assembly, always E/g/H')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args)
