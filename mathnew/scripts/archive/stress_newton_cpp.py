"""Independent or global sparse Newton: new / native old C++ squared-chord energies (smooth is optional).

Joint mode scatters all terms into one Hessian and uses one global solve/search.
It reuses the independent-mode saved fixtures. No interaction energies yet.
Legacy length remains squared chords; target is scaled by 0.5.
"""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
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
import yaml
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew._cpp import energy
from mathnew.src.newton import assemble_energy, optimize, optimize_joint


def solve(cg, cd, target, backend, old, settings, epsilon):
    calls = 0
    ng, nd, k, samples = (settings[key] for key in ('n_g', 'n_d', 'k', 'samples'))
    def objective(c):
        nonlocal calls
        calls += 1
        if backend == 'new_cpp':
            a = (energy.squared_length_energy(c, cd, samples, n_g=ng, n_d=nd, k=k) if epsilon is None
                 else energy.smooth_length_energy(c, cd, samples, epsilon, n_g=ng, n_d=nd, k=k))
            b = energy.target_energy(c, cd, target, n_g=ng, n_d=nd)
        else:
            a = old.length_native(c, samples, ng, nd, k)
            b = old.target_native_half(c, target, ng, nd, k)
        return tuple(x+settings['target_weight']*y for x, y in zip(a, b))
    start = perf_counter()
    result = optimize(cg, cd, target, objective=objective, **settings)
    elapsed = perf_counter()-start
    return result, calls, elapsed


def run_joint(args, old, settings, epsilon):
    fixture_path = ROOT/'mathnew/results/stress_newton_cpp/fixtures.npz'
    fixture = np.load(fixture_path)
    ng, nd, k, samples = (settings[key] for key in ('n_g', 'n_d', 'k', 'samples'))
    dimension = 2*ng+nd
    knots = [0.]*k+[j/(ng-k+1) for j in range(1, ng-k+1)]+[1.]*k
    B = np.diff(BSpline(knots, np.eye(ng), k-1)(np.linspace(0., 1., samples)), axis=0)
    report = dict(settings=settings, epsilon=epsilon, repeats=args.repeats,
        fixture=str(fixture_path.relative_to(ROOT)),
        fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        threads=threadpool_info(), runs=[],
        method='Full global COO scatter-add -> CSC; free-variable restriction; PolySolve Newton with Eigen::PardisoLDLT. Exact full-stage options read from math/config.yml as used by math/optimizer5.py. No manually added gradient-dependent damping.',
        scope='New C++ squared chords by default (smoothed if epsilon is supplied) versus unchanged old C++ squared chords; both use weight-10 half-squared endpoint distance. Shared Python global optimizer/assembly, single thread. Time controls and initial spatial points fixed. No interactions yet.',
        timing='Completed repeats are listed per row; backend order alternates; compilation, fixtures, checks and file IO excluded. Objective time includes C++ E/g/H, Python dispatch and global sparse assembly. Solver overhead includes free slicing, Python/native callback conversion, global Pardiso solve, PolySolve control flow and configuration loading; it is not a pure linear-solve timer.')
    report['cpu'] = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith('model name'))
    report['numpy'] = np.__version__
    report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), ROOT/'mathnew/src/newton.py',
                  Path(__file__).with_name('energy_cpp_bench.cpp'),
                  ROOT/'mathnew/cpp/energy.cpp', ROOT/'math/cpp/grad_hess_core.cpp']}
    for size in args.counts:
        initial = fixture['initial'][:size].copy()
        targets = fixture['target'][:size].copy()
        assert len(initial) == size, f'Expected {size} saved agents, got {len(initial)}'
        theta = np.column_stack((initial.reshape(size, 2*ng), np.tile(fixture['c_d'], (size, 1)))).ravel()
        indices = np.arange(size*dimension).reshape(size, dimension)
        free = indices[:, 2:2*ng].ravel()
        distances = np.linalg.norm(targets-initial[:, 0], axis=1)
        m = samples-1
        radii = 10*distances/(10+2/m)
        minimum = radii**2/m+5*(radii-distances)**2
        references = {'new_cpp': minimum, 'old_cpp': minimum}
        if epsilon is not None:
            radii = np.array([brentq(lambda r: r/np.hypot(r, m*epsilon)+10*(r-d), 0., d) for d in distances])
            references['new_cpp'] = m*(np.hypot(radii/m, epsilon)-epsilon)+5*(radii-distances)**2
        for repeat in range(args.repeats):
            for backend in (args.backends if repeat % 2 == 0 else args.backends[::-1]):
                calls = 0
                cpp_seconds = 0.0
                last_progress = perf_counter()

                def objective(x):
                    nonlocal calls, last_progress
                    calls += 1
                    controls = x.reshape(size, dimension)

                    def terms():
                        nonlocal cpp_seconds
                        for i in range(size):
                            cg = controls[i, :2*ng].reshape(ng, 2)
                            cd = controls[i, 2*ng:]
                            before = perf_counter()
                            if backend == 'new_cpp':
                                a = (energy.squared_length_energy(cg, cd, samples, n_g=ng, n_d=nd, k=k) if epsilon is None
                                     else energy.smooth_length_energy(cg, cd, samples, epsilon, n_g=ng, n_d=nd, k=k))
                                b = energy.target_energy(cg, cd, targets[i], n_g=ng, n_d=nd)
                            else:
                                a = old.length_native(cg, samples, ng, nd, k)
                                b = old.target_native_half(cg, targets[i], ng, nd, k)
                            cpp_seconds += perf_counter()-before
                            yield indices[i], a
                            yield indices[i], tuple(settings['target_weight']*v for v in b)

                    result = assemble_energy(terms(), size*dimension)
                    now = perf_counter()
                    if now-last_progress >= 20:
                        print(f'Joint {size} {backend} repeat {repeat+1}: eval {calls}, E={result[0]:.9g}, |grad|inf={np.max(np.abs(result[1][free])):.3g}', flush=True)
                        last_progress = now
                    return result

                # Warm up native calls/assembly outside each complete-solve timing.
                objective(theta)
                cpp_seconds = 0.0
                calls = 0
                before = perf_counter()
                result = optimize_joint(theta, objective, free)
                elapsed = perf_counter()-before
                final = result.pop('parameters').reshape(size, dimension)
                cg = final[:, :2*ng].reshape(size, ng, 2)
                delta = np.einsum('ji,aik->ajk', B, cg-initial[:, :1])
                squared = np.sum(delta**2, axis=2)
                if backend == 'new_cpp' and epsilon is not None:
                    q = np.sqrt(squared+epsilon**2)
                    values = np.sum(squared/(q+epsilon), axis=1)
                    gradients = np.einsum('ji,ajk->aik', B, delta/q[:, :, None])
                else:
                    values = np.sum(squared, axis=1)
                    gradients = 2*np.einsum('ji,ajk->aik', B, delta)
                values += 5*np.sum((cg[:, -1]-targets)**2, axis=1)
                gradients[:, -1] += 10*(cg[:, -1]-targets)
                gradient_inf = np.max(np.abs(gradients[:, 1:]), axis=(1, 2))
                gap = values-references[backend]
                np.testing.assert_array_equal(cg[:, 0], initial[:, 0])
                np.testing.assert_array_equal(final[:, 2*ng:], theta.reshape(size, dimension)[:, 2*ng:])
                np.testing.assert_allclose(values.sum(), result['value'], rtol=1e-12, atol=1e-10)
                np.testing.assert_allclose(gradient_inf.max(), result['history'][-1]['gradient_inf'], rtol=1e-4, atol=1e-10)
                assert np.all(gap >= -1e-9), f'Energy below analytic minimum: {gap.min()}'
                assert values.sum() <= result['history'][0]['value'], 'Final energy exceeds initial energy'
                if result['status'] == 'converged':
                    assert gradient_inf.max() <= settings['gradient_tolerance']+1e-10, gradient_inf.max()
                    assert gap.max() <= 1e-6, gap.max()
                result.update(agents=size, backend=backend, repeat=repeat+1, seconds=elapsed,
                    cpp_seconds=cpp_seconds,
                    assembly_dispatch_seconds=result['timings']['objective_seconds']-cpp_seconds,
                    full_dimension=dimension*size, free_dimension=int(free.size),
                    agents_meeting_gradient_tolerance=int(np.sum(gradient_inf <= settings['gradient_tolerance'])),
                    gradient_inf=float(gradient_inf.max()),
                    gradient_l2=float(np.linalg.norm(gradients[:, 1:])), max_agent_energy_gap=float(gap.max()),
                    total_energy_gap=float(gap.sum()), independent_value_error=float(abs(values.sum()-result['value'])))
                report['runs'].append(result)
                np.savez_compressed(args.output/f'joint_{size}_{backend}_{repeat+1}.npz', controls=cg,
                                    gradient_inf=gradient_inf, energy_gap=gap)
                (args.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
                print(f"Joint {size} {backend} repeat {repeat+1}: {elapsed:.3f}s, {result['status']}, {result['iterations']} steps, {calls} evals, |grad|inf={gradient_inf.max():.3g}, max gap={gap.max():.3g}", flush=True)

    write_joint_report(report, args.output)


def write_joint_report(report, output):
    counts = sorted({r['agents'] for r in report['runs']})
    settings, epsilon = report['settings'], report['epsilon']
    lines = ['# Global sparse Newton comparison', '', report['method'], '', report['scope'], '', report['timing'], '',
             f'Settings: `{settings}`; epsilon={epsilon}. Inputs: first N agents from `{report["fixture"]}`.', '',
             '| Agents | Backend | Median seconds | Steps | Evaluations | Objective seconds | Solver overhead seconds | Status |',
             '|---:|---|---:|---|---|---:|---:|---|']
    for size in counts:
        for backend in ('new_cpp', 'old_cpp'):
            runs = [r for r in report['runs'] if r['agents'] == size and r['backend'] == backend]
            if not runs:
                continue
            lines.append(f"| {size} | {backend} | {np.median([r['seconds'] for r in runs]):.3f} | {[r['iterations'] for r in runs]} | {[r['evaluations'] for r in runs]} | {np.median([r['timings']['objective_seconds'] for r in runs]):.3f} | {np.median([r['timings']['solver_overhead_seconds'] for r in runs]):.3f} | {', '.join(r['status'] for r in runs)} |")
    lines += ['', '| Agents | Backend | C++ E/g/H seconds | Assembly/dispatch seconds | C++ seconds per global evaluation | Final gradient infinity norm | Max per-agent energy gap |',
              '|---:|---|---:|---:|---:|---:|---:|']
    for size in counts:
        for backend in ('new_cpp', 'old_cpp'):
            runs = [r for r in report['runs'] if r['agents'] == size and r['backend'] == backend]
            if not runs:
                continue
            lines.append(f"| {size} | {backend} | {np.median([r['cpp_seconds'] for r in runs]):.3f} | {np.median([r['assembly_dispatch_seconds'] for r in runs]):.3f} | {np.median([r['cpp_seconds']/r['evaluations'] for r in runs]):.4f} | {max(r['gradient_inf'] for r in runs):.4g} | {max(r['max_agent_energy_gap'] for r in runs):.4g} |")
    lines += ['', 'The full parameter vector contains all spatial and time controls. Start positions and time controls are fixed for these two terms; the latter have exactly zero energy derivatives. Each local term contributes through global indices. Future pair terms use the same scatter assembly, including off-diagonal entries. PardisoLDLT receives the entire free Hessian; no per-agent Newton directions or line searches are computed.',
              '', 'Current Hessians are naturally block diagonal because there are no interactions. Sparse factorization can exploit these zeros internally. Timing with future collision/attraction will depend on cross-agent sparsity and factorization fill-in.',
              '', 'Independent checks: SciPy basis evaluation of each final objective/gradient, analytic minimum for each agent, fixed-variable preservation, decreasing total energy. Gradient convergence requires the global Euclidean gradient norm <= 1e-6; termination by the other PolySolve criteria is reported as stalled. Both objectives match when epsilon is omitted; supplying epsilon selects smooth length for the new backend.',
              '', 'The prior custom global optimizer used a gradient-dependent diagonal shift, SuperLU and a 200-step cap. This run uses the original full-stage PolySolve/Pardiso configuration, including its 1000-step cap and decrement criterion. No solo or block warm-up is applied.', '',
              '```bash', 'LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/scripts/stress_newton_cpp.py --mode joint --counts 100 1000' + ('' if epsilon is None else f' --epsilon {epsilon}'), '```', '']
    for run in report.get('incomplete_runs', []):
        lines += [f"Incomplete run: {run['agents']} agents, `{run['backend']}`, repeat {run['repeat']}; "
                  f"status `{run['status']}` after at least {run['observed_evaluations_at_least']} evaluations. "
                  + run['reason'], '']
    (output/'REPORT.md').write_text('\n'.join(lines))


def main(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(n_g=15, n_d=7, k=5, samples=257, length_weight=1., target_weight=10.,
                    fix_start=True, max_iterations=200, gradient_tolerance=1e-6, damping=1e-6)
    if args.mode == 'joint':
        config = yaml.safe_load((ROOT/'math/config.yml').read_text())
        settings.update(max_iterations=config['max_iter_full'], gradient_tolerance=float(config['tol_full']),
                        newton_decrement_tol=float(config['newton_decrement_tol']),
                        reg_weight_min=float(config['newton_reg_weight_min_full']))
        settings.pop('damping')
    epsilon = args.epsilon
    legacy = ROOT/'math/cpp'
    sources = [Path(__file__).with_name('energy_cpp_bench.cpp'),
               *(legacy/name for name in ('bspline.cpp', 'grid_sdf.cpp', 'grad_hess_core.cpp'))]
    with tempfile.TemporaryDirectory(prefix='stress_newton_cpp_') as build:
        library = Path(build)/('_energy_cpp_bench'+sysconfig.get_config_var('EXT_SUFFIX'))
        command = [os.environ.get('CXX', 'c++'), '-O3', '-shared', '-std=c++17', '-fPIC',
                   '-I'+pybind11.get_include(), '-I'+sysconfig.get_path('include'),
                   '-I'+str(legacy), *(str(p) for p in sources), '-o', str(library)]
        print('Compiling existing legacy kernels...', flush=True)
        subprocess.run(command, check=True)
        spec = importlib.util.spec_from_file_location('_energy_cpp_bench', library)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)

    if args.mode == 'joint':
        run_joint(args, old, settings, epsilon)
        return

    ng, nd, samples = settings['n_g'], settings['n_d'], settings['samples']
    rng = np.random.default_rng(args.seed)
    count = max(args.counts)
    initial = np.empty((count, ng, 2))
    targets = np.empty((count, 2))
    families = np.arange(count) % 3
    u = np.linspace(0., 1., ng)
    for i in range(count):
        start = rng.uniform(-20., 20., 2)
        angle = rng.uniform(0., 2*np.pi)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        distance = rng.uniform(2., 8.)
        if families[i] == 0:
            local = np.column_stack((u*distance, rng.uniform(.3, 3.)*np.sin(u*rng.uniform(1., 5.)*np.pi)))
            local += rng.normal(0., .15, (ng, 2))
        elif families[i] == 1:
            theta = u*rng.uniform(1., 2.5)*2*np.pi
            radius = .3+u*rng.uniform(1., 4.)
            local = radius[:, None]*np.column_stack((np.cos(theta), np.sin(theta)))
            local += rng.normal(0., .03, (ng, 2))
        else:
            local = np.column_stack((u*distance, np.zeros(ng))) + rng.normal(0., rng.uniform(.5, 3.), (ng, 2))
        initial[i] = (local-local[0])@rotation.T + start
        targets[i] = start+distance*rotation[:, 0]
    cd = np.linspace(0., 1., nd)
    np.savez_compressed(output/'fixtures.npz', initial=initial, target=targets, c_d=cd, family=families)
    source_paths = [Path(__file__), ROOT/'mathnew/src/newton.py', *sources,
                    *(legacy.glob('*.h')), *(ROOT/'mathnew/cpp').glob('*.cpp'), *(ROOT/'mathnew/cpp').glob('*.h')]
    cpu = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    report = dict(seed=args.seed, cpu=cpu, numpy=np.__version__, threads=threadpool_info(),
                  settings=settings, epsilon=epsilon, counts=args.counts,
                  initialization='Seeded wave, 1-2.5-turn spiral, noisy controls, interleaved equally; random translations and rotations; target distance 2..8.',
                  timing='Single-thread independent solves, shared Python Newton and C++ E/g/H. One complete pass per size. Alternating backend order. Total solve time is the sum of per-agent optimize() times, excludes compilation, fixtures, correctness checks, IO and plotting.',
                  scope='Only length + target; no interactions. New squared chords by default (smooth if epsilon is supplied); unchanged native old squared chords. Old target scaled by 0.5. c_d unchanged. 1000-agent set is a prefix of 10000, reoptimized in a separate run.',
                  fixture_sha256=hashlib.sha256((output/'fixtures.npz').read_bytes()).hexdigest(),
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                  results={})
    knots = [0.]*5+[j/(ng-4) for j in range(1, ng-4)]+[1.]*5
    N = BSpline(knots, np.eye(ng), 4)(np.linspace(0., 1., samples))
    B = np.diff(N, axis=0)

    # Warm-up/pilot checks are outside the main timings. Report failures honestly.
    pilot = Counter()
    for i in range(min(16, count)):
        for backend in ('new_cpp', 'old_cpp'):
            result, _, _ = solve(initial[i], cd, targets[i], backend, old, settings, epsilon)
            assert np.isfinite(result['value'])
            np.testing.assert_array_equal(result['c_g'][0], initial[i, 0])
            np.testing.assert_array_equal(result['c_d'], cd)
            pilot[backend+':'+result['status']] += 1
    report['pilot_statuses'] = dict(pilot)
    print('Pilot:', dict(pilot), flush=True)

    fields = ['agent', 'family', 'backend', 'status', 'seconds', 'iterations', 'objective_calls',
              'gradient_inf', 'initial_energy', 'final_energy', 'reference_optimum', 'energy_gap',
              'value_error', 'min_chord', 'endpoint_error_to_reference', 'correctness_ok', 'error']
    for size in args.counts:
        rows = []
        final_controls = np.full((2, size, ng, 2), np.nan)
        batch_start = perf_counter()
        last_progress = batch_start
        with (output/f'agents_{size}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i in range(size):
                cg, target = initial[i], targets[i]
                distance = np.linalg.norm(target-cg[0])
                m = samples-1
                smooth_radius = 10*distance/(10+2/m) if epsilon is None else brentq(lambda r: r/np.hypot(r, m*epsilon)+10*(r-distance), 0., distance)
                old_radius = 10*distance/(10+2/m)
                smooth_optimum = (smooth_radius**2/m if epsilon is None else m*(np.hypot(smooth_radius/m, epsilon)-epsilon)) + 5*(smooth_radius-distance)**2
                old_optimum = old_radius**2/m+5*(old_radius-distance)**2
                for backend in (('new_cpp', 'old_cpp') if i % 2 == 0 else ('old_cpp', 'new_cpp')):
                    reference = smooth_optimum if backend == 'new_cpp' else old_optimum
                    radius = smooth_radius if backend == 'new_cpp' else old_radius
                    before = perf_counter()
                    try:
                        result, calls, elapsed = solve(cg, cd, target, backend, old, settings, epsilon)
                    except (ValueError, OverflowError, np.linalg.LinAlgError) as error:
                        row = dict.fromkeys(fields)
                        row.update(agent=i, family=int(families[i]), backend=backend, status='exception',
                                   seconds=perf_counter()-before, correctness_ok=False, error=repr(error))
                    else:
                        final = result['c_g']
                        final_controls[0 if backend == 'new_cpp' else 1, i] = final
                        # Independent SciPy basis, value evaluation and scalar optimal-value reference.
                        lengths = np.linalg.norm(B@final, axis=1)
                        value = (np.sum(np.hypot(lengths, epsilon)-epsilon) if backend == 'new_cpp' and epsilon is not None
                                 else np.sum(lengths**2)) + 5*np.sum((final[-1]-target)**2)
                        gap = result['value']-reference
                        value_error = abs(value-result['value'])
                        gradient = result['history'][-1]['gradient_norm']
                        correctness = (np.isfinite(value) and value_error <= 1e-9*(1+abs(value))
                                       and gap >= -1e-9*(1+abs(reference))
                                       and np.array_equal(final[0], cg[0]) and np.array_equal(result['c_d'], cd)
                                       and np.all(np.diff([h['value'] for h in result['history']]) < 0))
                        if result['status'] == 'converged':
                            correctness = correctness and gradient <= settings['gradient_tolerance'] and gap <= 1e-6
                        row = dict(agent=i, family=int(families[i]), backend=backend, status=result['status'],
                                   seconds=elapsed, iterations=result['iterations'], objective_calls=calls,
                                   gradient_inf=gradient, initial_energy=result['history'][0]['value'],
                                   final_energy=result['value'], reference_optimum=reference, energy_gap=gap,
                                   value_error=value_error, min_chord=float(lengths.min()),
                                   endpoint_error_to_reference=float(np.linalg.norm(final[-1]-(cg[0]+radius*(target-cg[0])/distance))),
                                   correctness_ok=bool(correctness), error='')
                    writer.writerow(row)
                    rows.append(row)
                now = perf_counter()
                if now-last_progress >= 20 or i+1 == size:
                    statuses = {b: dict(Counter(r['status'] for r in rows if r['backend'] == b)) for b in ('new_cpp', 'old_cpp')}
                    print(f'{size} agents: {i+1}/{size}, elapsed {now-batch_start:.1f}s; {statuses}', flush=True)
                    f.flush()
                    last_progress = now
        np.savez_compressed(output/f'final_controls_{size}.npz', controls=final_controls)
        summary = dict(batch_wall_seconds=perf_counter()-batch_start, backends={})
        for backend in ('new_cpp', 'old_cpp'):
            selected = [r for r in rows if r['backend'] == backend]
            times = np.array([r['seconds'] for r in selected])
            completed = [r for r in selected if r['status'] != 'exception']
            converged = [r for r in selected if r['status'] == 'converged']
            summary['backends'][backend] = dict(status_counts=dict(Counter(r['status'] for r in selected)),
                total_solve_seconds=float(times.sum()), mean_ms=float(times.mean()*1e3),
                median_ms=float(np.median(times)*1e3), p95_ms=float(np.percentile(times, 95)*1e3),
                p99_ms=float(np.percentile(times, 99)*1e3), max_ms=float(times.max()*1e3),
                mean_iterations=float(np.mean([r['iterations'] for r in completed])),
                total_objective_calls=sum(r['objective_calls'] for r in completed),
                correctness_failures=sum(not r['correctness_ok'] for r in selected),
                max_value_error=max(r['value_error'] for r in completed),
                max_converged_energy_gap=max((r['energy_gap'] for r in converged), default=None),
                statuses_by_family={str(family): dict(Counter(r['status'] for r in selected if r['family']==family)) for family in range(3)})
        report['results'][str(size)] = summary
        (output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
        print('Completed', size, json.dumps(summary['backends']), flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    positions = np.arange(len(args.counts))
    for j, (backend, label, color) in enumerate((('new_cpp', 'New C++ squared chords' if epsilon is None else 'New C++ smooth length', '#0072b2'),
                                               ('old_cpp', 'Old C++ squared chords', '#009e73'))):
        stats = [report['results'][str(n)]['backends'][backend] for n in args.counts]
        x = positions+(j-.5)*.36
        bars = axes[0].bar(x, [s['total_solve_seconds'] for s in stats], width=.36, label=label, color=color)
        axes[0].bar_label(bars, fmt='%.1f s', fontsize=9, padding=3)
        bars = axes[1].bar(x, [s['status_counts'].get('converged', 0)/n*100 for n,s in zip(args.counts,stats)],
                           width=.36, label=label, color=color)
        axes[1].bar_label(bars, fmt='%.2f%%', fontsize=9, padding=3)
    for ax in axes:
        ax.set_xticks(positions, [f'{n:,} agents' for n in args.counts])
        ax.legend(fontsize=8, loc='upper left' if ax is axes[0] else 'lower left')
    axes[0].set(ylabel='Sum of optimization times (seconds)', title='All agents, including failed solves')
    axes[0].set_ylim(0, axes[0].get_ylim()[1]*1.15)
    axes[1].set(ylabel='Converged agents (%)', ylim=(0, 115), title='Free-gradient tolerance = 1e-6')
    fig.suptitle('Independent random curves | 15 controls | 257 samples | single thread\n'
                 'Same Python Newton; C++ energies; squared chords by default')
    fig.savefig(output/'summary.png', dpi=180)
    plt.close(fig)
    lines = ['# Random-agent Newton stress test', '', report['scope'], '', report['timing'], '',
             f'Seed: {args.seed}. Settings: `{settings}`; smooth epsilon={epsilon}. CPU: {cpu}.', '',
             'Initialization: '+report['initialization'], '',
             '| Agents | Backend | Total solve seconds | Mean ms | Median ms | P95 ms | Converged | Mean steps | Status counts |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---|']
    for n in args.counts:
        for name, s in report['results'][str(n)]['backends'].items():
            lines.append(f"| {n} | {name} | {s['total_solve_seconds']:.3f} | {s['mean_ms']:.3f} | {s['median_ms']:.3f} | {s['p95_ms']:.3f} | {s['status_counts'].get('converged',0)}/{n} | {s['mean_iterations']:.2f} | {s['status_counts']} |")
    lines += ['', 'Convergence failures are included in all-agent timings. C2 smoothness does not guarantee that this unchanged Newton implementation meets its gradient tolerance in every case.',
              'Correctness checks outside timing: independently evaluated SciPy-basis energies, fixed start and unchanged time controls, energy descent, analytic global minimum value from a straight equally sampled path. See JSON for error maxima and correctness failures.',
              '', 'Artifacts: per-agent CSV (status, timing, gradient and optimality gap), initial/final controls NPZ, summary JSON with source hashes.', '',
              '```bash', 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/scripts/stress_newton_cpp.py' + ('' if epsilon is None else f' --epsilon {epsilon}'), '```', '',
              '![Summary](summary.png)', '']
    (output/'REPORT.md').write_text('\n'.join(lines))
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['independent', 'joint'], default='independent')
    parser.add_argument('--counts', nargs='+', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--backends', nargs='+', choices=['new_cpp', 'old_cpp'],
                        default=['new_cpp', 'old_cpp'], help='Backends to run in joint mode.')
    parser.add_argument('--seed', type=int, default=20261209)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epsilon', type=float, help='Select smooth length with this positive scale; default is squared chords.')
    args = parser.parse_args()
    if args.mode != 'joint' and args.backends != ['new_cpp', 'old_cpp']:
        parser.error('--backends selection requires --mode joint')
    if args.counts is None:
        args.counts = [100, 1000] if args.mode == 'joint' else [1000, 10000]
    if args.output is None:
        args.output = ROOT/('mathnew/results/joint_newton_polysolve_cpp' if args.mode == 'joint' else 'mathnew/results/stress_newton_cpp')
        if args.epsilon is None:
            args.output = args.output.with_name(args.output.name + '_squared')
    if args.epsilon is not None and (not np.isfinite(args.epsilon) or args.epsilon <= 0):
        parser.error('epsilon must be finite and positive')
    if args.repeats <= 0:
        parser.error('repeats must be positive')
    if any(n <= 0 for n in args.counts):
        parser.error('counts must be positive')
    with threadpool_limits(limits=1):
        main(args)
