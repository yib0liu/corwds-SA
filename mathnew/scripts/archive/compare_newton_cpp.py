"""Reproducible curve optimization comparison: shared Python Newton, C++ E/g/H.

Run from crowds-SA with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Both lengths default to squared chords; --epsilon selects new smooth length.
Only existing legacy energy kernels are called. Legacy target is scaled by 0.5.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from time import perf_counter_ns

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybind11
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mathnew._cpp import energy
from mathnew.src.newton import optimize


def main(curve, epsilon):
    output = ROOT / 'mathnew/results' / ('newton_cpp_comparison' if curve == 'wave' else 'newton_cpp_spiral')
    if epsilon is not None:
        if not np.isfinite(epsilon) or epsilon <= 0.:
            raise ValueError(f'Expected finite epsilon > 0, got {epsilon}')
        output = output.with_name(output.name + '_smooth_' + str(epsilon).replace('.', 'p'))
    else:
        output = output.with_name(output.name + '_squared')
    output.mkdir(parents=True, exist_ok=True)
    legacy = ROOT / 'math/cpp'
    sources = [Path(__file__).with_name('energy_cpp_bench.cpp'),
               *(legacy / name for name in ('bspline.cpp', 'grid_sdf.cpp', 'grad_hess_core.cpp'))]
    with tempfile.TemporaryDirectory(prefix='newton_cpp_') as build:
        library = Path(build) / ('_energy_cpp_bench' + sysconfig.get_config_var('EXT_SUFFIX'))
        command = [os.environ.get('CXX', 'c++'), '-O3', '-shared', '-std=c++17', '-fPIC',
                   '-I'+pybind11.get_include(), '-I'+sysconfig.get_path('include'),
                   '-I'+str(legacy), *(str(p) for p in sources), '-o', str(library)]
        print('Compiling unchanged legacy C++ kernels and benchmark binding...', flush=True)
        subprocess.run(command, check=True)
        spec = importlib.util.spec_from_file_location('_energy_cpp_bench', library)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)

    nd, k = 7, 5
    if curve == 'wave':
        ng, samples = 7, 65
        cg = np.array([[0., 0.], [.8, 1.7], [1.7, -.9], [2.8, 2.0],
                       [3.7, -.6], [4.8, 1.8], [6., .2]])
        target = np.array([5., 1.])
    else:
        ng, samples = 15, 257
        angle = np.linspace(0., 4*np.pi, ng)
        radius = np.linspace(.4, 3., ng)
        cg = radius[:, None]*np.column_stack((np.cos(angle), np.sin(angle)))
        target = np.array([3.5, .6])
    cd = np.linspace(0., 1., nd)
    settings = dict(n_g=ng, n_d=nd, k=k, samples=samples, length_weight=1.,
                    target_weight=10., fix_start=True, max_iterations=200,
                    gradient_tolerance=1e-6, damping=1e-6)

    def new_objective(c):
        a = (energy.squared_length_energy(c, cd, samples, n_g=ng, n_d=nd, k=k) if epsilon is None
             else energy.smooth_length_energy(c, cd, samples, epsilon, n_g=ng, n_d=nd, k=k))
        b = energy.target_energy(c, cd, target, n_g=ng, n_d=nd)
        return tuple(x + 10*y for x, y in zip(a, b))

    def old_native(c):
        a = old.length_native(c, samples, ng, nd, k)
        b = old.target_native_half(c, target, ng, nd, k)
        return tuple(x + 10*y for x, y in zip(a, b))

    objectives = {'new_cpp': new_objective, 'old_cpp_native': old_native}
    knots = [0.]*k + [i/(ng-k+1) for i in range(1, ng-k+1)] + [1.]*k
    N = BSpline(knots, np.eye(ng), k-1)(np.linspace(0., 1., samples))
    B = np.diff(N, axis=0)
    # Independent exact quadratic solution for the native squared-chord objective.
    H = 2*np.kron(B.T @ B, np.eye(2))
    H[-2:, -2:] += 10*np.eye(2)
    rhs = np.zeros(2*ng)
    rhs[-2:] = 10*target
    exact_native = cg.copy()
    exact_native[1:] = np.linalg.solve(H[2:, 2:], rhs[2:] - H[2:, :2]@cg[0]).reshape(-1, 2)
    initial_native = old_native(cg)
    edges = B@cg
    reference_value = np.sum(edges**2) + 5*np.sum((cg[-1]-target)**2)
    np.testing.assert_allclose(initial_native[0], reference_value, rtol=1e-12)
    np.testing.assert_allclose(initial_native[1][:2*ng], H@cg.ravel()-rhs, atol=1e-12)
    np.testing.assert_allclose(initial_native[2][:2*ng, :2*ng], H, atol=1e-12)

    results, counts = {}, {}
    for name, objective in objectives.items():
        calls = 0
        def counted(c):
            nonlocal calls
            calls += 1
            return objective(c)
        results[name] = optimize(cg, cd, target, objective=counted, **settings)
        counts[name] = calls
        r = results[name]
        np.testing.assert_array_equal(r['c_g'][0], cg[0])
        np.testing.assert_array_equal(r['c_d'], cd)
        assert np.all(np.diff([h['value'] for h in r['history']]) < 0)
        print(name, r['status'], r['iterations'], 'iterations;', calls, 'E/g/H calls', flush=True)

    displacement = target - cg[0]
    distance = np.linalg.norm(displacement)
    if epsilon is None:
        expected_endpoint = exact_native[-1]
        new_optimum = old_native(exact_native)[0]
        for actual, expected in zip(new_objective(cg), initial_native):
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    else:
        # Jensen's inequality is tight for a straight curve with equal chords.
        # The remaining scalar minimization gives an independent reference optimum.
        radius = brentq(lambda r: r/np.hypot(r, (samples-1)*epsilon)+10*(r-distance), 0., distance)
        expected_endpoint = cg[0] + radius*displacement/distance
        new_optimum = (samples-1)*(np.hypot(radius/(samples-1), epsilon)-epsilon)+5*(radius-distance)**2
    if results['new_cpp']['status'] == 'converged':
        np.testing.assert_allclose(results['new_cpp']['c_g'][-1], expected_endpoint, atol=2e-6)
        np.testing.assert_allclose(results['new_cpp']['value'], new_optimum, atol=1e-10)
    if results['old_cpp_native']['status'] == 'converged':
        np.testing.assert_allclose(results['old_cpp_native']['c_g'], exact_native, atol=2e-5)
    # Compilation, correctness, plotting and fixtures are outside timed regions.
    # Warm up all methods, then rotate order to reduce thermal/order bias.
    names = list(objectives)
    times = {name: {'optimization_ms': [], 'objective_ms': []} for name in names}
    for _ in range(3):
        for objective in objectives.values():
            optimize(cg, cd, target, objective=objective, **settings)
    for repeat in range(31):
        for name in names[repeat % 2:] + names[:repeat % 2]:
            objective = objectives[name]
            start = perf_counter_ns()
            optimize(cg, cd, target, objective=objective, **settings)
            times[name]['optimization_ms'].append((perf_counter_ns()-start)/1e6)
            start = perf_counter_ns()
            for _ in range(100):
                objective(cg)
            times[name]['objective_ms'].append((perf_counter_ns()-start)/1e8)

    rows = {}
    for name, r in results.items():
        rows[name] = dict(status=r['status'], iterations=r['iterations'], objective_calls=counts[name],
                          initial_energy=r['history'][0]['value'], final_energy=r['value'],
                          free_gradient_inf=r['history'][-1]['gradient_norm'],
                          endpoint=r['c_g'][-1].tolist(), controls=r['c_g'].tolist(), history=r['history'])
        rows[name]['min_sampled_chord'] = float(np.linalg.norm(B@r['c_g'], axis=1).min())
        rows[name]['sampled_length'] = float(np.linalg.norm(B@r['c_g'], axis=1).sum())
        rows[name]['optimal_value'] = (float(new_optimum) if name == 'new_cpp'
                                      else float(old_native(exact_native)[0]))
        rows[name]['optimality_gap'] = r['value'] - rows[name]['optimal_value']
        for key, values in times[name].items():
            rows[name][key] = dict(median=float(np.median(values)),
                                   iqr=float(np.percentile(values, 75)-np.percentile(values, 25)),
                                   measurements=values)
    source_paths = [*sources, *legacy.glob('*.h'), Path(__file__),
                    ROOT/'mathnew/src/newton.py', * (ROOT/'mathnew/cpp').glob('*.cpp'),
                    *(ROOT/'mathnew/cpp').glob('*.h')]
    cpu = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    report = dict(curve=curve, epsilon=epsilon, cpu=cpu, compiler=command[0], numpy=np.__version__,
                  settings=settings, initial_controls=cg.tolist(), temporal_controls=cd.tolist(),
                  target=target.tolist(), threads=threadpool_info(), repeats=31,
                  scope='Shared Python damped Newton + C++ E/gradient/Hessian; no energy cache; single thread',
                  legacy_native='Original squared-chord length, target scaled by 0.5; objectives match unless epsilon is supplied',
                  results=rows,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    (output/'results.json').write_text(json.dumps(report, indent=2)+'\n')

    dense = BSpline(knots, np.eye(ng), k-1)(np.linspace(0., 1., 501))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    labels = {'new_cpp': 'New C++ (squared chords)' if epsilon is None else f'New C++ (smooth, eps={epsilon:g})',
              'old_cpp_native': 'Old C++ (squared chords)'}
    colors = {'new_cpp': '#0072b2', 'old_cpp_native': '#009e73'}
    for ax, methods, title in ((axes[0, 0], [names[0]], 'New C++: before / after'),
                               (axes[0, 1], [names[1]], 'Existing old C++: before / after')):
        ax.plot(*(dense@cg).T, color='0.5', lw=2, label='Initial curve')
        ax.plot(*cg.T, 'o:', color='0.7', ms=3, lw=1, label='Initial controls')
        for name in methods:
            r = results[name]
            ax.plot(*(dense@r['c_g']).T, color=colors[name], lw=2,
                    label=labels[name])
            ax.plot(*r['c_g'][-1], 'o', color=colors[name], ms=5)
        ax.plot(*target, '*', color='black', ms=13, label='Target (soft)')
        ax.plot(*cg[0], 's', color='black', ms=5, label='Fixed start')
        ax.set(title=title + '\n' + results[methods[0]]['status'], xlabel='x', ylabel='y')
        ax.set_aspect('equal', adjustable='datalim')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    for name in names:
        axes[1, 0].semilogy([max(h['gradient_norm'], 1e-16) for h in results[name]['history']],
                           label=labels[name], color=colors[name])
    axes[1, 0].axhline(settings['gradient_tolerance'], color='0.5', ls=':', label='Tolerance')
    axes[1, 0].set(xlabel='Accepted Newton steps', ylabel='Free gradient infinity norm', title='Convergence')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=.2)
    values = [rows[name]['optimization_ms']['median'] for name in names]
    bars = axes[1, 1].bar(['New C++', 'Old C++ (native)'], values, color=[colors[n] for n in names])
    axes[1, 1].bar_label(bars, fmt='%.2f ms', padding=4)
    axes[1, 1].set(ylabel='Median optimization run time (ms)', title='Shared Python Newton; C++ energies')
    axes[1, 1].set_ylim(0, max(values)*1.2)
    length_description = ('squared chords' if epsilon is None else f'smoothed chord norms (epsilon={epsilon:g})')
    fig.suptitle(f'{curve.capitalize()} | {ng} spatial controls | order {k} | {samples} samples | weights: length 1, target 10\n'
                 f'New length = {length_description}; old length = sum of squared chords.', fontsize=12)
    fig.savefig(output/'comparison.png', dpi=180)
    plt.close(fig)

    lines = ['# Newton optimization comparison', '', report['scope'], '',
             f'Settings: {curve}, {ng} spatial / {nd} temporal controls, order {k}, {samples} fixed samples, length weight 1, target weight 10, fixed start, gradient tolerance 1e-6. New length: {length_description}.', '',
             '| Backend | Status | Steps | E/g/H calls | Run median (IQR), ms | E/g/H median (IQR), ms | Final own energy |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, r in rows.items():
        opt, obj = r['optimization_ms'], r['objective_ms']
        lines.append(f"| {labels[name]} | {r['status']} | {r['iterations']} | {r['objective_calls']} | {opt['median']:.4f} ({opt['iqr']:.4f}) | {obj['median']:.4f} ({obj['iqr']:.4f}) | {r['final_energy']:.10f} |")
    lines += ['', 'The native old objective is a sum of squared chords, matching the default new objective. Its target energy and derivatives are scaled by 0.5 to match the new target convention.',
              'Convergence requires free gradient infinity norm <= 1e-6. Runs stop after at most 200 accepted steps. Timing for an unconverged run is not time to solution.',
              'Reference optima: analytic straight-path solution for the new objective, independent quadratic solve for the native old objective. With epsilon omitted, both backends use the same quadratic objective.',
              '', 'Compilation, initialization and plotting are excluded from timings. All runs start from identical controls; 31 timing repeats, rotated backend order. E/g/H timing averages 100 calls per block. No cache is reused.',
              '', 'Reproduce from `crowds-SA`:', '',
              '```bash',
              f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/scripts/compare_newton_cpp.py --curve {curve}' + ('' if epsilon is None else f' --epsilon {epsilon:g}'),
              '```', '', '![Comparison](comparison.png)', '']
    for name, r in rows.items():
        lines.append(f"{labels[name]}: gradient infinity norm {r['free_gradient_inf']:.6g}; energy gap to reference optimum {r['optimality_gap']:.6g}; shortest sampled chord {r['min_sampled_chord']:.6g}.")
    (output/'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:10]), flush=True)
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curve', choices=('wave', 'spiral'), default='wave')
    parser.add_argument('--epsilon', type=float, help='Use smooth length with this per-chord spatial scale; omit for squared chord lengths.')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.curve, args.epsilon)
