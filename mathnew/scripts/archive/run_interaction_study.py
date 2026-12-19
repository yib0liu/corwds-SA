"""Run seeded, matched mixed/walking interaction experiments and retain all outcomes.

Use a temporary output directory until the complete requested batch is reviewed.
Every solve delegates plotting and animations to bench_wall_newton.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def run_seed(seed, args):
    root = args.output.resolve()/str(seed)
    root.mkdir(parents=True, exist_ok=True)

    def execute(name, arguments):
        command = [sys.executable, '-u', '-m', *arguments]
        (root/f'{name}_command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (root/f'{name}.log').open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        return result.returncode

    scene = root/'scene/scene.npz'
    if not scene.exists():
        code = execute('scene', ['mathnew.scripts.build_random_wall_scene',
                      '--seed', str(seed), '--output', str(scene.parent)])
        if code:
            return dict(seed=seed, stage='scene', returncode=code, cases=[])
    fixtures = root/'input'
    if not all((fixtures/f'{mode}.npz').exists() for mode in args.modes):
        code = execute('initialization', ['mathnew.scripts.build_pair_fixture',
            '--scene', str(scene), '--output', str(fixtures), '--seed', str(seed),
            '--route-seed', str(seed+97), '--agents', str(args.agents),
            '--t1', str(args.t1), '--samples', str(args.samples)])
        if code:
            return dict(seed=seed, stage='initialization', returncode=code, cases=[])
    for mode in args.modes:
        with np.load(fixtures/f'{mode}.npz') as saved:
            if len(saved['initial']) != args.agents or float(saved['times'][-1]) != args.t1:
                raise ValueError('Existing fixture has different agent count or physical duration; use a new output directory')
    groups=fixtures/'groups.json'
    if args.attraction_weight and not groups.exists():
        code=execute('groups',['mathnew.scripts.build_attraction_groups','--fixture',str(fixtures/'walking.npz'),
            '--output',str(groups),'--t1',str(args.t1),'--seed',str(seed+401)])
        if code:return dict(seed=seed,stage='groups',returncode=code,cases=[])
    attraction_arguments=(['--attraction-weight',str(args.attraction_weight),'--attraction-groups',str(groups)]
                          if args.attraction_weight else [])
    cases = []
    for mode in args.modes:
        output = root/mode
        result_path = output/'results.json'
        code = None
        if not result_path.exists():
            code = execute(mode, ['mathnew.scripts.bench_wall_newton',
                '--scene', str(scene), '--fixture', str(fixtures/f'{mode}.npz'),
                '--output', str(output), '--seed', str(seed), '--agents', str(args.agents),
                '--t1', str(args.t1), '--target-mode', 'fixture', '--target-weight', '100',
                '--reverse-weight', '1000', '--pair-weight', '1',
                '--range-samples', str(args.samples), '--pair-samples', str(args.samples),
                '--record-iterates', '--max-iterations', str(args.max_iterations),
                '--solver',args.solver,'--trust-metric',args.trust_metric,*attraction_arguments])
        row = dict(seed=seed, mode=mode, returncode=code, directory=str(output))
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if (result['agents'] != args.agents or result['settings']['t1'] != args.t1
                    or result.get('time_range_model') != 'fixed_sampled_ipc'
                    or result.get('pair_settings', {}).get('samples') != args.samples
                    or result.get('pair_weight') != 1.
                    or result['weights'] != [1.,100.,1.,1.]
                    or result['settings']['reverse_weight'] != 1000.
                    or result.get('solver_backend', 'polysolve') != args.solver
                    or (args.solver=='trust-region' and
                        result['solver_params'].get('metric','diagonal')!=args.trust_metric)
                    or result.get('attraction_weight',0.) != args.attraction_weight):
                raise ValueError('Existing result uses a different study configuration; use a new output directory')
            if args.attraction_weight and result.get('attraction_groups') != json.loads(groups.read_text())['groups']:
                raise ValueError('Existing result uses different attraction groups')
            with np.load(fixtures/f'{mode}.npz') as fixture, np.load(output/'curves.npz') as saved:
                np.testing.assert_array_equal(saved['initial'], fixture['initial'])
                np.testing.assert_array_equal(saved['targets'], fixture['targets'])
            images = [output/f'paths_{args.agents}.png', output/f'motion_{args.agents}.gif',
                      output/f'motion_{args.agents}.mp4']
            if not all(path.exists() for path in images):
                execute(mode+'_render', ['mathnew.scripts.visualize_curves', str(output)])
            if not (output/'iteration_energy_audit.json').exists():
                execute(mode+'_audit',['mathnew.scripts.audit_iteration_energy',str(output)])
            if args.attraction_weight and not (output/'attraction_effect.json').exists():
                execute(mode+'_attraction_effect',['mathnew.scripts.audit_attraction_effect',str(output)])
            # Both tolerances are checked from numerical results, not status text.
            norm = result['history'][-1]['gradient_norm']
            relative = result['relative_gradient_norm']
            row.update(status=result['status'], iterations=result['iterations'],
                       seconds=result['seconds'], gradient_norm=norm,
                       relative_gradient_norm=relative,
                       converged=norm <= 1e-6 or (relative is not None and relative <= 1e-10),
                       visualization_complete=all(path.exists() for path in images))
        else:
            row.update(status='missing_result', converged=False)
        cases.append(row)
        print(json.dumps(row), flush=True)
    record = dict(seed=seed, stage='completed', cases=cases)
    (root/'study_summary.json').write_text(json.dumps(record, indent=2)+'\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--agents', type=int, default=20)
    parser.add_argument('--t1', type=float, required=True)
    parser.add_argument('--samples', type=int, default=1601)
    parser.add_argument('--max-iterations', type=int, default=4000)
    parser.add_argument('--solver',choices=['polysolve','trust-region'],default='polysolve')
    parser.add_argument('--trust-metric',choices=['diagonal','agent-block','global-spectral'],default='diagonal')
    parser.add_argument('--attraction-weight',type=float,default=0.)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--modes', choices=['mixed', 'walking'], nargs='+',
                        default=['mixed', 'walking'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda seed: run_seed(seed, args), args.seeds))
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    cases = [case for record in records for case in record['cases']]
    summary = dict(settings=settings, records=records,
                   expected_cases=len(args.seeds)*len(args.modes),
                   completed_cases=len(cases), converged_cases=sum(c['converged'] for c in cases))
    (args.output/'study_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
