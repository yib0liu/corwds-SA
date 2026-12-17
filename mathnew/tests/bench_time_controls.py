"""Matched 15-control experiments from knot-refined, preserved input fixtures.

Each size is an independent experiment process. Every agent within a case stays
in the coupled solve. Intermediate solves live under .experiments/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


def run_case(count, args):
    inputs = args.output.resolve()/'inputs'/f'n{count}'
    work = args.work.resolve()/f'n{count}_walking'
    work.mkdir(parents=True, exist_ok=True)
    record = dict(agents=count, n_d=15, mode='walking', stages=[], complete=False,
                  source_fixture=str(inputs/'original_7.npz'),
                  fixture=str(inputs/'refined_15.npz'), status='running')
    record_file = args.output/f'n{count}_progress.json'

    def save():
        record_file.write_text(json.dumps(record, indent=2)+'\n')

    source = None
    for label, weight in [('collision',0.), ('attraction_0001',.0001),
                           ('attraction_001',.001), ('attraction_01',.01)]:
        output = work/label
        output.mkdir(exist_ok=True)
        # Match the retained 20-agent baseline's solver; other stages used TR.
        solver = 'polysolve' if count == 20 and weight == 0. else 'trust-region'
        command = [sys.executable, '-u', '-m', 'mathnew.tests.bench_wall_newton',
            '--scene', str(inputs/'scene.npz'), '--fixture', str(inputs/'refined_15.npz'),
            '--output', str(output), '--seed', str(20270101 if count<100 else 20261220),
            '--agents', str(count), '--time-controls', '15', '--t1', '40',
            '--target-mode', 'fixture', '--target-weight', '100', '--reverse-weight', '1000',
            '--pair-weight', '1', '--pair-samples', '1601', '--range-samples', '1601',
            '--record-iterates', '--max-iterations', str(args.max_iterations),
            '--solver', solver, '--trust-metric', 'agent-block', '--checkpoint-every', '50',
            '--attraction-weight', str(weight), '--attraction-groups', str(inputs/'groups.json')]
        if source is not None:
            command += ['--warm-start', str(source)]
        if (output/'results.json').exists():
            raise FileExistsError(f'Use a new work directory: {output}')
        (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        row = dict(stage=label, attraction_weight=weight, solver=solver,
                   directory=str(output), status='running')
        record['stages'].append(row)
        save()
        print(json.dumps(dict(agents=count, **row)), flush=True)
        with (output/'solver.log').open('w') as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        row['returncode'] = code
        if not (output/'results.json').exists():
            row.update(status='process_error', converged=False)
        else:
            result = json.loads((output/'results.json').read_text())
            norm = result['history'][-1]['gradient_norm']
            relative = result['relative_gradient_norm']
            row.update(status=result['status'], seconds=result['seconds'],
                iterations=result['iterations'], trials=result.get('trials'),
                gradient_norm=norm, relative_gradient_norm=relative,
                converged=norm<=1e-6 or (relative is not None and relative<=1e-10))
        save()
        print(json.dumps(dict(agents=count, **row)), flush=True)
        if code or not row['converged']:
            record['status'] = 'incomplete'
            save()
            return record
        source = output/'curves.npz'
    record.update(status='converged', complete=True,
                  total_seconds=sum(row['seconds'] for row in record['stages']),
                  total_iterations=sum(row['iterations'] for row in record['stages']))
    save()
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('mathnew/results/time_controls_15'))
    parser.add_argument('--work', type=Path, default=Path('mathnew/.experiments/time_controls_15'))
    parser.add_argument('--agents', type=int, nargs='+', default=[20,50,100])
    parser.add_argument('--max-iterations', type=int, default=4000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(args.agents)) as pool:
        records = list(pool.map(lambda n: run_case(n,args), args.agents))
    (args.output/'summary.json').write_text(json.dumps(records, indent=2)+'\n')
