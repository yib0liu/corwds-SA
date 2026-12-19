"""Increase attraction weight from an existing collision solution.

Each stage keeps the original fixture, targets, fixed controls and gradient
reference. Only its starting iterate and attraction weight change. The final
stage is evaluated using the requested final weight and original tolerances.
"""
import argparse
import fcntl
import json
import signal
from pathlib import Path
import subprocess
import sys


def option(command, name, value):
    if name in command:
        command[command.index(name)+1] = str(value)
    else:
        command.extend([name, str(value)])


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.continuation.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Continuation already running in {args.output}') from error
        return run_stages(args)


def run_stages(args):
    command = json.loads(args.command.read_text())
    command[0] = sys.executable
    if '--resume' in command or '--warm-start' in command:
        raise ValueError('Provide a command starting from the original fixture')
    option(command, '--solver', 'trust-region')
    option(command, '--trust-metric', args.metric)
    option(command, '--checkpoint-every', 50)
    option(command, '--max-iterations', args.max_iterations)
    source = args.source.resolve()
    stages = []
    for number, weight in enumerate(args.weights):
        output = args.output.resolve()/f'stage_{number}'
        output.mkdir(exist_ok=True)
        current = command.copy()
        option(current, '--output', output)
        option(current, '--attraction-weight', weight)
        option(current, '--warm-start', source)
        (output/'command.json').write_text(json.dumps(current, indent=2)+'\n')
        if (output/'results.json').exists():
            raise ValueError('Use a fresh output directory to preserve earlier outcomes')
        row = dict(weight=weight, source=str(source), directory=str(output), status='running')
        stages.append(row)
        def save():
            (args.output/'continuation.json').write_text(json.dumps(dict(
                baseline=str(args.source), stages=stages,
                complete=len(stages)==len(args.weights) and all(s.get('converged') for s in stages)
            ), indent=2)+'\n')
        save()
        with (output/'solver.log').open('w') as stream:
            code = subprocess.run(current, stdout=stream, stderr=subprocess.STDOUT).returncode
        row['returncode'] = code
        if code < 0:
            row['terminating_signal'] = signal.Signals(-code).name
        result_file = output/'results.json'
        if result_file.exists():
            result = json.loads(result_file.read_text())
            norm = result['history'][-1]['gradient_norm']
            relative = result['relative_gradient_norm']
            row.update(status=result['status'], seconds=result['seconds'],
                       iterations=result['iterations'], trials=result['trials'],
                       gradient_norm=norm, relative_gradient_norm=relative,
                       converged=norm<=1e-6 or (relative is not None and relative<=1e-10))
        else:
            row.update(status='interrupted_or_error', converged=False)
        save()
        print(json.dumps(row), flush=True)
        if code or not row['converged']:
            return 128-code if code < 0 else (code or 1)
        source = output/'curves.npz'
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--command', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=float, nargs='+', default=[.0001,.001,.01])
    parser.add_argument('--metric', choices=['diagonal','agent-block','global-spectral'], default='agent-block')
    parser.add_argument('--max-iterations', type=int, default=4000)
    sys.exit(run(parser.parse_args()))
