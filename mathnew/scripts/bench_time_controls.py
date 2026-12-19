"""Matched 15-control experiments from knot-refined, preserved input fixtures.

Each size is an independent experiment process. Every agent within a case stays
in the coupled solve. Intermediate solves live under .experiments/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def summarize(root):
    """Publish all requested outcomes, with comparable complete solve times."""
    root = Path(root).resolve()
    previous = json.loads((root.parent/'interaction_timings.json').read_text())
    previous = {row['agents']: row for row in previous['cases']
                if row['seed'] == 20270101 and row['mode'] == 'walking'}
    rows = []
    for count in (20, 50, 100):
        path = root/f'n{count}_progress.json'
        if not path.exists(): continue
        record = json.loads(path.read_text())
        row = {key: record[key] for key in ('agents', 'status', 'complete', 'stages')}
        row['recorded_solve_seconds'] = sum(s.get('seconds', 0.) for s in row['stages'])
        row['accepted_steps'] = sum(s.get('iterations', 0) for s in row['stages'])
        if count in previous:
            old = previous[count]
            row['previous_7_controls'] = dict(seconds=old['total_seconds'],
                                              accepted_steps=old['total_steps'])
            old_case = root.parent/f'attraction{count}_random_validation/20270101_walking'
            if (old_case/'results.json').exists():
                old_result = json.loads((old_case/'results.json').read_text())
                row['previous_7_controls']['final_value'] = old_result['value']
        case = root/f'n{count}_walking'
        if (case/'results.json').exists():
            result = json.loads((case/'results.json').read_text())
            row['final_gradient_norm'] = result['history'][-1]['gradient_norm']
            row['final_value'] = result['value']
            row['final_boundary_audit'] = result['boundary_audit']
            row['free_parameters'] = result['free_parameters']
            diagnostics = json.loads((case/'checks/visualization_diagnostics.json').read_text())
            row['display_sample_diagnostics'] = list(diagnostics['states'].values())[-1]
        rows.append(row)
    (root/'comparison.json').write_text(json.dumps(rows, indent=2)+'\n')
    lines = ['# 7 versus 15 temporal controls', '',
             'T = 40 s; walking fixtures. All current stages use 15 temporal controls.',
             'The requested pipeline is collision followed by attraction weights '
             '0.0001 → 0.001 → 0.01. Timings include every solve stage and exclude '
             'rendering. Historical timings are separate runs, not repeated timing trials.', '',
             '| Agents | Complete pipeline | 15 controls: seconds / accepted steps | '
             '7 controls: seconds / accepted steps | Final energy: 7 → 15 | Final free gradient | Output |',
             '|---|---|---:|---:|---:|---:|---|']
    for row in rows:
        count = row['agents']
        old = row.get('previous_7_controls')
        old_text = f'{old["seconds"]:.3f} / {old["accepted_steps"]}' if old else 'No complete matched run'
        total = f'{row["recorded_solve_seconds"]:.3f} / {row["accepted_steps"]}'
        if not row['complete']:
            total += ' (finished stages only)' if row['status']=='running' else ' (incomplete pipeline)'
        grad = f'{row["final_gradient_norm"]:.3e}' if 'final_gradient_norm' in row else '—'
        values = (f'{old["final_value"]:.6f} → {row["final_value"]:.6f}'
                  if row['complete'] and old and 'final_value' in old else '—')
        case = root/f'n{count}_walking'
        artifacts = [('Report', 'REPORT.md'), ('MP4', f'animations/motion_{count}.mp4'),
                     ('paths', f'plots/paths_{count}.png')]
        links = ', '.join(f'[{label}](n{count}_walking/{path})' for label,path in artifacts
                          if (case/path).exists()) or f'[Progress](n{count}_progress.json)'
        lines.append(f'| {count} | {row["status"]} | {total} | {old_text} | {values} | {grad} | {links} |')
    lines += ['', 'Absolute gradient tolerance: 1e-6; relative tolerance: 1e-10. '
              'Final temporal controls remain free. Initial geometry, targets, g(t), '
              'positions and velocities were preserved by knot insertion.', '',
              'The three sizes use different fixtures. These results do not isolate '
              'agent count as the only source of runtime differences.', '',
              '[Configuration and input verification](REPORT.md) · '
              '[Machine-readable results](comparison.json)', '']
    (root/'COMPARISON.md').write_text('\n'.join(lines))


def collect_case(record, root):
    """Retain the requested outcome, with flat stage records and final media."""
    if record['status'] == 'running':
        raise ValueError('Cannot collect an experiment that is still running')
    root = Path(root).resolve()
    destination = root/record.get('name',f'n{record["agents"]}_walking')
    if destination.exists():
        raise FileExistsError(f'Refusing to replace retained result: {destination}')
    stages = record['stages']
    final = Path(stages[-1]['directory'])
    shutil.copytree(final, destination)
    for name in ('history','checks','logs','plots','animations'):
        (destination/name).mkdir(exist_ok=True)
    moves = {str(p.resolve()): destination/p.relative_to(final)
             for p in final.rglob('*') if p.is_file()}
    if (destination/'curves.npz').exists():
        from mathnew.scripts.result_layout import organize_run
        organized = organize_run(destination)
        moves = {before: organized.get(after, after) for before, after in moves.items()}
    copied_reports = []
    for stage in stages[:-1]:
        source = Path(stage['directory'])
        prefix = stage['stage']+'_'
        for p in source.rglob('*'):
            if not p.is_file() or p.suffix in ('.gif','.mp4') or p.name in (
                    'checkpoint.npz','initialization.npz','layout.json'):
                continue
            relative = p.relative_to(source)
            group = relative.parts[0] if len(relative.parts)>1 else 'history'
            if group not in ('checks','logs','plots','history'):
                group = 'history'
            target = destination/group/(prefix+p.name)
            shutil.copy2(p,target)
            moves[str(p.resolve())] = target
            if p.name == 'REPORT.md': copied_reports.append((p,target))
    replacements = sorted(moves.items(),key=lambda pair:len(pair[0]),reverse=True)
    for p in destination.rglob('*'):
        if p.suffix not in ('.json','.jsonl','.md'):continue
        content = p.read_text()
        for before,after in replacements:
            content = content.replace(before,str(after))
        p.write_text(content)
    for source, report in copied_reports:
        content = report.read_text()
        def link(match):
            before = (source.parent/match.group(1)).resolve()
            after = moves.get(str(before))
            return ']('+os.path.relpath(after,report.parent)+')' if after else match.group(0)
        content = re.sub(r'\]\(([^)]+)\)',link,content)
        # Intermediate animations are superseded by final-comparison media.
        content = '\n'.join(line for line in content.splitlines()
                            if not re.search(r'\]\([^)]*\.(?:gif|mp4)\)',line))+'\n'
        report.write_text(content)
    for stage in stages[:-1]:
        p = destination/'history'/f'{stage["stage"]}_results.json'
        if not p.exists():continue
        d = json.loads(p.read_text())
        if d.get('accepted_iterates_file'):
            d['accepted_iterates_file'] = stage['stage']+'_accepted_iterates.npz'
        p.write_text(json.dumps(d,indent=2)+'\n')
    lines = [f'# Temporal controls: {record.get("n_d",15)}', '',
             f'Agents: {record["agents"]}; original walking geometry and targets preserved.', '',
             f'Complete requested pipeline: **{record["complete"]}**.', '',
             '| Stage | Attraction weight | Seconds | Accepted steps | Status | Record |',
             '|---|---:|---:|---:|---|---|']
    for index,stage in enumerate(stages):
        link = 'results.json' if index==len(stages)-1 else f'history/{stage["stage"]}_results.json'
        lines.append(f'| {stage["stage"]} | {stage["attraction_weight"]:g} | '
                     f'{stage.get("seconds",float("nan")):.3f} | {stage.get("iterations","—")} | '
                     f'{stage["status"]} | [Data]({link}) |')
    total = sum(stage.get('seconds',0.) for stage in stages)
    lines += ['',f'Total recorded solve time: **{total:.3f} seconds**. Rendering and audits excluded.',
              '', '[Study and original 7-control comparisons](../REPORT.md)', '']
    report = destination/'REPORT.md'
    if report.exists():
        report.write_text('\n'.join(lines)+'\n'+report.read_text())
    else:report.write_text('\n'.join(lines))
    (destination/'history/pipeline.json').write_text(json.dumps(record,indent=2)+'\n')
    return destination


def run_case(count, args):
    nd=getattr(args,'time_controls',15)
    prefix=getattr(args,'case_prefix','')
    name=f'{prefix}n{count}_walking'
    inputs=Path(getattr(args,'inputs',args.output.resolve()/'inputs')).resolve()/f'n{count}'
    fixture=inputs/('original_7.npz' if nd==7 else 'refined_15.npz')
    work = args.work.resolve()/name
    work.mkdir(parents=True, exist_ok=True)
    record = dict(name=name,agents=count, n_d=nd, mode='walking', stages=[], complete=False,
                  source_fixture=str(inputs/'original_7.npz'),
                  fixture=str(fixture), status='running')
    record_file = args.output/f'{prefix}n{count}_progress.json'
    if record_file.exists():raise FileExistsError(f'Refusing to overwrite experiment: {record_file}')

    def save():
        temporary=record_file.with_suffix('.tmp')
        temporary.write_text(json.dumps(record,indent=2)+'\n')
        temporary.replace(record_file)

    source = None
    for label, weight in [('collision',0.), ('attraction_0001',.0001),
                           ('attraction_001',.001), ('attraction_01',.01)]:
        output = work/label
        output.mkdir(exist_ok=True)
        # Match the retained 20-agent baseline's solver; other stages used TR.
        solver = 'polysolve' if count == 20 and weight == 0. else 'trust-region'
        command = [sys.executable, '-u', '-m', 'mathnew.scripts.bench_wall_newton',
            '--scene', str(inputs/'scene.npz'), '--fixture', str(fixture),
            '--output', str(output), '--seed', str(20270101 if count<100 else 20261220),
            '--agents', str(count), '--time-controls', str(nd), '--t1', '40',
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
            row.update(status='interrupted' if code<0 else 'process_error', converged=False)
        else:
            result = json.loads((output/'results.json').read_text())
            norm = result['history'][-1]['gradient_norm']
            relative = result['relative_gradient_norm']
            row.update(status=result['status'], seconds=result['seconds'],
                termination_reason=result.get('termination_reason'),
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
    parser.add_argument('--collect-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        summarize(args.output)
        sys.exit(0)
    if args.collect_only:
        for count in args.agents:
            record=json.loads((args.output/f'n{count}_progress.json').read_text())
            print(collect_case(record,args.output))
        summarize(args.output)
        sys.exit(0)
    with ThreadPoolExecutor(max_workers=len(args.agents)) as pool:
        records = list(pool.map(lambda n: run_case(n,args), args.agents))
    (args.output/'summary.json').write_text(json.dumps(records, indent=2)+'\n')
