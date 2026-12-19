"""Run 7-control 20/50/100-agent cases, then their matched 15-control cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mathnew.scripts.bench_time_controls import run_case, collect_case


def verify_inputs(root):
    """Check the exact evaluator nodes and equality of the two initial motions."""
    from mathnew._cpp import bspline, energy, reparam_curve
    from mathnew.src import attraction
    from mathnew.src.time_domain import shared_time_nodes
    records=[]
    for count in (20,50,100):
        folder=root/'inputs'/f'n{count}'
        scene=np.load(folder/'scene.npz')
        groups=json.loads((folder/'groups.json').read_text())['groups']
        terms=attraction.window_terms(groups,t1=40.,agents=count,sample_dt=.025)
        pair_times=np.linspace(0.,40.,1601)
        nodes=np.unique(np.r_[shared_time_nodes(40.,1601,65),
                              attraction.time_nodes(dict(terms=terms))/40.])
        source=np.load(folder/'original_7.npz')
        reference=None
        for nd,name in ((7,'original_7.npz'),(15,'refined_15.npz')):
            saved=np.load(folder/name);x=saved['initial']
            assert x.shape==(count,30+nd)
            assert float(saved['times'][-1])==40.
            np.testing.assert_array_equal(x[:,:30],source['initial'][:,:30])
            np.testing.assert_array_equal(saved['targets'],source['targets'])
            np.testing.assert_array_equal(saved['centers'],scene['centers'])
            g=(bspline.basis(nodes,n=nd,k=4)@x[:,30:].T).T
            if not np.all((g>0.)&(g<1.)):
                raise ValueError(f'{count} agents / {nd} controls: invalid initial g(t)')
            geometry=bspline.basis(np.linspace(0.,1.,65),n=15,k=5)
            points=np.einsum('qi,aic->aqc',geometry,x[:,:30].reshape(-1,15,2))
            wall=energy.circle_sdf(np.ascontiguousarray(points.reshape(-1,2)),
                centers=scene['centers'],circle_radius=float(scene['circle_radius']),
                beta=float(scene['beta']))[0]-.12
            if not np.all(wall>0.):
                raise ValueError(f'{count} agents / {nd} controls: invalid initial wall gap')
            pair_value=energy.pair_collision_energy(x,t1=40.,samples=1601,
                minimum_distance=.6,activation_distance=.25,n_g=15,n_d=nd,k_g=5,
                derivative_order=0)[0]
            value=attraction.evaluate(x,terms=terms,t1=40.,n_g=15,n_d=nd,
                                     k_g=5,derivative_order=0)[0]
            motion=np.array([reparam_curve.evaluate(pair_times,row[:30].reshape(15,2),
                row[30:],40.,n_g=15,n_d=nd,k_g=5) for row in x])
            error=0.
            if reference is None:reference=motion
            else:
                error=float(np.max(np.abs(motion-reference)))
                np.testing.assert_allclose(motion,reference,rtol=1e-11,atol=1e-11)
            records.append(dict(agents=count,n_d=nd,valid=True,
                min_g=float(g.min()),max_g=float(g.max()),min_wall_gap=float(wall.min()),
                collision_value=float(pair_value),attraction_value=float(value),
                max_position_velocity_difference_from_7=error,
                fixture_sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest()))
    (root/'inputs/verification.json').write_text(json.dumps(dict(
        scope='Enabled energy nodes: 65 spatial wall samples; 1601 pair times; shared range union including attraction windows.',
        cases=records),indent=2)+'\n')


def report(root):
    records=[json.loads(p.read_text()) for p in sorted(root.glob('nd*_progress.json'))]
    records.sort(key=lambda r:(r['n_d'],r['agents']))
    (root/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
    lines=['# Independent group windows: 7 and 15 temporal controls','',
        'Physical duration: 40 s. Each JSON group specifies zero-based agent indices and its own time window. '
        'Group selection uses nearby initial motion; memberships and windows remain fixed. '
        'Each 15-control initial time spline is the knot-refined version of the corresponding 7-control spline.', '',
        'Execution order: all 7-control cases finish first, then all 15-control cases. '
        'The three sizes use different retained walking fixtures. Each case is a full coupled solve; '
        'cases run concurrently with one compute thread each.', '',
        'Weights: squared length 1, geometry target 100, speed 1, each time barrier 1, '
        'reverse 1000, wall 1, mutual collision 1. Attraction follows the existing '
        'collision baseline → 0.0001 → 0.001 → 0.01 staged procedure. '
        'Every stage keeps the original input/targets and the original gradient reference. '
        'An unconverged stage stops that case; later stages are not claimed as tested.', '',
        'The 20-agent collision baseline uses polysolve; other solves use trust-region with '
        'the agent-block metric, as in the retained comparison. Absolute free-gradient tolerance '
        '1e-6, relative tolerance 1e-10; 4000 trial/iteration budget per stage. '
        'Pair/range sampling: 1601 times. Individual attraction windows use spacing <=0.025 s; '
        'their times also enter the shared range-energy/check/CCD grid. Wall/speed settings are unchanged.', '',
        '| Agents | Group JSON | Initial group proximity |', '|---|---|---|']
    for n in (20,50,100):
        lines.append(f'| {n} | [Groups](inputs/n{n}/groups.json) | [Audit](inputs/n{n}/groups.audit.json) |')
    lines+=['','| Time controls | Agents | Pipeline status | Recorded solve seconds | Accepted steps | Last gradient | Output |',
            '|---:|---:|---|---:|---:|---:|---|']
    for r in records:
        stages=r['stages'];last=stages[-1] if stages else {}
        seconds=sum(s.get('seconds',0.) for s in stages);steps=sum(s.get('iterations',0) for s in stages)
        status=r['status'];name=r['name'];dest=root/name
        grad=f'{last["gradient_norm"]:.3e}' if 'gradient_norm' in last else '—'
        links=[]
        for label,path in [('Report','REPORT.md'),('MP4',f'animations/motion_{r["agents"]}.mp4'),('Paths',f'plots/paths_{r["agents"]}.png')]:
            if (dest/path).exists():links.append(f'[{label}]({name}/{path})')
        if not links:links=[f'[Stages](nd{r["n_d"]}_n{r["agents"]}_progress.json)']
        lines.append(f'| {r["n_d"]} | {r["agents"]} | {status} | {seconds:.3f} | {steps} | {grad} | {", ".join(links)} |')
    lines+=['','Recorded solve time sums all finished stages, including unsuccessful terminal stages. '
            'While running, the current stage time is available in its log. Rendering and offline audits are excluded.',
            '', 'Completed runs use `plots/`, `animations/`, `checks/`, `history/`, and `logs/`. '
            'Intermediate stages are retained with prefixes in the final case directory.', '']
    (root/'REPORT.md').write_text('\n'.join(lines))


def run(args):
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_inputs(root)
        report(root)
        for nd in (7,15):
            config=SimpleNamespace(output=root,work=args.work.resolve(),inputs=root/'inputs',
                time_controls=nd,case_prefix=f'nd{nd}_',max_iterations=args.max_iterations)
            print(f'Starting temporal controls = {nd}',flush=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures={pool.submit(run_case,n,config):n for n in (20,50,100)}
                for future in as_completed(futures):
                    record=future.result()
                    collect_case(record,root)
                    report(root)
        return records_complete(root)


def records_complete(root):
    rows=json.loads((root/'summary.json').read_text())
    return len(rows)==6 and all(row['complete'] for row in rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('mathnew/results/group_windows_7_vs_15'))
    p.add_argument('--work',type=Path,default=Path('mathnew/.experiments/group_windows_7_vs_15'))
    p.add_argument('--max-iterations',type=int,default=4000)
    p.add_argument('--report-only',action='store_true');a=p.parse_args()
    if a.report_only:report(a.output)
    else:run(a)
