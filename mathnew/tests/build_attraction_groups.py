"""Write fixed JSON groups and individual windows from nearby initial motion."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from mathnew._cpp import reparam_curve


def choose_groups(points, times, sizes, window_duration, seed):
    """Choose nearby small groups, then the window with least mean diameter."""
    if any(m<2 for m in sizes) or sum(sizes)>len(points):
        raise ValueError('Group sizes must be >=2 and fit the available agents')
    if not 0.<window_duration<=times[-1]-times[0]:
        raise ValueError('Invalid attraction window duration')
    dt=times[1]-times[0]
    window_samples=int(round(window_duration/dt))+1
    if not np.isclose((window_samples-1)*dt,window_duration):
        raise ValueError('Window duration must be a multiple of the selection time step')
    remaining=set(range(len(points)));mean=points.mean(axis=1)
    order=np.random.default_rng(seed).permutation(len(points))
    groups=[];checks=[]
    for size in sizes:
        best=None
        for anchor in order:
            anchor=int(anchor)
            if anchor not in remaining:continue
            nearest=sorted(remaining,key=lambda i:(np.linalg.norm(mean[i]-mean[anchor]),i))[:size]
            distances=np.array([np.linalg.norm(points[a]-points[b],axis=1) for a,b in combinations(nearest,2)])
            diameter=distances.max(axis=0)
            scores=np.convolve(diameter,np.ones(window_samples)/window_samples,mode='valid')
            start=int(scores.argmin());score=float(scores[start])
            if best is None or score<best[0]:best=(score,nearest,start,distances)
        score,ids,start,distances=best
        window=[round(float(times[start]),8),round(float(times[start+window_samples-1]),8)]
        groups.append(dict(agents=sorted(ids),time_window=window))
        window_distances=distances[:,start:start+window_samples]
        checks.append(dict(mean_diameter=score,min_pair_distance=float(window_distances.min()),
                           max_pair_distance=float(window_distances.max())))
        remaining.difference_update(ids)
    return groups,checks


def build(fixture, output, t1, seed, group_sizes=None, time_controls=7, window_duration=4.):
    if output.exists():raise FileExistsError(f'Refusing to overwrite group configuration: {output}')
    with np.load(fixture) as saved:
        controls=saved['initial'].copy()
        if float(saved['times'][-1])!=t1:raise ValueError('Fixture physical duration differs from t1')
    if controls.shape[1]!=30+time_controls:raise ValueError('Fixture control count differs from time_controls')
    n=len(controls)
    if group_sizes is None:
        group_sizes=[2]*max(1,n//20)+[3]*max(1,n//33)+[4]*max(1,n//50)
    times=np.linspace(0.,t1,round(t1*10)+1)
    points=np.array([reparam_curve.evaluate(times,row[:30].reshape(15,2),row[30:],t1,
                    n_g=15,n_d=time_controls,k_g=5)[0] for row in controls])
    groups,checks=choose_groups(points,times,group_sizes,window_duration,seed)
    output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(physical_duration=t1,groups=groups,source_fixture=str(fixture.resolve()),seed=seed)
    output.write_text(json.dumps(payload,indent=2)+'\n')
    output.with_suffix('.audit.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        rule='nearby initial mean-position candidates; minimum mean diameter over each fixed window',
        selection_time_step=float(times[1]-times[0]),groups=checks,
        ungrouped_agents=sorted(set(range(n))-{i for g in groups for i in g['agents']})),indent=2)+'\n')
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--t1',type=float,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--group-sizes',type=int,nargs='+')
    p.add_argument('--window-duration',type=float,default=4.)
    p.add_argument('--time-controls',type=int,default=7,choices=range(5,16));a=p.parse_args()
    print(build(a.fixture,a.output,a.t1,a.seed,a.group_sizes,a.time_controls,a.window_duration))


if __name__=='__main__':main()
