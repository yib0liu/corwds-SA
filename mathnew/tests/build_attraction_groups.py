"""Choose fixed groups from original walking positions; never modify a fixture."""
import argparse
import json
from pathlib import Path
import numpy as np
from mathnew._cpp import reparam_curve


def build(fixture, output, t1, seed, group_size=4):
    saved=np.load(fixture);controls=saved['initial']
    reference_time=t1/2
    points=np.array([reparam_curve.evaluate(np.array([reference_time]),row[:30].reshape(15,2),
                    row[30:],t1,n_g=15,n_d=7,k_g=5)[0][0] for row in controls])
    remaining=set(range(len(controls)));groups=[]
    order=np.random.default_rng(seed).permutation(len(controls))
    for anchor in order:
        anchor=int(anchor)
        if anchor not in remaining:continue
        nearest=sorted(remaining,key=lambda i:(np.linalg.norm(points[i]-points[anchor]),i))
        group=nearest[:group_size];groups.append(group);remaining.difference_update(group)
    # Avoid an unpaired singleton without discarding an agent.
    if len(groups)>1 and len(groups[-1])==1:groups[-2].extend(groups.pop())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(groups=groups,source_fixture=str(fixture),seed=seed,
        physical_duration=t1,reference_time=reference_time,rule='seeded greedy nearest groups, fixed before optimization'),indent=2)+'\n')
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--t1',type=float,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--group-size',type=int,default=4);a=p.parse_args()
    if a.group_size<2:raise ValueError('group size must be at least two')
    print(build(a.fixture,a.output,a.t1,a.seed,a.group_size))


if __name__=='__main__':main()
