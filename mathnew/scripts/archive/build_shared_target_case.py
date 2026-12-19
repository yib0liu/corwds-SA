"""Preserve the previous map and motion; give five nearby agents one target."""
import json
import shutil
from pathlib import Path
import numpy as np


def build(output, short_paths=False):
    source=Path('mathnew/results/group_windows_7_vs_15/inputs/n20')
    output.mkdir(parents=True,exist_ok=True)
    with np.load(source/'refined_15.npz') as saved:
        fixture={key:saved[key].copy() for key in saved.files}
    members=[5,6,15,16,19]
    common=fixture['targets'][6].copy()
    original_targets=fixture['targets'].copy()
    fixture['targets'][members]=common
    if short_paths:
        from mathnew.scripts.bench_wall_newton import fit_walking_time_controls
        from mathnew.scripts.visualize_curves import knots
        # Straight short approaches in the free corridor around the same target.
        # Greville controls represent each straight segment with linear s speed.
        u=np.array([np.mean(knots(15,5)[i+1:i+5]) for i in range(15)])
        approaches=[(5,[2.2,23.],[2.2,20.2]),(19,[3.2,22.],[3.2,19.9]),
                    (6,[2.2,21.8],[2.2,19.1]),(15,[2.1,12.5],[2.1,16.3]),
                    (16,[3.1,13.8],[3.1,17.4])]
        for agent,start,end in approaches:
            cg=(1-u[:,None])*start+u[:,None]*end
            fixture['initial'][agent,:30]=cg.ravel()
            fixture['initial'][agent,30:]=fit_walking_time_controls(
                cg,1.,fixture['times'],40.,n_d=15,k_g=5)
    np.savez_compressed(output/'fixture.npz',**fixture)
    shutil.copy2(source/'scene.npz',output/'scene.npz')
    (output/'case.json').write_text(json.dumps(dict(
        source_fixture=str(source/'refined_15.npz'),agents=20,n_g=15,k_g=5,n_d=15,k_d=4,t1=40.,
        shared_target_agents=members,shared_target=common.tolist(),
        original_targets=original_targets[members].tolist(),pair_minimum_distance=.6,
        short_paths=short_paths,
        description=('Original map and the other 15 agents unchanged. Shared-target agents use '
                    '2.1–3.8 m straight approaches, with temporal controls refitted for approximately '
                    '1 m/s followed by rest in the INITIALIZATION only. ' if short_paths else
                    'Original map and all initial spatial/time controls unchanged. ')+
                    'Only targets of agents 5,6,15,16,19 share agent 6 target. '
                    'Geometry target definition unchanged; no new stopping constraint or attraction.'
    ),indent=2)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('mathnew/results/shared_target_map_20/inputs'))
    parser.add_argument('--short-paths',action='store_true')
    args=parser.parse_args();build(args.output,args.short_paths)
