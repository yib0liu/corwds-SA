"""Report shared-target motion without changing the optimization objective."""
import json
from pathlib import Path
import numpy as np
from mathnew._cpp import reparam_curve


def audit(run,case,focus_animation=False):
    config=json.loads(case.read_text())
    result=json.loads((run/'results.json').read_text())
    data=np.load(run/'curves.npz')
    members=config['shared_target_agents']; target=np.array(config['shared_target'])
    times=np.linspace(0.,40.,1601)
    motion=np.array([reparam_curve.evaluate(times,row[:30].reshape(15,2),row[30:],
        40.,n_g=15,n_d=15,k_g=5) for row in data['final']])
    positions,velocity=motion[:,0],motion[:,1]
    speeds=np.linalg.norm(velocity,axis=-1)
    minimum=float('inf'); pair=None
    for i in range(20):
        for j in range(i):
            distances=np.linalg.norm(positions[i]-positions[j],axis=-1)
            if distances.min()<minimum:
                minimum=float(distances.min()); pair=[j,i]
    rows=[]
    for i in members:
        rows.append(dict(agent=i,final_position=positions[i,-1].tolist(),
            final_distance_to_target=float(np.linalg.norm(positions[i,-1]-target)),
            final_speed=float(speeds[i,-1]),
            observations=[dict(time=float(t),distance_to_target=float(np.linalg.norm(positions[i,q]-target)),
                               speed=float(speeds[i,q])) for t in (10,20,30,40)
                          for q in [int(t*40)]],
            max_speed_last_5_seconds=float(speeds[i,times>=35].max()),
            distance_travelled_last_5_seconds=float(np.linalg.norm(np.diff(positions[i,times>=35],axis=0),axis=-1).sum())))
    report=dict(status=result['status'],seconds=result['seconds'],iterations=result['iterations'],
        sample_scope='The same 1601 pair-collision time nodes used during optimization.',
        minimum_pair_distance=minimum,closest_pair=pair,required_distance=.6,shared_agents=rows)
    (run/'checks').mkdir(exist_ok=True)
    (run/'checks/shared_target.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    scene=np.load(case.parent/'scene.npz')
    axes[0].contourf(scene['grid_axis'],scene['grid_axis'],scene['sdf'],
                    levels=[scene['sdf'].min()-1,0],colors=['.8'])
    for i in members:
        line,=axes[0].plot(positions[i,:,0],positions[i,:,1],label=f'Agent {i}')
        axes[0].scatter(*positions[i,-1],color=line.get_color())
        axes[0].annotate(str(i),positions[i,-1],xytext=(4,4),textcoords='offset points')
        axes[1].plot(times,speeds[i],label=f'Agent {i}')
    axes[0].scatter(*target,marker='*',s=150,c='black',label='Shared target')
    axes[0].set(xlabel='x (m)',ylabel='y (m)',aspect='equal',title='Optimized motion; dots at 40 s')
    axes[0].legend();axes[1].legend()
    axes[1].set(xlabel='Physical time (s)',ylabel='Speed (m/s)',title='Shared-target agents')
    (run/'plots').mkdir(exist_ok=True)
    fig.savefig(run/'plots/shared_target_motion.png',dpi=160);plt.close(fig)
    lines=['\n## Shared geometry target','',f'Agents {members}; target {target.tolist()}.',
        '',f'Minimum pair distance at the 1601 collision nodes: {minimum:.9f} m (threshold 0.6 m).',
        '', '| Agent | Final target distance (m) | Final speed (m/s) | Maximum speed in last 5 s (m/s) | Travel in last 5 s (m) |',
        '|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["agent"]} | {r["final_distance_to_target"]:.4f} | {r["final_speed"]:.6f} | {r["max_speed_last_5_seconds"]:.6f} | {r["distance_travelled_last_5_seconds"]:.6f} |')
    with (run/'REPORT.md').open('a') as stream:stream.write('\n'.join(lines)+'\n')
    if focus_animation:
        from tempfile import TemporaryDirectory
        from mathnew.scripts.visualize_curves import animate
        import shutil
        # Reuse the standard physical-time renderer; only crop the display.
        with TemporaryDirectory(prefix='shared_focus_',dir=run) as temporary:
            focus_scene={key:scene[key] for key in scene.files}
            focus_scene['extent']=np.array([.8,6.,11.,24.])
            folder=Path(temporary)
            animate(folder,len(members),data['initial'][members],
                    {'Optimized':data['final'][members]},result['settings'],
                    data['targets'][members],focus_scene)
            for suffix in ('mp4','gif'):
                shutil.move(str(folder/f'motion_{len(members)}.{suffix}'),
                            str(run/f'animations/shared_target_focus.{suffix}'))
        with (run/'REPORT.md').open('a') as stream:
            stream.write('\n[Shared-target agents: cropped animation](animations/shared_target_focus.mp4)\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('case',type=Path)
    p.add_argument('--focus-animation',action='store_true')
    a=p.parse_args();audit(a.run,a.case,a.focus_animation)
