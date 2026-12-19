"""Measure grouping at exactly the attraction energy times, without changing a solve."""
import argparse
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mathnew.scripts.visualize_curves import knots
from mathnew.scripts.result_layout import artifact_path
from mathnew.src import attraction


def audit(directory):
    result=json.loads((directory/'results.json').read_text())
    cfg=result['attraction_settings'];groups=result['attraction_groups']
    data=np.load(directory/'curves.npz')
    temporal=BSpline(knots(cfg['n_d'],4),np.eye(cfg['n_d']),3)
    N=BSpline(knots(cfg['n_g'],cfg['k_g']),np.eye(cfg['n_g']),cfg['k_g']-1)
    terms=attraction.integration_terms(cfg)
    plot_terms=terms if 'terms' in cfg else [dict(pairs=attraction.group_pairs([g]),times=cfg['times']) for g in groups]
    def distances(rows,term):
        T=temporal(np.asarray(term['times'])/cfg['t1']);ng=cfg['n_g']
        points=np.array([N(T@row[2*ng:])@row[:2*ng].reshape(ng,2) for row in rows])
        return np.array([np.linalg.norm(points[a]-points[b],axis=1) for a,b in term['pairs']])
    values={};curves={}
    for state in ('initial','final'):
        rows=data[state];samples=[];energy=0.
        for term in terms:
            rho=distances(rows,term);samples.append(rho.ravel())
            excess=np.maximum(rho-cfg['maximum_distance'],0.)
            energy+=np.trapz(excess**3/3,term['times'],axis=1).sum()
        rho=np.concatenate(samples)
        excess=np.maximum(rho-cfg['maximum_distance'],0.)
        values[state]=dict(mean_distance=float(rho.mean()),maximum_distance=float(rho.max()),
            fraction_within_threshold=float(np.mean(rho<=cfg['maximum_distance'])),
            rms_excess=float(np.sqrt(np.mean(excess**2))),
            energy=float(result['attraction_weight']*energy))
        curves[state]=[distances(rows,term).mean(axis=0) for term in plot_terms]
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    palette=plt.cm.viridis(np.linspace(.05,.9,len(groups)))
    for ax,state in zip(axes,('initial','final')):
        for i,curve in enumerate(curves[state]):ax.plot(plot_terms[i]['times'],curve,color=palette[i],label=f'Group {i+1}')
        ax.axhline(cfg['maximum_distance'],ls='--',c='black',label='Desired distance')
        ax.set(title=state.capitalize(),xlabel='Time (s)',ylabel='Mean pair distance within group (m)');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7,ncol=2)
    fig.savefig(artifact_path(directory, 'attraction_distances.png'),dpi=150);plt.close(fig)
    values['scope']='Exactly the fixed attraction time samples; statistics do not impose extra constraints.'
    values['groups']=groups;values['maximum_distance']=cfg['maximum_distance']
    (artifact_path(directory, 'attraction_effect.json')).write_text(json.dumps(values,indent=2)+'\n')
    return values


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();print(json.dumps(audit(a.directory),indent=2))
