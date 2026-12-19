"""Random scene initialization and joint Newton, with optional sampled walls."""
import argparse
import os
from mathnew.src import attraction
from functools import partial
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.optimize import brentq, minimize, Bounds, LinearConstraint

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from mathnew._cpp import bspline, energy, reparam_curve
from mathnew.scripts.visualize_curves import plot_initialization, animate
from mathnew.src.newton import optimize_joint
from mathnew.src.time_domain import (validate_time_map, time_map_step_size, sampled_time_gaps,
                                      shared_time_nodes)


def fit_time_controls(cg, peak_speed, stop_go, rng, times, t1, *, n_d=7, k_g=5):
    """Set speed through c_d only; c_g is read-only. Peak uses the supplied time samples."""
    if peak_speed == 0.:
        return np.full(n_d, .005)
    for attempt in range(1000):
        increments=rng.uniform(.1, 1., n_d-1)
        increments[rng.integers(n_d-1)]=rng.uniform(4., 8.)
        cd=.005+.99*np.r_[0.,np.cumsum(increments)/increments.sum()]
        if stop_go:
            # Four equal cubic controls give a constant first knot interval.
            cd[:4]=.005
        def peak(scale):
            velocity=reparam_curve.evaluate(times,cg,.005+scale*(cd-.005),t1,
                                           n_g=len(cg),n_d=n_d,k_g=k_g)[1]
            return np.linalg.norm(velocity,axis=1).max()
        if peak(1.) >= peak_speed:
            scale=brentq(lambda a: peak(a)-peak_speed,0.,1.,xtol=1e-14)
            return .005+scale*(cd-.005)
    raise RuntimeError(f'Cannot fit temporal controls to requested peak {peak_speed}')


def fit_walking_time_controls(cg, speed, times, t1, *, start=.005, n_d=7, k_g=5):
    """Fit c_d to approximately constant physical speed, then rest if reached.

    Arc-length inversion is used only to construct this initialization. The
    trajectory evaluator remains p(t)=gamma(g(t)). Nonnegative increments are
    used only in this small initialization fit, not in the trajectory optimizer.
    """
    if not np.isfinite(speed) or speed <= 0.:
        raise ValueError(f'Expected positive walking speed, got {speed}')
    end=.995
    s=np.linspace(start,end,4097)
    positions=bspline.basis(s,n=len(cg),k=k_g)@cg
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(positions,axis=0),axis=1))]
    if np.any(np.diff(arc)<=0.):
        raise ValueError('Walking initialization requires positive sampled chord lengths')
    # The reference deliberately rests at end after covering the available path.
    desired=np.interp(speed*times,arc,s)
    cumulative=np.tril(np.ones((n_d,n_d-1)),-1)
    matrix=bspline.basis(times/t1,n=n_d,k=4)@cumulative
    # Forty seconds at 1 m/s need not reach the end of a longer curve.
    remaining=desired[-1]-start
    fit=minimize(lambda x: .5*np.mean((matrix@x+start-desired)**2),
                 np.full(n_d-1,remaining/(n_d-1)),
                 jac=lambda x: matrix.T@(matrix@x+start-desired)/len(times),
                 method='SLSQP',bounds=Bounds(0.,np.inf),
                 constraints=[LinearConstraint(np.ones((1,n_d-1)),remaining,remaining)],
                 options={'ftol':1e-12,'maxiter':500})
    if not fit.success:
        raise RuntimeError(f'Walking initialization fit failed: {fit.message}')
    return start+cumulative@fit.x


def add_overspeed_samples(initial, labels, count, times, t1, rng, *, n_g=15, n_d=7, k_g=5):
    """Refit selected temporal controls; preserve existing stationary and stop-go cases."""
    result=initial.copy(); labels=list(labels)
    cd=initial[:,2*n_g:]
    candidates=np.flatnonzero(np.any(cd[:,:4]!=cd[:,:1],axis=1))
    if not 0 <= count <= len(candidates):
        raise ValueError(f'Requested {count} overspeed samples; {len(candidates)} eligible agents')
    selected=rng.permutation(candidates)[:count]
    for j,i in enumerate(selected):
        cg=result[i,:2*n_g].reshape(n_g,2)
        start=initial[i,2*n_g]
        template=np.full(n_d,start)
        template[1 if j%2==0 else -1:]=.995
        target_speed=3. if j%2==0 else 4.
        def peak(scale):
            velocity=reparam_curve.evaluate(times,cg,start+scale*(template-start),t1,
                                           n_g=n_g,n_d=n_d,k_g=k_g)[1]
            return np.linalg.norm(velocity,axis=1).max()
        available=peak(1.)
        if available<target_speed:
            raise ValueError(f'Agent {i}: temporal template reaches {available} m/s, requested {target_speed}')
        scale=brentq(lambda a: peak(a)-target_speed,0.,1.,xtol=1e-14)
        result[i,2*n_g:]=start+scale*(template-start)
        labels[i]=f'overspeed {target_speed:g} m/s ({"early" if j%2==0 else "late"})'
    return result,labels,selected.tolist()


def run(args):
    if not np.isfinite(args.t1) or args.t1 <= 0.:
        raise ValueError(f'Physical duration t1 must be finite and positive, got {args.t1}')
    rng=np.random.default_rng(args.seed)
    time_rng=np.random.default_rng(args.seed+1)
    ng,nd,kg,Q=15,args.time_controls,5,65
    if nd not in range(5,16):
        raise ValueError('Expected 5..15 temporal controls')
    D=2*ng+nd
    scene=np.load(args.scene)
    centers=scene['centers']
    geometry=dict(circle_radius=float(scene['circle_radius']),beta=float(scene['beta']))
    extent=scene['extent']
    field=partial(energy.circle_sdf,centers=centers,**geometry)
    cfg=dict(t1=args.t1,n_g=ng,n_d=nd,k_g=kg,k_d=4,length_samples=65,time_samples=65,
             v_max=2.,activation_distance=.01,radius=.12,
             wall_activation_distance=.3,wall_weight=1.,wall_samples=Q,
             reverse_weight=args.reverse_weight)
    N=bspline.basis(np.linspace(0.,1.,Q),n=ng,k=kg)
    domain=dict(n_d=nd,strict=True)
    regimes=['stationary','near_zero','low','below_limit','threshold_below',
             'threshold','threshold_above','moderate','severe','stop_go']
    requested=args.initial_peak_speeds
    times=np.linspace(0.,cfg['t1'],2001)
    sample_times=np.linspace(0.,cfg['t1'],cfg['time_samples'])
    if args.fixture:
        saved=np.load(args.fixture)
        assert len(saved['initial'])>=args.agents, f'Fixture has {len(saved["initial"])} agents, requested {args.agents}'
        initial=saved['initial'][:args.agents];targets=saved['targets'][:args.agents];centers=saved['centers']
        if initial.shape != (args.agents,D):
            raise ValueError(f'Expected fixture shape {(args.agents,D)} for {nd} temporal controls, got {initial.shape}')
        np.testing.assert_array_equal(centers,scene['centers'])
        labels=saved['regimes'][:args.agents].tolist()
        source_t1=float(saved['times'][-1])
        if source_t1!=cfg['t1']:
            labels=[re.sub(r'([0-9]+(?:\.[0-9]*)?(?:e[+-]?\d+)?) m/s',
                           lambda match: f"{float(match[1])*source_t1/cfg['t1']:.7g} m/s",
                           label.replace('overspeed ', 'peak ')) for label in labels]
    else:
        controls=[];targets=[];labels=[]
        regime_order=rng.permutation(np.arange(args.agents)%len(regimes))
        for a,regime in enumerate(regime_order):
            for attempt in range(10000):
                anchor=rng.uniform([extent[0]+1.4,extent[2]+1.4],
                                   [extent[1]-1.4,extent[3]-1.4])
                if field(anchor[None,:])[0][0]<=cfg['radius']+.05:continue
                heading=rng.uniform(0.,2*np.pi)
                along=np.linspace(0.,rng.uniform(*args.path_length),ng)
                across=rng.uniform(.3,2.)*np.sin(np.linspace(0.,rng.uniform(2.,8.),ng))
                cg=anchor+np.column_stack((along,across))@np.array([
                    [np.cos(heading),np.sin(heading)],[-np.sin(heading),np.cos(heading)]])
                cg[1:]+=rng.normal(0.,.3,(ng-1,2))
                if np.min(field(N@cg)[0]-.12)>0.:break
            else:raise RuntimeError(f'No feasible initialization for agent {a}')
            # Geometry is complete before any temporal controls are chosen.
            cd = fit_time_controls(cg, requested[regime], regime==9, time_rng,
                                   times, cfg['t1'], n_d=nd, k_g=kg)
            label='stationary' if regime==0 else f'{"stop-go" if regime==9 else "peak"} {requested[regime]:.7g} m/s'
            controls.append(np.r_[cg.ravel(),cd]);labels.append(label)
            targets.append(cg[-1].copy())
        initial=np.array(controls);targets=np.array(targets)
    modified=[]
    if args.overspeed_agents:
        initial,labels,modified=add_overspeed_samples(initial,labels,args.overspeed_agents,
                times,cfg['t1'],time_rng,n_g=ng,n_d=nd,k_g=kg)
    if args.initial_walking_speed is not None:
        initial=initial.copy()
        for row in initial:
            row[2*ng:]=fit_walking_time_controls(row[:2*ng].reshape(ng,2),
                    args.initial_walking_speed,times,cfg['t1'],start=row[2*ng],n_d=nd,k_g=kg)
        labels=[f'walking fit {args.initial_walking_speed:g} m/s']*args.agents
        modified=list(range(args.agents))
    regimes=list(dict.fromkeys(labels))
    if args.target_mode=='endpoint':
        targets=initial[:,:2*ng].reshape(-1,ng,2)[:,-1].copy()
    weights=np.array([1.,args.target_weight,args.speed_weight,1.])
    wall_enabled=not args.without_wall and cfg['wall_weight']!=0.
    pair_weight=getattr(args,'pair_weight',0.)
    if not np.isfinite(pair_weight) or pair_weight<0.:
        raise ValueError('Pair weight must be finite and nonnegative')
    pair_cfg=dict(t1=args.t1,samples=getattr(args,'pair_samples',401),
                  minimum_distance=getattr(args,'pair_distance',.6),
                  activation_distance=getattr(args,'pair_activation_distance',.25),
                  n_g=ng,n_d=nd,k_g=kg)
    attraction_weight=getattr(args,'attraction_weight',0.)
    if not np.isfinite(attraction_weight) or attraction_weight<0.:
        raise ValueError('Attraction weight must be finite and nonnegative')
    attraction_cfg=None
    attraction_groups=[]
    if attraction_weight:
        if args.attraction_groups is None:
            raise ValueError('Enabled attraction requires an explicit group JSON file')
        payload=json.loads(args.attraction_groups.read_text())
        attraction_groups=payload['groups']
        attraction_cfg=dict(t1=args.t1,n_g=ng,n_d=nd,k_g=kg,maximum_distance=args.attraction_distance)
        if attraction_groups and isinstance(attraction_groups[0],dict):
            if 'physical_duration' in payload and payload['physical_duration']!=args.t1:
                raise ValueError('Attraction JSON physical_duration differs from t1')
            attraction_cfg['terms']=attraction.window_terms(attraction_groups,t1=args.t1,
                agents=args.agents,sample_dt=args.attraction_sample_dt)
        else:
            # Retained experiments keep their original common-window objective.
            if not 0.<=args.attraction_start<args.attraction_end<=args.t1 or args.attraction_samples<2:
                raise ValueError('Invalid attraction window or sample count')
            attraction_cfg.update(pairs=attraction.group_pairs(attraction_groups),
                times=np.linspace(args.attraction_start,args.attraction_end,args.attraction_samples).tolist())
    # One immutable union for the range ENERGY and its update checks. Include
    # every enabled evaluator that sends g(t) into the spatial spline.
    grids=[getattr(args,'range_samples',65),cfg['time_samples']]
    if pair_weight: grids.append(pair_cfg['samples'])
    range_nodes=shared_time_nodes(cfg['t1'],*grids)
    if attraction_cfg:
        range_nodes=np.unique(np.r_[range_nodes,attraction.time_nodes(attraction_cfg)/args.t1])
    cfg['time_nodes']=range_nodes.tolist()
    domain.update(time_nodes=range_nodes)
    counters=dict(wall_rejections=0,time_rejections=0,wall_limited_steps=0,time_limited_steps=0,
                  min_wall_step=1.,min_time_step=1.,pair_rejections=0,pair_limited_steps=0,
                  min_pair_step=1.)
    cost=dict(attraction_energy_seconds=0.,pair_energy_seconds=0.,base_energy_seconds=0.,ccd_seconds=0.,
              pair_calls=[0,0,0],max_hessian_nonzeros=0)
    def validate(x):
        data=x.reshape(-1,D)
        if weights[3]!=0.:
            try:
                validate_time_map(data[:,2*ng:],**domain)
            except ValueError:
                counters["time_rejections"]+=1
                raise
        if not wall_enabled:return
        points=np.einsum('qi,aic->aqc',N,data[:,:2*ng].reshape(-1,ng,2))
        gap=field(np.ascontiguousarray(points.reshape(-1,2)))[0]-.12
        if np.any(gap<=0.):
            counters['wall_rejections']+=1
            raise ValueError(f'Sampled softmin wall gap {gap.min()}')
    progress=perf_counter()
    def objective(x,derivative_order=2):
        nonlocal progress
        pair=None
        if pair_weight:
            begin=perf_counter()
            try:
                pair=energy.pair_collision_energy(x.reshape(-1,D),derivative_order=derivative_order,**pair_cfg)
            except ValueError:
                counters['pair_rejections']+=1
                raise
            finally:
                cost['pair_energy_seconds']+=perf_counter()-begin
                cost['pair_calls'][derivative_order]+=1
        begin=perf_counter()
        e,g,csc=energy.joint_energy(x.reshape(-1,D),targets,weights,sdf=field if wall_enabled else None,
                                   derivative_order=derivative_order,**{k:v for k,v in cfg.items() if k!='k_d'})
        cost['base_energy_seconds']+=perf_counter()-begin
        h=sparse.csc_matrix(csc,shape=(x.size,x.size)) if derivative_order==2 else None
        if pair is not None:
            e+=pair_weight*pair[0]
            if derivative_order>=1:g=g+pair_weight*pair[1]
            if derivative_order==2:
                h=h+pair_weight*sparse.csc_matrix(pair[2],shape=h.shape)
        if attraction_weight:
            begin=perf_counter()
            ae,ag,ah=attraction.evaluate(x.reshape(-1,D),derivative_order=derivative_order,**attraction_cfg)
            cost['attraction_energy_seconds']+=perf_counter()-begin
            e+=attraction_weight*ae
            if derivative_order>=1:g=g+attraction_weight*ag
            if derivative_order==2:h=h+attraction_weight*sparse.csc_matrix(ah,shape=h.shape)
        if h is not None:cost['max_hessian_nonzeros']=max(cost['max_hessian_nonzeros'],h.nnz)
        if perf_counter()-progress>=30.:
            print(f'Current trial energy: {e:.9g}; time-domain rejections: {counters["time_rejections"]}',flush=True)
            progress=perf_counter()
        return e,g,h
    def maxstep(x0,x1):
        begin=perf_counter()
        a,b=x0.reshape(-1,D),x1.reshape(-1,D)
        wall=1. if not wall_enabled else energy.circle_wall_step_size(a,b,centers,radius=.12,samples=Q,
                                          n_g=ng,n_d=nd,k_g=kg,**geometry)
        time=time_map_step_size(a[:,2*ng:],b[:,2*ng:],**domain) if weights[3]!=0. else 1.
        counters["wall_limited_steps"]+=int(wall<1.)
        counters["time_limited_steps"]+=int(time<1.)
        counters["min_wall_step"]=min(counters["min_wall_step"],wall)
        counters["min_time_step"]=min(counters["min_time_step"],time)
        cap=min(wall,time)
        if pair_weight and cap>0.:
            # First bound the time domain so pair evaluation is defined along
            # the candidate segment. Convert the pair fraction back to x0->x1.
            pair=energy.pair_collision_step_size(a,np.ascontiguousarray(a+cap*(b-a)),
                    **{k:v for k,v in pair_cfg.items() if k!='activation_distance'})
            counters['pair_limited_steps']+=int(pair<1.)
            counters['min_pair_step']=min(counters['min_pair_step'],pair)
            cap*=pair
        cost['ccd_seconds']+=perf_counter()-begin
        return cap
    free=np.ones(initial.shape,dtype=bool)
    free[:,:2]=False;free[:,2*ng]=False
    validate(initial.ravel())
    if pair_weight:
        energy.pair_collision_energy(initial,derivative_order=0,**pair_cfg)
    velocities=[];sampled_peaks=[];initial_positions=[];wall_values=[];speed_values=[]
    for row in initial:
        cg=row[:2*ng].reshape(ng,2).copy();cd=row[2*ng:].copy()
        positions,velocity=reparam_curve.evaluate(times,cg,cd,cfg['t1'],n_g=ng,n_d=nd)
        initial_positions.append(positions[0]);velocities.append(np.linalg.norm(velocity,axis=1))
        sampled_peaks.append(np.linalg.norm(reparam_curve.evaluate(sample_times,cg,cd,cfg['t1'],n_g=ng,n_d=nd)[1],axis=1).max())
        wall_values.append(energy.wall_energy(cg,cd,field,radius=.12,samples=Q,activation_distance=.3,n_g=ng,n_d=nd)[0])
        speed_values.append(energy.speed_energy(cg,cd,cfg['t1'],cfg['time_samples'],n_g=ng,n_d=nd)[0])
    speeds=np.array(velocities);sampled_peaks=np.array(sampled_peaks)
    initial_lo,initial_hi=sampled_time_gaps(initial[:,2*ng:],n_d=nd,time_nodes=range_nodes)
    gmin,gmax=initial_lo.min(axis=-1),1-initial_hi.min(axis=-1)
    points=np.einsum('qi,aic->aqc',N,initial[:,:2*ng].reshape(-1,ng,2))
    gaps=field(np.ascontiguousarray(points.reshape(-1,2)))[0].reshape(args.agents,Q)-.12
    straight=(1-np.linspace(0.,1.,Q)[None,:,None])*np.array(initial_positions)[:,None,:]+np.linspace(0.,1.,Q)[None,:,None]*targets[:,None,:]
    # Diagnostic straight lines may cross circle centers. Only SDF values are
    # needed here; derivatives at those obstacle-interior points are undefined.
    straight_distances=np.linalg.norm(straight.reshape(-1,2)[:,None,:]-centers[None,:,:],axis=-1)-geometry['circle_radius']
    direct_gaps=(-logsumexp(-geometry['beta']*straight_distances,axis=1)/geometry['beta']).reshape(args.agents,Q)-.12
    assert np.all(gaps>0.), f'Initial wall sample gap {gaps.min()}'
    target_gaps=field(targets)[0]-cfg['radius']
    assert np.all(target_gaps>0.), f'Target gap {target_gaps.min()}'
    summary=dict(agents=args.agents,seed=args.seed,settings=cfg,geometry=geometry,
                 requested_initial_peak_speeds=requested if not args.fixture else None,
                 requested_initial_walking_speed=args.initial_walking_speed,
                 source_fixture=str(args.fixture) if args.fixture else None,
                 modified_time_agents=modified,
                 target_mode=args.target_mode,
                 fixed_controls=['P0.x','P0.y','d0'],free_parameters=int(free.sum()),
                 wall_enabled=wall_enabled,scene=str(args.scene),
                 pair_weight=pair_weight,pair_settings=pair_cfg,
                 attraction_weight=attraction_weight,attraction_settings=attraction_cfg,attraction_groups=attraction_groups,
                 min_target_wall_gap=float(target_gaps.min()),
                 weights=weights.tolist(),time_min=float(gmin.min()),time_max=float(gmax.max()),
                 min_sampled_wall_gap=float(gaps.min()),wall_active_agents=int(np.count_nonzero(wall_values)),
                 speed_active_agents=int(np.count_nonzero(speed_values)),
                 min_target_distance=float(np.linalg.norm(initial[:,:2*ng].reshape(-1,ng,2)[:,-1]-targets,axis=1).min()),
                 straight_to_target_blocked=int(np.count_nonzero(direct_gaps.min(axis=1)<=0)),
                 sampled_peak_range=[float(sampled_peaks.min()),float(sampled_peaks.max())],
                 diagnostic_peak_range=[float(speeds.min()),float(speeds.max())],
                 initial_speed_range=[float(speeds[:,0].min()),float(speeds[:,0].max())],
                 regimes={name:dict(count=labels.count(name),
                     sample_peak_min=float(sampled_peaks[np.array(labels)==name].min()),
                     sample_peak_max=float(sampled_peaks[np.array(labels)==name].max())) for name in regimes if name in labels})
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'initialization.npz',initial=initial,targets=targets,centers=centers,
                        regimes=labels,times=times,speeds=speeds,
                        circle_radius=geometry['circle_radius'],beta=geometry['beta'])
    lengths=np.linalg.norm(np.diff(points,axis=1),axis=2).sum(axis=1)
    summary['spatial_length_range']=[float(lengths.min()),float(lengths.max())]
    summary['spatial_length_by_regime']={name: [float(lengths[np.array(labels)==name].min()), float(lengths[np.array(labels)==name].max())] for name in regimes if name in labels}
    (args.output/'initialization.json').write_text(json.dumps(summary,indent=2))
    plot_initialization(args.output,initial,targets,labels,cfg,scene)
    print(json.dumps(summary,indent=2),flush=True)
    if args.initialize_only:
        animate(args.output,args.agents,initial,{},cfg,targets,scene,groups=attraction_groups)
        (args.output/'REPORT.md').write_text(
            f'# Independent spatial and temporal initialization: {args.agents} agents\n\n'
            f'Physical duration: {cfg["t1"]:g} seconds; normalized time is t/t1.\n\n'
            f'Sampled full spatial lengths: {lengths.min():.3f}–{lengths.max():.3f} m. '
            'Geometry is generated before setting speed. Only temporal controls are adjusted to set speed; '
            f'Target selection: {args.target_mode}; stored fixture targets are preserved unless endpoint mode is explicit. '
            'Spatial P0 and temporal d0 are fixed; d_last is free.\n\n'
            f'Shared sampled time-map range: [{gmin.min():.9g}, {gmax.max():.9g}] within (0, 1). '
            f'Minimum wall clearance after agent radius: {gaps.min():.9g} m at 65 spatial samples. '
            'This is a sampled wall check, not a continuous collision certificate.\n\n'
            f'{summary["speed_active_agents"]} agents activate the speed penalty on its 65 time samples. '
            f'{len(modified)} agents had only temporal controls refitted. '
            f'Dense sampled maximum speed: {speeds.max():.9g} m/s. '
            'Stop-go uses a constant first time-spline interval. The speed fit uses 2001 time samples.\n\n'
            'Initialization only: no optimization has been run on this fixture.\n\n'
            '![Full spatial curves](initialization.png)\n\n![Initial speed profiles](initial_speeds.png)\n\n'
            f'![Physical-time animation](motion_{args.agents}.gif)\n\n[MP4](motion_{args.agents}.mp4)\n')
        return summary
    started=perf_counter()
    accepted_progress=started
    iteration_log=args.output/'iterations.jsonl'
    iteration_log.write_text('')
    def log_iteration(entry):
        nonlocal accepted_progress
        now=perf_counter()
        entry.update(seconds=now-started, counters=counters.copy(),
                     pair_energy_seconds=cost['pair_energy_seconds'],
                     base_energy_seconds=cost['base_energy_seconds'],
                     ccd_seconds=cost['ccd_seconds'])
        with iteration_log.open('a') as stream:
            stream.write(json.dumps(entry)+'\n')
        if now-accepted_progress>=30.:
            print(f'Accepted iteration {entry["iteration"]}: energy {entry["value"]:.9g}; '
                  f'gradient norm {entry["gradient_norm"]:.9g}; '
                  f'step norm {entry["accepted_step_norm"]:.9g}',flush=True)
            accepted_progress=now
    solver_backend=getattr(args,'solver','polysolve')
    prior_steps=0
    start=initial.ravel()
    reference_gradient=None
    if getattr(args,'resume',None) and getattr(args,'warm_start',None):
        raise ValueError('Choose checkpoint continuation or warm start, not both')
    if getattr(args,'warm_start',None):
        if solver_backend!='trust-region':raise ValueError('Warm start currently supports trust-region')
        from mathnew.scripts.interaction_checkpoint import load_warm_start
        start=load_warm_start(args.warm_start,initial,targets,centers,free)
        validate(start)
        # Preserve the reference of THIS objective at the ORIGINAL fixture.
        reference_gradient=float(np.linalg.norm(objective(initial.ravel(),derivative_order=1)[1][free.ravel()]))
    if getattr(args,'resume',None):
        if solver_backend!='trust-region':raise ValueError('Checkpoint continuation currently supports trust-region')
        from mathnew.scripts.interaction_checkpoint import load_checkpoint
        start,reference_gradient,prior_steps=load_checkpoint(args.resume,initial,targets,centers,summary,free)
        validate(start)
    segment_start=start.copy()
    polishing=None
    if getattr(args,'polish_blocks',0):
        if solver_backend!='trust-region':raise ValueError('Block polish currently supports trust-region')
        from mathnew.src.block_polish import polish
        if reference_gradient is None:
            reference_gradient=float(np.linalg.norm(objective(initial.ravel(),derivative_order=1)[1][free.ravel()]))
        linear_constraints=None
        if getattr(args,'polish_time_aware',False) and weights[3]!=0.:
            from scipy.interpolate import BSpline
            from mathnew.scripts.visualize_curves import knots
            T=BSpline(knots(nd,4),np.eye(nd),3)(range_nodes)
            A=sparse.kron(sparse.eye(args.agents),sparse.hstack([sparse.csr_matrix((len(T),2*ng)),
                sparse.csr_matrix(T)]),format='csr')
            def linear_constraints(x,indices):
                low,high=sampled_time_gaps(x.reshape(-1,D)[:,2*ng:],n_d=nd,time_nodes=range_nodes)
                return A[:,indices],-.99*low.ravel(),.99*high.ravel()
        start,polishing=polish(start,objective,free,rounds=args.polish_blocks,
            trials=args.polish_trials,validate=validate,step_size=maxstep,
            record_iterates=getattr(args,'record_iterates',False),linear_constraints=linear_constraints,
            columns=np.arange(2*ng,D) if getattr(args,'polish_time_only',False) else None)
        polishing['time_aware_directions']=linear_constraints is not None
        (args.output/'block_polish.json').write_text(json.dumps(
            {k:v for k,v in polishing.items() if k!='snapshots'},indent=2)+'\n')
    optimizer=optimize_joint
    optimizer_options={}
    solver_options=dict(max_iterations=args.max_iterations)
    if solver_backend=='trust-region':
        from mathnew.src.trust_newton import solve
        optimizer=solve
        solver_options['subproblem']=getattr(args,'trust_subproblem','krylov')
        def checkpoint(parameters,reference_gradient,accepted):
            interval=getattr(args,'checkpoint_every',100)
            if interval and accepted%interval==0:
                temporary=args.output/'checkpoint.tmp.npz'
                np.savez_compressed(temporary,parameters=parameters,initial=initial,targets=targets,
                    reference_gradient_norm=reference_gradient,accepted_steps=prior_steps+accepted+
                    (polishing['accepted_steps'] if polishing else 0))
                os.replace(temporary,args.output/'checkpoint.npz')
        optimizer_options['checkpoint_callback']=checkpoint
        optimizer_options['reference_gradient_norm']=reference_gradient
        metric=getattr(args,'trust_metric','diagonal')
        if metric=='agent-block':
            optimizer_options['block_sizes']=free.sum(axis=1).tolist()
        elif metric=='global-spectral':
            optimizer_options['block_sizes']=[int(free.sum())]
    result=optimizer(start,objective,np.flatnonzero(free.ravel()),
                          validate=validate,step_size=maxstep,derivative_orders=True,
                          record_iterates=getattr(args,'record_iterates',False),
                          iteration_callback=log_iteration,
                          solver_params=solver_options,**optimizer_options)
    elapsed=perf_counter()-started
    result.update(warm_started_from=str(args.warm_start) if getattr(args,'warm_start',None) else None,
                  continued_from=str(args.resume) if getattr(args,'resume',None) else None,
                  prior_accepted_steps=prior_steps,cumulative_accepted_steps=prior_steps+result['iterations'])
    accepted_iterates=result.pop('accepted_iterates',None)
    if polishing is not None:
        prefix=polishing.pop('snapshots')
        result['block_polish']=polishing
        result['cumulative_accepted_steps']+=polishing['accepted_steps']
        if accepted_iterates is not None:
            accepted_iterates={
                'parameters':np.concatenate([prefix,accepted_iterates['parameters']]),
                'kind':np.r_[['block_initial']+['block_step']*(len(prefix)-1),accepted_iterates['kind']],
                'iteration':np.r_[np.arange(-1,len(prefix)-1),accepted_iterates['iteration']],
                'solver_status':np.r_[np.zeros(len(prefix),dtype=int),accepted_iterates['solver_status']]}
    if accepted_iterates is not None:
        np.savez_compressed(args.output/'accepted_iterates.npz',**accepted_iterates)
        result['accepted_iterates_file']='accepted_iterates.npz'
        result['accepted_iterate_snapshots']=len(accepted_iterates['parameters'])
    final=result.pop('parameters').reshape(-1,D)
    np.testing.assert_array_equal(final[~free],initial[~free])
    validate(final.ravel())
    if pair_weight:
        energy.pair_collision_energy(final,derivative_order=0,**pair_cfg)
    print(f'{args.agents} agents: {result["status"]}, {result["iterations"]} steps, {elapsed:.3f}s',flush=True)
    lower_values,upper_values=sampled_time_gaps(final[:,2*ng:],n_d=nd,time_nodes=range_nodes)
    fmin,fmax=lower_values.min(axis=-1),1-upper_values.min(axis=-1)
    final_points=np.einsum('qi,aic->aqc',N,final[:,:2*ng].reshape(-1,ng,2))
    final_gap=field(np.ascontiguousarray(final_points.reshape(-1,2)))[0]-.12
    lower_gap,upper_gap=lower_values.min(axis=-1),upper_values.min(axis=-1)
    result['boundary_audit']=dict(scope='shared time samples',samples=len(range_nodes),min_time=float(fmin.min()),max_time=float(fmax.max()),
        min_lower_gap=str(lower_gap.min()),min_upper_gap=str(upper_gap.min()),
        min_wall_gap=float(final_gap.min()),counters=counters)
    print(json.dumps(dict(status=result['status'],iterations=result['iterations'],seconds=elapsed,
          final=result['history'][-1],last_iterations=result['history'][-4:],
          boundary_audit=result['boundary_audit'],rejected_steps=result['rejected_steps'],
          solver_params=result['solver_params']),indent=2),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    result.update(solver_backend=solver_backend,time_range_model='fixed_sampled_ipc',seconds=elapsed,settings=cfg,geometry=geometry,seed=args.seed,agents=args.agents,
                  target_mode=args.target_mode,
                  fixed_controls=['P0.x','P0.y','d0'],free_parameters=int(free.sum()),
                  final_d_last_range=[float(final[:,-1].min()),float(final[:,-1].max())],
                  changed_d_last_agents=int(np.count_nonzero(final[:,-1]!=initial[:,-1])),
                  weights=weights.tolist(),wall_enabled=wall_enabled,scene=str(args.scene))
    result.update(pair_weight=pair_weight,pair_settings=pair_cfg,cost=cost,
                  attraction_weight=attraction_weight,attraction_settings=attraction_cfg,attraction_groups=attraction_groups)
    np.savez_compressed(args.output/'curves.npz',initial=initial,optimization_start=segment_start.reshape(-1,D),
                        final=final,targets=targets,centers=centers)
    (args.output/'results.json').write_text(json.dumps(result,indent=2))
    animate(args.output,args.agents,initial,{f'Optimized: {result["status"]}':final},cfg,targets,scene,groups=attraction_groups)
    if attraction_weight:
        from mathnew.scripts.audit_attraction_effect import audit
        audit(args.output)
    (args.output/'REPORT.md').write_text(
        f'# Joint Newton ({solver_backend}): {args.agents} agents\n\n'
        f'Physical duration: {cfg["t1"]:g} seconds; normalized time is t/t1.\n\n'
        f'{elapsed:.3f} seconds; {result["iterations"]} iterations; '
        f'status: `{result["status"]}`; termination: `{result["termination_reason"]}`.\n\n'
        f'Iteration unit: {result.get("iteration_unit","accepted Newton step")}; '
        f'total trust-region proposals: {result.get("trials","not applicable")}.\n\n'
        f'Final free-gradient L2 norm: {result["history"][-1]["gradient_norm"]:.9g}. '
        'Absolute convergence requires <= 1e-6. Other stop criteria retain their names.\n\n'
        f'Warm-start source: {result.get("warm_started_from")}; checkpoint source: {result.get("continued_from")}. '
        'Original fixture and targets are preserved; plots compare the original fixture with the final state. '
        'Recorded accepted iterates cover this solve segment only.\n\n'
        f'Conditional block prepass: {result.get("block_polish")}. '
        'The reported final convergence test uses the full free gradient.\n\n'
        f'Wall energy and wall CCD enabled: {wall_enabled}. '
        f'Time feasibility checks and maxstep enabled: {weights[3]!=0.}. '
        f'Range barrier and maxstep use the same {len(range_nodes)} fixed time nodes, including endpoints and enabled pair/speed nodes. '
        'No between-node time extrema are enforced by the optimizer. '
        f'Weights [squared length, target, speed, both time barriers] = {weights.tolist()}. '
        f'Backward-progress soft weight = {args.reverse_weight:g}; exact span-wise integral, no backward CCD. '
        'Zero-weight terms are skipped by the joint C++ evaluator. '
        'Only spatial P0 and temporal d0 are fixed; d_last is free. '
        f'Target initialization mode: {args.target_mode}; targets stay fixed during the solve. '
        'Solver settings and iteration diagnostics '
        'are saved in results.json. Timing includes the joint solve only.\n\n'
        'Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. '
        f'Inter-agent collision weight: {pair_weight:g}; same-time samples: {pair_cfg["samples"]}; '
        f'minimum center distance: {pair_cfg["minimum_distance"]:g} m. '
        'Pair feasibility and CCD run only when this weight is positive. '
        'Pair CCD is continuous along the control update at those time nodes; '
        'physical motion between time nodes is not certified.\n\n'
        f'Attraction weight: {attraction_weight:g}; fixed groups: {attraction_groups}. '
        'Attraction uses its stored time window and adds no CCD constraint.\n\n'
        f'![Initialization](initialization.png)\n\n![Speed profiles](initial_speeds.png)\n\n'
        f'![Initial and final paths](paths_{args.agents}.png)\n\n'
        f'![Physical-time animation](motion_{args.agents}.gif)\n\n[MP4](motion_{args.agents}.mp4)\n')
    from mathnew.scripts.result_layout import organize_run
    organize_run(args.output)
    if accepted_iterates is not None:
        result['accepted_iterates_file'] = 'history/accepted_iterates.npz'
    return result


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--t1',type=float,required=True,help='Physical duration in seconds; normalized time is t/t1')
    parser.add_argument('--scene',type=Path,default=Path('mathnew/results/circle_sdf_30x30/scene.npz'))
    parser.add_argument('--without-wall',action='store_true')
    parser.add_argument('--target-weight',type=float,default=10.,help='Weight on the final spatial control point target penalty')
    parser.add_argument('--speed-weight',type=float,default=1.)
    parser.add_argument('--reverse-weight',type=float,default=0.,help='Soft penalty on negative physical-time progress rate; no hard monotonicity constraint')
    parser.add_argument('--attraction-weight',type=float,default=0.)
    parser.add_argument('--attraction-groups',type=Path,help='JSON groups with agents (zero-based) and time_window (seconds)')
    parser.add_argument('--attraction-sample-dt',type=float,default=.025,help='Maximum time spacing within each JSON group window')
    parser.add_argument('--attraction-distance',type=float,default=2.)
    parser.add_argument('--attraction-start',type=float,default=10.)
    parser.add_argument('--attraction-end',type=float,default=30.)
    parser.add_argument('--attraction-samples',type=int,default=801)
    parser.add_argument('--pair-weight',type=float,default=0.)
    parser.add_argument('--pair-samples',type=int,default=401)
    parser.add_argument('--range-samples',type=int,default=65,
                        help='Base time-boundary grid; unioned with enabled speed/pair grids and shared with maxstep')
    parser.add_argument('--pair-distance',type=float,default=.6)
    parser.add_argument('--pair-activation-distance',type=float,default=.25)
    parser.add_argument('--target-mode',choices=['endpoint','fixture'],default='fixture',
                        help='Preserve stored fixture targets by default; endpoint explicitly replaces them with current curve endpoints')
    parser.add_argument('--path-length',type=float,nargs=2,default=(8.,16.),metavar=('MIN','MAX'),help='Spatial longitudinal extent in meters, independent of speed')
    parser.add_argument('--agents',type=int,default=100)
    parser.add_argument('--time-controls',type=int,default=15,choices=range(5,16),
                        help='Number of cubic temporal controls; supplied fixture must match')
    parser.add_argument('--initialize-only',action='store_true')
    parser.add_argument('--record-iterates',action='store_true',help='Save accepted control snapshots for an offline energy-activation audit')
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--initial-peak-speeds',type=float,nargs=10,
                        default=[0.,1e-5,.5,1.8,2.-1e-6,2.,2.+1e-6,4.,12.,6.],
                        help='Ten physical peak speeds in m/s for new geometry; first stationary, last stop-go')
    temporal_fit=parser.add_mutually_exclusive_group()
    temporal_fit.add_argument('--overspeed-agents',type=int,default=0,help='Refit this many agents to early 3 m/s or late 4 m/s peaks; preserve geometry and existing stops')
    temporal_fit.add_argument('--initial-walking-speed',type=float,help='Refit c_d only: exact starting speed in m/s, approximate uniform walking followed by rest')
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--max-iterations',type=int,default=1500)
    parser.add_argument('--warm-start',type=Path,help='curves.npz final state; original fixture, targets and fixed controls must match')
    parser.add_argument('--polish-blocks',type=int,default=0,help='Optional largest-gradient-agent conditional rounds before the joint solve')
    parser.add_argument('--polish-trials',type=int,default=40,help='Trust trials per conditional round')
    parser.add_argument('--polish-time-aware',action='store_true',help='Include existing sampled time-domain limits in conditional quadratic directions')
    parser.add_argument('--polish-time-only',action='store_true',help='Update only temporal controls during the optional conditional prepass')
    parser.add_argument('--resume',type=Path,help='Accepted-state checkpoint; original fixture, targets and objective must match')
    parser.add_argument('--checkpoint-every',type=int,default=100,help='Trust-region accepted steps between diagnostic checkpoints; 0 disables')
    parser.add_argument('--trust-metric',choices=['diagonal','agent-block','global-spectral'],default='diagonal')
    parser.add_argument('--trust-subproblem',choices=['krylov','exact'],default='krylov')
    parser.add_argument('--solver',choices=['polysolve','trust-region'],default='polysolve',
                        help='Opt-in trust-region comparison; same objective, targets, feasibility hooks and gradient tolerances')
    parser.add_argument('--output',type=Path,default=Path('mathnew/results/circle_softmin_wall'))
    return parser.parse_args(argv)


if __name__=='__main__':
    run(parse_args())
