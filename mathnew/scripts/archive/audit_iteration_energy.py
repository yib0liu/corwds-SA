"""Replay every recorded accepted iterate and measure each enabled energy.

python -m mathnew.scripts.audit_iteration_energy RESULT_DIRECTORY

The audit does not change the optimization objective or its quadrature. Values
and gradients are weighted exactly as in the saved solve. Trial/rejected steps
are outside the recorded scope.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from mathnew._cpp import energy, reparam_curve
from mathnew.src import attraction
from mathnew.scripts.result_layout import artifact_path
from mathnew.src.time_domain import sampled_time_basis


NAMES = ('squared_length', 'target', 'speed', 'lower', 'upper', 'reverse', 'wall')
NEGATIVE_VALUE_TOLERANCE = 1e-12  # Weighted energy units; diagnostic only.


class TermEvaluator:
    """Use existing C++ kernels, requesting gradients without Hessians."""

    def __init__(self, settings, weights, targets, *, centers=None, geometry=None,
                 wall_enabled=False, pair_weight=0., pair_settings=None,
                 attraction_weight=0., attraction_settings=None):
        if 'quadrature_rtol' in settings or 'quadrature_atol' in settings:
            raise ValueError('Historical integrated-barrier results require their original code revision')
        self.cfg = {key: value for key, value in settings.items() if key != 'k_d'}
        self.ng, self.nd = settings['n_g'], settings['n_d']
        self.dimension = 2*self.ng+self.nd
        self.targets = np.ascontiguousarray(targets, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.wall_enabled = wall_enabled and settings.get('wall_weight', 0.) != 0.
        self.field = (partial(energy.circle_sdf, centers=np.ascontiguousarray(centers),
                              **geometry) if self.wall_enabled else None)
        self.term_weights = np.r_[self.weights[:3], self.weights[3], self.weights[3],
                                  settings.get('reverse_weight', 0.),
                                  settings.get('wall_weight', 0.) if self.wall_enabled else 0.]
        self.pair_weight = pair_weight
        self.pair_settings = pair_settings
        self.names = NAMES+('pair_collision',) if pair_weight else NAMES
        if pair_weight:
            self.term_weights = np.r_[self.term_weights, pair_weight]
        self.attraction_weight=attraction_weight
        self.attraction_settings=attraction_settings
        if attraction_weight:
            self.names+=('attraction',)
            self.term_weights=np.r_[self.term_weights,attraction_weight]
        self.minimum_pair_distance = float('inf')
        self.active_pairs = set()
        self.failure_data = {}
        # Only P0.x, P0.y and d0 are fixed in this experiment family.
        self.free = np.ones(self.dimension, dtype=bool)
        self.free[[0, 1, 2*self.ng]] = False
        if self.weights[3] != 0:
            nodes,self.time_basis=sampled_time_basis(n_d=self.nd,
                samples=settings['time_samples'],time_nodes=settings.get('time_nodes'),t1=settings['t1'])
            widths=np.diff(nodes.astype(np.longdouble))*np.longdouble(settings['t1'])/2
            self.time_weights=np.zeros(len(nodes),dtype=np.longdouble)
            self.time_weights[:-1]+=widths;self.time_weights[1:]+=widths

    def _call(self, controls, target, term, *, cfg=None):
        options = dict(self.cfg if cfg is None else cfg)
        options.update(reverse_weight=0., wall_weight=0.)
        weights = np.zeros(4)
        if term < 5:
            index = min(term, 3)
            weights[index] = self.weights[index]
        elif term == 5:
            options['reverse_weight'] = self.term_weights[term]
        else:
            options['wall_weight'] = self.term_weights[term]
        value, gradient, _ = energy.joint_energy(
            np.ascontiguousarray(controls.reshape(1, -1)), target.reshape(1, 2), weights,
            sdf=self.field if term == 6 else None, derivative_order=1, **options)
        return value, gradient

    def boundary(self, controls, target, side):
        """Evaluate each original gap without rounding transformed controls."""
        cd=np.asarray(controls[2*self.ng:],dtype=np.longdouble)
        offset=self.time_basis@(cd-cd[0])
        low=cd[0]+offset;high=(np.longdouble(1)-cd[0])-offset
        if not (np.all(low>0) and np.all(high>0)):
            raise ValueError('Time-range audit requires positive original sampled gaps')
        gap=high if side else low
        h=np.longdouble(self.cfg['activation_distance']);active=gap<h
        gap=gap[active];delta=gap-h;log=np.log(gap/h)
        weights=self.time_weights[active]*np.longdouble(self.weights[3])
        value=-np.sum(weights*delta*delta*log)
        first=(1 if side==0 else -1)*weights*(-2*delta*log-delta*delta/gap)
        gradient=np.zeros(self.dimension)
        gradient[2*self.ng:]=first@self.time_basis[active]
        return float(value),gradient

    def positions(self, controls, times, cfg):
        """Replay the optimizer's arithmetic for near-contact log barriers.

        Independent basis/derivative comparisons belong to the numerical tests;
        changing the position evaluator here amplifies last-bit differences by
        the reciprocal contact gap and misattributes the recorded energy.
        """
        return np.array([reparam_curve.evaluate(
            np.ascontiguousarray(times), np.ascontiguousarray(row[:2*self.ng].reshape(-1,2)),
            np.ascontiguousarray(row[2*self.ng:]), cfg['t1'],
            n_g=self.ng, n_d=self.nd, k_g=cfg['k_g'])[0] for row in controls])

    def evaluate(self, controls):
        self.failure_data = {}
        controls = np.asarray(controls).reshape(-1, self.dimension)
        values = np.zeros((len(controls), len(self.names)))
        gradients = np.zeros((len(controls), len(self.names), self.dimension))
        for agent, (row, target) in enumerate(zip(controls, self.targets)):
            for term in range(len(NAMES)):
                if self.term_weights[term] == 0:
                    continue
                if term in (3, 4):
                    value, gradient = self.boundary(row, target, term-3)
                else:
                    value, gradient = self._call(row, target, term)
                values[agent, term], gradients[agent, term] = value, gradient
        if self.pair_weight:
            e, g, _ = energy.pair_collision_energy(np.ascontiguousarray(controls),
                            derivative_order=1, **self.pair_settings)
            # Half of each pair value is attributed to each agent for display;
            # gradients are the full coupled objective's true agent blocks.
            cfg = self.pair_settings
            times = cfg['t1']*(np.arange(cfg['samples'], dtype=float)/(cfg['samples']-1))
            points = self.positions(controls, times, cfg)
            a, b = np.triu_indices(len(controls), 1)
            delta = points[a]-points[b]
            rho = np.hypot(delta[...,0], delta[...,1])
            if rho.size:
                self.minimum_pair_distance = min(self.minimum_pair_distance, float(rho.min()))
            d = rho-cfg['minimum_distance']
            if np.any(d<=0.):
                self.failure_data=dict(pair_points=points.copy(),
                    pair_indices=np.column_stack((a,b)),pair_deltas=delta.copy(),
                    pair_distances=rho.copy(),pair_gaps=d.copy(),pair_times=times.copy(),
                    pair_cpp_value=np.asarray(e))
                raise ValueError('Accepted iterate has infeasible sampled inter-agent distance')
            h = cfg['activation_distance']
            active = d<h
            self.active_pairs.update(zip(a[np.any(active, axis=1)].tolist(),
                                         b[np.any(active, axis=1)].tolist()))
            v = np.zeros_like(d)
            v[active] = -(d[active]-h)**2*np.log(d[active]/h)
            w = np.full(cfg['samples'], cfg['t1']/(cfg['samples']-1)); w[[0, -1]] *= .5
            pair_values = v@w*self.pair_weight
            np.add.at(values[:, self.names.index("pair_collision")], a, pair_values/2)
            np.add.at(values[:, self.names.index("pair_collision")], b, pair_values/2)
            gradients[:, self.names.index("pair_collision")] = self.pair_weight*g.reshape(controls.shape)
            try:
                np.testing.assert_allclose(pair_values.sum(), self.pair_weight*e, rtol=2e-10, atol=2e-9)
            except AssertionError:
                self.failure_data=dict(pair_integrands=v.copy(),pair_time_weights=w.copy(),
                    pair_values=pair_values.copy(),pair_cpp_value=np.asarray(self.pair_weight*e))
                raise
        if self.attraction_weight:
            cfg=self.attraction_settings
            e,g,_=attraction.evaluate(controls,derivative_order=1,**cfg)
            total=0.
            for term in attraction.integration_terms(cfg):
                times=np.asarray(term['times'])
                points=self.positions(controls,times,cfg)
                weights=np.zeros(len(times));weights[:-1]+=np.diff(times)/2;weights[1:]+=np.diff(times)/2
                for a,b in term['pairs']:
                    excess=np.linalg.norm(points[a]-points[b],axis=-1)-cfg['maximum_distance']
                    # The piecewise penalty itself, not a clamp of trajectory parameters.
                    v=np.zeros_like(excess);active=excess>0.;v[active]=excess[active]**3/3
                    pair_value=self.attraction_weight*(weights@v)
                    values[a,-1]+=pair_value/2;values[b,-1]+=pair_value/2;total+=pair_value
            gradients[:,-1]=self.attraction_weight*g.reshape(controls.shape)
            np.testing.assert_allclose(total,self.attraction_weight*e,rtol=2e-10,atol=2e-9)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gradients)):
            raise ValueError('Nonfinite energy audit result')
        # Keep raw signs: polynomial quadrature near a zero-rate interval can
        # produce tiny negative roundoff. The report exposes it without clipping.
        if values.min() < -NEGATIVE_VALUE_TOLERANCE:
            agent, term = np.unravel_index(np.argmin(values), values.shape)
            raise ValueError(f'Materially negative weighted {self.names[term]} energy '
                             f'{values[agent, term]} at agent {agent}; '
                             f'diagnostic tolerance is {NEGATIVE_VALUE_TOLERANCE}')
        return values, gradients

    def combined(self, controls):
        options = dict(self.cfg)
        if not self.wall_enabled:
            options['wall_weight'] = 0.
        value, gradient = energy.joint_energy(np.ascontiguousarray(controls), self.targets, self.weights,
                                   sdf=self.field, derivative_order=1, **options)[:2]
        if self.pair_weight:
            e, g, _ = energy.pair_collision_energy(np.ascontiguousarray(controls),
                              derivative_order=1, **self.pair_settings)
            value += self.pair_weight*e
            gradient = gradient+self.pair_weight*g
        if self.attraction_weight:
            e,g,_=attraction.evaluate(controls,derivative_order=1,**self.attraction_settings)
            value+=self.attraction_weight*e
            gradient=gradient+self.attraction_weight*g
        return value, gradient


def independent_boundary(cd, settings, side):
    """High-precision arithmetic oracle for the implemented cubic coefficients.

    Exact rational knots and the stored float coefficients differ at roundoff
    scale. Tiny barrier gaps amplify that difference, so this audit checks the
    recorded coefficient model; independent spline-basis tests cover its accuracy.
    """
    import mpmath as mp
    from mathnew.src.spline_basis.cubic_coefficients import COEFFICIENTS
    from mathnew.src.time_domain import uniform_time_nodes
    nd,h,t1=settings['n_d'],settings['activation_distance'],settings['t1']
    nodes=np.asarray(settings.get('time_nodes',uniform_time_nodes(settings['time_samples'],t1)))
    with mp.workdps(60):
        controls=[mp.mpf(float(c)) for c in cd]
        times=[mp.mpf(float(t)) for t in nodes]
        height=mp.mpf(h);duration=mp.mpf(t1)
        value=mp.mpf(0);gradient=[mp.mpf(0) for _ in cd]
        for q,time in enumerate(times):
            span=int(np.searchsorted(np.arange(1,nd-3)/(nd-3),nodes[q],side='right'))
            u=time*(nd-3)-span
            local=[sum(mp.mpf(float(c))*u**power for power,c in enumerate(row))
                   for row in COEFFICIENTS[nd][span]]
            local[0]=1-sum(local[1:])
            offset=sum(local[j]*(controls[span+j]-controls[0]) for j in range(4))
            gap=1-controls[0]-offset if side else controls[0]+offset
            if gap<=0:raise ValueError('Nonpositive gap at an energy sample')
            if gap>=height:continue
            weight=duration*((time-times[q-1] if q else 0)+
                             (times[q+1]-time if q+1<len(times) else 0))/2
            delta=gap-height;log=mp.log(gap/height)
            value-=weight*delta**2*log
            first=(1 if side==0 else -1)*weight*(-2*delta*log-delta**2/gap)
            for j in range(4):gradient[span+j]+=first*local[j]
        return float(value),np.array([float(v) for v in gradient]),0.


def _first_positive(values):
    indices = np.flatnonzero(values > 0)
    return int(indices[0]) if len(indices) else None


def sampled_wall_feasibility(settings, wall_enabled, agents, snapshots, distinct_snapshots):
    """Summarize the domain check already performed by every wall kernel call."""
    samples = settings['wall_samples'] if wall_enabled else 0
    return dict(status='passed' if wall_enabled else 'disabled',
        scope='Only the fixed spatial samples used by the wall energy, at recorded accepted states.',
        samples_per_agent=samples, agents=agents, recorded_snapshots=snapshots,
        distinct_evaluated_snapshots=distinct_snapshots,
        evaluated_distinct_sample_points=distinct_snapshots*agents*samples,
        covered_recorded_sample_points=snapshots*agents*samples,
        duplicate_states_reused=snapshots-distinct_snapshots,
        parameter_rule='s_j = j / (wall_samples - 1)',
        required_gap='circle-softmin SDF(gamma(s_j)) - radius > 0, finite',
        evidence='wall_energy calls ipc_barrier on every sample; ipc_barrier throws on nonfinite or nonpositive gap before activation filtering.',
        additional_field_evaluations=0, off_grid_points_checked=False,
        ccd_paths_independently_replayed=False, rejected_trials_audited=False)


def recorded_start(result,saved):
    """Resolve the segment's first state while retaining the original fixture."""
    if 'optimization_start' in saved:
        return saved['optimization_start']
    source=result.get('warm_started_from') or result.get('continued_from')
    if source:
        with np.load(source) as earlier:
            np.testing.assert_array_equal(earlier['initial'],saved['initial'])
            np.testing.assert_array_equal(earlier['targets'],saved['targets'])
            key='final' if result.get('warm_started_from') else 'parameters'
            return earlier[key].reshape(saved['initial'].shape)
    return saved['initial']


def audit_iterations(directory):
    directory = Path(directory)
    started = perf_counter()
    result = json.loads((directory/'results.json').read_text())
    saved = np.load(directory/'curves.npz')
    recorded = np.load(directory/result.get('accepted_iterates_file', 'accepted_iterates.npz'))
    parameters = recorded['parameters']
    count, agents = len(parameters), len(saved['initial'])
    evaluator = TermEvaluator(result['settings'], result['weights'], saved['targets'],
                              centers=saved['centers'] if 'centers' in saved else None,
                              geometry=result.get('geometry'), wall_enabled=result['wall_enabled'],
                              pair_weight=result.get('pair_weight', 0.), pair_settings=result.get('pair_settings'),
                              attraction_weight=result.get('attraction_weight',0.),attraction_settings=result.get('attraction_settings'))
    names = evaluator.names
    if result.get('fixed_controls') != ['P0.x', 'P0.y', 'd0']:
        raise ValueError('This audit expects the saved fixed controls P0.x, P0.y and d0')
    parameters = parameters.reshape(count, agents, evaluator.dimension)
    expected_start=recorded_start(result,saved)
    np.testing.assert_array_equal(parameters[0],expected_start)
    np.testing.assert_array_equal(parameters[-1], saved['final'])
    values = np.empty((count, agents, len(names)))
    gradient_l2 = np.empty_like(values)
    gradient_max = np.empty_like(values)
    total_gradients = np.empty_like(parameters)
    aliases = np.arange(count)
    seen = {}
    last_progress = started
    for snapshot, controls in enumerate(parameters):
        key = hashlib.sha256(controls.tobytes()).digest()
        if key in seen:
            earlier = seen[key]
            aliases[snapshot] = earlier
            values[snapshot] = values[earlier]
            gradient_l2[snapshot] = gradient_l2[earlier]
            gradient_max[snapshot] = gradient_max[earlier]
            total_gradients[snapshot] = total_gradients[earlier]
        else:
            seen[key] = snapshot
            try:
                value, gradient = evaluator.evaluate(controls)
            except Exception:
                np.savez_compressed(artifact_path(directory, 'audit_failure.npz'),snapshot=snapshot,
                    controls=controls,**evaluator.failure_data)
                print(f'{directory.name}: audit failed at snapshot {snapshot}; '
                      'saved audit_failure.npz',flush=True)
                raise
            values[snapshot] = value
            free_gradient = gradient[:, :, evaluator.free]
            gradient_l2[snapshot] = np.linalg.norm(free_gradient, axis=2)
            gradient_max[snapshot] = np.max(np.abs(free_gradient), axis=2)
            total_gradients[snapshot] = gradient.sum(axis=1)
        if perf_counter()-last_progress > 30 or snapshot == count-1:
            print(f'{directory.name}: audited {snapshot+1}/{count} snapshots '
                  f'({perf_counter()-started:.1f}s)', flush=True)
            last_progress = perf_counter()

    term_values = values.sum(axis=1)
    term_gradient_l2 = np.linalg.norm(gradient_l2, axis=1)
    term_gradient_max = gradient_max.max(axis=1)
    active_agents = np.count_nonzero(values > 0, axis=1)
    # Check initial/final and all distinct value, gradient, and active-count peaks.
    selected = {0, count-1}
    for array in (term_values, term_gradient_l2, active_agents):
        selected.update(np.argmax(array, axis=0).tolist())
    selected = sorted({int(aliases[index]) for index in selected})
    verification = []
    for snapshot in selected:
        combined_value, combined_gradient = evaluator.combined(parameters[snapshot])
        np.testing.assert_allclose(term_values[snapshot].sum(), combined_value, rtol=2e-10, atol=2e-9)
        np.testing.assert_allclose(total_gradients[snapshot].ravel(), combined_gradient,
                                   rtol=2e-7, atol=2e-9)
        verification.append(dict(snapshot=snapshot,
            value_error=float(abs(term_values[snapshot].sum()-combined_value)),
            gradient_error_max=float(np.max(np.abs(total_gradients[snapshot].ravel()-combined_gradient)))))
    boundary_checks = []
    if evaluator.weights[3] != 0:
        for side in (0, 1):
            term = 3+side
            peak, peak_agent = np.unravel_index(np.argmax(values[:, :, term]), values[:, :, term].shape)
            boundary_states = {(int(peak), int(peak_agent)),
                               (0, int(np.argmax(values[0, :, term]))),
                               (count-1, int(np.argmax(values[-1, :, term])))}
            for snapshot, agent in sorted(boundary_states):
                row = parameters[snapshot, agent]
                actual_value, actual_gradient = evaluator.boundary(row, evaluator.targets[agent], side)
                reference_value, reference_gradient, error = independent_boundary(
                    row[2*evaluator.ng:], result['settings'], side)
                reference_value *= evaluator.weights[3]
                reference_gradient *= evaluator.weights[3]
                np.testing.assert_allclose(actual_value, reference_value, rtol=2e-8, atol=2e-11)
                np.testing.assert_allclose(actual_gradient[2*evaluator.ng:], reference_gradient,
                                           rtol=2e-7, atol=2e-10)
                boundary_checks.append(dict(side=names[term], snapshot=snapshot, agent=agent,
                    value_error=float(abs(actual_value-reference_value)),
                    gradient_error_max=float(np.max(np.abs(actual_gradient[2*evaluator.ng:]-reference_gradient))),
                    independent_quadrature_error_estimate=error))

    terms = {}
    for index, name in enumerate(names):
        peak = int(np.argmax(term_values[:, index]))
        gradient_peak = int(np.argmax(term_gradient_l2[:, index]))
        terms[name] = dict(
            enabled=bool(evaluator.term_weights[index] != 0), weight=float(evaluator.term_weights[index]),
            strict_positive_in_any_recorded_state=bool(np.any(values[:, :, index] > 0)),
            first_positive_snapshot=_first_positive(term_values[:, index]),
            initial_value=float(term_values[0, index]), final_value=float(term_values[-1, index]),
            minimum_per_agent_value=float(values[:, :, index].min()),
            negative_per_agent_value_count=int(np.count_nonzero(values[:, :, index] < 0)),
            peak_value=float(term_values[peak, index]), peak_value_snapshot=peak,
            initial_active_agents=int(active_agents[0, index]), final_active_agents=int(active_agents[-1, index]),
            maximum_active_agents=int(active_agents[:, index].max()),
            maximum_active_agents_snapshot=int(np.argmax(active_agents[:, index])),
            agents_ever_positive=int(np.count_nonzero(np.any(values[:, :, index] > 0, axis=0))),
            peak_free_gradient_l2=float(term_gradient_l2[gradient_peak, index]),
            peak_free_gradient_l2_snapshot=gradient_peak,
            peak_free_gradient_max=float(term_gradient_max[:, index].max()),
            initial_free_gradient_l2=float(term_gradient_l2[0, index]),
            final_free_gradient_l2=float(term_gradient_l2[-1, index]),
            agents=[dict(agent=agent,
                first_positive_snapshot=_first_positive(values[:, agent, index]),
                peak_value=float(values[:, agent, index].max()),
                peak_value_snapshot=int(np.argmax(values[:, agent, index])),
                peak_free_gradient_l2=float(gradient_l2[:, agent, index].max()),
                peak_free_gradient_l2_snapshot=int(np.argmax(gradient_l2[:, agent, index])),
                peak_free_gradient_max=float(gradient_max[:, agent, index].max()))
                for agent in range(agents)])
    total_free = total_gradients[:, :, evaluator.free]
    total_gradient_l2 = np.linalg.norm(total_free.reshape(count, -1), axis=1)
    total_gradient_max = np.max(np.abs(total_free), axis=(1, 2))
    np.testing.assert_allclose(term_values[-1].sum(), result['value'], rtol=2e-10, atol=2e-9)
    np.testing.assert_allclose(total_gradient_l2[-1], result['history'][-1]['gradient_norm'],
                               rtol=1e-5, atol=2e-9)
    # Preserve raw magnitudes; a positive floating-point residue is not evidence
    # of a strong optimization effect. These are labeled magnitude bins, not
    # alternative definitions of activation or changed stopping tolerances.
    value_levels = np.array([0., 1e-12, 1e-9, 1e-6, 1e-3, 1.])
    magnitude_counts = np.stack([np.count_nonzero(values > level, axis=1) for level in value_levels], axis=-1)
    output = artifact_path(directory, 'iteration_energy_audit.npz')
    np.savez_compressed(output, names=np.array(names), weighted_values=values,
        free_gradient_l2=gradient_l2, free_gradient_max=gradient_max,
        total_free_gradient_l2=total_gradient_l2, total_free_gradient_max=total_gradient_max,
        total_term_values=term_values, total_term_free_gradient_l2=term_gradient_l2,
        active_agents=active_agents, value_levels=value_levels, value_magnitude_agent_counts=magnitude_counts,
        alias_of_snapshot=aliases, kind=recorded['kind'], iteration=recorded['iteration'],
        solver_status=recorded['solver_status'])
    report = dict(scope='All recorded states in this solve segment; excludes prior stages and rejected trials.',
        warm_started_from=result.get('warm_started_from'),continued_from=result.get('continued_from'),
        starts_at_original_fixture=bool(np.array_equal(expected_start,saved['initial'])),
        settings=result['settings'], weights=result['weights'], agents=agents, snapshots=count,
        distinct_snapshots=len(seen), solver_status=result['status'],
        sampled_wall_feasibility=sampled_wall_feasibility(result['settings'], evaluator.wall_enabled,
                                                        agents, count, len(seen)),
        snapshot_labels=[dict(snapshot=i, kind=str(recorded['kind'][i]),
            callback_iteration=int(recorded['iteration'][i]), solver_status=int(recorded['solver_status'][i]),
            alias_of_snapshot=int(aliases[i])) for i in range(count)],
        activation_definition='Strict positive weighted energy; no numerical cutoff.',
        magnitude_interpretation='Peak values and free gradients are reported separately; tiny positive residues alone do not establish a strong optimization effect.',
        negative_value_policy='Raw signed kernel outputs are preserved. Negative value counts and minima are reported per term; no clipping or projection is applied.',
        negative_weighted_value_failure_threshold=-NEGATIVE_VALUE_TOLERANCE,
        value_magnitude_levels=value_levels.tolist(),
        maximum_agents_above_value_levels={name: magnitude_counts[:, index].max(axis=0).tolist()
                                           for index, name in enumerate(names)},
        terms=terms, combined_objective_verification=verification,
        independent_boundary_verification=boundary_checks,
        boundary_component_arithmetic='Original controls and sampled gaps in numpy.longdouble; no control transformation.',
        boundary_reference_arithmetic='mpmath, 60 digits, implemented float cubic coefficients.',
        final_total_value=float(term_values[-1].sum()), final_free_gradient_l2=float(total_gradient_l2[-1]),
        final_free_gradient_max=float(total_gradient_max[-1]), audit_seconds=perf_counter()-started,
        pair_feasibility=dict(enabled=bool(evaluator.pair_weight), settings=evaluator.pair_settings,
            minimum_recorded_distance=evaluator.minimum_pair_distance if evaluator.pair_weight else None,
            distinct_active_pairs=len(evaluator.active_pairs)),
        arrays_file=output.name, plot_file='iteration_energy_history.png')
    (artifact_path(directory, 'iteration_energy_audit.json')).write_text(json.dumps(report, indent=2))
    plot_history(directory, term_values, term_gradient_l2, active_agents, values.max(axis=1), names=names)
    print(json.dumps({name: {key: term[key] for key in ('agents_ever_positive', 'peak_value',
                       'peak_free_gradient_l2')} for name, term in terms.items()}, indent=2), flush=True)
    return report


def plot_history(directory, term_values, term_gradients, active_agents, maximum_agent_values, names=NAMES):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True, constrained_layout=True)
    series = (term_values, term_gradients, active_agents, maximum_agent_values)
    labels = ('Total weighted energy', 'Free-gradient L2 norm',
              'Agents with strictly positive energy', 'Largest per-agent weighted energy')
    for axis, data, label in zip(axes.flat, series, labels):
        for index, name in enumerate(names):
            axis.plot(data[:, index], label=name, linewidth=1.4)
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
        if label != labels[2]:
            axis.set_yscale('symlog', linthresh=1e-12)
        axis.set_xlabel('Recorded snapshot: initial, accepted steps, final')
    axes[0, 0].legend(ncol=2, fontsize=9)
    figure.suptitle('Energy activation throughout the accepted optimization trajectory')
    figure.savefig(artifact_path(directory, 'iteration_energy_history.png'), dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    audit_iterations(parser.parse_args().directory)
