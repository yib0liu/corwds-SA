"""Audit saved solves, including backward progress and circle-softmin walls.

python -m mathnew.tests.audit_energy_activation RESULT_DIRECTORY [...]
"""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline, PPoly
from scipy.special import logsumexp

from mathnew._cpp import energy
from mathnew.src.time_domain import validate_time_map
from mathnew.tests.visualize_curves import diagnostics, knots


def circle_field_reference(points, centers, geometry, *, gradient=False):
    """Independent NumPy/SciPy field; bounded batches also support dense diagnostics."""
    values, gradients = [], []
    for start in range(0, len(points), 256):
        delta = points[start:start+256, None, :] - centers[None, :, :]
        rho = np.linalg.norm(delta, axis=2)
        logits = -geometry['beta'] * (rho-geometry['circle_radius'])
        normalizer = logsumexp(logits, axis=1)
        values.append(-normalizer/geometry['beta'])
        if gradient:
            if np.any(rho <= 0):
                raise ValueError('Circle-field gradient is undefined at a circle center')
            probabilities = np.exp(logits-normalizer[:, None])
            gradients.append(np.einsum('qm,qma->qa', probabilities, delta/rho[:, :, None]))
    return np.concatenate(values), np.concatenate(gradients) if gradient else None


def wall_reference(cg, cfg, centers, geometry, diagnostic_samples):
    """Sampled wall value/control gradient plus a denser, non-certifying gap audit."""
    ng, nd = cfg['n_g'], cfg['n_d']
    samples = cfg['wall_samples']
    basis = BSpline(knots(ng, cfg['k_g']), np.eye(ng), cfg['k_g']-1)
    parameter = np.linspace(0., 1., samples)
    N = basis(parameter)
    field, field_gradient = circle_field_reference(N@cg, centers, geometry, gradient=True)
    gap = field-cfg['radius']
    if not np.all(np.isfinite(gap) & (gap > 0)):
        raise ValueError(f'Sampled wall gap is invalid: {gap.min()}')
    h = cfg['wall_activation_distance']
    active = gap < h
    d = gap[active]
    difference, logarithm = d-h, np.log(d/h)
    barrier = -difference**2*logarithm
    derivative = -2*difference*logarithm-difference**2/d
    weights = np.full(samples, 1/(samples-1))
    weights[[0, -1]] *= .5
    value = np.dot(weights[active], barrier)
    gradient = np.zeros(2*ng+nd)
    gradient[:2*ng] = np.einsum('qi,q,qa->ia', N[active], weights[active]*derivative,
                               field_gradient[active]).ravel()
    dense_parameter = np.linspace(0., 1., diagnostic_samples)
    dense_gap = circle_field_reference(basis(dense_parameter)@cg, centers, geometry)[0]-cfg['radius']
    if not np.all(np.isfinite(dense_gap)):
        raise ValueError('Nonfinite dense diagnostic wall gap')
    return value, gradient, dict(
        min_sampled_gap_m=float(gap.min()), active_samples=int(np.count_nonzero(active)),
        min_dense_gap_m=float(dense_gap.min()),
        dense_min_parameter=float(dense_parameter[np.argmin(dense_gap)]),
        dense_nonpositive_samples=int(np.count_nonzero(dense_gap <= 0)),
    )


def backward_motion(controls, cfg):
    """Independent cubic roots: rate extrema and total backward parameter travel."""
    records = []
    t1, ng, nd = cfg['t1'], cfg['n_g'], cfg['n_d']
    for index, row in enumerate(controls):
        curve = BSpline(knots(nd, 4), row[2*ng:], 3)
        rate = curve.derivative()
        polynomial = PPoly.from_spline(rate)
        stationary = polynomial.derivative().roots(extrapolate=False)
        candidates = np.r_[np.unique(knots(nd, 4)),
                           stationary[np.isfinite(stationary) & (stationary>0) & (stationary<1)]]
        minimum = float(rate(candidates).min()/t1)
        roots = polynomial.roots(extrapolate=False)
        cuts = np.unique(np.r_[np.unique(knots(nd, 4)), roots[np.isfinite(roots) & (roots>0) & (roots<1)]])
        spatial = BSpline(knots(ng, cfg['k_g']), row[:2*ng].reshape(ng, 2), cfg['k_g']-1).derivative()
        travel = duration = distance = 0.
        for a, b in zip(cuts[:-1], cuts[1:]):
            if rate((a+b)/2) < 0:
                travel -= float(rate.integrate(a, b))
                duration += (b-a)*t1
                lo, hi = float(curve(b)), float(curve(a))
                interior = np.unique(knots(ng, cfg['k_g']))
                distance += quad(lambda s: float(np.linalg.norm(spatial(s))), lo, hi,
                                 points=interior[(interior>lo) & (interior<hi)], epsabs=1e-12)[0]
        records.append(dict(agent=index, min_g_dot=minimum, backward_progress=travel,
                            backward_seconds=duration, backward_distance_m=distance))
    return dict(rate_threshold=-1e-10,
                agents_with_backward_rate=sum(r['min_g_dot'] < -1e-10 for r in records),
                min_g_dot=min(r['min_g_dot'] for r in records),
                sum_backward_progress=sum(r['backward_progress'] for r in records),
                max_backward_progress=max(r['backward_progress'] for r in records),
                max_backward_distance_m=max(r['backward_distance_m'] for r in records),
                sum_backward_distance_m=sum(r['backward_distance_m'] for r in records), agents=records)


def audit_saved(directory, *, wall_diagnostic_samples=4097):
    result = json.loads((directory/'results.json').read_text())
    saved = np.load(directory/'curves.npz')
    cfg = result['settings']
    ng, nd = cfg['n_g'], cfg['n_d']
    D = 2*ng+nd
    weights = np.asarray(result['weights'])
    h = cfg['activation_distance']
    temporal = BSpline(knots(nd, 4), np.eye(nd), 3)
    free = np.ones((len(saved['initial']), D), dtype=bool)
    free[:, [0, 1, 2*ng]] = False
    wall_enabled = result['wall_enabled'] and cfg.get('wall_weight', 0.) != 0.
    field = None
    if wall_enabled:
        if wall_diagnostic_samples < cfg['wall_samples']:
            raise ValueError('Wall diagnostics must use at least as many points as the wall energy')
        centers, geometry = saved['centers'], result['geometry']
        field = partial(energy.circle_sdf, centers=centers, **geometry)
    reverse_weight = cfg.get('reverse_weight', 0.)
    names = ('squared_length', 'target', 'speed', 'lower', 'upper')
    if reverse_weight:
        names += ('reverse',)
    if wall_enabled:
        names += ('wall',)
    report = {'settings': cfg, 'weights': weights.tolist(), 'wall_enabled': wall_enabled, 'states': {}}
    for state in ('initial', 'final'):
        controls = saved[state]
        validate_time_map(controls[:, 2*ng:], n_d=nd, strict=True)
        values = np.zeros((len(controls), len(names)))
        gradients = np.zeros((len(controls), len(names), D))
        integral_errors = []
        wall_records, wall_value_errors, wall_gradient_errors = [], [], []
        for agent, (row, target) in enumerate(zip(controls, saved['targets'])):
            cg, cd = row[:2*ng].reshape(ng, 2).copy(), row[2*ng:].copy()
            terms = (
                energy.squared_length_energy(cg, cd, cfg['length_samples'], n_g=ng, n_d=nd, k=cfg['k_g']),
                energy.target_energy(cg, cd, target, n_g=ng, n_d=nd),
                energy.speed_energy(cg, cd, cfg['t1'], cfg['time_samples'],
                                    v_max=cfg['v_max'], n_g=ng, n_d=nd, k_g=cfg['k_g']),
            )
            for index, (value, gradient, _) in enumerate(terms):
                values[agent, index] = weights[index]*value
                gradients[agent, index] = weights[index]*gradient
            # Independent SciPy basis/integrator separates lower and upper terms.
            # Activation crossings prevent a narrow active interval being skipped.
            for side in (0, 1):
                sign = 1 if side == 0 else -1
                gap = BSpline(knots(nd, 4), cd if side == 0 else 1-cd, 3)
                poly = PPoly.from_spline(gap)
                activation = PPoly(poly.c.copy(), poly.x)
                activation.c[-1] -= h
                points = np.r_[np.unique(poly.x), poly.derivative().roots(extrapolate=False),
                               activation.roots(extrapolate=False)]
                points = np.unique(points[np.isfinite(points) & (points > 0) & (points < 1)])
                def integrand(tau):
                    d = float(gap(tau))
                    if d <= 0:
                        raise ValueError(f'Invalid {state} gap {d}, agent {agent}, tau {tau}')
                    if d >= h:
                        return np.zeros(1+nd)
                    delta, logarithm = d-h, np.log(d/h)
                    b = -delta**2*logarithm
                    derivative = -2*delta*logarithm-delta**2/d
                    return cfg['t1']*np.r_[b, sign*derivative*temporal(tau)]
                integral, error = quad_vec(integrand, 0., 1., points=points,
                                           epsabs=1e-12, epsrel=1e-10)
                values[agent, 3+side] = weights[3]*integral[0]
                gradients[agent, 3+side, 2*ng:] = weights[3]*integral[1:]
                integral_errors.append(float(error))
            reference = energy.time_range_energy(cg, cd, cfg['t1'], cfg['time_samples'],
                activation_distance=h, n_g=ng, n_d=nd,
                quadrature_rtol=cfg['quadrature_rtol'], quadrature_atol=cfg['quadrature_atol'])
            np.testing.assert_allclose(values[agent, 3:5].sum(), weights[3]*reference[0], rtol=2e-8, atol=2e-11)
            np.testing.assert_allclose(gradients[agent, 3:5].sum(axis=0), weights[3]*reference[1], rtol=2e-7, atol=2e-10)
            if reverse_weight:
                time_curve = BSpline(knots(nd, 4), cd, 3)
                rate_curve = time_curve.derivative()
                roots = PPoly.from_spline(rate_curve).roots(extrapolate=False)
                cuts = np.unique(np.r_[np.unique(knots(nd, 4)), roots[np.isfinite(roots) & (roots>0) & (roots<1)]])
                def reverse_integrand(tau):
                    rate = float(rate_curve(tau))/cfg['t1']
                    if rate >= 0:
                        return np.zeros(1+nd)
                    return cfg['t1']*np.r_[-rate**3/3, -rate**2*temporal(tau, nu=1)/cfg['t1']]
                integral, _ = quad_vec(reverse_integrand, 0., 1., points=cuts[1:-1], epsabs=1e-14, epsrel=1e-10)
                values[agent, 5] = reverse_weight*integral[0]
                gradients[agent, 5, 2*ng:] = reverse_weight*integral[1:]
                actual = energy.reverse_energy(cg, cd, cfg['t1'], n_g=ng, n_d=nd)
                np.testing.assert_allclose(actual[0], integral[0], rtol=1e-8, atol=1e-14)
                np.testing.assert_allclose(actual[1][2*ng:], integral[1:], rtol=1e-8, atol=1e-12)
            if wall_enabled:
                value, gradient, clearance = wall_reference(cg, cfg, centers, geometry,
                                                            wall_diagnostic_samples)
                actual = energy.wall_energy(cg, cd, field, radius=cfg['radius'],
                    samples=cfg['wall_samples'], activation_distance=cfg['wall_activation_distance'],
                    n_g=ng, n_d=nd, k_g=cfg['k_g'])
                np.testing.assert_allclose(actual[0], value, rtol=2e-9, atol=2e-12)
                np.testing.assert_allclose(actual[1], gradient, rtol=2e-8, atol=2e-10)
                wall_value_errors.append(float(abs(actual[0]-value)))
                wall_gradient_errors.append(float(np.max(np.abs(actual[1]-gradient))))
                index = names.index('wall')
                values[agent, index] = cfg['wall_weight']*value
                gradients[agent, index] = cfg['wall_weight']*gradient
                wall_records.append(dict(agent=agent, **clearance))
        total_gradient = gradients.sum(axis=1)
        joint = energy.joint_energy(controls, saved['targets'], weights, sdf=field, derivative_order=1,
                                   **{key: value for key, value in cfg.items() if key != 'k_d'})
        np.testing.assert_allclose(values.sum(), joint[0], rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose(total_gradient.ravel(), joint[1], rtol=2e-7, atol=2e-9)
        stats, _, _ = diagnostics(controls, cfg, saved['targets'])
        report['states'][state] = dict(
            terms={name: dict(weighted_value=float(values[:, index].sum()),
                             active_agents=int(np.count_nonzero(values[:, index] > 0)),
                             free_gradient_l2=float(np.linalg.norm(gradients[:, index][free])))
                   for index, name in enumerate(names)},
            total_value=float(values.sum()), free_gradient_l2=float(np.linalg.norm(total_gradient[free])),
            independent_range_integral_error_estimate_max=max(integral_errors),
            continuous_time_map_valid=True, motion_diagnostics=stats,
            backward_motion=backward_motion(controls, cfg),
        )
        if wall_enabled:
            report['states'][state]['wall_clearance'] = dict(
                energy_samples_per_agent=cfg['wall_samples'],
                diagnostic_samples_per_agent=wall_diagnostic_samples,
                whole_curve_certificate=False,
                min_sampled_gap_m=min(r['min_sampled_gap_m'] for r in wall_records),
                active_sample_count=sum(r['active_samples'] for r in wall_records),
                min_dense_gap_m=min(r['min_dense_gap_m'] for r in wall_records),
                agents_with_dense_nonpositive_gap=sum(r['dense_nonpositive_samples'] > 0 for r in wall_records),
                independent_value_error_max=max(wall_value_errors),
                independent_gradient_error_max=max(wall_gradient_errors), agents=wall_records)
    report['each_term_active_in_initial_or_final'] = {
        name: any(report['states'][state]['terms'][name]['active_agents'] > 0 for state in ('initial', 'final'))
        for name in names}
    np.testing.assert_allclose(report['states']['final']['total_value'], result['value'], rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(report['states']['final']['free_gradient_l2'],
                               result['history'][-1]['gradient_norm'], rtol=1e-5, atol=2e-9)
    (directory/'energy_activation_audit.json').write_text(json.dumps(report, indent=2))
    print(f"{directory}: {report['each_term_active_in_initial_or_final']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--wall-diagnostic-samples', type=int, default=4097)
    args = parser.parse_args()
    for directory in args.directories:
        audit_saved(directory, wall_diagnostic_samples=args.wall_diagnostic_samples)
