"""Audit saved no-wall solves, including an optional backward-progress term.

python -m mathnew.tests.audit_energy_activation RESULT_DIRECTORY [...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.interpolate import BSpline, PPoly

from mathnew._cpp import energy
from mathnew.src.time_domain import validate_time_map
from mathnew.tests.visualize_curves import diagnostics, knots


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


def audit_saved(directory):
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
    assert not result['wall_enabled'], 'This audit covers runs with walls disabled'
    reverse_weight = cfg.get('reverse_weight', 0.)
    names = ('squared_length', 'target', 'speed', 'lower', 'upper')
    if reverse_weight:
        names += ('reverse',)
    report = {'settings': cfg, 'weights': weights.tolist(), 'states': {}}
    for state in ('initial', 'final'):
        controls = saved[state]
        validate_time_map(controls[:, 2*ng:], n_d=nd, strict=True)
        values = np.zeros((len(controls), len(names)))
        gradients = np.zeros((len(controls), len(names), D))
        integral_errors = []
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
        total_gradient = gradients.sum(axis=1)
        joint = energy.joint_energy(controls, saved['targets'], weights, derivative_order=1,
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
    args = parser.parse_args()
    for directory in args.directories:
        audit_saved(directory)
